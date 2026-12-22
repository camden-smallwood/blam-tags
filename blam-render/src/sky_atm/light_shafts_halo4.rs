//! Halo 4's volumetric light shafts on the wgpu renderer (package W1c;
//! 1-h4 §5.6): `c_screen_postprocess::RenderLightShaftBuffer` (M
//! `0x1408BD370`, decompiled), the engine rule and constants in
//! `blam_sim::sky_atm::light_shafts_halo4`.
//!
//! Three passes on the screen quad, each a translated explicit shader:
//!
//! | # | Pass | From → to |
//! |---|---|---|
//! | 1 | 209 (`globals\materials\light_shafts` → `volumetric_light_shafts`) entry 0, the near mask | accumulation (+ depth) → temp (½) |
//! | 2 | 159 `downsample_block_bloom_2x2` entry 3 (luminance in alpha) | temp → temp2 (¼) |
//! | 3 | 209 entry 1, the march toward the sun | temp2 → shafts (¼) |
//!
//! The surfaces (MCC table `0x1424A6000`: `aux_volumetric_light_shafts_temp`,
//! `_temp2` R16G16B16A16_UNORM, the result R8G8B8A8) use UNORM8 for the
//! two temps when the submitting device cannot render and sample UNORM16.
//! The bloom then adds the result: `postprocess_bloom_buffer` (M
//! `0x1408BF920`) runs explicit 10 entry 1 (`add_three_ps`, `+ 1 · shafts`)
//! for the small add, which [`shafted_small_add`] puts in place of the
//! chain's binary add for a view whose shafts ran.
//!
//! Explicit 209's march uses the ordinary material registers, including the
//! animated `mask_map` transform. The extract and luminance passes do not
//! sample the material.

use std::sync::Arc;

use blam_sim::sky_atm::atmosphere_fog_halo4::Halo4Atmosphere;
use blam_sim::sky_atm::light_shafts_halo4::{Halo4LightShaftConstants, Halo4LightShaftSource, halo4_light_shaft_constants, halo4_light_shaft_source};
use blam_sim::sky_atm::patchy_fog_halo4::{Halo4LightShaft, Halo4PatchyFogLevel};
use blam_sim::bitmaps::bitmap_images::LodBias;
use blam_sim::render_methods::material_halo4::{bake_material, h4_sampler};
use blam_sim::render_methods::material_submit_halo4::{DrawnObject, H4Draw, H4Submit};
use blam_sim::render_methods::render_method_types::{Gen3Value, Gen3Values};
use blam_tags::material::{Material, MaterialShader};
use blam_tags::math::RealPoint3d;

use crate::render::screen_postprocess_halo4::{H4BloomLayer, H4BloomSettings};
use crate::decorators::decorators_halo4::{TechniqueRef, share_slot_samplers, translated_pass_with};
use crate::sky_atm::atmosphere_fog_halo4::fog_layout;
use crate::render::views::render_player_view_halo4::BILINEAR_CLAMP;
use crate::render::views::render_player_view_halo4::H4Exposure;
use crate::render::views::render_player_view_halo4::h4_level_frame_value;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_shade::shader_compiler::material_shader_halo4::ExplicitStage;
use crate::rasterizer::rasterizer_shader_definitions_halo4::h4_explicit_path;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use blam_sim::render::render_view::{View, mat_vec};
use crate::render::views::render_player_view::{BitmapSource, constant_texture};
use crate::render_methods::render_method_submit::{MemberValue, baked_sampler, write_member};
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::{PassState, SamplerState, ShaderId};
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::{ClearValues, TargetRef};
use crate::render::{PassFilter, Select, StageDesc, StageKind, StageView, TargetDesc, TargetSet};
use blam_shade::interface::{TextureKind as InterfaceTextureKind, WgpuInterface};
use blam_tags::tag_file_backends::TagSource;

/// `volumetric_light_shafts`' and the bloom downsample's places in
/// `rasterizer_globals.explicit shaders`.
pub const LIGHT_SHAFTS_EXPLICIT: usize = 209;
pub const BLOOM_DOWNSAMPLE_EXPLICIT: usize = 159;

pub const SHAFT_EXTRACT: EntryName = EntryName("halo4_shaft_extract");
pub const SHAFT_DOWNSAMPLE: EntryName = EntryName("halo4_shaft_downsample");
pub const SHAFT_MARCH: EntryName = EntryName("halo4_shaft_march");

/// The three surfaces: temp (½), temp2 (¼), the result (¼), as `game`
/// makes them. H2AMP's surface table (halo2a_tag_test `0x1424A74D8`, 88-byte
/// rows, the format at +24) makes all three (47, 48, 49) R8G8B8A8_UNORM
/// (28), so the extract's average and the downsample's luminance (alpha,
/// what the march reads) clamp to [0, 1] in 8 bits. Halo 4's table
/// (halo4_tag_test `0x1424A6008`) makes the two temps R16G16B16A16_UNORM
/// (11). Keep that preferred format in the CPU frame; the executor resolves
/// it against the submitting device, including after a device replacement.
pub fn shaft_targets(game: blam_tags::game::GameId) -> Vec<TargetDesc> {
    shaft_targets_for(game, true)
}

const SHAFT_TEMP: &str = "aux_volumetric_light_shafts_temp";
const SHAFT_TEMP2: &str = "aux_volumetric_light_shafts_temp2";

/// [`shaft_targets`] with the device's UNORM16 support given. Without it,
/// Halo 4's temps fall back to Rgba8Unorm: the same clamp to [0, 1] in the
/// write, at 8 bits where the game keeps 16 (a precision difference only on
/// such devices).
pub fn shaft_targets_for(game: blam_tags::game::GameId, unorm16: bool) -> Vec<TargetDesc> {
    let temp = if game != blam_tags::game::GameId::Halo2Amp && unorm16 { wgpu::TextureFormat::Rgba16Unorm } else { wgpu::TextureFormat::Rgba8Unorm };
    vec![
        TargetDesc::divided(SHAFT_TEMP, temp, 2),
        TargetDesc::divided(SHAFT_TEMP2, temp, 4),
        TargetDesc::divided("aux_volumetric_light_shafts", wgpu::TextureFormat::Rgba8Unorm, 4),
    ]
}

/// Only the two Halo 4 shaft temps opt into this fallback. An explicit
/// UNORM8 target (including H2AMP) or any other target keeps its format.
pub(crate) fn shaft_target_format(target: &TargetDesc, unorm16_targets: bool) -> wgpu::TextureFormat {
    if !unorm16_targets
        && target.format == wgpu::TextureFormat::Rgba16Unorm
        && matches!(target.name, SHAFT_TEMP | SHAFT_TEMP2)
    {
        wgpu::TextureFormat::Rgba8Unorm
    } else {
        target.format
    }
}

/// The result surface, the shafts' targets starting at frame target `base`.
pub fn shaft_result(base: u32) -> TargetRef {
    TargetRef::Frame(base + 2)
}

/// The sampler groups: the depth, the source, the mask map, the rest.
pub fn shaft_sampler_group(name: &str) -> u32 {
    if name.contains("depth") {
        0
    } else if name.contains("source") || name.contains("surface") {
        1
    } else if name.contains("mask_map") {
        2
    } else {
        3
    }
}

/// Keep the coordinate-sensitive parts of the translated shader in DX11
/// screen space. The frame stores render targets upside down; the bitmap
/// mask is an ordinary texture and does not share that convention.
fn shaft_screen_coordinates(kind: ShaftPassKind) -> Option<(&'static str, blam_shade::hlsl::emit::ScreenCoordinates<'static>)> {
    use blam_shade::hlsl::emit::ScreenCoordinates;
    match kind {
        // Pair the depth gathered by UV with the color loaded by
        // SV_Position * 2 and integer offsets, all in DX11 coordinates.
        ShaftPassKind::Extract => Some(("LightShaftNearMaskPS", ScreenCoordinates::FlippedHalfResolution {
            source: "source_sampler",
            depth: "depth_sampler",
        })),
        // The march walks in storage UVs; only the bitmap mask angle
        // uses the DX11 screen direction.
        ShaftPassKind::March => Some(("LightShaftRenderPS", ScreenCoordinates::FlippedAtan2Y)),
        ShaftPassKind::Downsample => None,
    }
}

/// The screen position of `eye + direction` in the march's texcoords; `None`
/// behind the camera. The source's `ps_screen_sun_pos` is the window's (v
/// down) and the march walks from the quad's texcoord toward it. Here every
/// stage's y is turned over (the top of the view on the last row) and
/// [`fog_quad`](crate::sky_atm::atmosphere_fog_halo4::fog_quad)'s texcoord v is the stored row's,
/// `(1 + y) / 2` of the unturned corner: 1 at the top of the view. So the
/// sun's v is `(1 + y) / 2` too; the window's `(1 − y) / 2` walked every
/// shaft toward the sun mirrored top to bottom (z11_valhalla: the near
/// mountains below the sun's mirror masked a wedge out of the sky).
pub fn sun_uv(view: &View, direction: [f32; 3]) -> Option<[f32; 2]> {
    let p = view.position;
    let eye = mat_vec(&view.view, [p[0] + direction[0], p[1] + direction[1], p[2] + direction[2], 1.0]);
    // H2AMP Sapien 0x140C47B2D / H4 0x140C494F2 check the affine
    // camera-space Z. At equality the projection helper has zeroed
    // screen XY, but the outer gate still accepts it (storage V = 1).
    if !eye[2].is_finite() || eye[2] > -1e-4 {
        return None;
    }
    if eye[2] == -1e-4 {
        return Some([0.0, 1.0]);
    }
    let clip = mat_vec(&view.projection, eye);
    if clip[3] == 0.0 { return None; }
    Some([clip[0] / clip[3] * 0.5 + 0.5, 0.5 + clip[1] / clip[3] * 0.5])
}

/// The stored depth `distance` ahead (the near mask's threshold).
pub fn depth_ahead(view: &View, distance: f32) -> f32 {
    let clip = mat_vec(&view.projection, [0.0, 0.0, -distance, 1.0]);
    if clip[3].abs() > 1e-12 { clip[2] / clip[3] } else { 0.0 }
}

/// Which of the three a pass is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaftPassKind {
    Extract,
    Downsample,
    March,
}

impl ShaftPassKind {
    /// The entry submitted to the explicit shader, including the material
    /// phase selection for the march (H2AMP Sapien `0x140C477D0`).
    fn technique(self) -> usize {
        match self {
            Self::Extract => 0,
            Self::Downsample => 3,
            Self::March => 1,
        }
    }

    fn pixel_size(self, scene_size: [u32; 2]) -> [f32; 4] {
        // H2AMP Sapien 0x140C48F10 derives this from the source, not the
        // destination. Only the march reads it; its surfaces are the same size.
        let divisor = match self {
            Self::Extract => 1,
            Self::Downsample => 2,
            Self::March => 4,
        };
        let [width, height] = TargetDesc::divided("", wgpu::TextureFormat::Rgba8Unorm, divisor)
            .size_at(scene_size).map(|side| side as f32);
        [width.recip(), height.recip(), width, height]
    }
}

fn shaft_material(reader: &TagLoader) -> Result<Material, String> {
    let path = h4_explicit_path(reader, LIGHT_SHAFTS_EXPLICIT, ExplicitStage::Pixel)?;
    let tag = reader.load(&path, "material", *b"mat ").map_err(|e| format!("{path}: {e}"))?;
    let material = Material::from_tag(&tag);
    if material.shader.is_empty() {
        return Err(format!("{path} names no material shader"));
    }
    Ok(material)
}

struct ShaftMaterial {
    submit: H4Submit,
    baked: Gen3Values,
    mask_map: Vec<MaterialTexture>,
    mask_bias: LodBias,
}

impl ShaftMaterial {
    fn new(reader: &TagLoader, tag_source: &TagSource, material: &Material) -> Result<Self, String> {
        let tag = reader.load(&material.shader, "material_shader", *b"mats")
            .map_err(|e| format!("{}: {e}", material.shader))?;
        let shader = MaterialShader::from_tag(&tag);
        let mut kinds = Default::default();
        let bake = bake_material(reader, material, &shader, &mut kinds);
        // Sapien 0x140C21150 passes the explicit entry to 0x140C25E20.
        // 0x140C06420 maps entry 1 to phase 1; 0x140C26080 tests that
        // phase for both pixel registers and texture transforms.
        let mut submit = H4Submit::new(bake, ShaftPassKind::Extract.technique(), ShaftPassKind::March.technique(), None);
        let mut mask_map = Vec::new();
        let mut mask_bias = LodBias::NONE;
        if let Some(mask) = submit.textures().iter().find(|t| t.parameter == "mask_map" && !t.vertex) {
            let sampler = baked_sampler(h4_sampler(mask));
            mask_bias = LodBias { mode: mask.mip_bias_mode & 0xf, by_height: false };
            let count = mask.frame_index_function.map_or(1, |_| {
                reader.load(&mask.bitmap, "bitmap", *b"bitm").ok()
                    .and_then(|tag| blam_tags::bitmap::Bitmap::new(&tag).ok().map(|bitmap| {
                        (0..).take_while(|&i| bitmap.image(i).is_some()).count()
                    }))
                    .unwrap_or(1).clamp(1, i16::MAX as usize + 1)
            });
            mask_map = (0..count).map(|image| BitmapSource {
                source: tag_source.clone(), path: mask.bitmap.clone(), image: image as i16, kind: InterfaceTextureKind::D2,
            }.texture(sampler)).collect();
            if let Some(index) = mask.frame_index_function {
                submit.add_frames("mask_mapTexture".to_owned(), index, count);
            }
        }
        let baked = submit.baked_values();
        Ok(Self { submit, baked, mask_map, mask_bias })
    }

    fn values(&self, time: f32) -> Gen3Values {
        let mut values = self.baked.clone();
        let screen = DrawnObject { values: None, time, owner: 0 };
        values.extend(self.submit.draw_values(H4Draw::Lit, &screen, [[0.0; 4]; 3]));
        values
    }
}

/// This view's values for a pass.
#[derive(Debug, Clone, Copy)]
struct ShaftView {
    constants: Halo4LightShaftConstants,
    near_mask_depth: f32,
}

impl ShaftView {
    /// Capture the mask depth and light for this view. The material and its
    /// texture bindings are shared; its animation reads the clock of the
    /// scene submitted with the frame.
    fn draw(self, pass: &H4ShaftPass) -> StageKind {
        let row = |v| MemberValue::Value(Gen3Value::Floats(v));
        let constants: Arc<[_]> = match pass.kind {
            ShaftPassKind::Extract => Arc::from([
                ("ps_scale", row([self.near_mask_depth, 0.0, 0.0, 0.0])),
                ("vs_near_mask_depth", row([self.near_mask_depth; 4])),
            ]),
            // The hosted renderer meters after building the frame. Leave
            // ps_view_exposure to draw_uniforms, which reads the updated value.
            ShaftPassKind::Downsample => return StageKind::Draw,
            ShaftPassKind::March => Arc::from([
                ("vs_near_mask_depth", row([self.near_mask_depth; 4])),
                ("ps_screen_sun_pos", row(self.constants.screen_sun_pos)),
                ("ps_screen_sun_col", row(self.constants.screen_sun_col)),
                ("ps_screen_maximum_range", row(self.constants.screen_maximum_range)),
            ]),
        };
        StageKind::DrawWith { constants, textures: Arc::default() }
    }
}

/// One pass as a material on the screen quad.
pub struct H4ShaftPass {
    kind: ShaftPassKind,
    entry: EntryName,
    stages: Vec<ShaderStage>,
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    /// The texture the source sampler reads (temp, temp2 or the HDR).
    source: TargetRef,
    material: Option<ShaftMaterial>,
    exposure: Arc<H4Exposure>,
}

impl H4ShaftPass {
    /// Pass `kind` reading `source`, its targets from frame target `base`.
    pub fn new(shaders: &mut H4Shaders, tag_source: &TagSource, kind: ShaftPassKind, base: u32) -> Result<Self, String> {
        let reader = crate::host::loader(shaders.host(), tag_source);
        let (path, material) = match kind {
            ShaftPassKind::Downsample => (h4_explicit_path(&reader, BLOOM_DOWNSAMPLE_EXPLICIT, ExplicitStage::Pixel)?, None),
            ShaftPassKind::Extract => (shaft_material(&reader)?.shader, None),
            ShaftPassKind::March => {
                let material = shaft_material(&reader)?;
                let baked = ShaftMaterial::new(&reader, tag_source, &material)?;
                (material.shader, Some(baked))
            }
        };
        let (stages, vertex, fragment, interface) = translated_pass_with(
            shaders, &path, &path, TechniqueRef::Place(kind.technique()), ("screen", "screen"), &[],
            &shaft_sampler_group, "halo4 light shafts", material.is_some(), shaft_screen_coordinates(kind),
        )?;
        let state = PassState { depth_write: false, cull: CullKey::NONE, write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4], ..PassState::default() };
        let pass = PassRef { vertex, fragment: Some(fragment), layout: fog_layout().id(), interface: Some(interface.clone()), state };
        let (entry, source) = match kind {
            ShaftPassKind::Extract => (SHAFT_EXTRACT, TargetRef::Hdr),
            ShaftPassKind::Downsample => (SHAFT_DOWNSAMPLE, TargetRef::Frame(base)),
            ShaftPassKind::March => (SHAFT_MARCH, TargetRef::Frame(base + 1)),
        };
        Ok(Self { kind, entry, stages, pass, interface, source, material, exposure: Arc::new(H4Exposure::preview()) })
    }

    /// The pass reading the level's shared view exposure.
    #[must_use]
    pub fn with_exposure(mut self, exposure: Arc<H4Exposure>) -> Self {
        self.exposure = exposure;
        self
    }

    /// The still material block at scene size `size`. View-specific
    /// constants are supplied by the stage at submission.
    pub fn block(&self, size: [u32; 2]) -> Vec<u8> {
        self.block_at(size, 0.0)
    }

    fn block_at(&self, size: [u32; 2], time: f32) -> Vec<u8> {
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        let material = self.material.as_ref().map(|material| material.values(time));
        let one = |x: [f32; 4]| MemberValue::Value(Gen3Value::Floats(x));
        for member in &block.members {
            let value = match member.name.as_str() {
                "ps_pixel_size" => one(self.kind.pixel_size(size)),
                "ps_scale" => one([1.0; 4]),
                name if name.strip_suffix("_lod_bias").is_some_and(|texture| texture.contains("mask_map")) => {
                    one([self.material.as_ref().map_or(0.0, |m| m.mask_bias.at(size[1])); 4])
                }
                name => match material.as_ref().and_then(|values| values.get(name)).cloned()
                    .or_else(|| h4_level_frame_value(&self.exposure, name)) {
                    Some(value) => MemberValue::Value(value),
                    None => continue,
                },
            };
            write_member(&mut bytes, member, &value);
        }
        bytes
    }
}

impl MaterialPasses for H4ShaftPass {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        for image in self.material.iter().flat_map(|material| &material.mask_map) {
            visit(image.clone(), InterfaceTextureKind::D2);
        }
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.entry).then(|| self.pass.clone())
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if entry != self.entry {
            return Vec::new();
        }
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings
            .iter()
            .map(|binding| match binding.name.as_str() {
                name if name.contains("depth") => MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()),
                name if name.contains("source") || name.contains("surface") => MaterialTexture::frame(self.source, BILINEAR_CLAMP),
                name if name.contains("mask_map") => {
                    self.material.as_ref().and_then(|material| {
                        let screen = DrawnObject { values: None, time: draw.scene.constants.view.time, owner: 0 };
                        let frame = material.submit.frame(name, &screen).unwrap_or(0);
                        material.mask_map.get(frame).cloned()
                    }).unwrap_or_else(|| constant_texture(binding.kind, [255; 4]))
                }
                _ => constant_texture(binding.kind, [255; 4]),
            })
            .collect();
        share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry == self.entry { self.block_at(draw.view.size, draw.scene.constants.view.time) } else { Vec::new() }
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// The level's light shafts.
pub struct H4LightShafts {
    pub level: Arc<Halo4PatchyFogLevel>,
    pub atmosphere: Halo4Atmosphere,
    pub atmosphere_index: Vec<(u8, Vec<Option<u16>>)>,
    pub suns: crate::render::render_patchy_fog_halo4::BspSuns,
    pub quad: u32,
    /// Extract, downsample, march.
    pub passes: [Arc<H4ShaftPass>; 3],
    /// The first of the three frame targets.
    pub base: u32,
}

impl H4LightShafts {
    /// Where the shafts stream from for an eye at `eye` in `cluster`, and
    /// the blended shaft; `None` when they do not run.
    pub fn source(&self, eye: [f32; 3], cluster: Option<(u8, u16)>) -> Option<(Halo4LightShaftSource, Halo4LightShaft)> {
        let camera_bsp = cluster.map(|(bsp, _)| bsp);
        let entry = cluster.and_then(|(bsp, c)| self.atmosphere_index.iter().find(|(b, _)| *b == bsp).and_then(|(_, cs)| cs.get(usize::from(c)).copied().flatten()));
        // AccumFog looks only in this BSP (H4 Sapien 0x140C08FE0; H2AMP
        // tag test 0x140884A30). The fallback search belongs to the shaft
        // source's no-fog-light branch, after the atmosphere blend.
        let camera_sun = self.suns.iter().find(|(bsp, _)| Some(*bsp) == camera_bsp).map(|(_, sun)| *sun);
        let other_suns = self.suns.iter().filter(|(bsp, _)| Some(*bsp) != camera_bsp).map(|(_, sun)| *sun);
        let suns: Vec<_> = camera_sun.into_iter().chain(other_suns).collect();
        let blend = self.level.sample(&self.atmosphere, entry, RealPoint3d { x: eye[0], y: eye[1], z: eye[2] }, camera_sun);
        Some((halo4_light_shaft_source(&blend, &suns)?, blend.shaft))
    }

    /// The view's constants: `None` when the shafts do not run for it.
    pub fn constants(&self, view: &View, cluster: Option<(u8, u16)>) -> Option<Halo4LightShaftConstants> {
        let (source, shaft) = self.source(view.position, cluster)?;
        halo4_light_shaft_constants(&source, &shaft, view.forward, sun_uv(view, source.direction))
    }

    /// The three stages for `view`, none when the shafts do not run.
    pub fn stages(&self, view: View, cluster: Option<(u8, u16)>) -> Vec<StageDesc> {
        let Some(constants) = self.constants(&view, cluster) else { return Vec::new() };
        let held = ShaftView { constants, near_mask_depth: depth_ahead(&view, constants.minimum_caster_distance) };
        let mut stages = shaft_stages(view, self.quad, self.base);
        for (stage, pass) in stages.iter_mut().zip(&self.passes) {
            stage.kind = held.draw(pass);
        }
        stages
    }
}

/// The three passes over `quad` from `view`, the targets from `base`.
pub fn shaft_stages(view: View, quad: u32, base: u32) -> Vec<StageDesc> {
    let visible = VisibleSet { instances: vec![(quad, 1.0)], objects: Vec::new() };
    let stage_view = Arc::new(StageView { view, visible: Some(visible), viewport: None });
    let select = Select { tags: DrawableTags::SCREEN, pass: PassFilter::All };
    let stage = |name: &'static str, entry, target: u32| StageDesc {
        name,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Frame(base + target)], depth: None, inputs: Vec::new() },
        // A pending mask texture or pipeline can skip the quad. Never let a
        // later pass sample another view's extraction or shafts.
        clear: Some(ClearValues { color: Some([0.0; 4]), ..Default::default() }),
        select,
        entry,
        view: Some(stage_view.clone()),
        ..StageDesc::default()
    };
    vec![stage("light shaft extract", SHAFT_EXTRACT, 0), stage("light shaft downsample", SHAFT_DOWNSAMPLE, 1), stage("light shafts", SHAFT_MARCH, 2)]
}

/// The name of the bloom chain's small add (`games::halo4::bloom`).
pub const SMALL_ADD: &str = "halo4 bloom small add";

fn wgsl_float(x: f32) -> String {
    if x.is_finite() { format!("{x:?}") } else { "0.0".to_owned() }
}

/// Explicit 10 entry 1 (`add_three_ps`) as the bloom's passes run it: the
/// small add with the shafts (`scale · small · tiny2.a + tiny2 + 1 ·
/// shafts`, alpha `tiny2.a`), reading the small surface, tiny2, the shafts
/// and the scene (the bloom chain's own reading of sizes and MCC's
/// resolution scale on the colour). Both set `ps_scale.a` to 1 and bind
/// point, bilinear, point with clamp (H4 Sapien `0x140C4B750 → 0x140C4A100`;
/// H2AMP tag test `0x1408BCA00 → 0x1408BB3B0`).
pub fn shafted_add_shader(settings: &H4BloomSettings) -> ShaderStage {
    let c = settings.colors[2];
    let k = [c[0] * settings.intensity, c[1] * settings.intensity, c[2] * settings.intensity];
    let source = format!(
        r#"@group(0) @binding(0) var input0: texture_2d<f32>;
@group(0) @binding(1) var input1: texture_2d<f32>;
@group(0) @binding(2) var input2: texture_2d<f32>;
@group(0) @binding(3) var scene: texture_2d<f32>;

fn point(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {{
    let size = vec2<i32>(textureDimensions(t));
    let p = vec2<i32>(floor(uv * vec2<f32>(size)));
    return textureLoad(t, clamp(p, vec2<i32>(0), size - vec2<i32>(1)), 0);
}}

fn bilinear(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {{
    let size = vec2<i32>(textureDimensions(t));
    let p = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let i0 = vec2<i32>(base);
    let hi = size - vec2<i32>(1);
    let a = textureLoad(t, clamp(i0, vec2<i32>(0), hi), 0);
    let b = textureLoad(t, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
    let c = textureLoad(t, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
    let d = textureLoad(t, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), hi), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}}

fn resolution_scale() -> f32 {{
    let s = vec2<f32>(textureDimensions(scene));
    if (s.x > 1280.0 || s.y > 720.0) {{
        return min(1.0, 921600.0 / (s.x * s.y));
    }}
    return 1.0;
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let target_size = max(floor(vec2<f32>(textureDimensions(scene)) / 4.0 + vec2<f32>(0.5)), vec2<f32>(1.0));
    let uv = frag.xy / target_size;
    let k = vec3<f32>({k0}, {k1}, {k2}) * {factor};
    let b = bilinear(input1, uv);
    let shafts = point(input2, uv);
    return vec4<f32>(k * point(input0, uv).rgb * b.a + b.rgb + shafts.rgb, b.a);
}}
"#,
        k0 = wgsl_float(k[0]),
        k1 = wgsl_float(k[1]),
        k2 = wgsl_float(k[2]),
        factor = if settings.resolution_scaled { "resolution_scale()" } else { "1.0" },
    );
    ShaderStage { label: "halo4 bloom small add with shafts", source: StageSource::Wgsl(Arc::from(source)), entry: "fs_main".to_owned() }
}

/// The settings of the chain a view on camera fx palette entry `entry`
/// takes (`H4BloomLayer::chain`'s choice).
pub fn bloom_settings_of(bloom: &H4BloomLayer, entry: Option<usize>) -> H4BloomSettings {
    let index = entry.and_then(|e| bloom.by_entry.get(e).copied().flatten()).unwrap_or(0);
    bloom.chains.get(index).or_else(|| bloom.chains.first()).map_or(H4BloomSettings::NONE, |(s, _)| *s)
}

/// Every chain's shafted add, once each (the frame registers them).
pub fn shafted_add_shaders(bloom: &H4BloomLayer) -> Vec<ShaderStage> {
    let mut out: Vec<ShaderStage> = Vec::new();
    for (settings, _) in &bloom.chains {
        let shader = shafted_add_shader(settings);
        if !out.iter().any(|known| known.id() == shader.id()) {
            out.push(shader);
        }
    }
    out
}

/// Put the shafted add (`settings`' small colour, the shafts at `result`)
/// in place of the chain's small add in `stages`; false when there is none.
pub fn shafted_small_add(stages: &mut [StageDesc], settings: &H4BloomSettings, result: TargetRef) -> bool {
    let Some(stage) = stages.iter_mut().find(|s| s.name == SMALL_ADD) else { return false };
    let shader = shafted_add_shader(settings);
    let mut inputs = stage.targets.inputs.clone();
    // The chain's inputs end with the scene: small, tiny2, scene.
    let at = inputs.len().saturating_sub(1);
    inputs.insert(at, result);
    stage.targets.inputs = inputs;
    stage.kind = StageKind::FullScreen(shader.id());
    true
}

#[cfg(test)]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::FrameDesc;
    fn kit_source(game: blam_tags::game::GameId) -> Option<blam_tags::tag_file_backends::TagSource> {
            blam_tags::test_kits::game_kit_tags(game).map(|root| blam_tags::tag_file_backends::TagSource::LooseFolder { root, game: Some(game), definitions_root: blam_tags::test_kits::definitions_root() })
        }
    use crate::render::screen_postprocess_halo4::h4_bloom_chain;
    use blam_tags::game::GameId;
    use blam_shade::hlsl::naga_check::naga_check;

    const SETTINGS: H4BloomSettings = H4BloomSettings { highlight: 0.05, inherent: 0.0, self_illum: 5.0, intensity: 3.0, colors: [[1.0; 3]; 3], resolution_scaled: true };

    fn level_view() -> View {
        blam_sim::camera::flying_camera::FlyingCamera { fov_y: 1.0, ..Default::default() }.view([640, 360])
    }

    /// The sun straight ahead lands at the centre; one behind lands
    /// nowhere (the control); the near mask's depth is `near / distance`.
    #[test]
    fn the_sun_projects_onto_the_screen() {
        let view = level_view();
        let uv = sun_uv(&view, view.forward).expect("ahead");
        assert!((uv[0] - 0.5).abs() < 1e-5 && (uv[1] - 0.5).abs() < 1e-5);
        assert!(sun_uv(&view, view.forward.map(|c| -c)).is_none());
        assert!(depth_ahead(&view, 100.0) < depth_ahead(&view, 10.0), "farther is smaller (reversed)");
    }

    #[test]
    fn the_shaft_sun_gate_uses_eye_z_before_projection() {
        let mut view = level_view();
        // Give W a different scale, so gating on it will fail the control.
        view.projection[2][3] = -4.0;
        let epsilon = 1e-4_f32;
        assert_eq!(sun_uv(&view, [epsilon.next_down(), 1.0, 0.0]), None);
        assert_eq!(sun_uv(&view, [epsilon, 1.0, 0.0]), Some([0.0, 1.0]));
        let uv = sun_uv(&view, [epsilon.next_up(), 1.0, 0.0]).expect("positive facing and far enough forward");
        assert!(uv[0].abs() > 1.0, "an offscreen light is allowed: {uv:?}");
    }

    /// A sun at the top edge of the view lands on the texcoord v the fog
    /// quad's top corners carry (the corner the camera's clip y +1 meets
    /// before the turn), so the march walks up the picture toward it. The
    /// control: a sun at the bottom edge lands on the bottom corners' v.
    #[test]
    fn the_sun_lands_on_the_quads_texcoords() {
        use crate::sky_atm::atmosphere_fog_halo4::fog_quad;
        use crate::render_methods::render_method_submit::MaterialId;
        let view = level_view();
        let quad = fog_quad(&[MaterialId(0)]);
        // (clip y, texcoord v) of each corner: floats 1 and 3 of 8.
        let corners: Vec<(f32, f32)> = quad.vertices.chunks(32).map(|v| (f32::from_le_bytes(v[4..8].try_into().unwrap()), f32::from_le_bytes(v[12..16].try_into().unwrap()))).collect();
        let v_at = |y: f32| corners.iter().find(|(cy, _)| *cy == y).map(|(_, v)| *v).unwrap();
        let half = 0.5f32;
        // The default camera looks down +x with +z up; `fov_y` 1 puts the
        // view's top and bottom edges 0.5 rad above and below.
        assert!((view.forward[0] - 1.0).abs() < 1e-6);
        let up = |angle: f32| {
            let (s, c) = angle.sin_cos();
            [c, 0.0, s]
        };
        let top = sun_uv(&view, up(half)).expect("ahead");
        let bottom = sun_uv(&view, up(-half)).expect("ahead");
        assert!((top[1] - v_at(1.0)).abs() < 1e-3, "top {top:?} vs the top corners' v {}", v_at(1.0));
        assert!((bottom[1] - v_at(-1.0)).abs() < 1e-3, "the control: bottom {bottom:?} vs {}", v_at(-1.0));
    }

    /// The shafted add reads the shafts before the scene and validates in
    /// naga; a chain without the small add is left alone (the control).
    #[test]
    fn the_shafts_join_the_small_add() {
        let chain = h4_bloom_chain(&SETTINGS, 20);
        let mut stages = chain.stages.clone();
        assert!(shafted_small_add(&mut stages, &SETTINGS, shaft_result(30)));
        let add = stages.iter().find(|s| s.name == SMALL_ADD).expect("the small add");
        assert_eq!(add.targets.inputs.len(), 4);
        assert_eq!(add.targets.inputs[2], TargetRef::Frame(32));
        assert_eq!(add.targets.inputs[3], TargetRef::Hdr, "the scene stays last");
        let shader = shafted_add_shader(&SETTINGS);
        assert!(matches!(add.kind, StageKind::FullScreen(id) if id == shader.id()));
        let StageSource::Wgsl(text) = &shader.source else { panic!("WGSL") };
        let module = naga::front::wgsl::parse_str(text).expect("the shafted add parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("validates");
        let mut bare: Vec<StageDesc> = chain.stages.iter().filter(|s| s.name != SMALL_ADD).cloned().collect();
        assert!(!shafted_small_add(&mut bare, &SETTINGS, shaft_result(30)));
        assert_eq!(shaft_targets(GameId::Halo4)[0].size_at([1280, 720]), [640, 360]);
        assert_eq!(shaft_targets(GameId::Halo4)[2].size_at([1280, 720]), [320, 180]);
    }

    /// H2AMP's three shaft surfaces are R8G8B8A8_UNORM (its surface table's
    /// rows 47–49 hold format 28), so the temps clamp what the march reads.
    /// The control: Halo 4's temps are UNORM16 (format 11) where the device
    /// can, else the 8-bit fallback; never a float surface.
    #[test]
    fn h2amp_shaft_temps_are_unorm8() {
        for unorm16 in [false, true] {
            let h2a = shaft_targets_for(GameId::Halo2Amp, unorm16);
            assert!(h2a.iter().all(|t| t.format == wgpu::TextureFormat::Rgba8Unorm), "{:?}", h2a.iter().map(|t| t.format).collect::<Vec<_>>());
        }
        let h4 = shaft_targets_for(GameId::Halo4, true);
        assert_eq!([h4[0].format, h4[1].format, h4[2].format], [wgpu::TextureFormat::Rgba16Unorm, wgpu::TextureFormat::Rgba16Unorm, wgpu::TextureFormat::Rgba8Unorm]);
        let fallback = shaft_targets_for(GameId::Halo4, false);
        assert!(fallback.iter().all(|t| t.format == wgpu::TextureFormat::Rgba8Unorm));
    }

    /// With a GPU: Halo 4's shaft temps are Rgba16Unorm (the game's
    /// R16G16B16A16_UNORM) where the device can draw into, sample and filter
    /// it, else the 8-bit fallback; either way the chosen format is made as
    /// a frame target here (render attachment + sampled) without a
    /// validation error. The 17:25 build chose Rgba16Unorm by the feature
    /// alone and panicked on Apple M5 (Metal), where it isn't renderable.
    #[test]
    fn halo4_shaft_temps_are_renderable_here() {
        let Some(gpu) = crate::harness::device::gpu_for("halo4_shaft_temps_are_renderable_here") else { return };
        let frame = FrameDesc { targets: shaft_targets(GameId::Halo4), ..FrameDesc::default() };
        let unorm16 = gpu.unorm16_targets();
        let want = if unorm16 { wgpu::TextureFormat::Rgba16Unorm } else { wgpu::TextureFormat::Rgba8Unorm };
        let layout = frame.target_layout([32, 32], unorm16);
        assert_eq!([layout[0].0, layout[1].0, layout[2].0], [want, want, wgpu::TextureFormat::Rgba8Unorm]);
        assert!(!unorm16 || gpu.has(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM));
        eprintln!("Halo 4 shaft temps on {}: {want:?}", gpu.info.name);
        let made = crate::rasterizer::with_error_scope(gpu, || {
            let mut caches = crate::cache::ResourceCaches::new(gpu, crate::cache::Budget::default());
            for (format, size, nth) in layout {
                let texture = caches.meshes.frame.target_nth(gpu, format, size, nth);
                assert_eq!(texture.format, format);
            }
        });
        let error = made.err();
        assert!(error.is_none(), "a shaft target is not renderable here: {error:?}");
    }

    /// With `BLAM_TEST_H4EK`: explicit 209 is the `light_shafts` material on
    /// `volumetric_light_shafts`, 159 the bloom downsample; the three passes
    /// translate, link and validate in naga, the march's block carries the
    /// sun constants. The control: the downsample's block has none.
    #[test]
    fn halo4_light_shaft_passes_validate_in_naga() {
        let Some(source) = kit_source(GameId::Halo4) else {
            eprintln!("halo4_light_shaft_passes_validate_in_naga: kit skipped (no Halo 4 kit)");
            return;
        };
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let material = shaft_material(&reader).expect("explicit 209's material");
        assert!(material.shader.contains("volumetric_light_shafts"));
        let mut shaders = H4Shaders::new(&crate::host::test_host(), &source);
        for kind in [ShaftPassKind::Extract, ShaftPassKind::Downsample, ShaftPassKind::March] {
            let pass = H4ShaftPass::new(&mut shaders, &source, kind, 10).unwrap_or_else(|e| panic!("{kind:?}: {e}"));
            let members: Vec<String> = pass.interface.block.as_ref().map(|b| b.members.iter().map(|m| m.name.clone()).collect()).unwrap_or_default();
            eprintln!("NOTE shafts {kind:?}: members {members:?}");
            let has_sun = members.iter().any(|m| m == "ps_screen_sun_pos");
            assert_eq!(has_sun, kind == ShaftPassKind::March, "{kind:?}");
            for stage in &pass.stages {
                let StageSource::Glsl { source, fragment } = &stage.source else { continue };
                let k = if *fragment { blam_shade::hlsl::emit::Stage::Pixel } else { blam_shade::hlsl::emit::Stage::Vertex };
                if let Err(e) = naga_check(source, k) {
                    panic!("{kind:?}: {e}");
                }
            }
        }
    }

    #[test]
    fn shafts_bind_source_pixel_size() {
        for (scene, half, quarter) in [
            ([1230, 784], [615.0, 392.0], [308.0_f32, 196.0]),
            ([1280, 720], [640.0, 360.0], [320.0, 180.0]),
        ] {
            let extract = ShaftPassKind::Extract.pixel_size(scene);
            let downsample = ShaftPassKind::Downsample.pixel_size(scene);
            let march = ShaftPassKind::March.pixel_size(scene);
            assert_eq!(extract[2..], scene.map(|n| n as f32));
            assert_eq!(downsample[2..], half);
            assert_eq!(march[2..], quarter);
            assert_eq!(march[..2], quarter.map(|n| n.recip()));
        }
    }

    #[test]
    fn h2amp_shaft_march_submits_the_material_banks() {
        use blam_sim::render::camera_fx_settings::Exposure;
        use blam_sim::render::camera_fx_settings_halo4::{H4ExposureMeter, h4_exposure};

        let Some(source) = kit_source(GameId::Halo2Amp) else {
            eprintln!("H2AMP shaft passes skipped (no H2AMP kit)");
            return;
        };
        let scene = [1230, 784];
        let mut view = level_view();
        view.size = scene;
        let mut draw_scene = crate::render::render_scene::Scene::default();
        let mut shaders = H4Shaders::new(&crate::host::test_host(), &source);
        for kind in [ShaftPassKind::Extract, ShaftPassKind::Downsample, ShaftPassKind::March] {
            let pass = H4ShaftPass::new(&mut shaders, &source, kind, 10)
                .unwrap_or_else(|e| panic!("{kind:?}: {e}"))
                .with_exposure(Arc::new(H4Exposure::new(0.0, 1.0)));
            let block = pass.interface.block.as_ref().expect("shaft pass uniform block");
            let held = ShaftView {
                near_mask_depth: 0.002,
                constants: Halo4LightShaftConstants {
                    screen_sun_pos: [0.4, 0.6, 100.0, 3.0],
                    screen_sun_col: [0.8, 0.6, 0.4, 0.8],
                    screen_maximum_range: [25.0, 25.0, 0.0, 0.0],
                    minimum_caster_distance: 100.0,
                },
            };
            let stage_for = |view, held: ShaftView| {
                let mut stage = shaft_stages(view, 0, 10).into_iter()
                    .find(|s| s.entry == pass.entry).expect("matching stage");
                stage.kind = held.draw(&pass);
                stage
            };
            let stage = stage_for(view, held);
            assert_eq!(stage.clear.and_then(|clear| clear.color), Some([0.0; 4]));
            // Queue another camera before the first has drawn. Both stages
            // share the material pass but keep their own camera constants.
            let other_view = blam_sim::camera::flying_camera::FlyingCamera {
                yaw: 0.5,
                ..Default::default()
            }.view([1280, 720]);
            let mut other = held;
            other.near_mask_depth = 0.007;
            other.constants.screen_sun_pos[0] = 0.9;
            let later = stage_for(other_view, other);
            let read = |bytes: &[u8], name: &str, index: u32| {
                let member = block.members.iter().find(|m| m.name == name)
                    .unwrap_or_else(|| panic!("{kind:?}: no {name} in {block:?}"));
                assert!(index < member.count);
                let offset = (member.offset + index * member.stride) as usize;
                std::array::from_fn::<f32, 4, _>(|lane| {
                    let start = offset + 4 * lane;
                    f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
                })
            };
            let submitted = |stage: &StageDesc, scene: &crate::render::render_scene::Scene| {
                let draw = DrawContext {
                    stage: stage.name, view: &stage.view.as_ref().expect("shaft stage view").view,
                    scene, instance: 0, instances: &[0],
                    mesh: crate::render::render_mesh::MeshId(0), part: 0, pass: &pass.pass,
                };
                let header = [0xf3; 32];
                let block = stage.draw_block(&pass, &draw, &header);
                assert_eq!(block[..header.len()], header);
                block[header.len()..].to_vec()
            };
            draw_scene.constants.view.time = 0.0;
            let at_zero = submitted(&stage, &draw_scene);
            let second = submitted(&later, &draw_scene);
            assert_eq!(at_zero, submitted(&stage, &draw_scene));
            match kind {
                ShaftPassKind::Extract => assert_eq!(read(&second, "ps_scale", 0)[0], other.near_mask_depth),
                ShaftPassKind::March => {
                    assert_eq!(read(&at_zero, "ps_screen_sun_pos", 0), held.constants.screen_sun_pos);
                    assert_eq!(read(&second, "ps_screen_sun_pos", 0), other.constants.screen_sun_pos);
                    assert_eq!(read(&second, "ps_pixel_size", 0)[2..], [320.0, 180.0]);
                }
                ShaftPassKind::Downsample => {}
            }
            if kind == ShaftPassKind::March {
                let material = pass.material.as_ref().unwrap();
                assert_eq!(material.mask_map.len(), 1);
                assert!(material.mask_map[0].key.tag.contains("tight_mono_noise"));
                for (time, phase) in [(0.0, 0.0), (7.5, 0.25), (15.0, 0.5), (30.0, 0.0)] {
                    draw_scene.constants.view.time = time;
                    let draw = DrawContext {
                        stage: "shaft test", view: &view, scene: &draw_scene,
                        instance: 0, instances: &[0],
                        mesh: crate::render::render_mesh::MeshId(0), part: 0, pass: &pass.pass,
                    };
                    let bytes = submitted(&stage, &draw_scene);
                    assert_eq!(read(&bytes, "user_parameter_160", 0)[..2], [1.0, 0.55]);
                    assert_eq!(read(&bytes, "ps_material_shader_transforms", 1), [2.0, 1.0, phase, phase]);
                    assert_eq!(read(&bytes, "ps_pixel_size", 0)[2..], [308.0, 196.0]);
                    assert_eq!(read(&bytes, "ps_screen_maximum_range", 0), held.constants.screen_maximum_range);
                    assert!(pass.draw_uniforms(SHAFT_EXTRACT, &draw).is_empty());
                    assert!(pass.draw_textures(SHAFT_MARCH, &draw).iter().any(|texture| {
                        texture.key == material.mask_map[0].key && texture.sampler == material.mask_map[0].sampler
                    }));
                }
            } else {
                assert!(pass.material.is_none());
                draw_scene.constants.view.time = 15.0;
                assert_eq!(at_zero, submitted(&stage, &draw_scene));
                assert!(!block.members.iter().any(|m| m.name == "ps_material_shader_transforms"));
                if kind == ShaftPassKind::Downsample {
                    assert_eq!(read(&at_zero, "ps_view_exposure", 0)[1], 8.0);
                    let settings = Exposure { auto: true, min: -2.0, max: 2.0, ..Exposure::default() };
                    let meter_then_submit = |stage: &StageDesc, measured, stops| {
                        // Each camera's first readback arrives after frame
                        // construction, before the shared pass is recorded.
                        let mut meter = H4ExposureMeter::default();
                        meter.snap(&settings, &[measured]);
                        assert_eq!(meter.exposure, stops);
                        pass.exposure.set(meter.exposure, 1.0);
                        let bytes = submitted(stage, &draw_scene);
                        assert_eq!(read(&bytes, "ps_view_exposure", 0)[..2], [h4_exposure(stops) / 8.0, 8.0]);
                        bytes
                    };
                    let first = meter_then_submit(&stage, -1.0, 1.0);
                    let _ = meter_then_submit(&later, 1.0, -1.0);
                    assert_eq!(first, meter_then_submit(&stage, -1.0, 1.0));
                } else {
                    assert_eq!(read(&at_zero, "ps_scale", 0)[0], held.near_mask_depth);
                }
            }
            for stage in &pass.stages {
                let StageSource::Glsl { source, fragment } = &stage.source else { continue };
                if *fragment {
                    // Extract: a checked Load helper and four calls; the
                    // clamped Gather reflects the footprint just once.
                    assert_eq!(source.matches("hlsl_flipped_screen_fetch(").count(), if kind == ShaftPassKind::Extract { 5 } else { 0 });
                    assert_eq!(source.matches(".y - 2 - ").count(), usize::from(kind == ShaftPassKind::Extract));
                    assert_eq!(source.matches("hlsl_dx11_screen_atan2(").count(), if kind == ShaftPassKind::March { 2 } else { 0 });
                }
                let stage = if *fragment { blam_shade::hlsl::emit::Stage::Pixel } else { blam_shade::hlsl::emit::Stage::Vertex };
                if let Err(error) = naga_check(source, stage) {
                    panic!("{kind:?}: {error}");
                }
            }
        }
    }

    #[test]
    fn halo4_fortsw_zero_authored_decay_uses_the_mcc_cap() {
        let Some(source) = kit_source(GameId::Halo4) else {
            eprintln!("Halo 4 shaft cap fixture skipped (no Halo 4 kit)");
            return;
        };
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let tag = reader.load(r"levels\firefight\ff90_fortsw\ff90_atm_fog", "atmosphere_fog", *b"fogg").expect("ff90_fortsw atmosphere");
        let extras = blam_sim::sky_atm::patchy_fog_halo4::halo4_fog_extras_read(tag.root());
        let light = Halo4LightShaftSource { direction: [1.0, 0.0, 0.0], colour: [1.0; 3] };
        let constants = halo4_light_shaft_constants(&light, &extras.shaft, light.direction, Some([0.5, 0.5])).expect("shafts facing the light");
        assert_eq!(constants.screen_sun_col[3], 1.0);
        assert_eq!(constants.screen_maximum_range, [64.0, 64.0, 0.0, 0.0]);
        assert!(halo4_light_shaft_constants(&light, &extras.shaft, [-1.0, 0.0, 0.0], None).is_none());
    }
}
