//! The sprite shader that particles, strips, volumes, leaves and tracers share,
//! made from the finished form of their render method or material, and the
//! corner of a quad.

use blam_tags::TagStruct;
use blam_tags::material::shader_flags;
use blam_tags::render_method::{AlphaBlendMode, BitmapAddressMode, BitmapFilterMode};

use crate::bitmaps::bitmap_images::{LodBias, Sampler};
use crate::effects::particles::look::{AlbedoConstants, ParticleAlbedo, ParticleLighting};
use crate::render::camera_fx_settings::ExposureStops;
use blam_tags::render_method::GlobalSortLayer;
use crate::render::render_view::View;
use crate::render_methods::render_method_definitions::{
    BlendModeOption, DepthFadeOption, OnOff, ParticleLightingOption, ParticleSelfIllumination,
    RenderMethodCategory as Category, RenderMethodOptionName, RenderTargetsOption, SpecializedRendering, WarpOption,
};
use crate::render_methods::render_method_forms::{BitmapUse, FinishedMaterial, FinishedRenderMethod, MethodBitmap, MethodPlace};
use crate::render_methods::render_method_types::Gen3Value;
use crate::render_methods::surface_shader::{SurfaceShader, embedded_shader};
use crate::tag_files::runtime_tag::BuildContext;

/// What a sprite of any kind is shaded by: a particle's, a beam's, a contrail's,
/// a light volume's, a tracer's, a leaf's.
#[derive(Debug, Clone)]
pub struct SpriteShader {
    /// The finished shader itself, for the games that draw with the kit's own:
    /// Halo 4 and Halo 2 Anniversary.
    pub material: SurfaceShader,
    pub albedo: ParticleAlbedo,
    pub blend: AlphaBlendMode,
    pub black_point: bool,
    pub frame_blend: bool,
    /// `depth_fade_range`, with the `depth_fade` option on.
    pub depth_fade: Option<f32>,
    pub add: [f32; 3],
    /// Reach's: `add` is at Reach's `V_ILLUM_EXPOSURE` (`default_vs`).
    pub add_at_illum: bool,
    /// Reach's beams: `sample_diffuse` takes a `particle_alpha` of 1
    /// (`effects__beam.hlsl` l.373-458), not the vertex's alpha.
    pub unit_particle_alpha: bool,
    /// `alpha_test.hlsl`: under a half of alpha it is gone, and otherwise
    /// solid, writing depth like anything opaque.
    pub alpha_test: bool,
    /// Whether the pixel is lit, as `per_pixel_ravi_order_3` is.
    pub lit_pixels: bool,
    /// `sort layer`: `transparent_layer_and_z_sort_proc` goes by this first.
    pub sort_layer: GlobalSortLayer,
    /// `distortion_scale`, for what bends the scene instead of covering it.
    pub distortion: Option<f32>,
    pub lighting: ParticleLighting,
    /// `starting_uv_scale` and `ending_uv_scale`.
    pub uv_scale: [f32; 2],
    pub constants: AlbedoConstants,
    /// Base, alpha, palette and second (`base_map2`, which only
    /// `palettized_plasma` reads). `None`: the shader reads no such map. A
    /// material has its first bitmap alone, which holds the sprites
    /// (`postprocess_frame_animation`).
    pub maps: [Option<MethodBitmap>; 4],
    /// Reach's `per_pixel_smooth`: `contrast_scale` and `contrast_offset`.
    pub contrast: [f32; 2],
    /// Reach's `warp` `sphere`: `sphere_warp_scale`.
    pub sphere_warp: Option<f32>,
    /// Reach's `depth_fade` `palette_shift`: `palette_shift_amount`.
    pub palette_shift: Option<f32>,
    /// Reach's plasmas read `base_map2` at the second sprite
    /// (`particle_render.hlsl`'s `texcoord_sprite1`), not the first.
    pub plasma_second_sprite: bool,
    /// The atmosphere dims each vertex's color from the eye and adds its light.
    /// Halo 3's and ODST's `fog` option `on` (`particle_render.hlsl`'s
    /// `compute_scattering(Camera_Position, position)`); Halo 4's and Halo 2
    /// Anniversary's every blended material but one with `disable atmosphere
    /// fog` (S 0x140C661F0, 0x140C35000; the flag is the load step's,
    /// 0x140BFB78C).
    pub fog: bool,
    /// Reach's `fog` option `on`: the same in the vertex shader, from the
    /// level's fog table (`get_atmosphere_fog_optimized_LUT`), under
    /// `SCOPE_TRANSPARENTS`, which a particle draws in.
    pub reach_fog: bool,
    /// Halo 3's and ODST's `render_targets` option `ldr_only`: the shader has
    /// no output for the dark target, so bloom and the exposure meter never
    /// see it (`particle_render.hlsl`'s `LDR_ONLY`).
    pub ldr_only: bool,
}

/// The sprite's maps, in [`SpriteShader::maps`]' order.
const SPRITE_MAPS: [&str; 4] = ["base_map", "alpha_map", "palette", "base_map2"];

/// The option of `category` that `method` chose, where the category has it.
fn chosen<O: RenderMethodOptionName>(method: &FinishedRenderMethod, category: Category) -> Option<O> {
    O::named(method.option(category.name())?)
}

fn is_on(method: &FinishedRenderMethod, category: Category) -> bool {
    chosen::<OnOff>(method, category) == Some(OnOff::On)
}

/// A number of `method` at rest; `missing` where none of its options has it.
fn real_of(method: &FinishedRenderMethod, name: &str, missing: f32) -> f32 {
    match method.parameter(name).map(|parameter| &parameter.value) {
        Some(Gen3Value::Floats([first, ..])) => *first,
        Some(Gen3Value::Integer(number)) => *number as f32,
        Some(Gen3Value::FloatArray(_)) | None => missing,
    }
}

/// The four lanes of a color, or of a bitmap's transform (scale, then offset).
fn lanes_of(method: &FinishedRenderMethod, name: &str) -> Option<[f32; 4]> {
    match &method.parameter(name)?.value {
        Gen3Value::Floats(lanes) => Some(*lanes),
        Gen3Value::Integer(_) | Gen3Value::FloatArray(_) => None,
    }
}

fn color_of(method: &FinishedRenderMethod, name: &str) -> Option<[f32; 3]> {
    lanes_of(method, name).map(|[red, green, blue, _]| [red, green, blue])
}

fn albedo_constants(method: &FinishedRenderMethod) -> AlbedoConstants {
    let transform = |name: &str| lanes_of(method, name).unwrap_or([1.0, 1.0, 0.0, 0.0]);
    AlbedoConstants {
        tint: color_of(method, "tint_color").unwrap_or([1.0; 3]),
        modulation: real_of(method, "modulation_factor", 0.0),
        alpha_modulation: real_of(method, "alpha_modulation_factor", 0.0),
        base_xform: transform("base_map"),
        second_xform: transform("base_map2"),
    }
}

impl SpriteShader {
    /// The render method or material `shader`, which stands at `place` in the
    /// tag that is being built. None for one that names no definition, and for
    /// one that could not be finished, which is noted.
    pub fn read(cx: &BuildContext<'_>, shader: TagStruct<'_>, place: &MethodPlace) -> Option<Self> {
        shader.reference("definition").or_else(|| shader.reference("material shader"))?;
        let finished = embedded_shader(cx, cx.key(), place);
        let read = match &finished {
            // Without its definition a render method has no options, so nothing
            // says how it draws.
            SurfaceShader::Method(method) if method.options.is_empty() => return None,
            SurfaceShader::Method(method) => Self::of_method(method, cx.rules().particles.later_render_method),
            SurfaceShader::Material(material) => Self::of_material(material),
            SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => return None,
        };
        Some(Self { material: finished, ..read })
    }

    /// A render method, by its options' names. `reach`: Reach's own reading of
    /// the options it shares with Halo 3 and ODST.
    fn of_method(method: &FinishedRenderMethod, reach: bool) -> Self {
        let depth_fade = chosen::<DepthFadeOption>(method, Category::DepthFade);
        // `compute_depth_fade`: Reach's `low_res` is `on` on DirectX 11, its
        // four taps being the 360's alone, and `palette_shift` fades as `on` does.
        let fades = match depth_fade {
            Some(DepthFadeOption::On) => true,
            Some(DepthFadeOption::LowRes | DepthFadeOption::PaletteShift) => reach,
            Some(DepthFadeOption::Off | DepthFadeOption::Biased) | None => false,
        };
        let opaque = chosen::<BlendModeOption>(method, Category::BlendMode) == Some(BlendModeOption::Opaque);
        let glows = chosen::<ParticleSelfIllumination>(method, Category::SelfIllumination) == Some(ParticleSelfIllumination::ConstantColor);
        let lighting = chosen::<ParticleLightingOption>(method, Category::Lighting);
        let distorts = chosen::<SpecializedRendering>(method, Category::SpecializedRendering);
        let albedo = ParticleAlbedo::named(method.option(Category::Albedo.name()).unwrap_or_default());
        let fogged = is_on(method, Category::Fog);
        Self {
            albedo,
            black_point: is_on(method, Category::BlackPoint),
            frame_blend: is_on(method, Category::FrameBlend),
            depth_fade: (fades && !opaque).then(|| real_of(method, "depth_fade_range", 1.0).max(1e-4)),
            add: color_of(method, "self_illum_color").filter(|_| glows).unwrap_or([0.0; 3]),
            lit_pixels: lighting == Some(ParticleLightingOption::PerPixelRaviOrder3),
            sort_layer: method.sort_layer,
            distortion: distorts
                .is_some_and(SpecializedRendering::is_distortion)
                .then(|| real_of(method, "distortion_scale", 1.0)),
            lighting: match lighting {
                Some(ParticleLightingOption::PerVertexRaviOrder0) => ParticleLighting::Ambient,
                Some(ParticleLightingOption::PerPixelRaviOrder3) => ParticleLighting::Directional,
                Some(ParticleLightingOption::PerVertexAmbient) => ParticleLighting::PerVertexAmbient,
                Some(ParticleLightingOption::PerPixelSmooth) => ParticleLighting::PerPixelSmooth,
                // Reach Sapien skips the lighting composite with low-resolution
                // transparency off (0x140BA45F0, 0x140BA4160). The full-resolution
                // smoke shader still packs its normal/alpha payload, but
                // `calculate_lighting_ps` returns unity for it.
                Some(ParticleLightingOption::SmokeLighting | ParticleLightingOption::None) | None => ParticleLighting::None,
            },
            uv_scale: ["starting_uv_scale", "ending_uv_scale"].map(|name| real_of(method, name, 1.0)),
            constants: albedo_constants(method),
            maps: SPRITE_MAPS.map(|name| method.parameter(name)?.bitmap.clone()),
            contrast: ["contrast_scale", "contrast_offset"].map(|name| real_of(method, name, 0.5)),
            sphere_warp: (reach && chosen::<WarpOption>(method, Category::Warp) == Some(WarpOption::Sphere))
                .then(|| real_of(method, "sphere_warp_scale", 0.41)),
            palette_shift: (reach && depth_fade == Some(DepthFadeOption::PaletteShift))
                .then(|| real_of(method, "palette_shift_amount", 0.5)),
            plasma_second_sprite: reach && matches!(albedo, ParticleAlbedo::PalettePlasma | ParticleAlbedo::Palette2dPlasma),
            fog: fogged && !reach,
            reach_fog: fogged && reach,
            ldr_only: chosen::<RenderTargetsOption>(method, Category::RenderTargets) == Some(RenderTargetsOption::LdrOnly),
            ..Self::plain(method.blend)
        }
    }

    /// A material, which draws by its own shader: what the renderer asks about
    /// it without that.
    fn of_material(material: &FinishedMaterial) -> Self {
        // The bitmaps come first, in the postprocess's order.
        let first = material.parameters.iter().find_map(|parameter| parameter.bitmap.clone());
        Self {
            sort_layer: material.submit.sort_layer(),
            fog: material.submit.takes_atmosphere_fog(),
            distortion: (material.shader_flags & shader_flags::IS_DISTORTION != 0).then(|| {
                match material.parameter("DistortionScale").map(|parameter| &parameter.value) {
                    Some(Gen3Value::Floats([value, ..])) => *value,
                    Some(Gen3Value::Integer(value)) => *value as f32,
                    Some(Gen3Value::FloatArray(_)) | None => 1.0,
                }
            }),
            alpha_test: material.shader_flags & shader_flags::IS_ALPHA_CLIP != 0,
            maps: [first, None, None, None],
            ..Self::plain(material.submit.alpha_blend_mode())
        }
    }

    /// Whether the atmosphere's fog reaches it at all; which fog is the game's
    /// ([`Self::fog`], [`Self::reach_fog`]).
    pub fn takes_atmosphere_fog(&self) -> bool {
        self.fog || self.reach_fog
    }

    /// The constant self-illumination added at a view's exposure:
    /// `self_illum_color * V_ILLUM_EXPOSURE` (`particle_render.hlsl`; Halo 3's
    /// kit defines `V_ILLUM_EXPOSURE` as `v_alt_exposure.g` too,
    /// `hlsl_constant_persist.fx`).
    pub fn add(&self, exposure: ExposureStops) -> [f32; 3] {
        let [_, illum] = vertex_exposures(exposure, self.add_at_illum);
        self.add.map(|channel| channel * illum)
    }

    /// Reach's `per_pixel_smooth` contrast, when its pixels are lit so.
    pub fn smooth_contrast(&self) -> Option<[f32; 2]> {
        (self.lighting == ParticleLighting::PerPixelSmooth).then_some(self.contrast)
    }

    /// One with nothing chosen and no shader tag behind it, for what is drawn
    /// with a map alone.
    pub fn plain(blend: AlphaBlendMode) -> Self {
        Self {
            material: SurfaceShader::Failed { shader: None, why: "it is drawn without a shader tag".into() },
            albedo: ParticleAlbedo::Diffuse,
            blend,
            black_point: false,
            frame_blend: false,
            depth_fade: None,
            add: [0.0; 3],
            add_at_illum: false,
            unit_particle_alpha: false,
            alpha_test: false,
            lit_pixels: false,
            sort_layer: GlobalSortLayer::Normal,
            distortion: None,
            lighting: ParticleLighting::None,
            uv_scale: [1.0; 2],
            constants: AlbedoConstants::default(),
            maps: [const { None }; 4],
            contrast: [0.0; 2],
            sphere_warp: None,
            palette_shift: None,
            plasma_second_sprite: false,
            fog: false,
            reach_fog: false,
            ldr_only: false,
        }
    }

    /// What a leaf draws with: `plate` cut out at half its alpha.
    /// `leaf_system_render_opaque` binds it clamped and bilinear.
    pub fn alpha_tested(blend: AlphaBlendMode, plate: BitmapUse) -> Self {
        Self { alpha_test: true, maps: [Some(clamped_plate(plate)), None, None, None], ..Self::plain(blend) }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn blank() -> Self {
        Self::plain(AlphaBlendMode::Additive)
    }
}

/// A plate's first image, clamped and bilinear.
pub(crate) fn clamped_plate(bitmap: BitmapUse) -> MethodBitmap {
    MethodBitmap {
        bitmap,
        image: 0,
        sampler: Sampler {
            address: [BitmapAddressMode::Clamp; 2],
            address_w: BitmapAddressMode::Clamp,
            filter: BitmapFilterMode::Bilinear,
            mips: [None; 2],
        },
        lod_bias: LodBias::NONE,
    }
}

/// The sprite index, with the final frame reserved for the end of a one-shot.
pub fn frame_variant(input: f32, count: usize, one_shot: bool, backwards: bool) -> f32 {
    if count <= 1 {
        return 0.0;
    }
    let span = (if one_shot { count - 1 } else { count }) as f32;
    let variant = span * input;
    if backwards { span - variant } else { variant }
}

/// Halo 3 `particle_update_hlsl.hlsl_include:230–231`: keep `frac` at the last row even after packing.
pub(super) fn below_one(value: f32) -> f32 {
    value.clamp(0.0, 1.0) * (1.0 - 0.002)
}

/// One corner of a quad, as the particle program reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleCorner {
    pub place: [f32; 3],
    pub sprite: [f32; 2],
    pub next_sprite: [f32; 2],
    pub billboard: [f32; 2],
    pub color: [f32; 4],
    /// Frame blend, palette row and black point.
    pub extra: [f32; 3],
    /// What a distortion's map leans along: its tangent and binormal, at scale.
    pub lean: [[f32; 3]; 2],
    /// `per_pixel_ravi_order_3`'s normal, bent as `surface_basis` bends it.
    pub normal: [f32; 3],
    /// `m_color_add` past the shader's constant self-illumination: the
    /// `fog` option's in-scatter at the frame's exposure
    /// (`particle_render.hlsl`: `m_color_add += inscatter * v_exposure.x`),
    /// added to the lit colour except under a multiply.
    pub add: [f32; 3],
}

/// What a particle system's or a strip's corners are drawn by in one view.
#[derive(Clone, Copy)]
pub struct ParticleDraw<'a> {
    pub view: &'a View,
    /// The ten lighting constants of the effect's sample: Halo 3's and ODST's
    /// `ravi_constants`, a later game's packed light probe
    /// ([`pack_probe_lighting`](crate::render::render_exposure::pack_probe_lighting)).
    pub lighting: &'a [[f32; 4]; 10],
    /// The view's exposure, an area screen effect's stops in it.
    pub exposure: ExposureStops,
    /// Over the whole system's alpha, 1 for one that stands.
    pub fade: f32,
}

/// Halo 3's and ODST's `get_render_exposure` divides `2^stops` by this white
/// point.
const HALO3_WHITE_POINT: f32 = 1.493_801_6;

/// The vertex shader's `v_exposure.x` and `V_ILLUM_EXPOSURE`
/// (`v_alt_exposure.y`) in a view. `reach`: Reach's, which hold the lit target
/// eight times down; else Halo 3's and ODST's.
fn vertex_exposures(exposure: ExposureStops, reach: bool) -> [f32; 2] {
    if reach {
        return [exposure.exposure()[0], exposure.alt_exposure()[1]];
    }
    let lit = exposure.stops.exp2() / HALO3_WHITE_POINT;
    [lit, lit * exposure.alt_exposure()[0]]
}

/// `default_vs`' exposure: none for a multiply, nor for Halo 2, whose colors
/// are what shows (`exposed`). Additives stand at `V_ILLUM_EXPOSURE`
/// (`BLEND_MODE_SELF_ILLUM`) and the rest at `v_exposure.x`, `own_terms` with
/// Reach's values. Beams and contrails take the same (`effects__beam.hlsl` and
/// `effects__contrail_render.hlsl`, l.258-269).
pub fn particle_exposure(blend: AlphaBlendMode, exposed: bool, own_terms: bool, exposure: ExposureStops) -> f32 {
    if blend == AlphaBlendMode::Multiply || !exposed {
        return 1.0;
    }
    let [lit, illum] = vertex_exposures(exposure, own_terms);
    if matches!(blend, AlphaBlendMode::Additive | AlphaBlendMode::AddSrcTimesSrcAlpha) { illum } else { lit }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturated_palette_does_not_wrap_at_one_after_packing() {
        let packed = (below_one(1.5) * 1023.0).round() / 1023.0;
        assert!(packed > 0.99 && packed < 1.0);
        assert_eq!(below_one(-0.5), 0.0);
        assert_eq!(below_one(0.5), 0.5 * below_one(1.0));
    }

    #[test]
    fn a_one_shot_selects_its_last_frame_in_both_directions() {
        assert_eq!(frame_variant(1.0, 4, true, false), 3.0);
        assert_eq!(frame_variant(0.0, 4, true, true), 3.0);
        assert_eq!(frame_variant(0.5, 4, true, false), 1.5);
        assert_eq!(frame_variant(1.0, 1, true, true), 0.0);
    }
}
