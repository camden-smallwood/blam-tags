//! The sprite shader that particles, strips, volumes, leaves and tracers share,
//! made from the finished form of their render method or material, and the
//! corner of a quad.

use blam_tags::TagStruct;
use blam_tags::material::shader_flags;
use blam_tags::render_method::{AlphaBlendMode, BitmapAddressMode, BitmapFilterMode};

use crate::bitmaps::bitmap_images::{LodBias, Sampler};
use crate::effects::particles::look::ParticleLighting;
use blam_tags::render_method::GlobalSortLayer;
use crate::render_methods::render_method_definitions::{
    OnOff, ParticleLightingOption, RenderMethodCategory as Category, RenderMethodOptionName, SpecializedRendering,
};
use crate::render_methods::render_method_forms::{BitmapUse, FinishedMaterial, FinishedRenderMethod, MethodBitmap, MethodPlace};
use crate::render_methods::render_method_types::Gen3Value;
use crate::render_methods::surface_shader::{SurfaceShader, embedded_shader};
use crate::tag_files::runtime_tag::BuildContext;

/// What a sprite of any kind is shaded by: a particle's, a beam's, a contrail's,
/// a light volume's, a tracer's, a leaf's. The finished shader draws it; the rest
/// is what the simulation and the renderer ask about it.
#[derive(Debug, Clone)]
pub struct SpriteShader {
    /// The finished shader itself, with which every game from Halo 2 on draws.
    pub material: SurfaceShader,
    pub blend: AlphaBlendMode,
    pub frame_blend: bool,
    /// `alpha_test.hlsl`: under a half of alpha it is gone, and otherwise
    /// solid, writing depth like anything opaque.
    pub alpha_test: bool,
    /// `sort layer`: `transparent_layer_and_z_sort_proc` goes by this first.
    pub sort_layer: GlobalSortLayer,
    /// `distortion_scale`, for what bends the scene instead of covering it.
    pub distortion: Option<f32>,
    pub lighting: ParticleLighting,
    /// A render method's `base_map`, or a material's first bitmap: it holds the
    /// sprites (`postprocess_frame_animation`). None where the shader reads no
    /// such map, and for Halo 2, whose maps are its passes'.
    pub map: Option<MethodBitmap>,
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
    /// Halo 2's `particle_plasma`, whose vertex shader reads the quad's corner
    /// and no sprite.
    pub h2_plasma: bool,
}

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
        let lighting = chosen::<ParticleLightingOption>(method, Category::Lighting);
        let distorts = chosen::<SpecializedRendering>(method, Category::SpecializedRendering);
        let fogged = is_on(method, Category::Fog);
        Self {
            frame_blend: is_on(method, Category::FrameBlend),
            sort_layer: method.sort_layer,
            // Unauthored, the option's own default (Reach Sapien 0x140B22A60,
            // `compile_real_constant`): 2 in the kit's distortion option.
            distortion: distorts
                .is_some_and(SpecializedRendering::is_distortion)
                .then(|| real_of(method, "distortion_scale", 1.0)),
            lighting: match lighting {
                Some(ParticleLightingOption::PerVertexRaviOrder0 | ParticleLightingOption::PerVertexAmbient) => ParticleLighting::PerVertex,
                Some(ParticleLightingOption::PerPixelRaviOrder3 | ParticleLightingOption::PerPixelSmooth) => ParticleLighting::PerPixel,
                // Reach's Sapien and game light smoke only while they draw it at
                // low resolution, which both leave off
                // (`render_low_res_transparents`, tested by 0x140BA45F0 and
                // 0x140BA4160). The full-resolution shader packs its normal and
                // alpha, and its `calculate_lighting_ps` returns 1.
                Some(ParticleLightingOption::SmokeLighting | ParticleLightingOption::None) | None => ParticleLighting::None,
            },
            map: method.parameter("base_map").and_then(|parameter| parameter.bitmap.clone()),
            fog: fogged && !reach,
            reach_fog: fogged && reach,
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
            map: first,
            ..Self::plain(material.submit.alpha_blend_mode())
        }
    }

    /// One with nothing chosen and no shader tag behind it, for what is drawn
    /// with a map alone.
    pub fn plain(blend: AlphaBlendMode) -> Self {
        Self {
            material: SurfaceShader::Failed { shader: None, why: "it is drawn without a shader tag".into() },
            blend,
            frame_blend: false,
            alpha_test: false,
            sort_layer: GlobalSortLayer::Normal,
            distortion: None,
            lighting: ParticleLighting::None,
            map: None,
            fog: false,
            reach_fog: false,
            h2_plasma: false,
        }
    }

    /// What a leaf draws with: `plate` cut out at half its alpha.
    /// `leaf_system_render_opaque` binds it clamped and bilinear.
    pub fn alpha_tested(blend: AlphaBlendMode, plate: BitmapUse) -> Self {
        Self { alpha_test: true, map: Some(clamped_plate(plate)), ..Self::plain(blend) }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn blank() -> Self {
        Self::plain(AlphaBlendMode::Additive)
    }
}

/// A plate's first image, clamped and bilinear.
fn clamped_plate(bitmap: BitmapUse) -> MethodBitmap {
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

/// One corner of a triangle that the processor works out: a Halo 2 particle's, or
/// a leaf's.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleCorner {
    pub place: [f32; 3],
    pub sprite: [f32; 2],
    pub next_sprite: [f32; 2],
    pub billboard: [f32; 2],
    pub color: [f32; 4],
    /// From `sprite` to `next_sprite`.
    pub blend: f32,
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

    /// With `BLAM_TEST_HREK`: a Reach volume reads its `fog` option
    /// (`lights\light_volume.hlsl` l.287-296 fogs at the profile under
    /// `IF_CATEGORY_OPTION(fog, on)`): 45_aftship's man cannon (template
    /// `_0_8_1_1`, fog `on`) fogs. Control: the pelican's thrusters
    /// (`_0_8_0_1`, fog `off`) do not, so the reading follows the option.
    #[test]
    fn kit_reach_volumes_read_their_fog() {
        use crate::effects::light_volumes::LightVolumeDefinition;
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let first = |path: &str| {
            let definition = tags.runtime::<LightVolumeDefinition>((b"ltvl", path), &()).expect(path);
            let LightVolumeDefinition::Later(volume) = &*definition else { panic!("{path}: a later volume") };
            (volume.own_terms, volume.shader.reach_fog, volume.shader.fog)
        };
        assert_eq!(first(r"levels\multi\45_aftship\fx\front_blue_cannon"), (true, true, false), "the man cannon's volume fogs");
        assert_eq!(first(r"objects\vehicles\human\pelican\fx\running\thrusters"), (true, false, false), "control: fog off reads off");
    }

    /// With `BLAM_TEST_HREK`: Reach's particle options read by name, and its
    /// seeds handed out from the top.
    #[test]
    fn kit_reach_particles_read_their_own_options_and_seeds() {
        use crate::effects::particles::look::ParticleLook;
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let read = |path: &str| tags.runtime::<ParticleLook>((b"prt3", path), &()).expect(path);
        let plasma = read(r"fx\particles\plasma\plasma_blue_medium");
        assert!(plasma.later_look && !plasma.cheap);
        assert_ne!(plasma.used_states & 1 << 25, 0, "its first random took seed 8: {:#x}", plasma.used_states);
        let paper = read(r"fx\particles\models\debris\blowing_paper\blowing_paper");
        assert_eq!(paper.shader.lighting, ParticleLighting::PerPixel);
        let shards = read(r"fx\particles\models\weapons\needler_shards\needler_shards");
        assert!(shards.cheap && shards.shader.lighting != ParticleLighting::PerPixel);
    }

    /// With `BLAM_TEST_HREK`: a Reach distortion that authors no
    /// `distortion_scale` takes `specialized_rendering_distortion`'s default
    /// of 2, as Reach Sapien does (0x140B22C65; the shader's own value
    /// replaces it only where it has one, 0x140B22D02), not the reader's
    /// fallback of 1.
    #[test]
    fn kit_reach_unauthored_distortion_scale_takes_its_option_default() {
        use crate::effects::particles::look::ParticleLook;
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let ring = tags.runtime::<ParticleLook>((b"prt3", r"fx\particles\distortion\distortion_ring"), &()).expect("the ring reads");
        assert_eq!(ring.shader.distortion, Some(2.0));
    }
}
