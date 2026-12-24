//! The passes of a model's solid parts: `shader_model`, and a
//! `shader_environment` on a model.
//!
//! Both draw through `ShaderModel()` of the kit's `fx\model_common.h`. What
//! feeds it follows `rasterizer_model_draw_model_shader_pp` (0x61EEF0) and
//! `rasterizer_model_draw_environment_shader_pp`; the lighting is
//! `default_object_lighting`, until an object's own takes its place.

use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use crate::render_methods::render_method_submit_halo1::base::{
    ALPHA_REFERENCE, FIRST_LIGHT_DIRECTION, RGB, Rows, SEEN_THROUGH, SOLID, blend, map, put_default_lights, request,
};
use crate::render_methods::render_method_submit_halo1::{DECAL, OPAQUE};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::Halo1Vertex;
use blam_sim::render::pass_animation_halo1::CeModelAnimation;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::{Halo1EnvironmentShader, Halo1ModelShader};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::render_methods::render_method_options_halo1::{CeDetailFunction, CeDetailMask};
use blam_sim::render_methods::render_state_dx9::{Dx9Cull, Dx9DepthBias};
use blam_sim::tag_files::tag_options_halo1::CeOption;
use std::sync::Arc;

/// `cf_DecalZBiasValue` (0x9F8F2C), which has no slope: its one reader takes
/// the slope from a value nothing writes (0x4C3D90).
const MODEL_DECAL_DEPTH_BIAS: Dx9DepthBias = Dx9DepthBias { offset: -5.5e-5, slope_scale: 0.0 };

/// How far from the eye a surface with `disable two-sided culling` turns into
/// one uncut draw (0x61F1D0, 0x9DFBD4), in world units.
const TWO_SIDED_DISTANCE: f32 = 8.0;

/// `reflection_tint_color`: alpha, then red, green and blue.
const REFLECTION_TINT: [f32; 4] = [0.5, 1.0, 1.0, 1.0];

/// `c_primary_change_color` of `model_common.h`.
const PRIMARY_CHANGE_COLOR: u32 = 0;

/// `c_self_illumination_color`: the glow's color; w: the multipurpose map has
/// the Xbox's channel order.
const SELF_ILLUMINATION: u32 = 4;

/// The fog's three rows of color correction and its color: with these values
/// the sky's share is none and the scene's all.
const NO_FOG: [(&str, [f32; 4]); 4] = [
    ("c_fog_color_correction_0", [0.0, 0.0, 0.0, 1.0]),
    ("c_fog_color_correction_E", [0.0; 4]),
    ("c_fog_color_correction_1", [0.0; 4]),
    ("c_fog_color", [0.0; 4]),
];

/// What `ShaderModel` is called with and fed, whichever group asked.
struct ModelPass<'a> {
    file: &'static str,
    function: String,
    alpha_test: bool,
    decal: bool,
    two_sided: bool,
    /// Drawn once, uncut, from [`TWO_SIDED_DISTANCE`] on.
    joins_far_sides: bool,
    base: &'a BitmapUse,
    detail: &'a BitmapUse,
    multipurpose: &'a BitmapUse,
    reflection: &'a BitmapUse,
    image: u32,
    base_scale: [f32; 2],
    detail_scale: [f32; 2],
    self_illumination: [f32; 4],
    change_color: Option<usize>,
    animation: Option<CeModelAnimation>,
    translucency: f32,
    /// Where the reflection starts to fade and where it is gone; both 0: it
    /// does not. The stage works one fade out for the whole object, from its
    /// center (0x61EEF0).
    reflection_falloff: f32,
    reflection_cutoff: f32,
    /// Red, green, blue and the brightness.
    perpendicular: [f32; 4],
    parallel: [f32; 4],
}

/// The passes of a `shader_model` on an object.
pub(super) fn shader_model_passes(shader: &Halo1ModelShader, image: u32) -> Vec<Dx9DrawPass> {
    let (file, function) = masked_function(shader.detail_mask, shader.detail_after_reflection, shader.detail_function);
    let xbox_order = if shader.multipurpose_xbox_order { 1.0 } else { 0.0 };
    // The form has the glow's color in register 0; this shader's is elsewhere.
    let mut animation = shader.animation.clone();
    for color in &mut animation.colors {
        color.register = SELF_ILLUMINATION;
    }
    passes(ModelPass {
        file,
        function,
        alpha_test: !shader.alpha_blended_decal && !shader.not_alpha_tested,
        decal: shader.alpha_blended_decal,
        two_sided: shader.two_sided,
        joins_far_sides: shader.disable_two_sided_culling,
        base: &shader.base_map,
        detail: &shader.detail_map,
        multipurpose: &shader.multipurpose_map,
        reflection: &shader.reflection_cube_map,
        image,
        base_scale: shader.map_scale,
        detail_scale: shader.detail_scale,
        self_illumination: [0.0, 0.0, 0.0, xbox_order],
        change_color: shader.change_color,
        animation: Some(animation),
        translucency: shader.translucency,
        reflection_falloff: shader.reflection_falloff,
        reflection_cutoff: shader.reflection_cutoff,
        perpendicular: shader.perpendicular,
        parallel: shader.parallel,
    })
}

/// The pass of a `shader_environment` on an object, which has no bump, no
/// glow and no scroll there.
pub(super) fn environment_passes(shader: &Halo1EnvironmentShader, image: u32) -> Vec<Dx9DrawPass> {
    static WHITE: BitmapUse = BitmapUse::Empty(DefaultImage::White);
    let with_brightness = |[red, green, blue]: [f32; 3], brightness| [red, green, blue, brightness];
    passes(ModelPass {
        file: "model_environment.psh",
        function: function_of(FIRST_PLAIN, false, shader.detail_function),
        alpha_test: shader.alpha_tested,
        decal: false,
        two_sided: false,
        joins_far_sides: false,
        base: &shader.base_map,
        detail: &shader.primary_detail.bitmap,
        // Its alpha is what a cut-out surface is cut by.
        multipurpose: if shader.alpha_tested { &shader.bump_map.bitmap } else { &WHITE },
        reflection: &shader.reflection_cube_map,
        image,
        base_scale: [1.0; 2],
        detail_scale: [shader.primary_detail.scale; 2],
        self_illumination: [0.0; 4],
        change_color: None,
        animation: None,
        translucency: 0.0,
        reflection_falloff: 0.0,
        reflection_cutoff: 0.0,
        perpendicular: with_brightness(shader.perpendicular_color, shader.perpendicular_brightness),
        parallel: with_brightness(shader.parallel_color, shader.parallel_brightness),
    })
}

// The first of the six functions with `ComplexFog` in each of the kit's files:
// a file without a mask holds six plain ones before them, a file with one two
// times six, for the mask and for its inverse.
const FIRST_PLAIN: usize = 6;
const FIRST_MASKED: usize = 12;
const FIRST_MASKED_INVERSE: usize = 18;

/// A function of the kit's six for a detail map: before or after the
/// reflection, by how it is laid on.
fn function_of(first: usize, after_reflection: bool, function: CeDetailFunction) -> String {
    format!("main_T{}_P0", first + 3 * usize::from(after_reflection) + function.number())
}

/// The file of a `shader_model` by the mask of its detail map, and the
/// function in it.
fn masked_function(mask: CeDetailMask, after_reflection: bool, function: CeDetailFunction) -> (&'static str, String) {
    let (file, first) = match mask {
        CeDetailMask::None => ("model_mask_none.psh", FIRST_PLAIN),
        CeDetailMask::ReflectionMaskInverse => ("model_mask_reflection.psh", FIRST_MASKED_INVERSE),
        CeDetailMask::ReflectionMask => ("model_mask_reflection.psh", FIRST_MASKED),
        CeDetailMask::SelfIlluminationMaskInverse => ("model_mask_self_illumination.psh", FIRST_MASKED_INVERSE),
        CeDetailMask::SelfIlluminationMask => ("model_mask_self_illumination.psh", FIRST_MASKED),
        CeDetailMask::ChangeColorMaskInverse => ("model_mask_change_color.psh", FIRST_MASKED_INVERSE),
        CeDetailMask::ChangeColorMask => ("model_mask_change_color.psh", FIRST_MASKED),
        CeDetailMask::MultipurposeMapAlphaInverse => ("model_mask_multipurpose.psh", FIRST_MASKED_INVERSE),
        CeDetailMask::MultipurposeMapAlpha => ("model_mask_multipurpose.psh", FIRST_MASKED),
    };
    (file, function_of(first, after_reflection, function))
}

fn tinted([red, green, blue, brightness]: [f32; 4]) -> [f32; 4] {
    let [alpha, tint_red, tint_green, tint_blue] = REFLECTION_TINT;
    [red * tint_red, green * tint_green, blue * tint_blue, brightness * alpha]
}

/// `model.vsh`'s rows.
fn rows(pass: &ModelPass<'_>) -> Rows {
    let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
    rows[0] = [pass.base_scale[0], 0.0, 0.0, 0.0];
    rows[1] = [0.0, pass.base_scale[1], 0.0, 0.0];
    rows[2] = [pass.detail_scale[0], pass.detail_scale[1], 0.0, 0.0];
    // The second is the way the normal points.
    rows[3] = [pass.translucency, 1.0, 0.0, 0.0];
    put_default_lights(&mut rows);
    rows[8] = [pass.reflection_cutoff, pass.reflection_falloff, 0.0, 0.0];
    rows
}

fn passes(pass: ModelPass<'_>) -> Vec<Dx9DrawPass> {
    let (entry, depth) = if pass.decal { (DECAL, SEEN_THROUGH) } else { (OPAQUE, SOLID) };
    let alpha_reference = if pass.alpha_test { ALPHA_REFERENCE } else { 0.0 };
    let shader = request(Halo1Vertex::Model, pass.file, &pass.function, alpha_reference);
    let mut draw = Dx9DrawPass::new(entry, Dx9Layer::Lightmap, shader, depth);
    draw.channels = RGB;
    if pass.decal {
        draw.depth_bias = MODEL_DECAL_DEPTH_BIAS;
        draw.blend = blend(Dx9BlendFactor::SrcAlpha, Dx9BlendFactor::OneMinusSrcAlpha);
    }
    draw.textures = vec![
        map(0, TextureKind::D2, pass.base, pass.image),
        map(1, TextureKind::D2, pass.detail, pass.image),
        map(2, TextureKind::D2, pass.multipurpose, pass.image),
        map(3, TextureKind::Cube, pass.reflection, pass.image),
    ];
    draw.constants = vec![(PRIMARY_CHANGE_COLOR, [1.0; 4]), (SELF_ILLUMINATION, pass.self_illumination)];
    draw.named = vec![("c_alpha_ref", [alpha_reference; 4])];
    draw.named.extend(NO_FOG);
    if let Some(channel) = pass.change_color {
        draw.change_colors = (0..3).map(|component| (PRIMARY_CHANGE_COLOR, component, channel)).collect();
    }
    draw.texture_rows = rows(&pass);
    draw.light_direct = FIRST_LIGHT_DIRECTION;
    draw.own_animation = pass.animation.map(Arc::new);

    let perpendicular = tinted(pass.perpendicular);
    let parallel = tinted(pass.parallel);
    draw.tints.values[0] = std::array::from_fn(|at| perpendicular[at] - parallel[at]);
    draw.tints.values[1] = parallel;
    if !pass.two_sided {
        return vec![draw];
    }

    // The game draws the far side again, with its normals turned to face.
    let mut back = draw.clone();
    back.cull = Dx9Cull::Front;
    back.texture_rows[3][1] = -1.0;
    let mut both = draw.clone();
    both.cull = Dx9Cull::None;
    draw.cull = Dx9Cull::Back;
    if !pass.joins_far_sides {
        return vec![draw, back];
    }
    draw.distance = 0.0..TWO_SIDED_DISTANCE;
    back.distance = 0.0..TWO_SIDED_DISTANCE;
    both.distance = TWO_SIDED_DISTANCE..f32::INFINITY;
    vec![draw, back, both]
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A `shader_model` with nothing set, as its load step leaves one.
    pub fn plain_model() -> Halo1ModelShader {
        Halo1ModelShader {
            detail_after_reflection: false,
            two_sided: false,
            not_alpha_tested: false,
            alpha_blended_decal: false,
            true_atmospheric_fog: false,
            disable_two_sided_culling: false,
            multipurpose_xbox_order: false,
            translucency: 0.0,
            change_color: None,
            map_scale: [1.0; 2],
            base_map: BitmapUse::Empty(DefaultImage::White),
            multipurpose_map: BitmapUse::Empty(DefaultImage::White),
            detail_function: CeDetailFunction::DoubleBiasedMultiply,
            detail_mask: CeDetailMask::None,
            detail_map: BitmapUse::Empty(DefaultImage::Gray),
            detail_scale: [1.0; 2],
            animation: CeModelAnimation::default(),
            reflection_falloff: 0.0,
            reflection_cutoff: 0.0,
            perpendicular: [0.0; 4],
            parallel: [0.0; 4],
            reflection_cube_map: BitmapUse::Empty(DefaultImage::Black),
            missing: Box::default(),
        }
    }

    /// Two draws near, and with `disable two-sided culling` one uncut draw
    /// from 8 units on, its normal as it is.
    #[test]
    fn a_two_sided_surface_joins_its_sides_in_the_distance() {
        let shader = Halo1ModelShader { two_sided: true, ..plain_model() };
        let sides = shader_model_passes(&shader, 0);
        assert_eq!(sides.iter().map(|pass| pass.cull).collect::<Vec<_>>(), [Dx9Cull::Back, Dx9Cull::Front]);
        assert!(sides.iter().all(|pass| pass.distance == (0.0..f32::INFINITY)), "control: always both");

        let shader = Halo1ModelShader { disable_two_sided_culling: true, ..shader };
        let [front, back, both]: [Dx9DrawPass; 3] = shader_model_passes(&shader, 0).try_into().unwrap();
        assert_eq!((front.distance, back.distance, both.distance), (0.0..8.0, 0.0..8.0, 8.0..f32::INFINITY));
        assert_eq!((both.cull, both.texture_rows[3][1]), (Dx9Cull::None, 1.0));
        assert_eq!(back.texture_rows[3][1], -1.0);
    }

    /// The kit's files and the places of their functions with the fog.
    #[test]
    fn a_detail_mask_picks_its_file_and_function() {
        let named = |mask, after, function| masked_function(mask, after, function);
        assert_eq!(
            named(CeDetailMask::None, false, CeDetailFunction::Multiply),
            ("model_mask_none.psh", "main_T7_P0".to_owned())
        );
        assert_eq!(
            named(CeDetailMask::ReflectionMask, true, CeDetailFunction::DoubleBiasedAdd),
            ("model_mask_reflection.psh", "main_T17_P0".to_owned())
        );
        assert_eq!(
            named(CeDetailMask::ChangeColorMaskInverse, false, CeDetailFunction::DoubleBiasedMultiply),
            ("model_mask_change_color.psh", "main_T18_P0".to_owned())
        );
    }

    /// 0x4C3D90's offset, which has no slope.
    #[test]
    fn a_decal_part_lies_a_little_nearer() {
        let [decal]: [Dx9DrawPass; 1] =
            shader_model_passes(&Halo1ModelShader { alpha_blended_decal: true, ..plain_model() }, 0).try_into().unwrap();
        assert_eq!((decal.entry, decal.depth), (DECAL, SEEN_THROUGH));
        assert_eq!(decal.depth_bias, Dx9DepthBias { offset: -5.5e-5, slope_scale: 0.0 });
    }
}
