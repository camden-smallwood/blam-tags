//! A level's walls: a `shader_environment` as the passes the game draws the
//! structure in, one stage after another over all of it. The light is laid
//! first and with it the depth; every later pass draws where the depth is
//! equal.
//!
//! The vertex stages are the kit's own. Their rows are its registers from c10
//! on: the scales of the maps a pass reads, then the base map's two rows,
//! whose last number the scroll moves.

use crate::rasterizer::Filter;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit_dx9::{CeGlows, Dx9DrawPass, Dx9DrawTexture};
use crate::render_methods::render_method_submit_halo1::base::{
    AGAIN, ALPHA, HANDED_ALPHA_REFERENCE, RGB, Rows, SOLID, bends, blend, kit_vertex, lightmap_page, map, mirror_picture, named,
    normalization, request, truth, wrapped,
};
use crate::render_methods::render_method_submit_halo1::{DIFFUSE, FOG, LIGHTMAP, MIRROR, REFLECTION, REFLECTION_MASK};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::{Halo1Vertex, PassRequest};
use blam_sim::render::pass_animation_halo1::CeModelAnimation;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::{Halo1EnvironmentReflection, Halo1EnvironmentShader, Halo1EnvironmentType};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::render_methods::render_method_options_halo1::CeDetailFunction;
use blam_sim::render_methods::render_state_dx9::{Dx9Cull, Dx9Depth};
use std::sync::Arc;

/// Every pass a wall may draw. Which of them a surface takes part in is the
/// frame's: the mirror's only where the view has its picture, the fog's only
/// under a fog, and by [`Dx9DrawPass::lightmap`] those with a lightmap page
/// or those without.
pub(super) fn structure_passes(shader: &Halo1EnvironmentShader, image: u32) -> Vec<Dx9DrawPass> {
    let mut passes = vec![lightmap_pass(shader, image, true), lightmap_pass(shader, image, false)];
    passes.push(diffuse_pass(shader, image));
    passes.push(fog_pass(shader));
    if shader.perpendicular_brightness > 0.0 || shader.parallel_brightness > 0.0 {
        passes.extend(reflection_mask_pass(shader));
        if shader.dynamic_mirror {
            passes.push(mirror_pass(shader, image));
        }
        if named(&shader.reflection_cube_map) {
            passes.push(cube_pass(shader, image));
        }
    }
    passes
}

/// A pass over the structure: the state all of them share, and the base map's
/// rows. `scales` is the first row, `micro` the micro detail map's.
fn wall_pass(
    shader: &Halo1EnvironmentShader,
    entry: EntryName,
    request: PassRequest,
    depth: Dx9Depth,
    scales: [f32; 4],
    micro: [f32; 2],
) -> Dx9DrawPass {
    let mut pass = Dx9DrawPass::new(entry, Dx9Layer::Lightmap, request, depth);
    // The game's CULLMODE 3 on the tag's own index order.
    pass.cull = Dx9Cull::Back;
    let mut rows: Rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
    rows[0] = scales;
    rows[1] = [1.0, 0.0, micro[0], 0.0];
    rows[2] = [0.0, 1.0, micro[1], 0.0];
    pass.texture_rows = rows;
    pass.base_scroll = Some(shader.scroll);
    pass
}

/// The bump map in slot 0, or a flat normal.
fn bump(shader: &Halo1EnvironmentShader, image: u32) -> Dx9DrawTexture {
    wrapped(map(0, TextureKind::D2, &shader.bump_map.bitmap, image))
}

/// The light on the wall (`_rasterizer_environment_lightmap_draw`, 0x681430):
/// its lightmap page bent by the bump map, or without a page full light, and
/// the self-illumination, whose three colors only the file for a page runs.
fn lightmap_pass(shader: &Halo1EnvironmentShader, image: u32, page: bool) -> Dx9DrawPass {
    let glows = named(&shader.self_illumination.bitmap);
    let file = match (page, glows) {
        (true, true) => "env_lm_normal.psh",
        (false, true) => "env_lm_no_lightmap.psh",
        (true, false) => "env_lm_no_illumination.psh",
        (false, false) => "env_lm_no_illumination_no_lightmap.psh",
    };
    let reference = if shader.alpha_tested { HANDED_ALPHA_REFERENCE } else { 0.0 };
    let scale = shader.bump_map.scale;
    let mut pass = wall_pass(
        shader,
        LIGHTMAP,
        request(Halo1Vertex::Environment, file, "main", reference),
        SOLID,
        [scale, scale, shader.self_illumination.scale, 1.0],
        [0.0; 2],
    );
    pass.lightmap = Some(page);

    // A bump map that is the specular mask bends nothing.
    let bump = if shader.bump_map_is_specular_mask {
        wrapped(map(0, TextureKind::D2, &BitmapUse::Empty(DefaultImage::FlatNormal), 0))
    } else {
        bump(shader, image)
    };
    pass.textures = vec![bump, normalization(3)];
    if page {
        pass.textures.push(lightmap_page(2));
    } else if glows {
        // The file without a page reads this one and drops it.
        pass.textures.push(map(2, TextureKind::D2, &BitmapUse::Empty(DefaultImage::White), 0));
    }

    let color = |[red, green, blue]: [f32; 3]| [red, green, blue, 1.0];
    pass.named = vec![
        ("c_material_color", color(shader.material_color)),
        ("c_alpha_ref", [reference; 4]),
        ("c_bump_attenuation_blending_v2", [truth(shader.bump_attenuation_variant_2); 4]),
        ("c_lightmap_incident_radiosity_enabled", [1.0; 4]),
    ];
    if page {
        pass.named.push(("c_debug_lightmap_ambient", [0.0; 4]));
    }
    if page && glows {
        pass.named.push(("c_plasma_on_color", color(shader.plasma_glow.on)));
        pass.named.push(("c_plasma_off_color", color(shader.plasma_glow.off)));
        pass.glows =
            Some(CeGlows { plasma: shader.plasma_glow, primary: shader.primary_glow, secondary: shader.secondary_glow });
        let mut glow = wrapped(map(1, TextureKind::D2, &shader.self_illumination.bitmap, image));
        if shader.self_illumination_unfiltered {
            glow.filter = Filter::Point;
        }
        pass.textures.push(glow);
    }
    pass
}

/// The wall's color maps times its light (0x6213D0), left out under the
/// first-person weapon and on alpha-tested decals by the stencil.
fn diffuse_pass(shader: &Halo1EnvironmentShader, image: u32) -> Dx9DrawPass {
    let kind = match shader.kind {
        Halo1EnvironmentType::Normal => "normal",
        Halo1EnvironmentType::Blended => "blended",
        Halo1EnvironmentType::BlendedBaseSpecular => "spec_mask",
    };
    let function = |function| match function {
        CeDetailFunction::DoubleBiasedMultiply => "bias_mul",
        CeDetailFunction::Multiply => "mul",
        CeDetailFunction::DoubleBiasedAdd => "bias_add",
    };
    let file = format!("env_tex_{kind}_{}_{}.psh", function(shader.detail_function), function(shader.micro_detail_function));
    let ([primary_u, primary_v], [secondary_u, secondary_v]) = (shader.primary_detail.wall_scale, shader.secondary_detail.wall_scale);
    let mut pass = wall_pass(
        shader,
        DIFFUSE,
        request(kit_vertex("environment_texture.vsh"), &file, "main", 0.0),
        AGAIN,
        [primary_u, primary_v, secondary_u, secondary_v],
        shader.micro_detail.wall_scale,
    );
    pass.blend = blend(Dx9BlendFactor::DstColor, Dx9BlendFactor::Zero);
    let wall = |slot, bitmap| wrapped(map(slot, TextureKind::D2, bitmap, image));
    pass.textures = vec![
        // The one map the game reads with more than three samples (0x620E50).
        Dx9DrawTexture { filter: Filter::Anisotropic, anisotropy: 8, ..wall(0, &shader.base_map) },
        wall(1, &shader.primary_detail.bitmap),
        wall(2, &shader.secondary_detail.bitmap),
        wall(3, &shader.micro_detail.bitmap),
    ];
    pass
}

/// The fog over the wall (`_rasterizer_environment_fog_begin`, 0x849030). Its
/// two density maps are the globals', its constants the view's.
fn fog_pass(shader: &Halo1EnvironmentShader) -> Dx9DrawPass {
    let request = request(kit_vertex("environment_fog.vsh"), "env_fog.psh", "main", 0.0);
    let mut pass = wall_pass(shader, FOG, request, AGAIN, [0.0; 4], [0.0; 2]);
    pass.blend = blend(Dx9BlendFactor::One, Dx9BlendFactor::OneMinusSrcAlpha);
    pass.channels = RGB;
    pass.planar_fog = true;
    pass
}

/// The lightmap's brightness in the frame's alpha, which the reflections are
/// multiplied by (`_rasterizer_environment_reflection_lightmap_mask_draw`,
/// 0x84C950): only with a page, and with a `lightmap brightness scale` below
/// 1.
fn reflection_mask_pass(shader: &Halo1EnvironmentShader) -> Option<Dx9DrawPass> {
    if shader.lightmap_brightness_scale >= 1.0 {
        return None;
    }
    let vertex = kit_vertex("environment_reflection_lightmap_mask.vsh");
    let request = request(vertex, "env_reflection_lm_mask.psh", "main", 0.0);
    let mut pass = wall_pass(shader, REFLECTION_MASK, request, AGAIN, [0.0; 4], [0.0; 2]);
    pass.lightmap = Some(true);
    pass.blend = blend(Dx9BlendFactor::DstAlpha, Dx9BlendFactor::Zero);
    pass.channels = ALPHA;
    pass.textures = vec![lightmap_page(0)];
    pass.constants = vec![(0, [0.0, 0.0, 0.0, shader.lightmap_brightness_scale])];
    Some(pass)
}

/// The mirror's picture on the wall (`_rasterizer_environment_reflection_mirrors_draw`,
/// 0x84CD60).
fn mirror_pass(shader: &Halo1EnvironmentShader, image: u32) -> Dx9DrawPass {
    let file =
        if shader.bump_map_is_specular_mask { "env_reflection_mirror_flat_specular.psh" } else { "env_reflection_mirror_flat.psh" };
    reflection_pass(shader, image, MIRROR, "environment_reflection_mirror.vsh", file, mirror_picture())
}

/// The cube map on the wall (`_rasterizer_environment_reflection_draw`,
/// 0x686620). The game draws `bumped radiosity` as `bumped cube-map`; without
/// a bump map, or with one that is the specular mask, both are flat.
fn cube_pass(shader: &Halo1EnvironmentShader, image: u32) -> Dx9DrawPass {
    let by_the_bump = match shader.reflection {
        Halo1EnvironmentReflection::BumpedCubeMap | Halo1EnvironmentReflection::BumpedRadiosity => true,
        Halo1EnvironmentReflection::FlatCubeMap => false,
    };
    let specular = shader.bump_map_is_specular_mask;
    let (vertex, file) = if by_the_bump && !specular && bends(&shader.bump_map.bitmap) {
        ("environment_reflection_bumped.vsh", "env_reflection_bumped.psh")
    } else if specular {
        ("environment_reflection_flat.vsh", "env_reflection_flat_specular.psh")
    } else {
        ("environment_reflection_flat.vsh", "env_reflection_flat.psh")
    };
    reflection_pass(shader, image, REFLECTION, vertex, file, map(3, TextureKind::Cube, &shader.reflection_cube_map, image))
}

/// A pass that adds `reflected` by the frame's alpha.
fn reflection_pass(
    shader: &Halo1EnvironmentShader,
    image: u32,
    entry: EntryName,
    vertex: &str,
    file: &str,
    reflected: Dx9DrawTexture,
) -> Dx9DrawPass {
    let scale = shader.bump_map.scale;
    let request = request(kit_vertex(vertex), file, "main", 0.0);
    let mut pass = wall_pass(shader, entry, request, AGAIN, [scale, scale, 0.0, 0.0], [0.0; 2]);
    pass.blend = blend(Dx9BlendFactor::DstAlpha, Dx9BlendFactor::One);
    pass.channels = RGB;
    pass.textures = vec![bump(shader, image), normalization(1), normalization(2), reflected];
    let with_brightness = |[red, green, blue]: [f32; 3], brightness| [red, green, blue, brightness];
    pass.constants = vec![
        // The way back along the view, which the animation puts in; w is 1
        // for a wall without a bump map.
        (EYE_FORWARD, [0.0, 0.0, 0.0, truth(!bends(&shader.bump_map.bitmap))]),
        (1, with_brightness(shader.perpendicular_color, shader.perpendicular_brightness)),
        (2, with_brightness(shader.parallel_color, shader.parallel_brightness)),
    ];
    pass.own_animation = Some(Arc::new(CeModelAnimation { eye_register: Some(EYE_FORWARD), ..CeModelAnimation::default() }));
    pass
}

/// `c_eye_forward` of the reflections.
const EYE_FORWARD: u32 = 0;

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::render_methods::render_method_submit_dx9::Dx9TextureSource;
    use blam_sim::render::pass_animation_halo1::{CeGlow, CeScroll};
    use blam_sim::render_methods::halo1_shader::{Halo1DetailMap, Halo1ScaledMap};
    use blam_sim::render_methods::render_method_forms::ExternTexture;
    use blam_sim::tag_files::tag_options_halo1::PeriodicFunction;

    /// A wall with a bump map and a cube map that the engine gives here, and
    /// nothing else.
    pub(in crate::render_methods::render_method_submit_halo1) fn wall() -> Halo1EnvironmentShader {
        let detail = || Halo1DetailMap { bitmap: BitmapUse::Empty(DefaultImage::Gray), scale: 1.0, wall_scale: [1.0; 2] };
        let still = CeScroll { function: PeriodicFunction::One, period: 1.0, scale: 0.0 };
        let glow = CeGlow { on: [1.0; 3], off: [0.0; 3], function: PeriodicFunction::One, period: 1.0, phase: 0.0 };
        let picture = BitmapUse::Extern(ExternTexture::SceneCopy);
        Halo1EnvironmentShader {
            alpha_tested: false,
            bump_map_is_specular_mask: false,
            true_atmospheric_fog: false,
            bump_attenuation_variant_2: false,
            kind: Halo1EnvironmentType::Normal,
            base_map: BitmapUse::Empty(DefaultImage::White),
            detail_function: CeDetailFunction::Multiply,
            primary_detail: detail(),
            secondary_detail: detail(),
            micro_detail_function: CeDetailFunction::DoubleBiasedAdd,
            micro_detail: detail(),
            material_color: [1.0; 3],
            bump_map: Halo1ScaledMap { bitmap: picture.clone(), scale: 1.0 },
            scroll: [still, still],
            self_illumination: Halo1ScaledMap { bitmap: BitmapUse::Empty(DefaultImage::White), scale: 1.0 },
            self_illumination_unfiltered: false,
            primary_glow: glow,
            secondary_glow: glow,
            plasma_glow: glow,
            overbright: false,
            specular_brightness: 0.0,
            perpendicular_color: [1.0; 3],
            parallel_color: [1.0; 3],
            dynamic_mirror: false,
            reflection: Halo1EnvironmentReflection::BumpedCubeMap,
            lightmap_brightness_scale: 1.0,
            perpendicular_brightness: 0.5,
            parallel_brightness: 1.0,
            reflection_cube_map: picture,
            missing: Box::default(),
        }
    }

    fn files(shader: &Halo1EnvironmentShader, entry: EntryName) -> Vec<String> {
        let passes = structure_passes(shader, 0);
        let of_entry = passes.into_iter().filter(|pass| pass.entry == entry);
        of_entry
            .map(|pass| {
                let PassRequest::Halo1 { file, .. } = pass.request else {
                    panic!("a Halo CE request");
                };
                file
            })
            .collect()
    }

    /// 0x686620 draws the reflection types 0 and 2 alike.
    #[test]
    fn a_bumped_radiosity_reflection_draws_as_a_bumped_cube_map() {
        let radiosity = Halo1EnvironmentShader { reflection: Halo1EnvironmentReflection::BumpedRadiosity, ..wall() };
        assert_eq!(files(&radiosity, REFLECTION), files(&wall(), REFLECTION));
        assert_eq!(files(&radiosity, REFLECTION), ["env_reflection_bumped.psh"]);
        let flat = Halo1EnvironmentShader { reflection: Halo1EnvironmentReflection::FlatCubeMap, ..wall() };
        assert_eq!(files(&flat, REFLECTION), ["env_reflection_flat.psh"], "control");
    }

    #[test]
    fn a_walls_maps_and_functions_pick_its_files() {
        assert_eq!(files(&wall(), LIGHTMAP), ["env_lm_no_illumination.psh", "env_lm_no_illumination_no_lightmap.psh"]);
        assert_eq!(files(&wall(), DIFFUSE), ["env_tex_normal_mul_bias_add.psh"]);
        assert!(files(&wall(), REFLECTION_MASK).is_empty(), "a scale of 1 masks nothing");
        let dull = Halo1EnvironmentShader { perpendicular_brightness: 0.0, parallel_brightness: 0.0, ..wall() };
        assert!(files(&dull, REFLECTION).is_empty());
    }

    /// 0x6213D0 and the others take image `permutation % count` of each map.
    #[test]
    fn a_wall_takes_the_materials_permutation() {
        let passes = structure_passes(&wall(), 3);
        let images = |entry: EntryName| -> Vec<u32> {
            let textures = passes.iter().filter(|pass| pass.entry == entry).flat_map(|pass| &pass.textures);
            textures
                .filter_map(|texture| match &texture.source {
                    Dx9TextureSource::Bitmap { image, .. } => Some(*image),
                    Dx9TextureSource::Frames { .. }
                    | Dx9TextureSource::Normalization
                    | Dx9TextureSource::Texaccum
                    | Dx9TextureSource::FrameCopy
                    | Dx9TextureSource::WaterRefraction
                    | Dx9TextureSource::Falloff
                    | Dx9TextureSource::Gel => None,
                })
                .collect()
        };
        assert_eq!(images(DIFFUSE), [3; 4]);
        assert_eq!(images(REFLECTION), [3; 2]);
    }
}
