//! `shader_transparent_glass`: its tint, reflection and diffuse passes
//! (`rasterizer_glass_draw_tint`, `_reflection` and `_diffuse`), in that
//! order.

use crate::render_methods::dx9_material::Dx9Place;
use crate::render_methods::render_method_submit_dx9::{Dx9DrawPass, Dx9DrawTexture};
use crate::render_methods::render_method_submit_halo1::TRANSPARENT;
use crate::render_methods::render_method_submit_halo1::base::{
    FIRST_LIGHT_DIRECTION, RGB, Rows, SEEN_THROUGH, bends, blend, cull, kit_vertex, lightmap_page, map, mirror_picture, named,
    normalization, put_default_lights, request, truth,
};
use crate::render_methods::render_method_submit_halo1::transparent::decal_bias;
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::Halo1Vertex;
use blam_sim::render::pass_animation_halo1::CeModelAnimation;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::Halo1GlassShader;
use blam_sim::render_methods::render_method_options_halo1::GlassReflection;
use std::sync::Arc;

/// The passes of `shader`; none where it has neither a tint, a reflection nor
/// a diffuse map.
pub(super) fn glass_passes(shader: &Halo1GlassShader, image: u32, place: Dx9Place) -> Vec<Dx9DrawPass> {
    let mut passes = Vec::new();
    passes.extend(tint_pass(shader, image));
    passes.extend(reflection_pass(shader, image, place));
    passes.extend(diffuse_passes(shader, image, place));
    for pass in &mut passes {
        pass.channels = RGB;
        pass.cull = cull(shader.two_sided);
        pass.hidden_by_camo = true;
        pass.depth_bias = decal_bias(shader.decal);
        pass.light_direct = FIRST_LIGHT_DIRECTION;
    }
    passes
}

/// The rows of the lit vertex stage: two maps by scale, and the light.
fn lit_rows(scale: [f32; 4]) -> Rows {
    let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
    rows[2] = scale;
    put_default_lights(&mut rows);
    rows
}

/// The rows of the vertex stage with a bump map's frame, for one map at
/// `scale`.
pub(super) fn bumped_rows(scale: f32) -> Rows {
    let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
    rows[0] = [1.0, 1.0, 0.0, 0.0];
    rows[2] = [scale, scale, 0.0, 0.0];
    rows
}

/// What is behind times the tint. With neither a map nor a color it would
/// change nothing.
fn tint_pass(shader: &Halo1GlassShader, image: u32) -> Option<Dx9DrawPass> {
    let [red, green, blue] = shader.background_tint;
    if !named(&shader.background_tint_map.bitmap) && [red, green, blue] == [1.0; 3] {
        return None;
    }
    let request = request(kit_vertex("transparent_glass_tint.vsh"), "transparent_glass_tint.psh", "main", 0.0);
    let mut pass = Dx9DrawPass::new(TRANSPARENT, Dx9Layer::Transparent, request, SEEN_THROUGH);
    pass.blend = blend(Dx9BlendFactor::Zero, Dx9BlendFactor::SrcColor);
    pass.textures = vec![map(0, TextureKind::D2, &shader.background_tint_map.bitmap, image)];
    pass.constants = vec![(0, [red, green, blue, 1.0])];
    let scale = shader.background_tint_map.scale;
    pass.texture_rows = lit_rows([scale, scale, 0.0, 0.0]);
    Some(pass)
}

/// The reflection of a cube map, or on a level of the mirror's picture. An
/// object of the `dynamic mirror` type has nothing to reflect.
fn reflection_pass(shader: &Halo1GlassShader, image: u32, place: Dx9Place) -> Option<Dx9DrawPass> {
    let [.., perpendicular] = shader.perpendicular;
    let [.., parallel] = shader.parallel;
    if perpendicular <= 0.0 && parallel <= 0.0 {
        return None;
    }
    let bump = &shader.bump_map;
    let has_bump = bends(&bump.bitmap);
    let mut rows = lit_rows([bump.scale, bump.scale, 0.0, 0.0]);
    let (vertex, file, reflected): (Halo1Vertex, &str, Dx9DrawTexture) = match shader.reflection {
        GlassReflection::DynamicMirror => {
            if place != Dx9Place::Structure {
                return None;
            }
            // The kit's own stage: c10 the bump map's scale, c12.y a one.
            rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
            rows[0] = [bump.scale, bump.scale, 0.0, 0.0];
            rows[1] = [1.0, 0.0, 0.0, 0.0];
            rows[2] = [0.0, 1.0, 0.0, 0.0];
            (kit_vertex("transparent_glass_reflection_mirror.vsh"), "transparent_glass_reflection_mirror.psh", mirror_picture())
        }
        GlassReflection::BumpedCubeMap | GlassReflection::FlatCubeMap => {
            if !named(&shader.reflection_map) {
                return None;
            }
            let bumped = shader.reflection == GlassReflection::BumpedCubeMap && !shader.bump_map_is_specular_mask && has_bump;
            let cube = map(3, TextureKind::Cube, &shader.reflection_map, image);
            if bumped {
                rows = bumped_rows(bump.scale);
                (Halo1Vertex::ModelReflection, "transparent_glass_reflection_bumped.psh", cube)
            } else {
                (kit_vertex("transparent_glass_reflection_flat.vsh"), "transparent_glass_reflection_flat.psh", cube)
            }
        }
    };
    let mut pass = Dx9DrawPass::new(TRANSPARENT, Dx9Layer::Transparent, request(vertex, file, "main", 0.0), SEEN_THROUGH);
    pass.blend = blend(Dx9BlendFactor::SrcAlpha, Dx9BlendFactor::One);
    pass.textures = vec![map(0, TextureKind::D2, &bump.bitmap, image), normalization(1), normalization(2), reflected];
    pass.constants = vec![
        // The way back along the view, which the animation puts in.
        (EYE_FORWARD, [0.0, 0.0, 0.0, 1.0]),
        (1, shader.perpendicular),
        (2, shader.parallel),
        (3, [1.0, truth(!has_bump), truth(shader.bump_map_is_specular_mask), 0.0]),
    ];
    pass.texture_rows = rows;
    pass.own_animation = Some(Arc::new(CeModelAnimation { eye_register: Some(EYE_FORWARD), ..CeModelAnimation::default() }));
    Some(pass)
}

/// `c_eye_forward` of the glass reflections.
const EYE_FORWARD: u32 = 0;

/// The glass's own color under the light on it. On a level a surface with a
/// lightmap page takes its light from the page (0x753E10, case 9), by the
/// file's second function.
fn diffuse_passes(shader: &Halo1GlassShader, image: u32, place: Dx9Place) -> Vec<Dx9DrawPass> {
    let (diffuse, detail) = (&shader.diffuse_map, &shader.diffuse_detail_map);
    if !named(&diffuse.bitmap) && !named(&detail.bitmap) {
        return Vec::new();
    }
    let pass = |vertex, function: &str| {
        let request = request(vertex, "transparent_glass_diffuse.psh", function, 0.0);
        let mut pass = Dx9DrawPass::new(TRANSPARENT, Dx9Layer::Transparent, request, SEEN_THROUGH);
        pass.blend = blend(Dx9BlendFactor::SrcAlpha, Dx9BlendFactor::OneMinusSrcAlpha);
        pass.textures =
            vec![map(0, TextureKind::D2, &diffuse.bitmap, image), map(1, TextureKind::D2, &detail.bitmap, image)];
        pass.texture_rows = lit_rows([diffuse.scale, diffuse.scale, detail.scale, detail.scale]);
        pass
    };
    let mut without_page = pass(kit_vertex("transparent_glass_diffuse_light.vsh"), "main_T0_P0");
    match place {
        Dx9Place::Structure => {
            without_page.lightmap = Some(false);
            let mut with_page = pass(Halo1Vertex::GlassDiffuseLight, "main_T0_P1");
            with_page.lightmap = Some(true);
            with_page.textures.push(lightmap_page(2));
            vec![with_page, without_page]
        }
        Dx9Place::Object | Dx9Place::Sky | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => vec![without_page],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::Filter;
    use crate::render_methods::render_method_submit_dx9::{Dx9Address, Dx9TextureSource};
    use blam_shade::shader_library::PassRequest;
    use blam_sim::render_methods::halo1_shader::Halo1ScaledMap;
    use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage, ExternTexture};

    /// Glass with a diffuse map, whose picture the engine gives here: any
    /// map that is not empty does.
    fn glass() -> Halo1GlassShader {
        let empty = |image| Halo1ScaledMap { bitmap: BitmapUse::Empty(image), scale: 1.0 };
        Halo1GlassShader {
            alpha_tested: false,
            decal: false,
            two_sided: false,
            bump_map_is_specular_mask: false,
            background_tint: [1.0; 3],
            background_tint_map: empty(DefaultImage::White),
            reflection: GlassReflection::BumpedCubeMap,
            perpendicular: [1.0; 4],
            parallel: [1.0; 4],
            reflection_map: BitmapUse::Empty(DefaultImage::Black),
            bump_map: empty(DefaultImage::FlatNormal),
            diffuse_map: Halo1ScaledMap { bitmap: BitmapUse::Extern(ExternTexture::SceneCopy), scale: 2.0 },
            diffuse_detail_map: empty(DefaultImage::Gray),
            missing: Box::default(),
        }
    }

    fn functions(passes: &[Dx9DrawPass]) -> Vec<(String, Option<bool>)> {
        let function = |pass: &Dx9DrawPass| {
            let PassRequest::Halo1 { entry, .. } = &pass.request else {
                panic!("a Halo CE request");
            };
            (entry.clone(), pass.lightmap)
        };
        passes.iter().map(function).collect()
    }

    /// Glass floors take the light of their lightmap page; without a page, and
    /// on an object, the light on the object.
    #[test]
    fn glass_on_a_level_is_lit_by_its_lightmap() {
        let level = glass_passes(&glass(), 0, Dx9Place::Structure);
        assert_eq!(functions(&level), [("main_T0_P1".to_owned(), Some(true)), ("main_T0_P0".to_owned(), Some(false))]);
        let page = level[0].textures.iter().find(|texture| texture.slot == 2).unwrap();
        assert!(
            matches!(&page.source, Dx9TextureSource::Bitmap { bitmap: BitmapUse::Extern(ExternTexture::LightmapIntensity), .. })
        );
        assert_eq!(page.address, Some([Dx9Address::Clamp; 3]));
        assert_eq!(page.filter, Filter::Bilinear);
        assert!(matches!(&level[0].request, PassRequest::Halo1 { vertex: Halo1Vertex::GlassDiffuseLight, .. }));

        let object = glass_passes(&glass(), 0, Dx9Place::Object);
        assert_eq!(functions(&object), [("main_T0_P0".to_owned(), None)], "control: an object has no page");
    }

    /// The mirror's picture is a level's only.
    #[test]
    fn mirror_glass_reflects_on_a_level_alone() {
        let mirror = Halo1GlassShader { reflection: GlassReflection::DynamicMirror, ..glass() };
        assert_eq!(glass_passes(&mirror, 0, Dx9Place::Structure).len(), 3);
        assert_eq!(glass_passes(&mirror, 0, Dx9Place::Object).len(), 1);
    }
}
