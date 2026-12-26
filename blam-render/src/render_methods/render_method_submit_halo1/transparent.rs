//! The transparent shaders: which of them draw when, and the generic and
//! chicago shaders' passes with their stages, fades and maps.

use crate::render_methods::dx9_material::Dx9Place;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit_dx9::{Dx9DrawPass, Dx9DrawTexture, Dx9TextureSource};
use crate::render_methods::render_method_submit_halo1::base::{
    ALPHA_REFERENCE, FIRST_LIGHT_DIRECTION, NO_COLOR, RGB, SEEN_THROUGH, SOLID, UNFILTERED, cull, kit_vertex, map, request, truth,
};
use crate::render_methods::render_method_submit_halo1::{
    DECAL, IMMEDIATE, MIRROR_GLASS, SELF_OCCLUSION, TRANSPARENT, TRANSPARENT_WATER, glass, special,
};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::Halo1Vertex;
use blam_sim::render::parameter_animation::PassVisibility;
use blam_sim::render::pass_animation_halo1::{CeNumeric, identity_map_rows};
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::{
    Halo1ChicagoShader, Halo1GenericShader, Halo1Shader, Halo1TransparentShader,
};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::render_methods::render_method_options_halo1::{ChicagoFunction, FirstMapType};
use blam_sim::render_methods::render_state_dx9::Dx9DepthBias;
use blam_sim::tag_files::tag_options_halo1::FadeMode;
use std::fmt::Write as _;
use std::sync::Arc;

/// `cf_TransparentDecalZBiasValue` and its slope (0x9F8F28 and 0x9F8F24), as
/// `rasterizer_transparent_geometry_group_draw` sets them for a shader with
/// the `decal` flag (0x7545B7).
const TRANSPARENT_DECAL_DEPTH_BIAS: Dx9DepthBias = Dx9DepthBias { offset: -5e-5, slope_scale: -0.05 };

/// The bias of a transparent shader by its `decal` flag.
pub(super) fn decal_bias(decal: bool) -> Dx9DepthBias {
    if decal { TRANSPARENT_DECAL_DEPTH_BIAS } else { Dx9DepthBias::default() }
}

/// Every pass of a transparent `shader` at `place`, each under the entry that
/// says when it draws.
pub(super) fn transparent_passes(shader: &Halo1Shader, image: u32, place: Dx9Place) -> Vec<Dx9DrawPass> {
    let mut passes = group_passes(shader, image, place);
    let entry = entry_of(shader, place);
    for pass in &mut passes {
        pass.entry = entry;
    }
    match place {
        Dx9Place::Structure => {
            // Water with `draw before fog` stays in the queue after its first
            // draw (0x84E4C0), so it comes round again with the other waters.
            if let Halo1Shader::Water(water) = shader
                && water.draw_before_fog
            {
                passes.push(special::late_water_depth());
            }
        }
        Dx9Place::Object => {
            if let Halo1Shader::Plasma(plasma) = shader {
                passes.iter_mut().for_each(|pass| special::draw_as_hologram(pass, &plasma.plasma));
            } else if occludes_itself(shader) {
                let depths: Vec<Dx9DrawPass> = passes.iter().cloned().map(occlusion_pass).collect();
                passes.extend(depths);
            }
        }
        Dx9Place::Sky | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => {}
    }
    passes
}

/// A shader's extra layers, each by its own group, then the shader itself
/// (0x753E10). Several passes of one group draw one after another, so they
/// are all under the entry of the shader the surface names.
fn group_passes(shader: &Halo1Shader, image: u32, place: Dx9Place) -> Vec<Dx9DrawPass> {
    let layered = |transparent: &Halo1TransparentShader, own: Dx9DrawPass| -> Vec<Dx9DrawPass> {
        let layers = transparent.extra_layers.iter().flat_map(|layer| group_passes(layer, image, place));
        layers.chain(digits(transparent, own, image)).collect()
    };
    match shader {
        Halo1Shader::TransparentGeneric(shader) => layered(&shader.transparent, generic_pass(shader, image, place)),
        Halo1Shader::TransparentChicago(shader) => {
            layered(&shader.transparent, chicago_pass(shader, image, place == Dx9Place::Sky))
        }
        Halo1Shader::TransparentChicagoExtended(shader) => {
            layered(&shader.transparent, chicago_pass(shader, image, false))
        }
        Halo1Shader::Water(shader) => special::water_passes(shader, image, place),
        Halo1Shader::Glass(shader) => glass::glass_passes(shader, image, place),
        Halo1Shader::Meter(shader) => vec![special::meter_pass(shader, image)],
        Halo1Shader::Plasma(shader) => vec![special::plasma_pass(shader, image)],
        // No layer is one: `Halo1Shader` keeps only the groups that draw as
        // one, and the others do not come here.
        Halo1Shader::Environment(_) | Halo1Shader::Model(_) => Vec::new(),
    }
}

/// What the generic, chicago and extended shaders share, for one of them.
fn shared(shader: &Halo1Shader) -> Option<&Halo1TransparentShader> {
    match shader {
        Halo1Shader::TransparentGeneric(shader) => Some(&shader.transparent),
        Halo1Shader::TransparentChicago(shader) | Halo1Shader::TransparentChicagoExtended(shader) => Some(&shader.transparent),
        Halo1Shader::Environment(_)
        | Halo1Shader::Model(_)
        | Halo1Shader::Water(_)
        | Halo1Shader::Glass(_)
        | Halo1Shader::Meter(_)
        | Halo1Shader::Plasma(_) => None,
    }
}

/// When a transparent surface draws. An object draws its decals at once, with
/// its solid parts (0x620890), and the rest is sorted.
fn entry_of(shader: &Halo1Shader, place: Dx9Place) -> EntryName {
    match place {
        Dx9Place::Structure => structure_entry(shader),
        Dx9Place::Object | Dx9Place::Sky | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => {
            if shader.decal() { DECAL } else { TRANSPARENT }
        }
    }
}

/// On a level a decal, and water with `draw before fog`, draws as it is
/// submitted; what is flagged `draw before water` and the other waters after
/// the fog; the rest sorted by distance, and with it the glass that shows a
/// mirror, in a frame that has the mirror's picture.
fn structure_entry(shader: &Halo1Shader) -> EntryName {
    if shader.mirror() {
        return MIRROR_GLASS;
    }
    if shader.decal() {
        return IMMEDIATE;
    }
    if let Halo1Shader::Water(water) = shader {
        return if water.draw_before_fog { IMMEDIATE } else { TRANSPARENT_WATER };
    }
    if shared(shader).is_some_and(|transparent| transparent.draw_before_water) { TRANSPARENT_WATER } else { TRANSPARENT }
}

/// Whether a part of an object with `transparent self-occlusion` lays its
/// depth before the first of the object's transparent parts draws: all that
/// are sorted, but for the shaders flagged `ignore effect` (0x753E10).
fn occludes_itself(shader: &Halo1Shader) -> bool {
    !shader.decal() && !shared(shader).is_some_and(|transparent| transparent.ignore_effect)
}

/// `pass` as it lays that depth: no color and no blending, the depth written.
fn occlusion_pass(mut pass: Dx9DrawPass) -> Dx9DrawPass {
    pass.entry = SELF_OCCLUSION;
    pass.blend = None;
    pass.channels = NO_COLOR;
    pass.depth = SOLID;
    pass
}

/// A `numeric` shader draws one digit of a number: a pass for each image its
/// first map holds, of which one shows. The surface's permutation says which
/// place of the number it is.
fn digits(shader: &Halo1TransparentShader, pass: Dx9DrawPass, place: u32) -> Vec<Dx9DrawPass> {
    let Some(numeric) = &shader.numeric else {
        return vec![pass];
    };
    (0..numeric.count)
        .map(|digit| {
            let mut pass = pass.clone();
            for texture in pass.textures.iter_mut().filter(|texture| texture.slot == 0) {
                if let Dx9TextureSource::Bitmap { image, .. } = &mut texture.source {
                    *image = digit as u32;
                }
            }
            let numeric = CeNumeric { digit, place: place as usize, ..numeric.clone() };
            pass.numeric = Some(Arc::new(numeric) as Arc<dyn PassVisibility>);
            pass
        })
        .collect()
}

/// A table of `N` zeros with `pairs` (index, value) laid into it.
fn table<const N: usize>(pairs: &[(usize, f32)]) -> [f32; N] {
    let mut table = [0.0; N];
    for (index, value) in pairs {
        table[*index] = *value;
    }
    table
}

/// A stage's color function as the kit's chicago shader reads it from c1:
/// the switch at MCC Sapien `0x618E00`, called by `0x619160` per stage.
fn chicago_color_table(function: ChicagoFunction) -> [f32; 12] {
    use ChicagoFunction::*;
    table(match function {
        Current => &[(3, 1.0), (10, 1.0)],
        NextMap => &[(0, 1.0), (3, 1.0), (10, 1.0)],
        Multiply => &[(0, 1.0), (10, 1.0)],
        DoubleMultiply => &[(0, 1.0), (10, 2.0)],
        Add => &[(0, 1.0), (3, 1.0), (9, 1.0), (8, 1.0), (10, 1.0), (11, 1.0)],
        AddSignedCurrent => &[(0, 1.0), (3, 1.0), (5, 1.0), (8, 2.0), (11, -1.0), (10, 1.0)],
        AddSignedNextMap => &[(3, 1.0), (5, 1.0), (6, 1.0), (8, 2.0), (11, -1.0), (10, 1.0)],
        SubtractCurrent => &[(0, 1.0), (3, 1.0), (9, 1.0), (11, -1.0), (8, 1.0), (10, 1.0)],
        SubtractNextMap => &[(3, 1.0), (4, 1.0), (9, 1.0), (11, -1.0), (8, 1.0), (10, 1.0)],
        BlendCurrentAlpha => &[(0, 1.0), (7, 1.0), (2, 1.0), (11, 1.0), (8, 1.0), (10, 1.0)],
        BlendCurrentAlphaInverse => {
            &[(4, 1.0), (7, 1.0), (2, 1.0), (11, 1.0), (8, 1.0), (10, 1.0)]
        }
        BlendNextMapAlpha => &[
            (0, 1.0),
            (1, 1.0),
            (6, 1.0),
            (7, 1.0),
            (2, 1.0),
            (11, 1.0),
            (8, 1.0),
            (10, 1.0),
        ],
        BlendNextMapAlphaInverse => &[
            (1, 1.0),
            (6, 1.0),
            (4, 1.0),
            (7, 1.0),
            (2, 1.0),
            (11, 1.0),
            (8, 1.0),
            (10, 1.0),
        ],
    })
}

/// The same for a stage's alpha function (MCC Sapien `0x618FA0`, which
/// clears 12 and sets the first 10).
fn chicago_alpha_table(function: ChicagoFunction) -> [f32; 10] {
    use ChicagoFunction::*;
    table(match function {
        Current => &[(2, 1.0), (8, 1.0)],
        NextMap => &[(0, 1.0), (2, 1.0), (8, 1.0)],
        Multiply => &[(0, 1.0), (8, 1.0)],
        DoubleMultiply => &[(0, 1.0), (8, 2.0)],
        Add => &[(0, 1.0), (2, 1.0), (7, 1.0), (9, 1.0), (6, 1.0), (8, 1.0)],
        AddSignedCurrent => &[(0, 1.0), (2, 1.0), (4, 1.0), (6, 2.0), (9, -1.0), (8, 1.0)],
        AddSignedNextMap => &[(2, 1.0), (4, 1.0), (5, 1.0), (6, 2.0), (9, -1.0), (8, 1.0)],
        SubtractCurrent => &[(0, 1.0), (2, 1.0), (7, 1.0), (9, -1.0), (6, 1.0), (8, 1.0)],
        SubtractNextMap => &[(2, 1.0), (3, 1.0), (7, 1.0), (9, -1.0), (6, 1.0), (8, 1.0)],
        BlendCurrentAlpha => &[(0, 1.0), (9, 1.0), (6, 1.0), (8, 1.0)],
        BlendCurrentAlphaInverse => &[(3, 1.0), (9, 1.0), (6, 1.0), (8, 1.0)],
        BlendNextMapAlpha => &[(0, 1.0), (1, 1.0), (5, 1.0), (9, 1.0), (6, 1.0), (8, 1.0)],
        BlendNextMapAlphaInverse => &[(1, 1.0), (5, 1.0), (3, 1.0), (9, 1.0), (6, 1.0), (8, 1.0)],
    })
}

/// The stage arguments of `S#_CONFIGURATION`, which a stage's enums fill in
/// the tag's order (0x71B7B0).
fn generic_stage_macro(
    index: usize,
    color_mux: bool,
    alpha_mux: bool,
    values: &[i32; 26],
    fog: bool,
) -> String {
    let list = |range: std::ops::Range<usize>| {
        values[range]
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    format!(
        "{index},{},{color_mux},{},{},{alpha_mux},{},{fog}",
        list(0..8),
        list(8..14),
        list(14..22),
        list(22..26),
    )
}

/// The stage the game adds for a blend function's fade (0x71B7B0). Vertex inputs by
/// fade mode: its color input, then its alpha one.
fn generic_fade_stage(blend: FramebufferBlend, fade: FadeMode, index: usize) -> String {
    const SCRATCH: i32 = 11;
    let (color_input, alpha_input) = match fade {
        FadeMode::WhenPerpendicular => (20, 10),
        FadeMode::WhenParallel => (10, 20),
        FadeMode::None => (19, 9),
    };
    let mut values = [0; 26];
    let fade_alpha = |values: &mut [i32; 26]| {
        values[14] = SCRATCH;
        values[16] = alpha_input;
        values[24] = 1;
    };
    let fade_color = |values: &mut [i32; 26]| {
        values[0] = SCRATCH;
        values[2] = color_input;
        values[12] = 1;
    };
    match blend {
        FramebufferBlend::AlphaBlend => fade_alpha(&mut values),
        FramebufferBlend::Multiply
        | FramebufferBlend::DoubleMultiply
        | FramebufferBlend::ComponentMin => {
            fade_color(&mut values);
            values[4] = if blend == FramebufferBlend::DoubleMultiply { 2 } else { 1 };
            values[6] = color_input;
            values[7] = 1;
        }
        FramebufferBlend::AlphaMultiplyAdd => {
            fade_alpha(&mut values);
            fade_color(&mut values);
        }
        FramebufferBlend::Add | FramebufferBlend::Subtract | FramebufferBlend::ComponentMax => {
            fade_color(&mut values);
        }
    }
    generic_stage_macro(index, false, false, &values, true)
}

/// Which vertex stage draws the maps. The lit form is one of the game's by
/// itself, whatever the first map is (0x601C80).
fn vertex_stage(shader: &Halo1TransparentShader) -> Halo1Vertex {
    if shader.lit {
        return Halo1Vertex::TransparentLit;
    }
    match shader.first_map {
        FirstMapType::ReflectionCube => Halo1Vertex::TransparentCube,
        FirstMapType::ObjectCenteredCube => kit_vertex("transparent_generic_object_centered.vsh"),
        FirstMapType::ViewerCenteredCube => kit_vertex("transparent_generic_viewer_centered.vsh"),
        FirstMapType::Map2D if shader.first_map_in_screenspace => kit_vertex("transparent_generic_screenspace.vsh"),
        FirstMapType::Map2D => Halo1Vertex::Transparent,
    }
}

/// The four maps a stage can read. An empty one is opaque black, so it adds
/// nothing where the surface adds; one past the shader's last reads 0.
fn stage_textures(shader: &Halo1TransparentShader, image: u32) -> Vec<Dx9DrawTexture> {
    const PAST_THE_LAST: BitmapUse = BitmapUse::Empty(DefaultImage::Black);
    (0..4)
        .map(|slot| {
            let cube = slot == 0 && shader.first_map.is_cube();
            let kind = if cube { TextureKind::Cube } else { TextureKind::D2 };
            let Some(stage) = shader.maps.get(slot) else {
                return map(slot as u32, kind, &PAST_THE_LAST, 0);
            };
            let mut texture = map(slot as u32, kind, &stage.bitmap, image);
            texture.address = Some(stage.address);
            if stage.unfiltered {
                texture.filter = UNFILTERED;
            }
            texture
        })
        .collect()
}

/// A transparent pass's state, whichever group fills its constants.
fn transparent_pass(shader: &Halo1TransparentShader, file: &str, function: &str, image: u32) -> Dx9DrawPass {
    let reference = if shader.alpha_tested { ALPHA_REFERENCE } else { 0.0 };
    let request = request(vertex_stage(shader), file, function, reference);
    let mut pass = Dx9DrawPass::new(TRANSPARENT, Dx9Layer::Transparent, request, SEEN_THROUGH);
    pass.channels = RGB;
    pass.blend = Some(shader.blend.gl());
    pass.cull = cull(shader.two_sided);
    pass.hidden_by_camo = !shader.stays_in_camouflage;
    pass.depth_bias = decal_bias(shader.decal);
    pass.textures = stage_textures(shader, image);
    pass.texture_rows = identity_map_rows();
    pass.first_map_by_distance = shader.scale_first_map_with_distance;
    pass.light_direct = FIRST_LIGHT_DIRECTION;
    pass.own_animation = Some(Arc::new(shader.animation.clone()));
    pass
}

/// `shader_transparent_generic`: its stages are defines of the kit's shader,
/// written before the name of its function.
fn generic_pass(shader: &Halo1GenericShader, image: u32, place: Dx9Place) -> Dx9DrawPass {
    let transparent = &shader.transparent;
    let mut stages: Vec<String> = Vec::new();
    // Each stage's two colors take a register in each half of the 16.
    let mut constants: Vec<(u32, [f32; 4])> = (0..16).map(|register| (register, [0.0; 4])).collect();
    if shader.stages.is_empty() {
        let mut values = [0; 26];
        (values[0], values[2], values[8]) = (5, 1, 1);
        (values[14], values[16], values[22]) = (5, 1, 1);
        stages.push(generic_stage_macro(0, false, false, &values, false));
    }
    for (index, stage) in shader.stages.iter().enumerate().take(MAXIMUM_GENERIC_STAGES) {
        stages.push(generic_stage_macro(index, stage.color_mux, stage.alpha_mux, &stage.combiners, false));
        constants[index].1 = stage.color0;
        constants[index + 8].1 = stage.color1;
    }
    let fade_stage = stages.len();
    let sky_fog = place == Dx9Place::Sky && transparent.blend == FramebufferBlend::AlphaBlend;
    stages.push(generic_fade_stage(transparent.blend, transparent.fade, fade_stage));
    // Sapien 0x7B7E90: the extra stage takes either the ordinary fade path
    // or the planar tint path, using that stage's constant 0 as the tint.
    constants.push((16, [1.0, truth(sky_fog), 0.0, 0.0]));

    let mut function = String::new();
    for (index, stage) in stages.iter().enumerate() {
        let _ = writeln!(function, "#define S{index}_CONFIGURATION {stage}");
    }
    if transparent.first_map.is_cube() {
        function += "#define FIRST_MAP_IS_CUBE 1\n";
    }
    function += "main";
    let mut pass = transparent_pass(transparent, "transparent_generic_shader.psh", &function, image);
    pass.map_registers = if transparent.maps.is_empty() { 0 } else { 8 };
    pass.constants = constants;
    pass.ce_sky_fog = sky_fog.then_some(fade_stage as u32);
    pass
}

/// `shader_transparent_generic`'s stage limit.
const MAXIMUM_GENERIC_STAGES: usize = 7;

/// `shader_transparent_chicago` and `_extended`: one shader of the kit, its
/// stages in constants.
fn chicago_pass(shader: &Halo1ChicagoShader, image: u32, sky: bool) -> Dx9DrawPass {
    let transparent = &shader.transparent;
    let mut replicate = [0.0; 3];
    let mut functions = [(ChicagoFunction::Current, ChicagoFunction::Current); 3];
    // The last map joins nothing.
    let joining = &transparent.maps[..transparent.maps.len().saturating_sub(1)];
    for (index, stage) in joining.iter().enumerate().take(functions.len()) {
        functions[index] = (stage.color_function, stage.alpha_function);
        replicate[index] = truth(stage.alpha_replicate);
    }
    let blend = match transparent.blend {
        FramebufferBlend::AlphaBlend => 0,
        FramebufferBlend::Multiply | FramebufferBlend::ComponentMin => 1,
        FramebufferBlend::DoubleMultiply => 2,
        FramebufferBlend::Add | FramebufferBlend::Subtract | FramebufferBlend::ComponentMax => 3,
        FramebufferBlend::AlphaMultiplyAdd => 4,
    };

    let mut constants = vec![(0, [0.0; 4])];
    for (stage, (color, alpha)) in functions.into_iter().enumerate() {
        let (color, alpha) = (chicago_color_table(color), chicago_alpha_table(alpha));
        let first = 1 + 6 * stage as u32;
        for row in 0..3 {
            let at = row as usize * 4;
            constants.push((first + row, std::array::from_fn(|index| color[at + index])));
            constants.push((first + 3 + row, std::array::from_fn(|index| alpha.get(at + index).copied().unwrap_or(0.0))));
        }
    }
    constants.push((19, [replicate[0], replicate[1], replicate[2], truth(shader.custom_edition_blending)]));
    // Sapien 0x7B22D0: all three fade selectors off select the sky tint.
    let sky_fog = sky && transparent.blend == FramebufferBlend::AlphaBlend;
    let fades = |mode| truth(!sky_fog && transparent.fade == mode);
    constants.push((20, [fades(FadeMode::None), fades(FadeMode::WhenPerpendicular), fades(FadeMode::WhenParallel), 0.0]));
    constants.push((21, [truth(blend == 0), truth(blend == 1), truth(blend == 2), truth(blend == 3)]));

    let function = if transparent.first_map.is_cube() { "#define USE_CUBE 1\nmain" } else { "#define USE_CUBE 0\nmain" };
    let mut pass = transparent_pass(transparent, "chicago_shader.psh", function, image);
    pass.map_registers = 8;
    pass.constants = constants;
    pass.ce_sky_fog = sky_fog.then_some(0);
    pass
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::shader_library::PassRequest;
    use blam_sim::render::pass_animation_halo1::CeModelAnimation;
    use blam_sim::render_methods::halo1_shader::Halo1StageMap;
    use blam_sim::render_methods::render_state_dx9::Dx9Address;

    fn plain() -> Halo1TransparentShader {
        Halo1TransparentShader {
            lit: false,
            alpha_tested: false,
            decal: false,
            two_sided: false,
            first_map_in_screenspace: false,
            draw_before_water: false,
            ignore_effect: false,
            scale_first_map_with_distance: false,
            numeric: None,
            stays_in_camouflage: false,
            first_map: FirstMapType::Map2D,
            blend: FramebufferBlend::Add,
            fade: FadeMode::None,
            extra_layers: Box::default(),
            maps: Box::default(),
            animation: CeModelAnimation::default(),
            missing: Box::default(),
        }
    }

    fn chicago(transparent: Halo1TransparentShader) -> Halo1Shader {
        Halo1Shader::TransparentChicago(Halo1ChicagoShader { transparent, custom_edition_blending: false })
    }

    fn entries(shader: &Halo1Shader, place: Dx9Place) -> Vec<EntryName> {
        transparent_passes(shader, 0, place).iter().map(|pass| pass.entry).collect()
    }

    /// 0x7545B7's offset and slope, and what draws unsorted.
    #[test]
    fn a_transparent_decal_draws_at_once_and_a_little_nearer() {
        let decal = chicago(Halo1TransparentShader { decal: true, ..plain() });
        assert_eq!(entries(&decal, Dx9Place::Object), [DECAL], "and lays no depth of its own");
        assert_eq!(entries(&decal, Dx9Place::Structure), [IMMEDIATE]);
        let [pass]: [Dx9DrawPass; 1] = transparent_passes(&decal, 0, Dx9Place::Object).try_into().unwrap();
        assert_eq!(pass.depth_bias, Dx9DepthBias { offset: -5e-5, slope_scale: -0.05 });

        let sorted = chicago(plain());
        assert_eq!(entries(&sorted, Dx9Place::Structure), [TRANSPARENT]);
        assert_eq!(transparent_passes(&sorted, 0, Dx9Place::Structure)[0].depth_bias, Dx9DepthBias::default());
    }

    #[test]
    fn a_self_occluding_part_lays_depth_unless_it_ignores_the_effect() {
        let [own, depth]: [Dx9DrawPass; 2] = transparent_passes(&chicago(plain()), 0, Dx9Place::Object).try_into().unwrap();
        assert_eq!((own.entry, own.depth), (TRANSPARENT, SEEN_THROUGH));
        assert_eq!((depth.entry, depth.depth, depth.channels), (SELF_OCCLUSION, SOLID, NO_COLOR));
        assert!(own.blend.is_some() && depth.blend.is_none());

        let ignoring = chicago(Halo1TransparentShader { ignore_effect: true, ..plain() });
        assert_eq!(entries(&ignoring, Dx9Place::Object), [TRANSPARENT]);
    }

    #[test]
    fn transparent_passes_select_the_vertex_stream_at_the_material_entry() {
        let shader = chicago(Halo1TransparentShader { lit: true, ..plain() });
        let first = |place| crate::render_methods::render_method_submit_halo1::halo1_passes(&shader, 0, place).remove(0).request;
        assert!(matches!(first(Dx9Place::Structure), PassRequest::Halo1 {
            vertex: Halo1Vertex::Kit(file), ..
        } if file == "transparent_generic_lit.vsh"));
        assert!(matches!(first(Dx9Place::Object), PassRequest::Halo1 { vertex: Halo1Vertex::TransparentLit, .. }));
    }

    /// MCC Sapien `0x7B1800` uploads the transforms of a generic that has a map,
    /// `0x7B22D0` a chicago's always. A layer has its own.
    #[test]
    fn a_group_fills_the_registers_of_its_maps() {
        let stage = Halo1StageMap {
            bitmap: BitmapUse::Empty(DefaultImage::OpaqueBlack),
            unfiltered: false,
            address: [Dx9Address::Wrap; 3],
            alpha_replicate: false,
            color_function: ChicagoFunction::Current,
            alpha_function: ChicagoFunction::Current,
        };
        let generic = |transparent| Halo1Shader::TransparentGeneric(Halo1GenericShader { transparent, stages: Box::default() });
        let filled = |shader: &Halo1Shader| transparent_passes(shader, 0, Dx9Place::Structure).iter().map(|pass| pass.map_registers).collect::<Vec<_>>();
        assert_eq!(filled(&generic(Halo1TransparentShader { maps: [stage].into(), ..plain() })), [8]);
        assert_eq!(filled(&generic(Halo1TransparentShader { extra_layers: [chicago(plain())].into(), ..plain() })), [8, 0]);
    }

    /// The layers come first, each in full, under the surface's own entry.
    #[test]
    fn an_extra_layer_draws_under_its_shader() {
        let layer = chicago(Halo1TransparentShader { blend: FramebufferBlend::Multiply, ..plain() });
        let shader = chicago(Halo1TransparentShader { extra_layers: [layer].into(), draw_before_water: true, ..plain() });
        let [under, own]: [Dx9DrawPass; 2] = transparent_passes(&shader, 0, Dx9Place::Structure).try_into().unwrap();
        assert_eq!((under.blend, own.blend), (Some(FramebufferBlend::Multiply.gl()), Some(FramebufferBlend::Add.gl())));
        assert_eq!((under.entry, own.entry), (TRANSPARENT_WATER, TRANSPARENT_WATER));
    }

    #[test]
    fn only_alpha_blended_chicago_and_generic_sky_groups_replace_their_fade() {
        let alpha = || Halo1TransparentShader {
            blend: FramebufferBlend::AlphaBlend,
            fade: FadeMode::WhenParallel,
            ..plain()
        };
        let chicago = chicago(alpha());
        let extended = Halo1Shader::TransparentChicagoExtended(Halo1ChicagoShader {
            transparent: alpha(),
            custom_edition_blending: false,
        });
        let generic = Halo1Shader::TransparentGeneric(Halo1GenericShader {
            transparent: alpha(),
            stages: Box::default(),
        });
        let sky = |shader| transparent_passes(shader, 0, Dx9Place::Sky).remove(0);
        let constant = |pass: &Dx9DrawPass, register| pass.constants.iter().find(|row| row.0 == register).unwrap().1;

        let pass = sky(&chicago);
        assert_eq!(pass.ce_sky_fog, Some(0));
        assert_eq!(constant(&pass, 20), [0.0; 4]);
        let pass = sky(&extended);
        assert_eq!(pass.ce_sky_fog, None);
        assert_eq!(constant(&pass, 20), [0.0, 0.0, 1.0, 0.0]);
        let pass = sky(&generic);
        assert_eq!(pass.ce_sky_fog, Some(1), "the stage after the implicit texture stage");
        assert_eq!(constant(&pass, 16), [1.0, 1.0, 0.0, 0.0]);

        let shader = Halo1Shader::TransparentGeneric(Halo1GenericShader {
            transparent: Halo1TransparentShader { extra_layers: [chicago].into(), ..plain() },
            stages: Box::default(),
        });
        let [layer, own]: [Dx9DrawPass; 2] = transparent_passes(&shader, 0, Dx9Place::Sky).try_into().unwrap();
        assert_eq!((layer.ce_sky_fog, own.ce_sky_fog), (Some(0), None));
        let pass = &transparent_passes(&generic, 0, Dx9Place::Structure)[0];
        assert_eq!(pass.ce_sky_fog, None);
        assert_eq!(constant(pass, 16), [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_numeric_shader_draws_one_of_its_digits() {
        let numeric = CeNumeric { count: 10, limit: 60, digit: 0, place: 0, timer: false };
        let stage = Halo1StageMap {
            bitmap: BitmapUse::Empty(DefaultImage::OpaqueBlack),
            unfiltered: false,
            address: [Dx9Address::Wrap; 3],
            alpha_replicate: false,
            color_function: ChicagoFunction::Current,
            alpha_function: ChicagoFunction::Current,
        };
        let shader = chicago(Halo1TransparentShader { numeric: Some(numeric), maps: [stage].into(), ..plain() });
        let passes = transparent_passes(&shader, 1, Dx9Place::Effect);
        let shown: Vec<u32> = passes
            .iter()
            .filter(|pass| pass.numeric.as_ref().is_some_and(|numeric| numeric.shows(&[0.5, 0.0, 0.0, 0.0])))
            .map(|pass| {
                let Dx9TextureSource::Bitmap { image, .. } = &pass.textures[0].source else {
                    panic!("a bitmap's image");
                };
                *image
            })
            .collect();
        // Half of 60 is 30, and permutation 1 is its tens.
        assert_eq!((passes.len(), shown), (10, vec![3]));
    }

    /// The defines come before the function's name, a stage each and the
    /// fade's last.
    #[test]
    fn a_generic_shader_without_stages_still_has_two() {
        let shader = Halo1GenericShader { transparent: plain(), stages: Box::default() };
        let PassRequest::Halo1 { entry, .. } = generic_pass(&shader, 0, Dx9Place::Object).request else {
            panic!("a Halo CE request");
        };
        let lines: Vec<&str> = entry.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("#define S0_CONFIGURATION 0,5,0,1,"));
        assert!(lines[1].starts_with("#define S1_CONFIGURATION 1,"));
        assert_eq!(lines[2], "main");
    }

    /// The tables the kit's chicago shader reads a stage's functions from,
    /// as MCC Sapien's switches at `0x618E00` (color) and `0x618FA0`
    /// (alpha) write them, case by case in the tag's option order.
    #[test]
    fn a_chicago_stage_reads_the_engine_tables() {
        use ChicagoFunction::*;
        let functions = [
            Current, NextMap, Multiply, DoubleMultiply, Add, AddSignedCurrent, AddSignedNextMap, SubtractCurrent,
            SubtractNextMap, BlendCurrentAlpha, BlendCurrentAlphaInverse, BlendNextMapAlpha, BlendNextMapAlphaInverse,
        ];
        let color: [&[(usize, f32)]; 13] = [
            &[(3, 1.0), (10, 1.0)],
            &[(0, 1.0), (3, 1.0), (10, 1.0)],
            &[(0, 1.0), (10, 1.0)],
            &[(0, 1.0), (10, 2.0)],
            &[(0, 1.0), (3, 1.0), (8, 1.0), (9, 1.0), (10, 1.0), (11, 1.0)],
            &[(0, 1.0), (3, 1.0), (5, 1.0), (8, 2.0), (10, 1.0), (11, -1.0)],
            &[(3, 1.0), (5, 1.0), (6, 1.0), (8, 2.0), (10, 1.0), (11, -1.0)],
            &[(0, 1.0), (3, 1.0), (8, 1.0), (9, 1.0), (10, 1.0), (11, -1.0)],
            &[(3, 1.0), (4, 1.0), (8, 1.0), (9, 1.0), (10, 1.0), (11, -1.0)],
            &[(0, 1.0), (2, 1.0), (7, 1.0), (8, 1.0), (10, 1.0), (11, 1.0)],
            &[(2, 1.0), (4, 1.0), (7, 1.0), (8, 1.0), (10, 1.0), (11, 1.0)],
            &[(0, 1.0), (1, 1.0), (2, 1.0), (6, 1.0), (7, 1.0), (8, 1.0), (10, 1.0), (11, 1.0)],
            &[(1, 1.0), (2, 1.0), (4, 1.0), (6, 1.0), (7, 1.0), (8, 1.0), (10, 1.0), (11, 1.0)],
        ];
        let alpha: [&[(usize, f32)]; 13] = [
            &[(2, 1.0), (8, 1.0)],
            &[(0, 1.0), (2, 1.0), (8, 1.0)],
            &[(0, 1.0), (8, 1.0)],
            &[(0, 1.0), (8, 2.0)],
            &[(0, 1.0), (2, 1.0), (6, 1.0), (7, 1.0), (8, 1.0), (9, 1.0)],
            &[(0, 1.0), (2, 1.0), (4, 1.0), (6, 2.0), (8, 1.0), (9, -1.0)],
            &[(2, 1.0), (4, 1.0), (5, 1.0), (6, 2.0), (8, 1.0), (9, -1.0)],
            &[(0, 1.0), (2, 1.0), (6, 1.0), (7, 1.0), (8, 1.0), (9, -1.0)],
            &[(2, 1.0), (3, 1.0), (6, 1.0), (7, 1.0), (8, 1.0), (9, -1.0)],
            &[(0, 1.0), (6, 1.0), (8, 1.0), (9, 1.0)],
            &[(3, 1.0), (6, 1.0), (8, 1.0), (9, 1.0)],
            &[(0, 1.0), (1, 1.0), (5, 1.0), (6, 1.0), (8, 1.0), (9, 1.0)],
            &[(1, 1.0), (3, 1.0), (5, 1.0), (6, 1.0), (8, 1.0), (9, 1.0)],
        ];
        for (at, function) in functions.into_iter().enumerate() {
            assert_eq!(chicago_color_table(function), table::<12>(color[at]), "color {function:?}");
            assert_eq!(chicago_alpha_table(function), table::<10>(alpha[at]), "alpha {function:?}");
        }
    }

    /// The stage the game adds for the fade (0x71B7B0) follows the blend:
    /// alpha blend fades the alpha alone, multiply toward white, double
    /// multiply toward grey.
    #[test]
    fn the_fade_stage_follows_the_blend_function() {
        let blend = |blend| generic_fade_stage(blend, FadeMode::None, 3);
        let alpha = blend(FramebufferBlend::AlphaBlend);
        assert!(alpha.contains(",0,0,0,0,0,0,0,0,false,0,0,0,0,0,0,11,0,9,0,"), "{alpha}");
        let multiply = blend(FramebufferBlend::Multiply);
        assert!(multiply.contains(",11,0,19,0,1,0,19,1,false,"), "{multiply}");
        let double = blend(FramebufferBlend::DoubleMultiply);
        assert!(double.contains(",11,0,19,0,2,0,19,1,false,"), "{double}");
    }
}
