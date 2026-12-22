//! The meter, water and plasma shaders' passes, and the pass for a shader nothing draws.

use blam_sim::render::pass_animation_halo1::CeMeter;
use blam_sim::render::pass_animation_halo1::CeModelAnimation;
use blam_sim::render::pass_animation_halo1::CePlasma;
use blam_sim::render::pass_animation_halo1::CePlasmaNoise;
use blam_sim::render::pass_animation_halo1::function_source;
use blam_sim::render::pass_animation_halo1::nonzero;
use crate::render_methods::render_method_submit_halo1::base::METER_FILE;
use crate::render_methods::render_method_submit_halo1::base::PLASMA_FILE;
use blam_sim::render::render_method_resolve_halo1::ShaderFlags;
use crate::render_methods::render_method_submit_halo1::base::SimplePass;
use crate::render_methods::render_method_submit_halo1::base::WATER_OPACITY_FILE;
use crate::render_methods::render_method_submit_halo1::base::WATER_REFLECTION_FILE;
use crate::render_methods::render_method_submit_halo1::base::WHITE;
use crate::render_methods::render_method_submit_halo1::base::flat;
use crate::render_methods::render_method_submit_halo1::base::flat_normal;
use crate::render_methods::render_method_submit_halo1::base::normalization;
use crate::render_methods::render_method_submit_halo1::base::plain_blend;
use crate::render_methods::render_method_submit_halo1::base::texture;
use crate::render_methods::render_method_submit_halo1::base::CeShaderSource;
use crate::render_methods::render_method_submit_halo1::glass::bumped_rows;
use blam_sim::render::render_water_halo1::CeWaterRipples;
use blam_sim::render::render_water_halo1::with_ripples;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use crate::render_methods::render_method_submit_halo1::Dx9Compare;
use crate::render_methods::render_method_submit_halo1::Dx9Cull;
use crate::render_methods::render_method_submit_halo1::Dx9Depth;
use crate::render_methods::render_method_submit_halo1::Dx9DrawPass;
use crate::render_methods::render_method_submit_halo1::Dx9DrawTexture;
use crate::render_methods::render_method_submit_halo1::Dx9VertexStage;
use blam_sim::bitmaps::bitmap_images::Image;
use crate::render_methods::render_method_submit_halo1::PASS_GLSL_VERSION;
use blam_tags::bitmap::SamplerKind;
use blam_sim::render_methods::render_state_dx9::Dx9Address;
use blam_sim::tag_files::tag_fields as fields;
use blam_tags::TagStruct;
use std::sync::Arc;

/// The `shader_transparent_meter` case of
/// `rasterizer_transparent_geometry_group_draw`.
pub fn meter_pass(
    source: &mut CeShaderSource<'_>,
    root: TagStruct<'_>,
    flags: &ShaderFlags<'_>,
    bitmap: &mut impl FnMut(&str, SamplerKind) -> Option<Arc<Image>>,
) -> Result<Dx9DrawPass, String> {
    let rgb = |name: &str| fields::rgb(root, name);
    let has = |flag: &str| flags.has(flag);
    let real = |name: &str| fields::real_or(root, name, 0.0);
    let meter = CeMeter {
        sources: [
            function_source(root, "meter brightness source"),
            function_source(root, "flash brightness source"),
            function_source(root, "value source"),
            function_source(root, "flash-extension source"),
        ],
        flash: rgb("flash color"),
        maximum: rgb("gradient max color"),
        minimum: rgb("gradient min color"),
        background: rgb("background color"),
        tint: rgb("tint color"),
        transparency: has("tint mode-2")
            .then(|| [real("meter transparency"), real("background transparency")]),
        negative: has("flash color is negative"),
    };
    let image = fields::ref_path(root, "map").and_then(|path| bitmap(&path, SamplerKind::Texture2D));
    let shader = source.translate(METER_FILE, &[])?;
    let mut pass = SimplePass {
        stage: Dx9VertexStage::CeMeter,
        fragment: shader.entry("pixel_main(i)"),
        blend: plain_blend(Dx9BlendFactor::One, Dx9BlendFactor::One),
        two_sided: has("two-sided"),
        write_depth: false,
        channels: [true, true, true, false],
        textures: vec![texture(
            0,
            SamplerKind::Texture2D,
            image.or_else(|| Some(flat(WHITE))),
        )],
        constants: (0..6).map(|register| (register, [0.0; 4])).collect(),
        rows: [[0.0; 4]; DX9_TEXTURE_ROWS],
    }
    .build();
    pass.own_animation = Some(Arc::new(CeModelAnimation {
        meter: Some(meter),
        ..Default::default()
    }));
    Ok(pass)
}

/// `rasterizer_water_draw` (MCC `sub_623200`): the base map's opacity and
/// background passes, then the reflection, bumped by the ripples
/// ([`blam_sim::render::render_water_halo1`]). The base map is bound clamped on both axes, as the draw
/// sets stage 0's address (`sub_613470(0, 1 | 2, 3)`): a mask such as b30's
/// `water mask` (a dark blot in a white field) covers one stretch of the water,
/// not every repeat of it. The ripple map is wrapped (stage 0's address `1`
/// in `rasterizer_water_build_bumpmap`).
pub fn water_passes(
    source: &mut CeShaderSource<'_>,
    root: TagStruct<'_>,
    flags: &ShaderFlags<'_>,
    bitmap: &mut impl FnMut(&str, SamplerKind) -> Option<Arc<Image>>,
) -> Result<Vec<Dx9DrawPass>, String> {
    let has = |flag: &str| flags.has(flag);
    let path = |name: &str| fields::ref_path(root, name);
    let base = path("base map")
        .and_then(|path| bitmap(&path, SamplerKind::Texture2D))
        .or_else(|| Some(flat(WHITE)));
    let clamped = |image: Option<Arc<Image>>| Dx9DrawTexture {
        address: Some([Dx9Address::Clamp; 3]),
        ..texture(0, SamplerKind::Texture2D, image)
    };
    let reflection = path("reflection map").and_then(|path| bitmap(&path, SamplerKind::Cube));
    let perpendicular = root
        .read_real("view perpendicular brightness")
        .unwrap_or(0.0);
    let parallel = nonzero(root.read_real("view parallel brightness"), 1.0);
    let modulates_reflection = has("base map alpha modulates reflection");
    let opacity = source.translate(WATER_OPACITY_FILE, &[])?;
    let constants = vec![(0, [perpendicular; 4]), (1, [parallel; 4]), (2, [0.0; 4])];
    let mut passes = Vec::new();
    // One depth-write state for all three passes (tag_test `0x8615B0`). The
    // opacity draw establishes the same depth as the destination-alpha mask
    // before the reflection reads it. `draw before fog` water must leave the
    // depth of the ground under it for the fog pass, which tests EQUAL; its
    // own comes later ([`water_depth_pass`]).
    let write_surface_depth = !has("draw before fog");
    let surface = |call: &str, blend, channels, textures, constants| {
        SimplePass {
            stage: Dx9VertexStage::CeWaterOpacity,
            fragment: opacity.entry(call),
            blend,
            two_sided: true,
            write_depth: write_surface_depth,
            channels,
            textures,
            constants,
            rows: [[0.0; 4]; DX9_TEXTURE_ROWS],
        }
        .build()
    };
    if modulates_reflection {
        let mut mask = surface(
            "main_T0_P0(i)",
            plain_blend(Dx9BlendFactor::One, Dx9BlendFactor::Zero),
            [false, false, false, true],
            vec![clamped(base.clone()), normalization(1)],
            constants.clone(),
        );
        mask.blend = None;
        passes.push(mask);
    }
    if has("base map color modulates background") {
        passes.push(surface(
            "main_T0_P1(i)",
            plain_blend(Dx9BlendFactor::Zero, Dx9BlendFactor::SrcColor),
            [true, true, true, false],
            vec![clamped(base), normalization(1)],
            constants,
        ));
    }
    let shader = source.translate(WATER_REFLECTION_FILE, &[])?;
    let source = if modulates_reflection {
        Dx9BlendFactor::DstAlpha
    } else {
        Dx9BlendFactor::One
    };
    // c0 the tint (white, alpha 0, for a group with no plane: `xmmword_9E0040`;
    // a coplanar structure surface's is worked out per draw), c1 the fog flag.
    let mut constants = vec![(0, [1.0, 1.0, 1.0, 0.0]), (1, [0.0; 4])];
    let ripple_map = path("ripple maps").and_then(|path| bitmap(&path, SamplerKind::Texture2D));
    let ripple_size = ripple_map.as_deref().and_then(|image| match image {
        Image::Flat(flat) => Some(flat.width.max(flat.height) as f32),
        _ => None,
    });
    let (fragment, bump, water) = match (ripple_map, ripple_size) {
        (Some(map), Some(size)) => {
            let water = CeWaterRipples::read(root, size);
            constants.extend(water.constants());
            let wrapped = Dx9DrawTexture {
                address: Some([Dx9Address::Wrap; 3]),
                ..texture(0, SamplerKind::Texture2D, Some(map))
            };
            (with_ripples(&shader.entry("pixel_main(i)"))?, wrapped, Some(water))
        }
        // No ripple map: the target holds no ripples, a flat normal.
        _ => (shader.entry("pixel_main(i)"), texture(0, SamplerKind::Texture2D, Some(flat_normal())), None),
    };
    let mut pass = SimplePass {
        stage: Dx9VertexStage::Bumped,
        fragment,
        blend: plain_blend(source, Dx9BlendFactor::One),
        two_sided: true,
        write_depth: write_surface_depth,
        channels: [true, true, true, false],
        textures: vec![bump, texture(3, SamplerKind::Cube, reflection)],
        constants,
        rows: bumped_rows(1.0),
    }
    .build();
    if let Some(water) = water {
        let mut rows = pass.texture_rows;
        water.apply_rows(&mut rows, 0.0);
        pass.texture_rows = rows;
        pass.own_animation = Some(Arc::new(CeModelAnimation {
            water: Some(water),
            ..Default::default()
        }));
    }
    passes.push(pass);
    Ok(passes)
}

/// The second draw of `draw before fog` water (tag_test `0x8615B0`): once
/// the fog is down, the queued group lays the surface's depth and no color,
/// through the opacity passes' vertex shader. The game binds no pixel
/// shader; this one's color is masked off.
pub fn water_depth_pass() -> Dx9DrawPass {
    let fragment = format!("{PASS_GLSL_VERSION}out vec4 out_color;\nvoid main() {{ out_color = vec4(0.0); }}\n");
    let depth = Dx9Depth {
        compare: Some(Dx9Compare::LessOrEqual),
        write: true,
    };
    let mut pass = Dx9DrawPass::new(Dx9VertexStage::CeWaterOpacity, fragment, depth);
    pass.cull = Dx9Cull::None;
    pass.channels = [false; 4];
    pass
}

/// Changes `pass`, one of a water shader's ([`water_passes`]), to how a sky
/// model draws it: the reflection replaces what is behind it, since the game
/// turns blending off for it there (group flag 0x10, tag_test `0x8615B0`).
/// The background pass still multiplies.
pub fn draw_water_in_sky(pass: &mut Dx9DrawPass) {
    if pass.stage == Dx9VertexStage::Bumped {
        pass.blend = None;
    }
}

/// `rasterizer_plasma_energy_draw`. All the kit's are shield hits, unseen until
/// `recent shield damage` raises their intensity. `tint color source` is none
/// on all of them, so it is not read.
pub fn plasma_pass(
    source: &mut CeShaderSource<'_>,
    root: TagStruct<'_>,
    bitmap: &mut impl FnMut(&str, SamplerKind) -> Option<Arc<Image>>,
) -> Result<Dx9DrawPass, String> {
    let real = |name: &str| fields::real_or(root, name, 0.0);
    let tinted = |brightness: &str, tint: &str| {
        let color = root.read_rgb(tint);
        [color.red, color.green, color.blue, real(brightness)]
    };
    let noise = |name: &str| {
        let direction = root.read_vec3(&format!("{name} animation direction"));
        CePlasmaNoise {
            period: nonzero(root.read_real(&format!("{name} animation period")), 1.0),
            direction: [direction.i, direction.j, direction.k],
            scale: real(&format!("{name} noise map scale")),
        }
    };
    let plasma = CePlasma {
        intensity_source: function_source(root, "intensity source"),
        intensity_exponent: nonzero(root.read_real("intensity exponent"), 1.0),
        offset_source: function_source(root, "offset source"),
        offset_exponent: nonzero(root.read_real("offset exponent"), 1.0),
        offset_amount: real("offset amount"),
        perpendicular: tinted("perpendicular brightness", "perpendicular tint color"),
        parallel: tinted("parallel brightness", "parallel tint color"),
        primary: noise("primary"),
        secondary: noise("secondary"),
    };
    let mut volume = |slot, name: &str| {
        let image = fields::ref_path(root, name).and_then(|path| bitmap(&path, SamplerKind::Volume));
        texture(slot, SamplerKind::Volume, image)
    };
    let textures = vec![
        volume(0, "primary noise map"),
        volume(1, "secondary noise map"),
    ];
    let shader = source.translate(PLASMA_FILE, &[])?;
    let mut pass = SimplePass {
        stage: Dx9VertexStage::CePlasma,
        fragment: shader.entry("pixel_main(i)"),
        blend: plain_blend(Dx9BlendFactor::SrcAlpha, Dx9BlendFactor::One),
        two_sided: true,
        write_depth: false,
        channels: [true, true, true, false],
        textures,
        constants: Vec::new(),
        rows: [[0.0; 4]; DX9_TEXTURE_ROWS],
    }
    .build();
    pass.own_animation = Some(Arc::new(CeModelAnimation {
        plasma: Some(plasma),
        ..Default::default()
    }));
    Ok(pass)
}

/// A pass that draws nothing, for a surface with nothing to show a lone model.
pub fn unseen_pass() -> Dx9DrawPass {
    let fragment = format!(
        "{PASS_GLSL_VERSION}in vec4 v_color0;\nout vec4 out_color;\nvoid main() {{ discard; }}\n"
    );
    let depth = Dx9Depth {
        compare: Some(Dx9Compare::LessOrEqual),
        write: false,
    };
    let mut pass = Dx9DrawPass::new(Dx9VertexStage::CeMeter, fragment, depth);
    pass.channels = [false; 4];
    pass
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, VertexLayoutId};
    use crate::render_methods::render_method_submit_halo1::base::CeTranslated;
    use crate::render_methods::render_method_submit_halo1::materials::{CePassMaterial, TRANSPARENT, pass_state};
    use blam_shade::translate::translate_halo1::translate_fx;
    use blam_tags::TagFile;
    use blam_tags::tag_files::tag_files_dx9::ClassicEngine;

    /// Stands in for the kit's two water shaders, whose code sets no state.
    const PIXEL: &str = "struct PS_INPUT {\n   float4 Pos : SV_POSITION;\n};\n\
        half4 main(PS_INPUT i) : SV_TARGET\n{\nreturn half4(1, 1, 1, 1);\n};\n";

    /// The passes of a water shader with `flags` set and no maps.
    fn passes_with(flags: &[&str]) -> Vec<Dx9DrawPass> {
        let schema = blam_tags::test_kits::definition("haloce_mcc/shader_transparent_water.json");
        let mut tag = TagFile::new_classic(schema, ClassicEngine::HaloCe).unwrap();
        let mut set = 0;
        tag.root_mut().for_each_field_mut(|mut field| {
            for name in flags {
                if let Some(mut flag) = field.flag_mut(name) {
                    flag.set(true).unwrap();
                    set += 1;
                }
            }
        });
        assert_eq!(set, flags.len());
        let shader = Arc::new(translate_fx("water.psh", PASS_GLSL_VERSION, &[], |_| Ok(PIXEL.to_owned())).unwrap());
        let mut translated = CeTranslated::new();
        for file in [WATER_OPACITY_FILE, WATER_REFLECTION_FILE] {
            translated.insert((file, Vec::new()), Ok(Arc::clone(&shader)));
        }
        let mut source = CeShaderSource { directory: std::path::Path::new(""), translated: &mut translated };
        let mut no_maps = |_: &str, _: SamplerKind| -> Option<Arc<Image>> { None };
        water_passes(&mut source, tag.root(), &ShaderFlags::of(tag.root()), &mut no_maps).unwrap()
    }

    const MASK_AND_BACKGROUND: [&str; 2] = ["base map alpha modulates reflection", "base map color modulates background"];

    #[test]
    fn a_water_shaders_passes_share_one_depth_write() {
        for (extra, writes) in [(None, true), (Some("draw before fog"), false)] {
            let flags: Vec<&str> = MASK_AND_BACKGROUND.into_iter().chain(extra).collect();
            let passes = passes_with(&flags);
            assert_eq!(passes.len(), 3);
            for pass in &passes {
                assert_eq!(pass.depth, Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: writes }, "{extra:?} {:?}", pass.stage);
            }
        }
    }

    #[test]
    fn the_late_water_draw_lays_depth_and_no_color() {
        let state = pass_state(&water_depth_pass(), false);
        assert!(state.depth_write);
        assert_eq!(state.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
        assert_eq!((state.cull, state.write_mask), (CullKey::NONE, [0; 4]));
        assert_eq!(state.blend, [BlendKey::NONE; 4]);
        // Its shader links with the opacity passes' vertex stage.
        CePassMaterial::new(water_depth_pass(), TRANSPARENT, VertexLayoutId(0), false).unwrap();
    }

    #[test]
    fn a_skys_water_reflection_replaces_what_is_behind_it() {
        let mut passes = passes_with(&MASK_AND_BACKGROUND);
        let [mask, background, reflection] = [0, 1, 2].map(|at| passes[at].blend);
        assert!(background.is_some() && reflection.is_some());
        for pass in &mut passes {
            draw_water_in_sky(pass);
        }
        assert_eq!([0, 1, 2].map(|at| passes[at].blend), [mask, background, None]);
    }
}
