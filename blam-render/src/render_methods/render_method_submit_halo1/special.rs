//! The meter, water and plasma shaders' passes.

use crate::rasterizer::Filter;
use crate::render_methods::dx9_material::Dx9Place;
use crate::render_methods::render_method_submit_dx9::{CeWaterTint, Dx9DrawPass, Dx9DrawTexture};
use crate::render_methods::render_method_submit_halo1::base::{
    ALPHA, NO_COLOR, RGB, SEEN_THROUGH, SOLID, blend, clamped, cull, engine_map, kit_vertex, map, named, normalization, request,
    wrapped,
};
use crate::render_methods::render_method_submit_halo1::glass::bumped_rows;
use crate::render_methods::render_method_submit_halo1::transparent::decal_bias;
use crate::render_methods::render_method_submit_halo1::{TRANSPARENT, TRANSPARENT_WATER};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::Halo1Vertex;
use blam_sim::render::parameter_animation::PassVisibility;
use blam_sim::render::pass_animation_halo1::{CeModelAnimation, CePlasma};
use blam_sim::render::render_blend_dx9::{Dx9Blend, Dx9BlendFactor};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::halo1_shader::{Halo1MeterShader, Halo1PlasmaShader, Halo1WaterShader};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage, ExternTexture};
use blam_sim::render_methods::render_state_dx9::Dx9Cull;
use std::sync::Arc;

const WATER_OPACITY_VERTEX: &str = "transparent_water_opacity.vsh";
const WATER_OPACITY_PIXEL: &str = "transparent_water_opacity.psh";

/// The `shader_transparent_meter` case of
/// `rasterizer_transparent_geometry_group_draw` (0x753E10, case 10). Its
/// constants are all the meter's own, worked out from the object's outputs.
pub(super) fn meter_pass(shader: &Halo1MeterShader, image: u32) -> Dx9DrawPass {
    let request = request(kit_vertex("transparent_meter.vsh"), "transparent_meter.psh", "main", 0.0);
    let mut pass = Dx9DrawPass::new(TRANSPARENT, Dx9Layer::Transparent, request, SEEN_THROUGH);
    pass.blend = blend(Dx9BlendFactor::One, Dx9BlendFactor::One);
    pass.cull = cull(shader.two_sided);
    pass.channels = RGB;
    pass.depth_bias = decal_bias(shader.decal);
    let mut needle = map(0, TextureKind::D2, &shader.map, image);
    if shader.unfiltered {
        needle.filter = Filter::Point;
    }
    pass.textures = vec![needle];
    pass.constants = (0..6).map(|register| (register, [0.0; 4])).collect();
    pass.own_animation = Some(Arc::new(CeModelAnimation { meter: Some(shader.meter.clone()), ..CeModelAnimation::default() }));
    pass
}

/// `rasterizer_water_draw` (0x623200): the base map's opacity and background
/// passes, then the reflection, bent by the ripples. The base map is bound
/// clamped on both axes: a mask such as b30's `water mask`, a dark blot in a
/// white field, covers one stretch of the water, not every repeat of it.
///
/// All three share one depth write (0x8615B0): the opacity pass lays the same
/// depth as the mask it leaves in the frame's alpha, before the reflection
/// reads it. Water with `draw before fog` must leave the depth of the ground
/// under it for the fog, which draws where the depth is equal; its own comes
/// later ([`late_water_depth`]).
pub(super) fn water_passes(shader: &Halo1WaterShader, image: u32, place: Dx9Place) -> Vec<Dx9DrawPass> {
    let depth = if shader.draw_before_fog { SEEN_THROUGH } else { SOLID };
    let surface = |vertex: Halo1Vertex, file: &str, function: &str, blend: Option<Dx9Blend>, channels: [bool; 4]| {
        let mut pass = Dx9DrawPass::new(TRANSPARENT, Dx9Layer::Transparent, request(vertex, file, function, 0.0), depth);
        pass.blend = blend;
        pass.cull = Dx9Cull::None;
        pass.channels = channels;
        pass
    };
    let over_the_base = |function: &str, blend, channels| {
        let mut pass = surface(kit_vertex(WATER_OPACITY_VERTEX), WATER_OPACITY_PIXEL, function, blend, channels);
        pass.textures = vec![clamped(map(0, TextureKind::D2, &shader.base_map, image)), normalization(1)];
        let [.., perpendicular] = shader.perpendicular;
        let [.., parallel] = shader.parallel;
        pass.constants = vec![(0, [perpendicular; 4]), (1, [parallel; 4]), (2, [0.0; 4])];
        pass.water_fog = shader.atmospheric_fog.then_some(2);
        pass
    };
    let mut passes = Vec::new();
    if shader.alpha_modulates_reflection {
        passes.push(over_the_base("main_T0_P0", None, ALPHA));
    }
    if shader.color_modulates_background {
        passes.push(over_the_base("main_T0_P1", blend(Dx9BlendFactor::Zero, Dx9BlendFactor::SrcColor), RGB));
    }

    let strength = if shader.alpha_modulates_reflection { Dx9BlendFactor::DstAlpha } else { Dx9BlendFactor::One };
    // In a sky the game turns blending off for the reflection (group flag
    // 0x10, 0x8615B0), so it replaces what is behind it. The background pass
    // still multiplies.
    let laid = match place {
        Dx9Place::Sky => None,
        Dx9Place::Structure | Dx9Place::Object | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => {
            blend(strength, Dx9BlendFactor::One)
        }
    };
    let mut reflection = surface(kit_vertex("transparent_water_reflection.vsh"), "transparent_water_reflection.psh", "main", laid, RGB);
    reflection.textures = vec![ripples(shader), map(3, TextureKind::Cube, &shader.reflection_map, image)];
    // The tint of water on no plane is white (0x9E0040); on a level's plane it
    // goes by how squarely the camera looks at it.
    reflection.constants = vec![(0, [1.0, 1.0, 1.0, 0.0]), (1, [0.0; 4])];
    reflection.water_fog = shader.atmospheric_fog.then_some(1);
    reflection.water_tint = match place {
        Dx9Place::Structure => {
            let color = |[red, green, blue, _]: [f32; 4]| [red, green, blue];
            Some(CeWaterTint { perpendicular: color(shader.perpendicular), parallel: color(shader.parallel) })
        }
        Dx9Place::Object | Dx9Place::Sky | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => None,
    };
    reflection.texture_rows = bumped_rows(1.0);
    if named(&shader.ripple_maps) {
        shader.scroll.apply(&mut reflection.texture_rows, 0.0);
        let animation = CeModelAnimation { water: Some(shader.scroll), ..CeModelAnimation::default() };
        reflection.own_animation = Some(Arc::new(animation));
    }
    passes.push(reflection);
    passes
}

/// What bends the reflection: the ripple picture drawn for the frame, which
/// repeats over the surface, or the flat normal of a shader without ripples.
fn ripples(shader: &Halo1WaterShader) -> Dx9DrawTexture {
    let picture = if named(&shader.ripple_maps) {
        engine_map(0, ExternTexture::RippleSlope)
    } else {
        map(0, TextureKind::D2, &shader.ripple_maps, 0)
    };
    wrapped(picture)
}

/// The second draw of `draw before fog` water (0x8615B0): once the fog is
/// down, it lays the surface's depth and no color. The game binds no pixel
/// shader; this one's color is masked off.
pub(super) fn late_water_depth() -> Dx9DrawPass {
    let request = request(kit_vertex(WATER_OPACITY_VERTEX), WATER_OPACITY_PIXEL, "main_T0_P0", 0.0);
    let mut pass = Dx9DrawPass::new(TRANSPARENT_WATER, Dx9Layer::Transparent, request, SOLID);
    pass.cull = Dx9Cull::None;
    pass.channels = NO_COLOR;
    pass.textures = vec![map(0, TextureKind::D2, &BitmapUse::Empty(DefaultImage::White), 0), normalization(1)];
    pass
}

/// `rasterizer_plasma_energy_draw` (0x7B3BB0). The kit's are all shield hits.
/// `tint color source` is none on all of them, so it is not read.
pub(super) fn plasma_pass(shader: &Halo1PlasmaShader, image: u32) -> Dx9DrawPass {
    let request = request(kit_vertex("transparent_plasma.vsh"), "transparent_plasma.psh", "main", 0.0);
    let mut pass = Dx9DrawPass::new(TRANSPARENT, Dx9Layer::Transparent, request, SEEN_THROUGH);
    pass.blend = blend(Dx9BlendFactor::SrcAlpha, Dx9BlendFactor::One);
    pass.cull = Dx9Cull::None;
    pass.channels = RGB;
    let volume = |slot, noise| wrapped(map(slot, TextureKind::D3, noise, image));
    pass.textures = vec![volume(0, &shader.primary_noise_map), volume(1, &shader.secondary_noise_map)];
    pass.map_registers = 6;
    pass.own_animation = Some(Arc::new(CeModelAnimation { plasma: Some(shader.plasma.clone()), ..CeModelAnimation::default() }));
    pass
}

/// Makes `pass`, a plasma's on an object, one of the object's `modifier
/// shader`: drawn after its transparent parts, at full strength on a
/// camouflaged unit too (0x5E72C0, 0x620890, 0x753E10), and left out only
/// while its intensity is nothing, as it is until the shield is hit.
pub(super) fn draw_as_hologram(pass: &mut Dx9DrawPass, plasma: &CePlasma) {
    pass.layer = Dx9Layer::Hologram;
    pass.hidden_by_camo = false;
    pass.numeric = Some(Arc::new(PlasmaShows(plasma.clone())) as Arc<dyn PassVisibility>);
}

/// A plasma that draws while it has an intensity.
#[derive(Debug)]
struct PlasmaShows(CePlasma);

impl PassVisibility for PlasmaShows {
    fn shows(&self, outputs: &[f32; 4]) -> bool {
        self.0.intensity(outputs) > 0.0
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_methods::render_method_submit_halo1::{IMMEDIATE, halo1_passes};
    use blam_sim::render::pass_animation_halo1::{CePlasmaNoise, CeWaterScroll};
    use blam_sim::render_methods::halo1_shader::{Halo1Ripple, Halo1Shader};

    /// Water with a mask and a background, and no maps.
    fn water() -> Halo1WaterShader {
        Halo1WaterShader {
            alpha_modulates_reflection: true,
            color_modulates_background: true,
            atmospheric_fog: false,
            draw_before_fog: false,
            base_map: BitmapUse::Empty(DefaultImage::White),
            perpendicular: [1.0, 1.0, 1.0, 0.5],
            parallel: [1.0; 4],
            reflection_map: BitmapUse::Empty(DefaultImage::Black),
            scroll: CeWaterScroll { scale: 1.0, angle: 0.0, velocity: 0.0 },
            ripple_maps: BitmapUse::Empty(DefaultImage::FlatNormal),
            ripples: [Halo1Ripple::NONE; 4],
            ripple_levels: 1,
            ripple_fade: 0.0,
            ripple_detail_bias: 0.0,
            missing: Box::default(),
        }
    }

    #[test]
    fn a_water_shaders_passes_share_one_depth_write() {
        for (draw_before_fog, depth) in [(false, SOLID), (true, SEEN_THROUGH)] {
            let passes = water_passes(&Halo1WaterShader { draw_before_fog, ..water() }, 0, Dx9Place::Structure);
            assert_eq!(passes.iter().map(|pass| pass.depth).collect::<Vec<_>>(), [depth; 3]);
        }
    }

    /// Water before the fog comes round again after it, for its depth alone.
    #[test]
    fn the_late_water_draw_lays_depth_and_no_color() {
        let shader = Halo1Shader::Water(Halo1WaterShader { draw_before_fog: true, ..water() });
        let passes = halo1_passes(&shader, 0, Dx9Place::Structure);
        let entries: Vec<_> = passes.iter().map(|pass| pass.entry).collect();
        assert_eq!(entries, [IMMEDIATE, IMMEDIATE, IMMEDIATE, TRANSPARENT_WATER]);
        let late = &passes[3];
        assert_eq!((late.depth, late.channels, late.cull), (SOLID, NO_COLOR, Dx9Cull::None));
        assert!(late.blend.is_none());

        let after = halo1_passes(&Halo1Shader::Water(water()), 0, Dx9Place::Structure);
        assert!(after.len() == 3 && after.iter().all(|pass| pass.entry == TRANSPARENT_WATER), "control");
    }

    #[test]
    fn a_skys_water_reflection_replaces_what_is_behind_it() {
        let shader = Halo1Shader::Water(water());
        let blends = |place| halo1_passes(&shader, 0, place).iter().map(|pass| pass.blend).collect::<Vec<_>>();
        let level = blends(Dx9Place::Structure);
        assert!(level[0].is_none() && level[1].is_some() && level[2].is_some());
        assert_eq!(blends(Dx9Place::Sky), [level[0], level[1], None]);
    }

    /// The shield flash: after the object's own transparent parts, seen
    /// through a camouflage, and nowhere without an intensity.
    #[test]
    fn a_plasma_on_an_object_shows_with_its_intensity() {
        let noise = || CePlasmaNoise { period: 1.0, direction: [0.0; 3], scale: 1.0 };
        let plasma = CePlasma {
            intensity_source: Some(1),
            intensity_exponent: 1.0,
            offset_source: None,
            offset_exponent: 1.0,
            offset_amount: 0.0,
            perpendicular: [1.0; 4],
            parallel: [1.0; 4],
            primary: noise(),
            secondary: noise(),
        };
        let shader = Halo1Shader::Plasma(Halo1PlasmaShader {
            plasma,
            primary_noise_map: BitmapUse::Empty(DefaultImage::OpaqueBlack),
            secondary_noise_map: BitmapUse::Empty(DefaultImage::OpaqueBlack),
            missing: Box::default(),
        });
        let [flash]: [Dx9DrawPass; 1] = halo1_passes(&shader, 0, Dx9Place::Object).try_into().unwrap();
        assert_eq!((flash.layer, flash.hidden_by_camo), (Dx9Layer::Hologram, false));
        let shows = flash.numeric.expect("it asks for its intensity");
        assert!(!shows.shows(&[1.0, 0.0, 1.0, 1.0]));
        assert!(shows.shows(&[0.0, 0.5, 0.0, 0.0]));
    }

    /// The fog's flag is another register in each of the water's two files.
    #[test]
    fn water_under_the_fog_says_where_the_flag_goes() {
        let passes = water_passes(&Halo1WaterShader { atmospheric_fog: true, ..water() }, 0, Dx9Place::Structure);
        assert_eq!(passes.iter().map(|pass| pass.water_fog).collect::<Vec<_>>(), [Some(2), Some(2), Some(1)]);
    }

    /// With the Halo CE kit: b30's water (`base map alpha modulates
    /// reflection` only) draws the opacity pass, then the reflection. The
    /// base map (`water mask`, a dark blot in a white field) is clamped as
    /// `rasterizer_water_draw` binds it (0x623200), so the blot covers one
    /// stretch of the sea; the ripples are wrapped and animate.
    #[test]
    fn b30_water_clamps_its_mask_and_reads_its_ripples() {
        use blam_sim::render_methods::render_state_dx9::Dx9Address;
        use blam_sim::tag_files::test_kits::kit;
        use blam_tags::game::GameId;

        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let shader = tags.runtime::<Halo1Shader>((b"swat", r"levels\b30\shaders\water"), &()).expect("b30's water");
        let Halo1Shader::Water(water) = &*shader else { panic!("a water shader") };
        assert!(water.alpha_modulates_reflection && !water.color_modulates_background, "the kit's flags");
        assert!(named(&water.base_map) && named(&water.ripple_maps), "the mask and the ripples are the kit's");
        let passes = water_passes(water, 0, Dx9Place::Structure);
        let [opacity, reflection] = passes.as_slice() else { panic!("opacity, reflection: {} passes", passes.len()) };
        assert_eq!(opacity.depth, reflection.depth, "the mask and the reflection share one depth state");
        assert!(opacity.depth.write, "regular water writes depth from the mask on");
        assert!(opacity.blend.is_none(), "the mask replaces the frame's alpha");
        let slot = |pass: &Dx9DrawPass, slot: u32| pass.textures.iter().find(|texture| texture.slot == slot).cloned().expect("bound");
        assert_eq!(slot(opacity, 0).address, Some([Dx9Address::Clamp; 3]), "the mask is clamped");
        assert_eq!(slot(reflection, 0).address, Some([Dx9Address::Wrap; 3]), "the ripples are wrapped");
        assert!(opacity.own_animation.is_none() && reflection.own_animation.is_some());
    }
}
