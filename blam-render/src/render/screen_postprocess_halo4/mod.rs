//! Halo 4 and Halo 2 Anniversary's final composite, shared by both views.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::HALO4_COMPOSITE;
use blam_sim::effects::screen_effect::Gen3ScreenSettings;
use blam_sim::render::camera_fx_settings_halo4::h4_filmic_params;
use blam_sim::render::render_view::View;
use blam_tags::math::color_math::srgb_to_linear;

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOverrides, OverrideValue, StageDesc, TargetRef, TargetSet, TextureSlot};
use crate::render::screen_picture_end::GradingTable;
use crate::render::screen_postprocess::{ScreenQuad, corner_layout, corner_mesh, screen_state};
use crate::render::views::game_views::Halo4View;
use crate::render::views::render_view_frame::ExposureValue;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};
use crate::render_methods::shader_pass::{ShaderPass, named_texture, texture_index};

pub const COMPOSITE: EntryName = EntryName("halo4_composite");
const SURFACE: [&str; 2] = ["ps_surface_sampler_texture", "ps_surface_samplerTexture"];
const BLOOM: [&str; 2] = ["ps_bloom_sampler_texture", "ps_bloom_samplerTexture"];
const FIRST_GRADING: [&str; 2] = ["ps_color_grading_0Texture", "ps_color_grading_0_texture"];
const SECOND_GRADING: [&str; 2] = ["ps_color_grading_1Texture", "ps_color_grading_1_texture"];
const IDENTITY_FILMIC: [f32; 5] = [0.0, 1.0, 0.0, 0.0, 1.0];

pub struct H4Composite {
    by_lookup_count: [ScreenQuad; 3],
    slots: [[TextureSlot; 4]; 3],
    no_bloom: MaterialTexture,
}

impl H4Composite {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Self, LoadError> {
        let materials = cx.materials()?;
        let load = |count| -> Result<Arc<ShaderPass>, String> {
            ShaderPass::engine(materials, HALO4_COMPOSITE, count)?
                .entry(COMPOSITE)
                .layout(corner_layout().id())
                .state(screen_state())
                .build()
        };
        let [plain, single, blend] = [load(0), load(1), load(2)];
        let passes = [plain.map_err(LoadError::Failed)?, single.map_err(LoadError::Failed)?, blend.map_err(LoadError::Failed)?];
        let slots = passes.each_ref().map(|pass| [SURFACE, BLOOM, FIRST_GRADING, SECOND_GRADING].map(|names| {
            names.into_iter().find_map(|name| named_texture(pass.interface()?, name))
                .map_or(TextureSlot::Name(names[0]), |binding| TextureSlot::Index(texture_index(binding)))
        }));
        let by_lookup_count = passes.map(|pass| ScreenQuad::on(sink, COMPOSITE, pass, corner_mesh));
        let no_bloom = TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::LINEAR_CLAMP);
        Ok(Self { by_lookup_count, slots, no_bloom })
    }

    pub fn overrides(&self, view: &Halo4View, exposure: ExposureValue) -> DrawOverrides {
        self.graded_overrides(view, &view.grading.tables, exposure)
    }

    /// [`Self::overrides`] with `tables` in place of the view's: those the
    /// device can bind.
    fn graded_overrides(&self, view: &Halo4View, tables: &[(Arc<GradingTable>, f32)], exposure: ExposureValue) -> DrawOverrides {
        let mut overrides = graded_values(view, tables, exposure);
        let [surface, bloom, first, second] = self.slots[tables.len().min(2)];
        let texture = |slot, texture| (None, slot, texture);
        overrides.textures.push(texture(surface, MaterialTexture::frame(TargetRef::Hdr, SamplerState::point_clamp())));
        overrides.textures.push(texture(bloom, MaterialTexture::frame(TargetRef::Frame(TargetId::BloomSmall), SamplerState::LINEAR_CLAMP)));
        for (slot, (table, _)) in [first, second].into_iter().zip(tables) {
            overrides.textures.push(texture(slot, table.texture.clone()));
        }
        overrides
    }

    /// The view's light is already exposed at draw time. The composite reads
    /// it in that space, with the blender's output or a black bloom input.
    pub(crate) fn stage(
        &self,
        camera: &View,
        view: &Halo4View,
        exposure: ExposureValue,
        source: TargetRef,
        destination: TargetRef,
        bloom: bool,
    ) -> StageDesc {
        self.graded_stage(camera, view, &view.grading.tables, exposure, source, destination, bloom)
    }

    /// [`Self::stage`] grading with `tables` in place of the view's: those the
    /// device can bind (`bindable_tables`).
    #[allow(clippy::too_many_arguments, reason = "the stage's own seven inputs")]
    pub(crate) fn graded_stage(
        &self,
        camera: &View,
        view: &Halo4View,
        tables: &[(Arc<GradingTable>, f32)],
        exposure: ExposureValue,
        source: TargetRef,
        destination: TargetRef,
        bloom: bool,
    ) -> StageDesc {
        let mut overrides = self.graded_overrides(view, tables, exposure);
        overrides.textures[0].2 = MaterialTexture::frame(source, SamplerState::point_clamp());
        if !bloom {
            overrides.textures[1].2 = self.no_bloom.clone();
        }
        let inputs = [source, TargetRef::Frame(TargetId::BloomSmall)];
        let targets = TargetSet { color: vec![destination], ..TargetSet::default() };
        let stage = self.by_lookup_count[tables.len().min(2)].draw(
            StageId::Composite, camera, targets, &inputs[..1 + usize::from(bloom)], overrides,
        );
        StageDesc { content: Content::Overwrite, ..stage }
    }
}

#[cfg(test)]
fn composite_values(view: &Halo4View, exposure: ExposureValue) -> DrawOverrides {
    graded_values(view, &view.grading.tables, exposure)
}

fn graded_values(view: &Halo4View, tables: &[(Arc<GradingTable>, f32)], _exposure: ExposureValue) -> DrawOverrides {
    let screen = &view.screen.sample.settings;
    let filmic = if view.grading.filmic == [0.0; 5] {
        view.camera_effects.h4.filmic.map_or(IDENTITY_FILMIC, |curve| h4_filmic_params(curve, false))
    } else {
        view.grading.filmic
    };
    let matrix = screen.color_matrix();
    let apply_matrix = matrix != Gen3ScreenSettings::default().color_matrix();
    let gamma = screen.gamma();
    let contrast = gamma - 1.0;
    let mut scale_weight = [[0.0; 4]; 2];
    let mut offset = [[0.0; 4]; 2];
    for (index, (table, weight)) in tables.iter().take(2).enumerate() {
        let [r, g, b] = table.scale;
        let [x, y, z] = table.offset;
        scale_weight[index] = [r, g, b, *weight];
        offset[index] = [x, y, z, 0.0];
    }
    let mut values = vec![
        (None, "ps_filmic_tone_curve_params", OverrideValue::Rows(Arc::from(filmic.map(|value| [value; 4])))),
        (None, "ps_apply_color_matrix", OverrideValue::Bool(apply_matrix)),
        // Sapien sets the contrast's switch when its gamma less 1 is at least
        // 1e-4 either way (Halo 4 Sapien 0x140C4C525 to 0x140C4C540).
        (None, "ps_apply_contrast", OverrideValue::Bool(contrast.abs() >= 1.0e-4)),
        (None, "ps_hue_saturation_matrix", OverrideValue::Matrix(std::array::from_fn(|i| matrix[i % 4][i / 4]))),
        // Sapien writes (gamma, gamma, gamma, gamma - 1) (Halo 4 Sapien
        // 0x140C4C4FF to 0x140C4C520); the shader reads only `.w`
        // (`apply_hue_saturation_contrast`, final_composite_functions.fxh).
        (None, "ps_contrast", OverrideValue::Vec4([gamma, gamma, gamma, contrast])),
        (None, "ps_color_grading_scale_offset", OverrideValue::Rows(Arc::from(scale_weight))),
        (None, "ps_color_grading_half_texel_offset", OverrideValue::Rows(Arc::from(offset))),
    ];
    if let Some(noise) = view.screen.noise {
        let [x, y] = noise.offset;
        values.extend([
            (None, "ps_noise_params", OverrideValue::Vec4(noise.params)),
            (None, "ps_noise_offset", OverrideValue::Vec4([x, y, 0.0, 0.0])),
        ]);
    }
    DrawOverrides { values, ..DrawOverrides::default() }
}

/// H2A Sapien 0x140BFDED0: the albedo's background and the encoded +Z normal.
/// Albedo's render attachment is sRGB, so give the clear its linear value.
pub(crate) fn h2a_gbuffer_clears() -> [[f64; 4]; 2] {
    let [r, g, b] = [0x1b, 0x3c, 0x8d].map(|channel| f64::from(srgb_to_linear(channel as f32 / 255.0)));
    [[r, g, b, 0.0], [128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_view_features::NoiseFrame;
    use crate::render::screen_picture_end::GradingTable;

    #[test]
    fn unset_camera_uses_identity_filmic_and_grain_is_a_draw_constant() {
        let mut view = Halo4View::default();
        let noise = NoiseFrame { number: 1, params: [0.5, 0.1, 0.75, 0.0], offset: [0.0, 0.5] };
        view.screen.noise = Some(noise);
        let exposure = ExposureValue { value: 1.0, stops: 0.0, settled: true };
        let values = composite_values(&view, exposure).values;
        let value = |name| values.iter().find(|(_, member, _)| *member == name).map(|(_, _, value)| value);
        assert_eq!(value("ps_filmic_tone_curve_params"), Some(&OverrideValue::Rows(Arc::from(IDENTITY_FILMIC.map(|v| [v; 4])))));
        assert_eq!(value("ps_noise_params"), Some(&OverrideValue::Vec4(noise.params)));
        assert_eq!(value("ps_noise_offset"), Some(&OverrideValue::Vec4([0.0, 0.5, 0.0, 0.0])));
    }

    const EXPOSURE: ExposureValue = ExposureValue { value: 1.0, stops: 0.0, settled: true };

    /// One pass per count of lookups, all at their slots' first names.
    fn composite() -> H4Composite {
        let names = [SURFACE[0], BLOOM[0], FIRST_GRADING[0], SECOND_GRADING[0]];
        H4Composite {
            by_lookup_count: [0, 1, 2].map(|slot| ScreenQuad::placed(slot, COMPOSITE)),
            slots: [names.map(TextureSlot::Name); 3],
            no_bloom: TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::LINEAR_CLAMP),
        }
    }

    fn table(side: u32, offset: f32) -> Arc<GradingTable> {
        Arc::new(GradingTable {
            size: [side; 3],
            texture: TextureTable::constant(TextureKind::D3, [255; 4], SamplerState::LINEAR_CLAMP),
            scale: [(side - 1) as f32 / side as f32; 3],
            offset: [offset; 3],
            alpha: Arc::from([255]),
        })
    }

    fn value<'a>(values: &'a DrawOverrides, name: &str) -> Option<&'a OverrideValue> {
        values.values.iter().find(|(_, member, _)| *member == name).map(|(_, _, value)| value)
    }

    fn drawn(stage: &StageDesc) -> &DrawOverrides {
        let crate::render::render_stages::StageKind::Draw(draw) = &stage.kind else { panic!("the composite is a draw") };
        draw.overrides.as_deref().expect("its overrides")
    }

    /// Without a lookup the composite is the pass of none, and both lookups'
    /// rows are 0: nothing grades.
    #[test]
    fn level_composite_zero_lookup_and_native_alpha_on_gpu() {
        let view = Halo4View::default();
        let stage = composite().stage(&View::default(), &view, EXPOSURE, TargetRef::Hdr, TargetRef::Ldr, true);
        let crate::render::render_stages::StageKind::Draw(draw) = &stage.kind else { panic!("the composite is a draw") };
        let visible = stage.view.as_ref().and_then(|view| view.visible.as_ref()).expect("the composite's quad");
        assert_eq!(visible.instances, [(0, 1.0)], "the pass without lookups");
        assert_eq!(draw.entry, COMPOSITE);
        let values = drawn(&stage);
        assert_eq!(value(values, "ps_color_grading_scale_offset"), Some(&OverrideValue::Rows(Arc::from([[0.0; 4]; 2]))));
        assert_eq!(value(values, "ps_color_grading_half_texel_offset"), Some(&OverrideValue::Rows(Arc::from([[0.0; 4]; 2]))));
        assert_eq!(values.textures.len(), 2, "the picture and the bloom, no lookup");
    }

    /// Each lookup hands the composite its own scale with its weight and its
    /// own offset, in the camera's order; with two the pass of two draws.
    #[test]
    fn level_composite_lut_weights_and_transitions_on_gpu() {
        let mut view = Halo4View::default();
        let (first, second) = (table(16, 1.0 / 32.0), table(32, 0.0));
        view.grading.tables = vec![(Arc::clone(&first), 0.25), (Arc::clone(&second), 0.5)];
        let stage = composite().stage(&View::default(), &view, EXPOSURE, TargetRef::Hdr, TargetRef::Ldr, true);
        let visible = stage.view.as_ref().and_then(|view| view.visible.as_ref()).expect("the composite's quad");
        assert_eq!(visible.instances, [(2, 1.0)], "the pass of two lookups");
        let values = drawn(&stage);
        let scale = |table: &GradingTable, weight: f32| [table.scale[0], table.scale[1], table.scale[2], weight];
        assert_eq!(value(values, "ps_color_grading_scale_offset"), Some(&OverrideValue::Rows(Arc::from([scale(&first, 0.25), scale(&second, 0.5)]))));
        assert_eq!(value(values, "ps_color_grading_half_texel_offset"), Some(&OverrideValue::Rows(Arc::from([[1.0 / 32.0, 1.0 / 32.0, 1.0 / 32.0, 0.0], [0.0; 4]]))));
        let lookups: Vec<_> = values.textures.iter().skip(2).map(|(_, slot, texture)| (*slot, texture.key.clone())).collect();
        assert_eq!(lookups, [(TextureSlot::Name(FIRST_GRADING[0]), first.texture.key.clone()), (TextureSlot::Name(SECOND_GRADING[0]), second.texture.key.clone())]);

        view.grading.tables.truncate(1);
        let one = composite().stage(&View::default(), &view, EXPOSURE, TargetRef::Hdr, TargetRef::Ldr, true);
        let rows = value(drawn(&one), "ps_color_grading_scale_offset").cloned();
        assert_eq!(rows, Some(OverrideValue::Rows(Arc::from([scale(&first, 0.25), [0.0; 4]]))), "the second's rows are 0");
    }

    /// A volume the device cannot make is left out of the composite: with a
    /// 3D limit of 16 the 32-cubed first table goes, the 16-cubed one draws
    /// alone in the pass of one lookup, at the first slot and its weight
    /// (`bindable_tables`, Sapien 0x140C49960).
    #[test]
    fn a_refused_palette_volume_is_omitted_from_the_composite() {
        let mut view = Halo4View::default();
        let (large, small) = (table(32, 0.0), table(16, 1.0 / 32.0));
        view.grading.tables = vec![(Arc::clone(&large), 0.75), (Arc::clone(&small), 0.25)];
        let tables = crate::render::color_grading_halo4::bindable_tables(&view.grading.tables, 16);
        let stage = composite().graded_stage(&View::default(), &view, &tables, EXPOSURE, TargetRef::Hdr, TargetRef::Ldr, true);
        let visible = stage.view.as_ref().and_then(|view| view.visible.as_ref()).expect("the composite's quad");
        assert_eq!(visible.instances, [(1, 1.0)], "the pass of one lookup");
        let values = drawn(&stage);
        let row = [small.scale[0], small.scale[1], small.scale[2], 0.75];
        assert_eq!(value(values, "ps_color_grading_scale_offset"), Some(&OverrideValue::Rows(Arc::from([row, [0.0; 4]]))));
        let lookups: Vec<_> = values.textures.iter().skip(2).map(|(_, slot, texture)| (*slot, texture.key.clone())).collect();
        assert_eq!(lookups, [(TextureSlot::Name(FIRST_GRADING[0]), small.texture.key.clone())]);
    }

    /// The screen effects' color matrix goes in transposed and is applied only
    /// when it is not the plain one; their gamma less 1 is the contrast,
    /// applied only when it is not 0.
    #[test]
    fn level_composite_screen_controls_and_gamma_threshold_on_gpu() {
        let mut view = Halo4View::default();
        let plain = composite_values(&view, EXPOSURE);
        assert_eq!(value(&plain, "ps_apply_color_matrix"), Some(&OverrideValue::Bool(false)));
        assert_eq!(value(&plain, "ps_apply_contrast"), Some(&OverrideValue::Bool(false)));
        assert_eq!(value(&plain, "ps_contrast"), Some(&OverrideValue::Vec4([1.0, 1.0, 1.0, 0.0])));

        let screen = Gen3ScreenSettings {
            hue_right: 15.0,
            desaturate: 0.25,
            color_filter: [0.75, 0.5, 1.0],
            color_floor: [0.0625, 0.0, 0.03125],
            gamma_reduce: 0.25,
            ..Gen3ScreenSettings::default()
        };
        view.screen.sample.settings = screen;
        let graded = composite_values(&view, EXPOSURE);
        let matrix = screen.color_matrix();
        assert_eq!(value(&graded, "ps_apply_color_matrix"), Some(&OverrideValue::Bool(true)));
        assert_eq!(value(&graded, "ps_hue_saturation_matrix"), Some(&OverrideValue::Matrix(std::array::from_fn(|i| matrix[i % 4][i / 4]))));
        assert_eq!(value(&graded, "ps_apply_contrast"), Some(&OverrideValue::Bool(true)));
        let gamma = screen.gamma();
        assert_eq!(value(&graded, "ps_contrast"), Some(&OverrideValue::Vec4([gamma, gamma, gamma, gamma - 1.0])), "as Sapien writes it");
    }

    /// The contrast is switched on from a gamma 1e-4 off 1, either way, and
    /// not short of it (Halo 4 Sapien 0x140C4C535).
    #[test]
    fn the_contrast_switches_on_at_a_ten_thousandth() {
        let mut view = Halo4View::default();
        let switched = |view: &Halo4View| value(&composite_values(view, EXPOSURE), "ps_apply_contrast").cloned();
        for (enhance, reduce, on) in [(0.0001, 0.0, true), (0.00009, 0.0, false), (0.0, 0.0001, true), (0.0, 0.00009, false)] {
            view.screen.sample.settings = Gen3ScreenSettings { gamma_enhance: enhance, gamma_reduce: reduce, ..Gen3ScreenSettings::default() };
            assert_eq!(switched(&view), Some(OverrideValue::Bool(on)), "enhance {enhance}, reduce {reduce}");
        }
    }

    /// The level's composite reads the bloom of the frame; with the bloom off
    /// it reads black in its place and asks nothing of the bloom's target.
    #[test]
    fn the_level_composite_adds_the_bloom() {
        let view = Halo4View::default();
        let composite = composite();
        let bloom = TargetRef::Frame(TargetId::BloomSmall);
        for on in [true, false] {
            let stage = composite.stage(&View::default(), &view, EXPOSURE, TargetRef::Hdr, TargetRef::Ldr, on);
            let (_, slot, texture) = &drawn(&stage).textures[1];
            assert_eq!(*slot, TextureSlot::Name(BLOOM[0]));
            if on {
                assert_eq!(texture.frame_target(), Some(bloom));
            } else {
                assert_eq!((texture.frame_target(), &texture.key), (None, &composite.no_bloom.key), "black");
            }
            assert_eq!(stage.reads.iter().any(|(target, _)| *target == bloom), on);
        }
    }
}
