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
        let mut overrides = composite_values(view, exposure);
        let [surface, bloom, first, second] = self.slots[view.grading.tables.len().min(2)];
        let texture = |slot, texture| (None, slot, texture);
        overrides.textures.push(texture(surface, MaterialTexture::frame(TargetRef::Hdr, SamplerState::point_clamp())));
        overrides.textures.push(texture(bloom, MaterialTexture::frame(TargetRef::Frame(TargetId::BloomSmall), SamplerState::LINEAR_CLAMP)));
        for (slot, (table, _)) in [first, second].into_iter().zip(&view.grading.tables) {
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
        let mut overrides = self.overrides(view, exposure);
        overrides.textures[0].2 = MaterialTexture::frame(source, SamplerState::point_clamp());
        if !bloom {
            overrides.textures[1].2 = self.no_bloom.clone();
        }
        let inputs = [source, TargetRef::Frame(TargetId::BloomSmall)];
        let targets = TargetSet { color: vec![destination], ..TargetSet::default() };
        let stage = self.by_lookup_count[view.grading.tables.len().min(2)].draw(
            StageId::Composite, camera, targets, &inputs[..1 + usize::from(bloom)], overrides,
        );
        StageDesc { content: Content::Overwrite, ..stage }
    }
}

fn composite_values(view: &Halo4View, _exposure: ExposureValue) -> DrawOverrides {
    let screen = &view.screen.sample.settings;
    let filmic = if view.grading.filmic == [0.0; 5] {
        view.camera_effects.h4.filmic.map_or(IDENTITY_FILMIC, |curve| h4_filmic_params(curve, false))
    } else {
        view.grading.filmic
    };
    let matrix = screen.color_matrix();
    let apply_matrix = matrix != Gen3ScreenSettings::default().color_matrix();
    let contrast = screen.gamma() - 1.0;
    let mut scale_weight = [[0.0; 4]; 2];
    let mut offset = [[0.0; 4]; 2];
    for (index, (table, weight)) in view.grading.tables.iter().take(2).enumerate() {
        let [r, g, b] = table.scale;
        let [x, y, z] = table.offset;
        scale_weight[index] = [r, g, b, *weight];
        offset[index] = [x, y, z, 0.0];
    }
    let mut values = vec![
        (None, "ps_filmic_tone_curve_params", OverrideValue::Rows(Arc::from(filmic.map(|value| [value; 4])))),
        (None, "ps_apply_color_matrix", OverrideValue::Bool(apply_matrix)),
        (None, "ps_apply_contrast", OverrideValue::Bool(contrast.abs() >= 1.0e-4)),
        (None, "ps_hue_saturation_matrix", OverrideValue::Matrix(std::array::from_fn(|i| matrix[i % 4][i / 4]))),
        (None, "ps_contrast", OverrideValue::Vec4([0.0, 0.0, 0.0, contrast])),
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
}
