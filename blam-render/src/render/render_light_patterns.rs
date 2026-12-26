//! Redraw the actual receiver materials for a light, with its projection and
//! optional shadow map. Blended receivers take the inline light rows instead.

use std::sync::Arc;

use blam_sim::render::render_view::{MAT4_IDENTITY, Mat4, View, invert, look_along, reversed_projection};
use blam_tags::math::real_math::{SphereTest, dot, plus_scaled, sphere_test};

use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CompareKey, DepthBiasKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::{FrameContext, StageList};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_screen::LightVolume;
use crate::render::render_receivers::DrawAgain;
use crate::render::render_rules::RenderRules;
use crate::render::render_shadow_pass::{CasterBias, CasterMap, SHADOW_GENERATE, ShadowGenerate, map_key, with_depth_moved};
use crate::render::render_stages::{
    ClearValues, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageView, TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_view_features::FeatureGame;
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};

/// The picture a light throws.
#[derive(Debug, Clone)]
pub struct LightPattern {
    pub image: LightImage,
    pub rows: [[f32; 4]; 3],
    pub scroll: [f32; 2],
}

#[derive(Debug, Clone)]
pub enum LightImage {
    Flat(MaterialTexture),
    Cube(MaterialTexture),
}

/// One light and the material passes it draws again.
#[derive(Debug, Clone)]
pub struct RerenderLight {
    pub light: u32,
    pub color: [f32; 3],
    pub volume: LightVolume,
    pub scissor: [u32; 4],
    pub receivers: Arc<DrawAgain>,
    pub pattern: Option<Arc<LightPattern>>,
    pub shadow: Option<u32>,
    pub constants: [[f32; 4]; 5],
}

pub struct RerenderRules {
    pub entry: EntryName,
    pub cap: usize,
    pub map_side: u32,
    pub near: f32,
    pub bias: f32,
}

/// A Reach material redraw always uses a 512-texel map, independently of the
/// screen-space lamp map selected by video quality.
pub(crate) const REACH_RERENDER_MAP_SIDE: u32 = 512;

fn map_target(cx: &FrameContext<'_>) -> TargetId {
    if cx.game.reach().is_some() { TargetId::RerenderShadowMap } else { TargetId::LightShadowMap }
}

pub(crate) fn light_camera(light: &RerenderLight, rules: &RerenderRules, halo3: bool) -> Option<View> {
    let LightVolume::Cone { apex, axis, reach, half_angle } = light.volume else { return None };
    let orthographic = halo3 && half_angle == 0.0;
    let mut width = half_angle.tan();
    let mut up = if axis[2].abs() < 0.99 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
    let mut height = width;
    let mut shear = [0.0; 2];
    if let Some(pattern) = light.pattern.as_deref().filter(|pattern| matches!(&pattern.image, LightImage::Flat(_))) {
        let sign = if halo3 { 1.0 } else { -1.0 };
        let slope = |row: usize| std::array::from_fn(|i| 2.0 * pattern.rows[row][i] - pattern.rows[2][i]);
        let y = slope(1);
        let vertical = plus_scaled(y, axis, -dot(y, axis));
        let length = blam_tags::math::real_math::length(vertical);
        if length > 1e-6 {
            up = vertical.map(|value| sign * value / length);
            height = 1.0 / length;
        }
        if halo3 {
            let x = slope(0);
            shear = [dot(x, axis), dot(y, axis)];
            if orthographic {
                width = 1.0 / blam_tags::math::real_math::length(plus_scaled(x, axis, -shear[0]));
            }
        }
    }
    let tip = if halo3 && light.constants[4][0] > 0.0 { reach - light.constants[4][0].sqrt() } else { 0.0 };
    let near = rules.near.max(tip).max(reach / 100.0).min(reach * 0.99);
    (width.is_finite() && width > 0.0 && height > 0.0 && near > 0.0 && rules.map_side > 0).then(|| {
        let mut projection = if orthographic {
            let span = (reach - near).recip();
            [[width.recip(), 0.0, 0.0, 0.0], [0.0, height.recip(), 0.0, 0.0], [0.0, 0.0, span, 0.0], [0.0, 0.0, reach * span, 1.0]]
        } else {
            reversed_projection(2.0 * height.atan(), width / height, near, Some(reach))
        };
        projection[2][0] = -shear[0];
        projection[2][1] = -shear[1];
        View {
            position: apex,
            view: look_along(apex, axis, up),
            projection,
            size: [rules.map_side; 2],
            forward: axis,
            ..View::default()
        }
    })
}

fn lamp_map(cx: &FrameContext<'_>, light: &RerenderLight, view: View, rules: &RerenderRules, casters: &[u32]) -> StageDesc {
    let shadow_rules = RenderRules::of(cx.world.assets.game).shadows;
    let bias = CasterBias { constant: rules.bias, slope: shadow_rules.lamp.map_or(0.0, |lamp| lamp.slope), ..shadow_rules.apply.caster };
    let generate = ShadowGenerate {
        entry: SHADOW_GENERATE,
        // The material's kit PCF uses step(receiver, stored).
        state: Some(PassState {
            depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual),
            bias: DepthBiasKey::new(0, bias.slope),
            ..bias.state()
        }),
        clear: ClearValues { depth: Some(1.0), ..ClearValues::default() },
    };
    let view = View { projection: with_depth_moved(lamp_depth(view.projection), bias.constant), ..view };
    let map = CasterMap {
        id: StageId::LightShadowMap,
        map: map_target(cx),
        format: wgpu::TextureFormat::Depth32Float,
        generate: &generate,
        view,
        side: rules.map_side,
        casters,
    };
    map.stage(cx, map_key(cx.world, &view, rules.map_side, (StageId::LightShadowMap, light.light), casters))
}

fn lamp_depth(projection: Mat4) -> Mat4 {
    projection.map(|[x, y, z, w]| [x, y, w - z, w])
}

fn sampled_projection(camera: View) -> Mat4 {
    lamp_depth(camera.view_projection()).map(|[x, y, z, w]| [(x + w) * 0.5, (y + w) * 0.5, z, w])
}

fn uniforms(light: &RerenderLight, view: &View, projection: Option<View>, map: Option<TargetRef>, halo3: bool) -> DrawOverrides {
    let mut draw = DrawOverrides::default();
    let mut rows = [[0.0; 4]; 40];
    rows[..5].copy_from_slice(&light.constants);
    let count = if halo3 { OverrideValue::Vec4([1.0, 0.0, 5.0, 0.0]) } else { OverrideValue::Int(1) };
    draw.values.extend([
        (None, "simple_light_count", count.clone()),
        (None, "v_simple_light_count", count),
        (None, "simple_lights", OverrideValue::Rows(Arc::from(rows))),
        (None, "dynamic_light_shadowing", OverrideValue::Int(i32::from(map.is_some()))),
    ]);
    let mut matrix = projection.map_or(MAT4_IDENTITY, sampled_projection);
    if let Some(pattern) = &light.pattern {
        let mut rows = pattern.rows;
        for i in 0..2 {
            for j in 0..4 {
                rows[i][j] += pattern.scroll[i] * rows[2][j];
            }
        }
        if halo3 {
            // Halo 3 projects the gel with the same homogeneous position as
            // the map. X/Y are picture coordinates and W is the divisor.
            for (i, column) in matrix.iter_mut().enumerate() {
                column[0] = rows[0][i];
                column[1] = rows[1][i];
                column[3] = rows[2][i];
            }
        } else {
            draw.values.push((None, "p_analytical_gel_xform", OverrideValue::Rows(Arc::from(rows))));
        }
        let (name, texture) = match &pattern.image {
            LightImage::Flat(image) => ("dynamic_light_gel_texture", image),
            LightImage::Cube(image) => ("ps_dynamic_light_texture_cube", image),
        };
        draw.textures.push((None, TextureSlot::Name(name), texture.clone()));
    }
    draw.values.push((None, "Shadow_Projection", OverrideValue::Matrix(std::array::from_fn(|i| matrix[i / 4][i % 4]))));
    if let (Some(projection), Some(inverse)) = (projection, invert(&view.view_projection())) {
        // The vertex shader tests against its clip position, not world space.
        let planes: Vec<_> = projection.frustum().into_iter().map(|[x, y, z, d]| {
            inverse.map(|column| -x * column[0] - y * column[1] - z * column[2] + d * column[3])
        }).collect();
        draw.values.push((None, "v_dynamic_light_clip_plane", OverrideValue::Rows(planes.into())));
    }
    if let Some(map) = map {
        for name in ["shadow_depth_map_1", "shadow"] {
            draw.textures.push((None, TextureSlot::Name(name), MaterialTexture::frame(map, SamplerState::point_clamp())));
        }
    }
    draw
}

/// Draw a light's map, when it needs one, before drawing its receivers.
pub fn rerender_stages<G: FeatureGame>(cx: &FrameContext<'_>, lights: &[RerenderLight], rules: &RerenderRules, slot: G::Slot, out: &mut StageList<G>) {
    if lights.is_empty() {
        return;
    }
    let mut possible = Vec::new();
    if lights.iter().any(|light| light.shadow.is_some()) {
        possible.extend(cx.world.instances.iter()
            .filter(|&(slot, row)| {
                row.tags.intersects(DrawableTags::SHADOW_CASTER)
                    && cx.world.object_of(slot).is_none_or(|object| object.shown)
            })
            .map(|(slot, row)| (slot, row.object.is_some(), cx.world.sphere(slot))));
    }
    rerender_with_casters(cx, lights, rules, slot, out, |light, view, slots| {
        let planes = view.frustum();
        let only_objects = cx.game.halo3().is_some() && light.shadow == Some(1);
        slots.extend(possible.iter().filter_map(|&(slot, object, sphere)| {
            ((!only_objects || object) && sphere_test(&planes, &sphere) != SphereTest::Outside).then_some(slot)
        }));
    });
}

pub(crate) fn rerender_with_casters<G: FeatureGame>(
    cx: &FrameContext<'_>, lights: &[RerenderLight], rules: &RerenderRules, slot: G::Slot, out: &mut StageList<G>,
    mut casters: impl FnMut(&RerenderLight, &View, &mut Vec<u32>),
) {
    let halo3 = cx.game.halo3().is_some();
    let mut slots = Vec::new();
    for light in lights.iter().take(rules.cap) {
        if light.receivers.instances.is_empty() {
            continue;
        }
        let projection = light_camera(light, rules, halo3);
        let mut map = None;
        if let Some(view) = projection.filter(|_| light.shadow.is_some()) {
            slots.clear();
            casters(light, &view, &mut slots);
            if !slots.is_empty() {
                out.push(slot, lamp_map(cx, light, view, rules, &slots));
                map = Some(TargetRef::Frame(map_target(cx)));
            }
        }
        let visible = VisibleSet::new(light.receivers.instances.clone(), Vec::new());
        let mut color = vec![TargetRef::Hdr];
        if halo3 {
            color.push(TargetRef::Frame(TargetId::Dark));
        }
        out.push(slot, StageDesc {
            targets: TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() },
            depth_read_only: true,
            scissor: Some(light.scissor),
            view: Some(Arc::new(StageView { view: cx.input.view, visible: Some(visible), viewport: None })),
            // Some materials take their color and normal from the surface pass.
            reads: map.into_iter().chain([TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)]).map(|target| (target, Read::Material)).collect(),
            ..StageDesc::draw(StageId::RerenderLight, DrawStage {
                entry: rules.entry,
                select: Select { tags: DrawableTags::ALL, pass: PassFilter::All },
                parts: Some(Arc::clone(&light.receivers.parts)),
                overrides: Some(Arc::new(uniforms(light, &cx.input.view, projection, map, halo3))),
                ..DrawStage::default()
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_view::mat_vec;

    #[test]
    fn kit_lamp_compare_and_map_agree_about_near_and_far() {
        let camera = View {
            view: MAT4_IDENTITY,
            projection: reversed_projection(1.0, 1.0, 1.0, Some(10.0)),
            ..View::default()
        };
        let sample = sampled_projection(camera);
        let stored = lamp_depth(camera.projection);
        let depth = |matrix: &Mat4, z| {
            let p = mat_vec(matrix, [0.0, 0.0, z, 1.0]);
            p[2] / p[3]
        };
        assert!(depth(&sample, -1.0).abs() < 1e-6);
        assert!((depth(&sample, -10.0) - 1.0).abs() < 1e-6);
        assert!(depth(&stored, -3.0) < depth(&sample, -5.0));
        assert!(depth(&stored, -3.0) > depth(&sample, -2.0));
    }

    /// A Reach light drawn again over its receivers is light 0 of one, with its
    /// own rows, its own shadow matrix and the switch of its map: on with a
    /// map, off without.
    #[test]
    fn a_reach_light_drawn_again_is_light_0_of_one() {
        let constants = std::array::from_fn(|row| [row as f32 + 1.0; 4]);
        let light = RerenderLight {
            light: 3,
            color: [1.0; 3],
            volume: LightVolume::Sphere { center: [0.0, 0.0, 3.0], reach: 5.0 },
            scissor: [0, 0, 64, 64],
            receivers: Arc::default(),
            pattern: None,
            shadow: Some(0),
            constants,
        };
        let view = View { size: [64, 64], ..View::default() };
        let lamp = View { projection: reversed_projection(1.0, 1.0, 0.1, Some(10.0)), ..view };
        let value = |draw: &DrawOverrides, name: &str| draw.values.iter().find(|(_, known, _)| *known == name).map(|(.., value)| value.clone());

        let mapped = uniforms(&light, &view, Some(lamp), Some(TargetRef::Frame(TargetId::RerenderShadowMap)), false);
        for name in ["simple_light_count", "v_simple_light_count"] {
            assert_eq!(value(&mapped, name), Some(OverrideValue::Int(1)), "{name}");
        }
        let Some(OverrideValue::Rows(rows)) = value(&mapped, "simple_lights") else { panic!("the light's rows") };
        assert_eq!(rows.len(), 40);
        assert_eq!(rows[..5], constants, "the light is light 0");
        assert!(rows[5..].iter().all(|row| *row == [0.0; 4]));
        assert_eq!(value(&mapped, "dynamic_light_shadowing"), Some(OverrideValue::Int(1)));
        let Some(OverrideValue::Matrix(projection)) = value(&mapped, "Shadow_Projection") else { panic!("its shadow matrix") };
        let sampled = sampled_projection(lamp);
        assert_eq!(projection, std::array::from_fn(|i| sampled[i / 4][i % 4]));
        assert!(mapped.textures.iter().any(|(_, slot, _)| matches!(slot, TextureSlot::Name("shadow_depth_map_1"))));

        let unmapped = uniforms(&light, &view, None, None, false);
        assert_eq!(value(&unmapped, "dynamic_light_shadowing"), Some(OverrideValue::Int(0)));
        assert_eq!(value(&unmapped, "Shadow_Projection"), Some(OverrideValue::Matrix(std::array::from_fn(|i| MAT4_IDENTITY[i / 4][i % 4]))));
        assert!(unmapped.textures.is_empty());
    }
}
