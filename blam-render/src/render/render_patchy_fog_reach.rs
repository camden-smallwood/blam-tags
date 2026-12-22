//! Reach's eight noise sheets and the sorted pass that composites them.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::stage::{ShaderStage, StageSource};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;
use blam_tags::math::real_math::Aabb;

use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_stages::{Content, DrawStage, PassFilter, Select, StageDesc, TargetDesc, TargetRef, TargetSet, TargetSize};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_view_features::view_exposures;
use crate::render_methods::render_method_submit::{EntryName, MaterialId, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::screen_fog::draw_view;

pub(super) const PATCHY_PREPASS: EntryName = EntryName("reach_patchy_fog_prepass");
const BUFFERS: [TargetId; 2] = [TargetId::PatchyOpticalDepth, TargetId::PatchyColor];
const SIZE: TargetSize = TargetSize::Divided(4);

pub(super) fn targets() -> [TargetDesc; 2] {
    // Sapien 0x1423D2670: the two patchy surfaces have quarter sides and 8 bits per sheet.
    BUFFERS.map(|id| TargetDesc { id, format: wgpu::TextureFormat::Rgba8Unorm, size: SIZE })
}

pub(super) fn prepass(view: &View, slot: u32) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: BUFFERS.map(TargetRef::Frame).into(), ..TargetSet::default() },
        content: Content::Overwrite,
        view: Some(draw_view(view, [(slot, 1.0)])),
        ..StageDesc::draw(StageId::PatchyFogLayers, DrawStage {
            entry: PATCHY_PREPASS, select: Select { tags: DrawableTags::PATCHY_FOG, pass: PassFilter::All }, ..DrawStage::default()
        })
    }
}

pub(super) fn triangle(material: MaterialId) -> MeshDesc {
    let vertices: Vec<_> = [[-1.0f32, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]]
        .into_iter().flatten().flat_map(f32::to_le_bytes).collect();
    let mut part = MeshPart::new(0, 3, material);
    part.kind = PartKind::Transparent;
    MeshDesc::new(position_layout(), vertices, vec![0, 1, 2], vec![part], Aabb { min: [-1.0; 3], max: [1.0; 3] })
}

pub(super) fn passes(noise: MaterialTexture) -> Result<(Arc<ShaderPass>, Arc<ShaderPass>), String> {
    let state = PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always), depth_write: false, cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4], ..PassState::default()
    };
    let blend = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::OneMinusSrcAlpha, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add };
    let apply_state = PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: blend, alpha: blend })); 4],
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4], ..state.clone()
    };
    let vertex = ShaderStage::new("reach patchy fog vertex", StageSource::Wgsl(Arc::from(VERTEX)), "vs_patchy");
    let fragment = |label, text, entry| {
        ShaderStage::new(label, StageSource::Wgsl(Arc::from(format!("{ROWS}{text}"))), entry)
    };
    let prepass = ShaderPass::wgsl(vertex.clone(), Some(fragment("reach patchy fog sheets", SHEETS, "fs_sheets")), &[TextureKind::D2])
        .entry(PATCHY_PREPASS).layout(position_layout().id()).state(state).texture("noise", noise)
        .draw_values(&["patchy"], Arc::new(|draw, slots| {
            let Some(c) = draw.frame.game.reach().and_then(|view| view.patchy.constants.as_ref()) else { return };
            let [width, height] = draw.view.size.map(|side| side.max(1) as f32);
            let [low_width, low_height] = SIZE.at(draw.view.size).map(|side| side as f32);
            let mut rows = [[0.0; 4]; 34];
            rows[..4].copy_from_slice(&draw.view.relative_world());
            let [x, y, z] = draw.view.forward;
            rows[4] = [x, y, z, 0.0];
            rows[5] = [width, height, low_width, low_height];
            rows[9] = c.optical_depth_scale;
            rows[12..16].copy_from_slice(&c.texcoord_offsets);
            rows[16..20].copy_from_slice(&c.texcoord_x_scale);
            rows[20..24].copy_from_slice(&c.texcoord_y_scale);
            rows[24..26].copy_from_slice(&c.height_fade_scales);
            rows[26..28].copy_from_slice(&c.height_fade_offset);
            rows[32..34].copy_from_slice(&c.sheet_fade);
            slots.set(0, UniformValue::Rows(&rows));
        })).build()?;
    let apply = ShaderPass::wgsl(vertex, Some(fragment("reach patchy fog apply", APPLY, "fs_apply")), &[TextureKind::D2; 3])
        .entry(TRANSPARENT_ENTRY).layout(position_layout().id()).state(apply_state)
        .texture("scene_depth", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
        .texture("sheets_low", MaterialTexture::frame(TargetRef::Frame(BUFFERS[0]), SamplerState::bilinear_clamp()))
        .texture("sheets_high", MaterialTexture::frame(TargetRef::Frame(BUFFERS[1]), SamplerState::bilinear_clamp()))
        .draw_values(&["patchy"], Arc::new(|draw, slots| {
            let Some(c) = draw.frame.game.reach().and_then(|view| view.patchy.constants.as_ref()) else { return };
            let [width, height] = draw.view.size.map(|side| side.max(1) as f32);
            let mut rows = [[0.0; 4]; 34];
            rows[5] = [width, height, 0.0, 0.0];
            rows[6] = draw.view.depth_to_distance();
            rows[7] = c.tint_color;
            rows[8] = c.tint_color2;
            rows[9] = c.optical_depth_scale;
            rows[10] = view_exposures(draw.frame).exposure;
            rows[28..30].copy_from_slice(&c.depth_fade_scales);
            rows[30..32].copy_from_slice(&c.depth_fade_offset);
            slots.set(0, UniformValue::Rows(&rows));
        })).build()?;
    Ok((apply, prepass))
}

const VERTEX: &str = r"
@vertex
fn vs_patchy(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.0, 1.0);
}
";

const ROWS: &str = r"
struct Patchy {
    pixel_to_eye: mat4x4<f32>,            // rows 0..4
    forward: vec4<f32>,                   // row 4
    size: vec4<f32>,                      // row 5, full and low view sizes
    depth_to_distance: vec4<f32>,         // row 6
    tint: vec4<f32>,                      // row 7
    tint_inner: vec4<f32>,                // row 8
    optical: vec4<f32>,                   // row 9, -density and tangents
    exposure: vec4<f32>,                  // row 10
    reserved: vec4<f32>,                  // row 11
    offsets: array<vec4<f32>, 4>,        // rows 12..16
    x_scale: array<vec4<f32>, 4>,        // rows 16..20
    y_scale: array<vec4<f32>, 4>,        // rows 20..24
    height_scale: array<vec4<f32>, 2>,   // rows 24..26
    height_offset: array<vec4<f32>, 2>,  // rows 26..28
    depth_scale: array<vec4<f32>, 2>,    // rows 28..30
    depth_offset: array<vec4<f32>, 2>,   // rows 30..32
    fade: array<vec4<f32>, 2>,           // rows 32..34
};
@group(3) @binding(3) var<uniform> patchy: Patchy;
";

const SHEETS: &str = r"
@group(1) @binding(0) var noise: texture_2d<f32>;
@group(1) @binding(1) var noise_sampler: sampler;

fn sheet_pair(pair: u32, pos: vec2<f32>) -> vec2<f32> {
    let uv = patchy.offsets[pair] + patchy.x_scale[pair] * pos.x + patchy.y_scale[pair] * pos.y;
    return vec2<f32>(textureSample(noise, noise_sampler, uv.xy).r, textureSample(noise, noise_sampler, uv.zw).r);
}

struct Sheets {
    @location(0) low: vec4<f32>,
    @location(1) high: vec4<f32>,
};

@fragment
fn fs_sheets(@builtin(position) fragment: vec4<f32>) -> Sheets {
    let viewport_uv = fragment.xy / patchy.size.zw;
    let ndc = viewport_uv * 2.0 - 1.0;
    let ray = patchy.pixel_to_eye * vec4<f32>(viewport_uv * patchy.size.xy, 0.5, 1.0);
    let world_ray = ray.xyz / max(dot(ray.xyz, patchy.forward.xyz), 1.0e-6);
    let warped = ndc * patchy.optical.zw;
    let radius2 = dot(warped, warped);
    let pos = ndc * (1.0 - 0.185 * radius2 - 0.023 * radius2 * radius2);
    let low = vec4<f32>(sheet_pair(0u, pos), sheet_pair(1u, pos));
    let high = vec4<f32>(sheet_pair(2u, pos), sheet_pair(3u, pos));
    let h0 = clamp(patchy.height_scale[0] * world_ray.z + patchy.height_offset[0], vec4<f32>(0.0), vec4<f32>(1.0));
    let h1 = clamp(patchy.height_scale[1] * world_ray.z + patchy.height_offset[1], vec4<f32>(0.0), vec4<f32>(1.0));
    return Sheets(low * h0 * h0 * patchy.fade[0], high * h1 * h1 * patchy.fade[1]);
}
";

const APPLY: &str = r"
@group(1) @binding(0) var scene_depth: texture_2d<f32>;
@group(1) @binding(2) var sheets_low: texture_2d<f32>;
@group(1) @binding(3) var low_sampler: sampler;
@group(1) @binding(4) var sheets_high: texture_2d<f32>;
@group(1) @binding(5) var high_sampler: sampler;

@fragment
fn fs_apply(@builtin(position) fragment: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(fragment.xy);
    let z = textureLoad(scene_depth, pixel, 0).r;
    let d = patchy.depth_to_distance;
    let distance = (d.x + z * d.y) / max(d.z + z * d.w, 1.0e-12);
    let uv = fragment.xy / patchy.size.xy;
    let n0 = textureSample(sheets_low, low_sampler, uv);
    let n1 = textureSample(sheets_high, high_sampler, uv);
    let f0 = clamp(distance * patchy.depth_scale[0] + patchy.depth_offset[0], vec4<f32>(0.0), vec4<f32>(1.0));
    let f1 = clamp(distance * patchy.depth_scale[1] + patchy.depth_offset[1], vec4<f32>(0.0), vec4<f32>(1.0));
    let extinction = exp2((dot(f0, n0 * n0) + dot(f1, n1 * n1)) * patchy.optical.x);
    return vec4<f32>(mix(patchy.tint_inner.rgb, patchy.tint.rgb, extinction) * patchy.exposure.x, extinction);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sheet_buffers_round_to_nearest_quarter_size() {
        for target in targets() {
            assert_eq!(target.size.at([801, 603]), [200, 151]);
            assert_eq!(target.format, wgpu::TextureFormat::Rgba8Unorm);
        }
    }
}
