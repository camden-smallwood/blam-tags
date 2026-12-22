//! Reach's water entry selection, patch culling and lightmap inputs.

use std::sync::Arc;

use blam_shade::{engine_constants::EngineConstant, interface::TextureKind};
use blam_sim::geometry::water::WaterPart;
use blam_sim::render::render_view::{View, invert, mat_mul};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_sim::scenario::scenario_lightmap::{BakedLight, LightmapKind, cluster_light};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_tags::math::real_math::Aabb;

use crate::rasterizer::SamplerState;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_stages::{DrawOverrides, OverrideValue};
use crate::render::render_structure::LightKind;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::{EntrySpec, REACH_WATER};
use crate::render_methods::material_build::{LightmapPages, MaterialBuild, SurfaceInputs};
use crate::render_methods::render_method_submit::{EntryName, StorageData};

mod ripples;
pub(in crate::render) use ripples::{HEIGHT, Ripples, SLOPE};
pub(crate) use blam_sim::geometry::water::{REACH_WATER_PATCH_TABLE, water_records_reach as records};

pub const REACH_WATER_ENTRY: EntryName = EntryName("reach_water");

/// Entry points in `shaders\water.render_method_definition` (MCC 0x140811200).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaterEntry {
    Albedo = 1,
    StaticDefault = 2,
    SinglePassPerPixel = 18,
    SinglePassPerVertex = 19,
}

impl WaterEntry {
    pub fn name(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::StaticDefault => "static_default",
            Self::SinglePassPerPixel => "single_pass_per_pixel",
            Self::SinglePassPerVertex => "single_pass_per_vertex",
        }
    }
}

pub fn water_entry(per_pixel: bool, refraction_available: bool) -> (WaterEntry, u8) {
    match (per_pixel, refraction_available) {
        (true, true) => (WaterEntry::SinglePassPerPixel, 0),
        (false, true) => (WaterEntry::SinglePassPerVertex, 0),
        (true, false) => (WaterEntry::StaticDefault, 5),
        (false, false) => (WaterEntry::Albedo, 5),
    }
}

pub(super) fn entries(light: LightKind) -> &'static [EntrySpec] {
    let (entry, _) = water_entry(light != LightKind::PerVertex, true);
    let (per_vertex, per_pixel) = REACH_WATER.split_at(1);
    match entry {
        WaterEntry::SinglePassPerVertex => per_vertex,
        WaterEntry::SinglePassPerPixel => per_pixel,
        WaterEntry::Albedo | WaterEntry::StaticDefault => &[],
    }
}

pub(super) fn tessellates(shader: &SurfaceShader, light: LightKind) -> bool {
    let SurfaceShader::Method(method) = shader else { return false };
    light != LightKind::PerVertex && method.option("waveshape").is_none_or(|option| option == "default")
}

/// Keep adjacent triangles together to limit draws, with real bounds for each group.
/// Every visible triangle still uses the fixed 15-segment patch.
pub(super) fn batches(part: &WaterPart) -> Vec<WaterPart> {
    const TRIANGLES_PER_BATCH: usize = 32;
    part.triangles.chunks(TRIANGLES_PER_BATCH).map(|triangles| {
        let bounds = Aabb::from_points(triangles.iter().flatten().map(|corner| corner.position));
        WaterPart { triangles: Arc::from(triangles), bounds: [bounds.min, bounds.max], ..part.clone() }
    }).collect()
}

pub(super) fn wave_reach(shader: &SurfaceShader, part: &WaterPart) -> f32 {
    let SurfaceShader::Method(method) = shader else { return 0.0 };
    // water_shading.hlsl adds the two sampled displacements, scales x/y
    // by choppiness, and adds at most 0.2 along the normal for interaction.
    // The shape paint multiplies these by sampled channels in [0, 1].
    let parameter = |name| match method.parameter(name).map(|parameter| &parameter.value) {
        Some(Gen3Value::Floats(value)) => value[0].abs(),
        Some(Gen3Value::Integer(_) | Gen3Value::FloatArray(_)) | None => 0.0,
    };
    let length = |vector: [f32; 3]| vector[0].hypot(vector[1]).hypot(vector[2]);
    let (mut tangent, mut normal) = (0.0f32, 0.0f32);
    for corner in part.triangles.iter().flatten() {
        tangent = tangent.max(length(corner.tangent));
        normal = normal.max(length(corner.normal));
    }
    let wave = parameter("wave_height") + parameter("wave_height_aux");
    let along = parameter("choppiness_forward").max(parameter("choppiness_backward"));
    let sideways = parameter("choppiness_side");
    // The shader reconstructs the binormal with cross(normal, tangent).
    wave * (tangent * along + normal * tangent * sideways + normal) + normal * 0.2
}

pub(super) fn view_values(view: &View, out: &mut DrawOverrides) {
    let mut projected = view.view_projection();
    for column in &mut projected { column[1] = -column[1]; }
    let screen = [[2.0, 0.0, 0.0, 0.0], [0.0, -2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-1.0, 1.0, 0.0, 1.0]];
    if let Some(inverse) = invert(&projected) {
        let transform = super::render_water::matrix(mat_mul(&inverse, &screen));
        out.values.push((None, "k_ps_texcoord_to_world_matrix", OverrideValue::Matrix(transform)));
    }
}

pub(super) fn lighting(build: &MaterialBuild<'_>, level: &LoadedLevel, part: &WaterPart) -> (LightKind, InstanceLighting, SurfaceInputs) {
    let Some(bsp) = level.bsp(part.bsp) else { return (LightKind::None, InstanceLighting::None, SurfaceInputs::default()) };
    let mut inputs = SurfaceInputs::default();
    let bitmap = |reference| build.textures.bitmap(build.tags, Some(reference), DefaultImage::Black, TextureKind::D2Array, SamplerState::LINEAR_CLAMP);
    let lighting = level.assembly.reach().and_then(|reach| reach.bsp(part.bsp)).map(|bsp| &bsp.lighting);
    let per_vertex = || {
        let lighting = lighting?;
        let cluster = part.cluster?;
        let record = lighting.clusters.get(usize::from(cluster)).copied().flatten()?;
        let data = lighting.per_vertex.as_ref()?;
        Some((record, data))
    };
    if part.per_vertex_light && let Some((record, data)) = per_vertex() {
        // Water's part function writes its stored offset and scale (MCC 0x140811200).
        inputs.storage.push(("per_vertex_lightprobe_buffer", StorageData::new(Arc::from(data.data.bytes()))));
        return (LightKind::PerVertex, InstanceLighting::PerVertex { bsp: part.bsp, offset: record.offset as u32, scale: record.hdr_scale }, inputs);
    }
    if let Some(lightmap) = &bsp.lightmap {
        let page = part.cluster.and_then(|cluster| match cluster_light(Some(lightmap), cluster) {
            BakedLight::PerPixel { page, .. } => Some(page),
            BakedLight::None | BakedLight::PerVertex { .. } | BakedLight::Probe { .. } => None,
        }).unwrap_or(0);
        let mut picture = Vec::new();
        match &lightmap.kind {
            LightmapKind::Halo3Sh { lightprobe, intensity, compression } => {
                picture.extend([(ExternTexture::LightmapDirection, bitmap(lightprobe)), (ExternTexture::LightmapDominant, bitmap(intensity))]);
                inputs.constants.extend([
                    (EngineConstant::LightmapCompressConstant0, Box::<[[f32; 4]]>::from([[compression[0][0], compression[1][0], compression[2][0], 0.0]])),
                    (EngineConstant::LightmapCompressConstant1, Box::<[[f32; 4]]>::from([[compression[3][0], compression[4][0], 0.0, 0.0]])),
                ]);
            }
            LightmapKind::ReachDualVmf { a, b, scale } => {
                picture.extend([(ExternTexture::LightmapDirection, bitmap(a)), (ExternTexture::LightmapIntensity, bitmap(b))]);
                inputs.constants.push((EngineConstant::LightmapCompressConstant0, Box::from([[*scale, 0.0, 0.0, 0.0]])));
            }
            LightmapKind::Halo4Vmf { textures } => {
                let roles = [ExternTexture::LightmapIntensity, ExternTexture::LightmapDirection, ExternTexture::LightmapAnalytic];
                picture.extend(roles.into_iter().zip(textures).map(|(role, tag)| (role, bitmap(tag))));
                if let Some(bsp) = level.assembly.halo4().and_then(|halo4| halo4.bsp(part.bsp)) {
                    let lighting = &bsp.lighting;
                    inputs.constants.extend([
                        (EngineConstant::LightmapCompressConstant1, Box::<[[f32; 4]]>::from([lighting.compress_1])),
                        (EngineConstant::LightmapCompressConstant2, Box::<[[f32; 4]]>::from([lighting.compress_2])),
                        (EngineConstant::VertexLightmapCompressConstant, Box::<[[f32; 4]]>::from([lighting.vs_compress])),
                        (EngineConstant::LightmapScaleConstants, Box::<[[f32; 4]]>::from([lighting.scale_constants])),
                    ]);
                }
            }
            LightmapKind::Halo1Pages { .. } | LightmapKind::Halo2 { .. } => {}
        }
        if !picture.is_empty() {
            inputs.lightmap = Some(Arc::new(LightmapPages { pages: vec![picture] }));
            return (LightKind::PerPixel, InstanceLighting::PerPixel { bsp: part.bsp, page }, inputs);
        }
    }
    (LightKind::None, InstanceLighting::None, inputs)
}

pub(super) fn cube(build: &MaterialBuild<'_>, level: &LoadedLevel, part: &WaterPart, inputs: &mut SurfaceInputs) -> Option<u16> {
    let cube = (|| {
        let cluster = part.cluster?;
        let image = level.assembly.reach()?.bsp(part.bsp)?.cubemaps.cluster_image(usize::from(cluster))?;
        let bsp = level.scenario.bsps.get(usize::from(part.bsp))?;
        let key = build.tags.key(bsp.cubemap_bitmaps.as_ref().or(bsp.cubemap.as_ref())?).ok()?;
        Some((image, key))
    })();
    let image = cube.as_ref().map(|(image, _)| *image);
    let bitmap = cube.map(|(_, key)| key).or_else(|| build.tags.key((b"bitm", "shaders\\default_bitmaps\\bitmaps\\default_dynamic_cube_map")).ok());
    if let Some(texture) = bitmap.and_then(|key| {
        let sampler = SamplerState { filter: crate::rasterizer::rasterizer_sampler_state_cache::Filter::Trilinear, ..SamplerState::point_clamp() };
        build.textures.get(build.tags, &BitmapUse::Tag(key), u32::from(image.unwrap_or(0)), TextureKind::Cube, sampler)
    }) {
        let pages = inputs.lightmap.get_or_insert_with(|| Arc::new(LightmapPages { pages: vec![Vec::new()] }));
        if let Some(page) = Arc::get_mut(pages).and_then(|pages| pages.pages.first_mut()) {
            page.extend([(ExternTexture::DynamicCube0, texture.clone()), (ExternTexture::DynamicCube1, texture)]);
        }
    }
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_entry_follows_lighting_and_refraction() {
        assert_eq!(water_entry(true, true), (WaterEntry::SinglePassPerPixel, 0));
        assert_eq!(water_entry(false, true), (WaterEntry::SinglePassPerVertex, 0));
        assert_eq!(water_entry(true, false), (WaterEntry::StaticDefault, 5));
        assert_eq!(water_entry(false, false), (WaterEntry::Albedo, 5));
    }
}
