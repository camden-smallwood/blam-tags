//! Halo 2 structure materials and the lighting stream of each section.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::render_method_forms::{BitmapUse, ExternTexture, MethodPlace};
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::scenario::scenario_lightmap::{BakedLight, LightmapBsp, LightmapKind, PerVertexBlock};
use blam_sim::structures::structures::StructureOwn;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::RealPlane3d;
use blam_tags::render_geometry::{GeometryPiece, LevelVertexLayout, VertexRange, VertexStream};
use blam_tags::render_model::RenderMeshPart;
use blam_tags::TagReferenceAt;

use crate::rasterizer::SamplerState;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_mesh::{PartKind, SortPlane, SortPoint, StreamDesc, layout_id_with};
use crate::render::render_objects_halo2::{h2_material, queue_material};
use crate::render::render_structure::{LightKind, StructureMaterialRequest, StructurePiece, StructureRules};
use crate::render::render_surface_library::SurfaceKey;
use crate::render::views::render_player_view_halo2::entries::TRANSPARENT;
use crate::render_methods::dx9_material::{Dx9Material, Dx9Part, Dx9Place};
use crate::render_methods::material_build::{LightmapPages, MaterialBuild, SurfaceInputs};
use crate::render_methods::render_method_submit::{MaterialEntry, VertexKind};

#[derive(Debug, Clone, Copy)]
pub struct H2StructureRules;

impl StructureRules for H2StructureRules {
    fn request(&self, request: &StructureMaterialRequest<'_>) -> Option<SurfaceKey> {
        if request.shader.is_none() {
            return None;
        }
        // Page images are bound per BSP, selected by the instance's light.
        let light = match request.light {
            LightKind::None => 0,
            LightKind::PerPixel => 1,
            LightKind::PerVertex => 2,
            LightKind::Probe => 3,
        };
        let place = light | (u32::from(request.instanced) << 2) | (u32::from(request.bsp) << 8);
        Some(SurfaceKey { shader: None, at: MethodPlace::Tag, place })
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, inputs: SurfaceInputs) -> Option<MaterialEntry> {
        self.materials(cx, key, inputs).into_iter().next()
    }

    fn streams(&self, piece: &StructurePiece<'_>) -> Vec<StreamDesc> {
        let light = match piece.light {
            BakedLight::PerPixel { uvs: Some(uvs), .. } => lightmap_coordinates(piece.geometry, uvs),
            BakedLight::PerVertex { block, offset } => piece.lightmap
                .and_then(|map| map.per_vertex.get(block as usize))
                .and_then(|block| halo2_vertex_light(piece.geometry, block, offset)),
            BakedLight::None | BakedLight::PerPixel { uvs: None, .. } | BakedLight::Probe { .. } => None,
        };
        structure_streams(piece.geometry, light)
    }

    fn lighting(&self, piece: &StructurePiece<'_>) -> InstanceLighting {
        let bsp = piece.bsp;
        match piece.light {
            BakedLight::None => InstanceLighting::None,
            BakedLight::PerPixel { page, .. } => InstanceLighting::PerPixel { bsp, page },
            BakedLight::PerVertex { offset, .. } => InstanceLighting::PerVertex { bsp, offset, scale: 1.0 },
            BakedLight::Probe { probe } => InstanceLighting::Probe(probe),
        }
    }

    fn part_kind(&self, _piece: &StructurePiece<'_>, material: &MaterialEntry) -> PartKind {
        if material.passes.pass(TRANSPARENT, VertexKind::World).is_some() {
            return PartKind::Transparent;
        }
        PartKind::Opaque
    }
}

impl H2StructureRules {
    /// One material for each pass ordinal and draw queue. The opaque and
    /// transparent queues are separate even when a template draws in both.
    pub(super) fn materials(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, inputs: SurfaceInputs) -> Vec<MaterialEntry> {
        let tag = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
        let shader = surface_shader(cx.tags, tag);
        if !matches!(shader, SurfaceShader::Halo2(_)) {
            return Vec::new();
        }
        let light = match key.place & 3 {
            0 => LightKind::None,
            1 => LightKind::PerPixel,
            2 => LightKind::PerVertex,
            _ => LightKind::Probe,
        };
        let streams = structure_streams_for_layout();
        let part = Dx9Part {
            light,
            layout: Some(layout_id_with(&VertexLayout::of(LevelVertexLayout::World), &streams)),
            classification: Some(u8::from(key.place & 4 != 0)),
            ..Dx9Part::default()
        };
        let turns = Dx9Material::turns(&shader, Dx9Place::Structure, &part);
        let mut entries = Vec::new();
        for turn in 0..turns {
            let Some(entry) = h2_material(cx, key, &shader, Dx9Place::Structure, Dx9Part { turn, ..part }, inputs.clone()) else { continue };
            for transparent in [false, true] {
                let made = queue_material(entry.clone(), transparent);
                if let Some(made) = made {
                    entries.push(made);
                }
            }
        }
        entries
    }
}

fn structure_streams_for_layout() -> [StreamDesc; 2] {
    [StreamDesc::of(VertexStream::Halo2Light, None), StreamDesc::of(VertexStream::Halo2Bones, None)]
}

fn structure_streams(piece: &GeometryPiece, light: Option<VertexRange>) -> Vec<StreamDesc> {
    let mut streams = structure_streams_for_layout();
    streams[0].data = light.or_else(|| piece.stream(VertexStream::Halo2Light).cloned());
    streams[1].data = piece.stream(VertexStream::Halo2Bones).cloned();
    Vec::from(streams)
}

/// Overwrite the UVs alone. Incident radiosity and vertex colors remain those
/// of the source section.
fn lightmap_coordinates(piece: &GeometryPiece, uvs: &VertexRange) -> Option<VertexRange> {
    let coordinates = uvs.bytes();
    let count = piece.vertex_count as usize;
    if coordinates.len() != count.checked_mul(8)? {
        return None;
    }
    let mut bytes = light_stream_bytes(piece)?;
    let stride = usize::from(VertexStream::Halo2Light.table().stride);
    for (vertex, uv) in bytes.chunks_exact_mut(stride).zip(coordinates.chunks_exact(8)) {
        vertex[..8].copy_from_slice(uv);
    }
    Some(bytes.into())
}

/// The BSP's bucket over the shared section, starting at the instance's
/// stored section offset. Preserve the section's incident direction when the
/// bucket has none.
fn halo2_vertex_light(piece: &GeometryPiece, block: &PerVertexBlock, offset: u32) -> Option<VertexRange> {
    if !block.has_color && !block.has_incident_direction {
        return None;
    }
    let mut bytes = light_stream_bytes(piece)?;
    let stride = usize::from(VertexStream::Halo2Light.table().stride);
    for (index, vertex) in bytes.chunks_exact_mut(stride).enumerate() {
        let Some(words) = block.words::<12>((offset as usize).checked_add(index)?) else { continue };
        apply_bucket(vertex, &words, block.has_color, block.has_incident_direction);
    }
    Some(bytes.into())
}

fn light_stream_bytes(piece: &GeometryPiece) -> Option<Vec<u8>> {
    let stride = usize::from(VertexStream::Halo2Light.table().stride);
    let len = (piece.vertex_count as usize).checked_mul(stride)?;
    let bytes = piece.stream(VertexStream::Halo2Light).map(VertexRange::bytes);
    Some(bytes.filter(|bytes| bytes.len() == len).map_or_else(|| vec![0; len], <[u8]>::to_vec))
}

fn apply_bucket(vertex: &mut [u8], words: &[u16; 12], color: bool, incident: bool) {
    // The bucket stores six floats split low word first. Halo2Light is UV
    // (bytes 0..8), incident direction (8..20), and RGB (20..32).
    for (present, at, values) in [(color, 20, &words[..6]), (incident, 8, &words[6..])] {
        if present {
            for (out, value) in vertex[at..at + 12].chunks_exact_mut(4).zip(values.chunks_exact(2)) {
                let value = u32::from(value[0]) | (u32::from(value[1]) << 16);
                out.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
}

/// The tag's part number is independent of the position in the packed mesh.
/// Instance planes are keyed by definition and use the odd part indices.
pub(super) fn halo2_sort_point(piece: &StructurePiece<'_>, index: usize, part: &RenderMeshPart) -> SortPoint {
    let definition = piece.instance.and_then(|index| {
        let definition = piece.model.instances.get(usize::from(index))?.definition?;
        Some((definition, piece.model.definitions.get(usize::from(definition))?))
    });
    let position = match definition {
        Some((_, definition)) => {
            let center = definition.bounding_sphere_center;
            [center.x, center.y, center.z]
        }
        None => part.sort_position.map_or([0.0; 3], |sort| [sort.position.x, sort.position.y, sort.position.z]),
    };
    let plane = (|| {
        let StructureOwn::Halo2(halo2) = &piece.model.own else { return None };
        let section = definition.map(|(number, _)| number).or(piece.cluster).or(piece.instance)?;
        let number = *piece.geometry.part_numbers.get(index)?;
        let key = plane_key(section, number, definition.is_some())?;
        let RealPlane3d { i, j, k, d } = *halo2.transparent_planes.get(&key)?;
        Some(SortPlane { plane: [i, j, k, d], radius: 0.0 })
    })();
    SortPoint { position, farther: 0.0, plane }
}

fn plane_key(section: u16, part: u16, instance: bool) -> Option<(i16, i16)> {
    let part = i16::try_from(part).ok()?.checked_mul(2)? | i16::from(instance);
    Some((section as i16, part))
}

/// Lightmaps use the stored Halo 2 bitmap images through TextureTable, rather
/// than building another bitmap source for every section that names a page.
pub(super) fn halo2_lightmap_pages(cx: &MaterialBuild<'_>, lightmap: &LightmapBsp) -> Option<Arc<LightmapPages>> {
    let LightmapKind::Halo2 { bitmaps, .. } = &lightmap.kind else { return None };
    if bitmaps.is_none() {
        return None;
    }
    let tag = cx.tags.noted(cx.tags.key(bitmaps))?;
    let count = cx.tags.runtime::<BitmapHeader>(&tag, &()).map_or_else(|_| {
        // A missing bitmap still stands in for every authored page that names
        // it. A page number of -1 names nothing and never enters this table.
        lightmap.clusters.iter().chain(&lightmap.instances)
            .filter_map(|record| u16::try_from(record.bitmap_index?).ok())
            .map(|page| usize::from(page) + 1)
            .max().unwrap_or(0)
    }, |header| header.images.len());
    let bitmap = BitmapUse::Tag(tag);
    let pages = (0..count).map(|image| {
        cx.textures.get(cx.tags, &bitmap, image as u32, TextureKind::D2, SamplerState::LINEAR_CLAMP)
            .map_or_else(Vec::new, |texture| vec![(ExternTexture::LightmapIntensity, texture)])
    }).collect();
    Some(Arc::new(LightmapPages { pages }))
}

#[cfg(test)]
mod block_tests;
