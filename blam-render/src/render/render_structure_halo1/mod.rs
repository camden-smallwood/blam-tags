//! Halo CE structure: authored material order, shared BSP buffers, and the
//! surface lists drawn from them in each window.

mod bindings;
mod clip;
pub mod receiver_surfaces;
pub mod receivers;
pub mod surfaces;

pub use receiver_surfaces::{ReceiverGather, ReceiverVolume};
pub use receivers::ReceiverIndices;

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use blam_shade::interface::TextureKind;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::geometry::geometry_definitions::MeshOwner;
use blam_sim::render_methods::halo1_shader::Halo1Shader;
use blam_sim::render_methods::render_method_forms::{BitmapUse, MethodPlace};
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::scenario::scenario_lightmap::LightmapKind;
use blam_sim::scenario::scenario_zone_state::LoadedBsp;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structures::StructureOwn;
use blam_sim::tag_files::kit_files::DRAWN_PLAINLY;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::TagReferenceAt;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags::render_geometry::{GeometryPiece, VertexStream};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind, SortPoint, StreamDesc};
use crate::render::render_plain::{self, PlainMaterial};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageKind, TargetRef, TargetSet};
use crate::render::render_structure::{InstanceOrigin, LightKind, MeshOrigin, SceneOrigins, StructureCluster, StructureLayer, StructurePart, StructureParts};
use crate::render::views::game_views::Halo1Game;
use crate::render_methods::dressed::Dressed;
use crate::render_methods::dx9_material::{CE_LIGHTMAP_VERTEX, Dx9Material, Dx9Part, Dx9Place};
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::material_build::{LightmapPages, MaterialBuild, SurfaceInputs, request_ahead};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialPasses, MaterialSort, SortLayer, StorageData, VertexKind};
use crate::render_methods::render_method_submit_halo1::{
    DIFFUSE, FOG, IMMEDIATE, LIGHTMAP, MIRROR, MIRROR_GLASS, REFLECTION, REFLECTION_MASK, TRANSPARENT, TRANSPARENT_WATER, halo1_passes,
};
use crate::render_methods::shader_pass::ShaderPass;

struct Material {
    turns: Vec<MaterialEntry>,
    kind: PartKind,
    page: Option<u16>,
    centroid: Option<[f32; 3]>,
}

fn lightmap_inputs(cx: &MaterialBuild<'_>, bsp: &LoadedBsp, page: Option<u16>) -> SurfaceInputs {
    let Some(page) = page else { return SurfaceInputs::default() };
    let Some(LightmapKind::Halo1Pages { bitmap }) = bsp.lightmap.as_ref().map(|lightmap| &lightmap.kind) else {
        return SurfaceInputs::default();
    };
    let Ok(key) = cx.tags.key(bitmap) else { return SurfaceInputs::default() };
    let Some(texture) = cx.textures.get(cx.tags, &BitmapUse::Tag(key), u32::from(page), TextureKind::D2, SamplerState::LINEAR_CLAMP) else {
        return SurfaceInputs::default();
    };
    let lightmap = Arc::new(LightmapPages { pages: vec![vec![(ExternTexture::LightmapIntensity, texture)]] });
    SurfaceInputs { lightmap: Some(lightmap), ..SurfaceInputs::default() }
}

fn material(cx: &MaterialBuild<'_>, bsp: &LoadedBsp, index: u16, layout: VertexLayoutId) -> Material {
    let source = bsp.structure.materials.get(usize::from(index));
    let facts = bsp.structure.parts.palettes.halo1.as_ref().and_then(|environment| environment.materials.get(usize::from(index)));
    let shader = surface_shader(cx.tags, source.and_then(|reference| {
        Some(TagReferenceAt { group: reference.group?, name: &reference.path })
    }));
    let opaque = match &shader {
        SurfaceShader::Failed { .. } => source.is_some_and(|reference| reference.group == Some(u32::from_be_bytes(*b"senv"))),
        _ => !shader.sort().transparent,
    };
    let kind = if opaque { PartKind::Opaque } else { PartKind::Transparent };
    let centroid = facts.map(|facts| facts.centroid);
    let page = facts.and_then(|facts| facts.lightmap_bitmap).or_else(|| {
        let raw = bsp.lightmap.as_ref()?.material_bitmaps.get(usize::from(index))?;
        u16::try_from(*raw).ok()
    });
    let inputs = lightmap_inputs(cx, bsp, page);
    let mut part = Dx9Part {
        permutation: facts.map_or(0, |facts| facts.shader_permutation),
        layout: Some(layout),
        light: if inputs.lightmap.is_some() { LightKind::PerPixel } else { LightKind::None },
        plane: facts.filter(|facts| facts.coplanar).map_or([0.0; 3], |facts| [facts.plane[0], facts.plane[1], facts.plane[2]]),
        ..Dx9Part::default()
    };
    let origin = source.and_then(|reference| cx.tags.key(reference).ok()).map(|shader| MaterialOrigin { shader, place: MethodPlace::Tag });
    let lights = facts.map(|facts| bindings::LightRows::new(&facts.lighting));
    // Sapien 0x505690 selects fallback mode 1 only if the BSP has no
    // lightmap bitmap reference. 0x681430 then writes these c13–c16 rows.
    let fallback_light = if matches!(&bsp.structure.own, StructureOwn::Halo1(ce) if ce.lightmap.is_none()) {
        Some(Arc::new(DrawOverrides {
            values: vec![(None, CE_LIGHTMAP_VERTEX, OverrideValue::Rows(Arc::from([
                [0.5, 0.6, 0.6, 1.0], [0.0, 0.0, 1.0, 0.1],
                [0.9, 0.9, 0.8, 0.0], [0.1, 0.1, 0.3, 0.0],
            ])))],
            ..DrawOverrides::default()
        }))
    } else {
        None
    };
    let glass_passes = match &shader {
        SurfaceShader::Halo1(form) if matches!(&**form, Halo1Shader::Glass(_)) => halo1_passes(form, part.permutation, Dx9Place::Structure),
        _ => Vec::new(),
    };
    let mut turns = Vec::new();
    let failed = matches!(shader, SurfaceShader::Failed { .. });
    let mut whys: Vec<String> = Vec::new();
    for turn in 0..Dx9Material::turns(&shader, Dx9Place::Structure, &part) {
        part.turn = turn;
        let drawn = match Dx9Material::for_part(cx, &shader, Dx9Place::Structure, part, inputs.clone()) {
            Ok(drawn) => drawn,
            Err(why) => {
                if !whys.contains(&why) {
                    whys.push(why);
                }
                continue;
            }
        };
        if opaque {
            let passes: Arc<dyn MaterialPasses> = if let Some(light) = &fallback_light {
                let mut dressed = Dressed::new(drawn);
                dressed.overrides = Some(Arc::clone(light));
                dressed.build()
            } else {
                drawn
            };
            turns.push(MaterialEntry { passes, origin: origin.clone(), wants_scope_camera: false });
            continue;
        }
        let mut dressed = Dressed::new(drawn);
        let mut mirror = false;
        let mut immediate = false;
        dressed.inner.passes(&mut |entry, _, _| {
            mirror |= entry == MIRROR_GLASS;
            immediate |= entry == IMMEDIATE;
        });
        if mirror {
            dressed.entries = Box::new([(TRANSPARENT, MIRROR_GLASS)]);
        }
        // Immediate glass keeps the device bank. Its own map rows and fog
        // are supplied by the material; only queued glass takes this upload.
        if !immediate && let Some(lights) = lights {
            let entry = if mirror { MIRROR_GLASS } else { TRANSPARENT };
            let has_page = part.light == LightKind::PerPixel;
            let rows = glass_passes.iter().filter(|pass| pass.entry == entry && pass.lightmap.is_none_or(|page| page == has_page))
                .nth(usize::from(turn)).map(|pass| pass.texture_rows.as_slice());
            let mut overrides = DrawOverrides::default();
            lights.write(&mut overrides, None, rows, None);
            dressed.overrides = Some(Arc::new(overrides));
        }
        turns.push(MaterialEntry { passes: dressed.build(), origin: origin.clone(), wants_scope_camera: false });
    }
    let mut plainly = false;
    if turns.is_empty() && (failed || !whys.is_empty()) && source.is_some_and(|source| !source.path.is_empty()) {
        match plain_fallback(cx, &shader, part, opaque, layout) {
            Ok(passes) => {
                plainly = true;
                turns.push(MaterialEntry { passes, origin, wants_scope_camera: false });
            }
            Err(why) => cx.tags.note(why),
        }
    }
    if let Some(reference) = source && (plainly || !whys.is_empty()) {
        // One note with the reason, so that a missing file is told once.
        let why = whys.join("; ");
        cx.tags.note(match (plainly, whys.is_empty()) {
            (true, true) => format!("{}: {DRAWN_PLAINLY}", reference.path),
            (true, false) => format!("{}: {DRAWN_PLAINLY}: {why}", reference.path),
            (false, _) => format!("{}: {why}", reference.path),
        });
    }
    Material { turns, kind, page: page.filter(|_| inputs.lightmap.is_some()), centroid }
}

fn plain_fallback(
    cx: &MaterialBuild<'_>, shader: &SurfaceShader, part: Dx9Part, opaque: bool, layout: VertexLayoutId,
) -> Result<Arc<dyn MaterialPasses>, String> {
    static EMPTY_BONES: LazyLock<StorageData> = LazyLock::new(|| StorageData::new(Arc::from([0u8; 16])));
    let plain = PlainMaterial::new([1.0; 4]).pass(render_plain::MATERIAL, VertexKind::World).ok_or("no plain material pass")?;
    let (entry, bitmap) = match shader {
        SurfaceShader::Halo1(form) => {
            let entry = halo1_passes(form, part.permutation, Dx9Place::Structure).first().map_or(TRANSPARENT, |pass| pass.entry);
            let bitmap = match &**form {
                Halo1Shader::Environment(shader) => Some(&shader.base_map),
                Halo1Shader::Model(shader) => Some(&shader.base_map),
                Halo1Shader::TransparentGeneric(shader) => shader.transparent.maps.first().map(|map| &map.bitmap),
                Halo1Shader::TransparentChicago(shader) | Halo1Shader::TransparentChicagoExtended(shader) => {
                    shader.transparent.maps.first().map(|map| &map.bitmap)
                }
                Halo1Shader::Water(shader) => Some(&shader.base_map),
                Halo1Shader::Glass(shader) => Some(&shader.diffuse_map.bitmap),
                Halo1Shader::Meter(shader) => Some(&shader.map),
                Halo1Shader::Plasma(_) => None,
            };
            (entry, bitmap)
        }
        _ => (if opaque { LIGHTMAP } else { TRANSPARENT }, None),
    };
    let bitmap = bitmap.filter(|bitmap| matches!(bitmap, BitmapUse::Tag(_))).and_then(|bitmap| {
        cx.textures.get(cx.tags, bitmap, 0, TextureKind::D2, SamplerState::wrap())
    });
    let [gray, alpha] = if bitmap.is_some() { [1.0, 1.0] } else { [0.75, if opaque { 1.0 } else { 0.5 }] };
    let state = if opaque { render_plain::opaque_state() } else { render_plain::transparent_state() };
    let mut pass = ShaderPass::wgsl(plain.vertex.clone(), plain.fragment.clone(), &[TextureKind::D2; 6])
        .entry(entry)
        .layout(layout)
        .state(state)
        .sort(MaterialSort { layer: if matches!(shader, SurfaceShader::Failed { .. }) { SortLayer::NORMAL } else { SortLayer(shader.sort().layer) }, offset: 0.0 })
        .value("color", UniformValue::Vec4([gray, gray, gray, alpha]))
        .value("flags", UniformValue::Vec4([f32::from(u8::from(bitmap.is_some())), 0.0, 0.0, 0.0]))
        .value("uv_base_alpha", UniformValue::Vec4([1.0; 4]))
        .value("light", UniformValue::Vec4([0.3713907, 0.278_543, 0.8854377, 1.0]))
        .storage("bones", EMPTY_BONES.clone());
    if let Some(bitmap) = bitmap {
        pass = pass.texture("t0", bitmap);
    }
    let pass = pass.build()?;
    request_ahead(cx.sink, &*pass);
    if entry == MIRROR_GLASS {
        let mut dressed = Dressed::new(pass);
        dressed.entries = Box::new([(TRANSPARENT, MIRROR_GLASS)]);
        Ok(dressed.build())
    } else {
        Ok(pass)
    }
}

/// The first layer. Scene meshes borrow the tag's vertex and index buffers;
/// splitting a material between clusters or passes only adds rows and ranges.
pub fn structure(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<StructureLayer, LoadError> {
    fn source_mesh(piece: &GeometryPiece, bounds: Aabb) -> MeshDesc {
        let mut mesh = MeshDesc::of_piece(piece, bounds, Vec::new());
        if !mesh.streams.iter().any(|stream| stream.kind == Some(VertexStream::LightmapUv)) {
            mesh.streams.push(StreamDesc::of(VertexStream::LightmapUv, None));
        }
        mesh
    }

    let mut layer = StructureLayer { origins: SceneOrigins::default(), clusters: Vec::new(), cluster_parts: None };
    let Some(level) = cx.level else { return Ok(layer) };
    let material_cx = cx.materials()?;
    let mut part_rows: Vec<Box<[StructurePart]>> = Vec::new();
    for bsp in &level.level.bsps {
        cx.cancel.check()?;
        let model = &bsp.structure;
        let first_cluster = layer.clusters.len();
        layer.origins.cluster_counts.push((bsp.index, model.clusters.len()));
        layer.clusters.extend((0..model.clusters.len()).map(|cluster| StructureCluster {
            cluster: ClusterReference { bsp: bsp.index, cluster: cluster as u16 }, parts: Vec::new(), instances: Vec::new(),
        }));

        let meshes: Vec<_> = bsp.geometry.owners.iter().enumerate().filter_map(|(index, owner)| {
            let MeshOwner::Cluster(cluster) = *owner else { return None };
            let geometry = bsp.geometry.mesh(index)?;
            (usize::from(cluster) < model.clusters.len()).then_some((index as u16, cluster, geometry))
        }).flat_map(|(index, cluster, mesh)| {
            let [min, max] = mesh.bounds;
            mesh.pieces.iter().map(move |piece| (index, cluster, piece, source_mesh(piece, Aabb { min, max })))
        }).collect();
        let mut needed = Vec::new();
        let mut request_ids = HashMap::new();
        let mut placements = Vec::new();
        for (at, (_, _, piece, mesh)) in meshes.iter().enumerate() {
            let layout = mesh.layout_id();
            for (part, source) in piece.parts.iter().enumerate() {
                if source.index_count == 0 || !source.index_start.is_multiple_of(3) {
                    continue;
                }
                let key = (source.material_index, layout);
                let id = *request_ids.entry(key).or_insert_with(|| {
                    let index = needed.len();
                    needed.push(key);
                    index
                });
                placements.push((source.material_index, at, part, id));
            }
        }
        let materials = cx.map(&needed, |&(material_index, layout)| Ok(material(material_cx, bsp, material_index, layout)))?;
        let mut material_ids = Vec::with_capacity(materials.len());
        for ((source, _), material) in needed.into_iter().zip(materials) {
            let ids = material.turns.into_iter().map(|turn| {
                layer.origins.materials.push(Some((bsp.index, source)));
                sink.material(turn)
            }).collect::<Vec<_>>();
            material_ids.push((ids, material.kind, material.page, material.centroid));
        }
        // Slot order is the lightmap/material order, including in Views that
        // use a binary search to find an individual run.
        placements.sort_unstable();
        for (_, at, part, id) in placements {
            let (index, cluster, piece, mesh) = &meshes[at];
            let source = &piece.parts[part];
            let (ids, kind, page, centroid) = &material_ids[id];
            let sort = (*kind == PartKind::Transparent).then(|| SortPoint {
                position: centroid.unwrap_or_else(|| clip::centroid(piece, source.index_start, source.index_count)),
                ..SortPoint::default()
            });
            let source_number = piece.part_numbers.get(part).copied().unwrap_or(part as u16);
            let shared = model.clusters[usize::from(*cluster)].shared_parts.iter().find(|shared| shared.parts.contains(&source_number));
            let rows: Vec<_> = ids.iter().map(|&id| {
                MeshPart { kind: *kind, sort, ..MeshPart::new(source.index_start, source.index_count, id) }
            }).collect();
            let glass = model.materials.get(usize::from(source.material_index))
                .is_some_and(|shader| shader.group == Some(u32::from_be_bytes(*b"sgla")));
            // Per-turn glass overrides keep each pass's own map scales.
            // The water sort consumes only one entry for that surface.
            let turn_count = if glass { 1 } else { rows.len().max(1) };
            for parts in rows.chunks(turn_count) {
                let mesh = sink.mesh(MeshDesc { parts: parts.to_vec(), ..mesh.clone() });
                part_rows.push(vec![StructurePart { number: source_number, bounds: None }; parts.len()].into_boxed_slice());
                layer.origins.meshes.push(MeshOrigin { bsp: bsp.index, mesh: *index, layer: None });
                let slot = sink.base.instance + sink.scene.instances.len() as u32;
                let slot = sink.instance(Instance {
                    mesh, transform: IDENTITY_TRANSFORM,
                    lighting: page.map_or(InstanceLighting::None, |page| InstanceLighting::PerPixel { bsp: bsp.index, page }),
                    cubemap: None, fade: FadeRange::default(), cluster: Some((bsp.index, *cluster)), tags: DrawableTags::STRUCTURE,
                    // Picking uses the source ranges. Picture stages use
                    // the visibility walk's replacement index lists.
                    pick: PickId::instance(slot), object: None, parts: PartChoice::All, layer: Layer::Structure,
                });
                layer.origins.instances.push(InstanceOrigin::Cluster { bsp: bsp.index, cluster: *cluster });
                layer.clusters[first_cluster + usize::from(*cluster)].parts.push(slot);
                if let Some(shared) = shared {
                    for &other in &shared.clusters {
                        if other != *cluster && let Some(entry) = layer.clusters.get_mut(first_cluster + usize::from(other)) {
                            entry.parts.push(slot);
                        }
                    }
                }
            }
            if !ids.is_empty() {
                sink.scene.bounds = sink.scene.bounds.union(mesh.bounds);
            }
        }
    }
    layer.origins.parts = Arc::new(StructureParts::new(part_rows));
    Ok(layer)
}

fn draw(id: StageId, entry: EntryName, tags: DrawableTags, pass: PassFilter, order: DrawOrder) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        ..StageDesc::draw(id, DrawStage { entry, select: Select { tags, pass }, order, ..DrawStage::default() })
    }
}

pub struct CeStructure;
impl FrameFeature<Halo1Game> for CeStructure {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(view) = cx.game.halo1() else { return };
        let Some(runs) = &view.surfaces else { return };
        for (slot, id, entry) in [
            (Halo1Slot::Lightmap, StageId::Lightmap, LIGHTMAP),
            (Halo1Slot::StructureDiffuse, StageId::StructureDiffuse, DIFFUSE),
            (Halo1Slot::StructureTransparent, StageId::StructureTransparent, IMMEDIATE),
        ] {
            let immediate = entry == IMMEDIATE;
            if immediate && !cx.input.layers.shown(Layer::Transparents) {
                continue;
            }
            let filter = if immediate { PassFilter::Transparent } else { PassFilter::Opaque };
            let mut stage = draw(id, entry, DrawableTags::STRUCTURE, filter, DrawOrder::AsListed);
            if let StageKind::Draw(draw) = &mut stage.kind {
                draw.indices = Some(runs.indices(entry));
            }
            out.push(slot, stage);
        }
    }
}

pub struct CeReflections;
impl FrameFeature<Halo1Game> for CeReflections {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(view) = cx.game.halo1() else { return };
        let Some(runs) = &view.surfaces else { return };
        for (slot, id, entry) in [
            (Halo1Slot::ReflectionMask, StageId::ReflectionMask, REFLECTION_MASK),
            (Halo1Slot::MirrorReflections, StageId::MirrorReflections, MIRROR),
            (Halo1Slot::MirrorReflections, StageId::MirrorReflections, REFLECTION),
        ] {
            if entry == MIRROR && view.mirror.is_none() {
                continue;
            }
            let mut stage = draw(id, entry, DrawableTags::STRUCTURE, PassFilter::Opaque, DrawOrder::AsListed);
            if let StageKind::Draw(draw) = &mut stage.kind {
                draw.indices = Some(runs.indices(entry));
            }
            if entry == MIRROR {
                stage.reads.push((TargetRef::Frame(TargetId::MirrorColor), Read::Material));
            }
            out.push(slot, stage);
        }
    }
}

pub struct CeStructureFog;
impl FrameFeature<Halo1Game> for CeStructureFog {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(runs) = cx.game.halo1().and_then(|view| view.surfaces.as_ref()) else { return };
        let mut stage = draw(StageId::AtmosphericFog, FOG, DrawableTags::STRUCTURE, PassFilter::Opaque, DrawOrder::AsListed);
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.indices = Some(runs.indices(FOG));
        }
        out.push(Halo1Slot::AtmosphericFog, stage);
    }
}

pub struct CeWater;
impl FrameFeature<Halo1Game> for CeWater {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let mut tags = DrawableTags::OBJECT;
        if cx.input.layers.shown(Layer::Structure) {
            tags = tags.union(DrawableTags::STRUCTURE);
        }
        let mut stage = draw(StageId::Water, TRANSPARENT_WATER, tags, PassFilter::Transparent, DrawOrder::BackToFront);
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.indices = cx.game.halo1().and_then(|view| view.surfaces.as_ref()).map(|runs| runs.indices(TRANSPARENT_WATER));
        }
        out.push(Halo1Slot::TransparentWater, stage);
    }
}

pub struct CeTransparents;
impl FrameFeature<Halo1Game> for CeTransparents {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let mut tags = DrawableTags::OBJECT.union(DrawableTags::PARTICLES);
        if cx.input.layers.shown(Layer::Structure) {
            tags = tags.union(DrawableTags::STRUCTURE);
        }
        let mut stage = draw(StageId::Transparents, TRANSPARENT, tags, PassFilter::Transparent, DrawOrder::BackToFront);
        if let Some(view) = cx.game.halo1() {
            if let StageKind::Draw(draw) = &mut stage.kind {
                draw.indices = view.surfaces.as_ref().map(|runs| runs.transparents(view.mirror.is_some()));
                draw.overrides = view.surfaces.as_ref().and_then(|runs| runs.transparent_light(view.mirror.is_some(), view.fog.vertex_constants().c9));
            }
            if view.mirror.is_some() {
                stage.reads.push((TargetRef::Frame(TargetId::MirrorColor), Read::Material));
            }
        }
        out.push(Halo1Slot::Transparents, stage);
    }
}

#[cfg(test)]
mod tests {
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::game::game_rules::GameRules;
    use blam_sim::structures::cluster_partitions::engine_point;
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;
    use blam_tags::math::real_math::{cross, dot, length, minus};

    use super::{IMMEDIATE, MIRROR_GLASS, TRANSPARENT, TRANSPARENT_WATER, VertexKind};
    use crate::harness::world_shot::WorldShot;
    use crate::rasterizer::rasterizer_states::CullKey;

    const A30: &str = r"levels\a30\a30";
    /// Its first BSP. a10's one transparent structure shader, `cryo glass`,
    /// is two-sided (its flags' bit 2), so no pass of it culls; a30's lights
    /// and glass floor are one-sided.
    const A30_A: &str = r"levels\a30\a30_a";

    /// Whether a triangle whose corners land at `clip` is drawn with `cull`:
    /// the renderer's front face is OpenGL's counter-clockwise, every stage
    /// turning y over (`FrontFace::Cw`, `rasterizer_states`).
    fn drawn(cull: CullKey, clip: [[f32; 4]; 3]) -> bool {
        let ndc = clip.map(|[x, y, _, w]| [x / w, y / w]);
        let area: f32 = (0..3).map(|at| {
            let (a, b) = (ndc[at], ndc[(at + 1) % 3]);
            a[0] * b[1] - b[0] * a[1]
        }).sum();
        if cull == CullKey::BACK {
            area > 0.0
        } else if cull == CullKey::FRONT {
            area < 0.0
        } else {
            true
        }
    }

    /// With `BLAM_TEST_HCEEK`: transparent structure draws the side it faces.
    /// a30_a's largest transparent triangle in a culled pass, read from the
    /// tag (its `surfaces` corners in its material's `uncompressed vertices`,
    /// wound clockwise seen from where its stored normal points), seen from
    /// the front through the view the level is drawn with, is drawn with the
    /// cull its loaded material's pass has, and seen from behind it is not.
    /// The control: Direct3D's cull left unturned under the y flip would
    /// hide its front.
    #[test]
    fn ce_transparent_structure_draws_its_front() {
        let game = GameId::HaloCe;
        let Some(kit) = test_kits::kit(game) else { return };
        let Some(shot) = WorldShot::level(game, A30, None) else { return };
        let bsp = kit.tags().raw((b"sbsp", A30_A)).unwrap_or_else(|why| panic!("{A30_A}: {why}"));
        let root = bsp.root();
        let corners: Vec<[usize; 3]> = root.elements("surfaces").iter().map(|surface| {
            let mut at = [usize::MAX; 3];
            if let Some(vertices) = surface.field("vertices").and_then(|field| field.as_array()) {
                for (corner, vertex) in at.iter_mut().zip(vertices.iter()) {
                    *corner = vertex.field("a").and_then(|field| field.value()).and_then(|value| value.int_any()).map_or(usize::MAX, |v| v as usize);
                }
            }
            at
        }).collect();
        // The cull of each culled transparent pass a loaded material has, by
        // the material's shader.
        let world = &shot.preview.world;
        let culled = |group: u32, name: &str| -> Option<CullKey> {
            world.assets.materials.iter()
                .filter(|material| material.origin.as_ref().is_some_and(|origin| origin.shader.group == group && origin.shader.name.as_str().eq_ignore_ascii_case(name)))
                .find_map(|material| [TRANSPARENT, IMMEDIATE, TRANSPARENT_WATER, MIRROR_GLASS].into_iter().find_map(|entry| {
                    let cull = material.passes.pass(entry, VertexKind::World)?.state.cull;
                    (cull != CullKey::NONE).then_some(cull)
                }))
        };
        let float = |bytes: &[u8], at: usize| bytes.get(at..at + 4).map_or(f32::NAN, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        // (area, corners, normal, cull)
        type Candidate = (f32, [[f32; 3]; 3], [f32; 3], CullKey);
        let mut best: Option<Candidate> = None;
        let (mut tag_wound, mut other_wound) = (0, 0);
        for lightmap in root.elements("lightmaps") {
            for material in lightmap.elements("materials") {
                let Some(shader) = material.reference("shader") else { continue };
                let Some(cull) = culled(shader.group, shader.name) else { continue };
                let count = material.elements("vertex buffers").first().map_or(0, |buffer| buffer.int("count").max(0) as usize);
                let blob = material.field("uncompressed vertices").and_then(|field| field.as_data()).unwrap_or_default();
                let vertex = |v: usize, offset: usize| [0, 1, 2].map(|k| float(blob, v * 56 + offset + 4 * k));
                let first = material.int("surfaces").max(0) as usize;
                let surfaces = material.int("surface count").max(0) as usize;
                for triangle in corners.iter().skip(first).take(surfaces) {
                    if triangle.iter().any(|&v| v >= count) {
                        continue;
                    }
                    let [a, b, c] = triangle.map(|v| vertex(v, 0));
                    let normal = vertex(triangle[0], 12);
                    let crossed = cross(minus(b, a), minus(c, a));
                    if dot(crossed, normal) >= 0.0 {
                        other_wound += 1;
                        continue;
                    }
                    tag_wound += 1;
                    let area = length(crossed);
                    if best.is_none_or(|found| area > found.0) {
                        best = Some((area, [a, b, c], normal, cull));
                    }
                }
            }
        }
        let (_, triangle, normal, cull) = best.unwrap_or_else(|| panic!("{A30_A}: no transparent triangle in a culled pass"));
        assert!(tag_wound > other_wound, "{A30_A}: the tag winds its triangles clockwise from the front: {tag_wound} do, {other_wound} not");
        let n = normal.map(|axis| axis / length(normal));
        let center = [0, 1, 2].map(|k| (triangle[0][k] + triangle[1][k] + triangle[2][k]) / 3.0);
        let reach = triangle.iter().map(|corner| length(minus(*corner, center))).fold(0.0_f32, f32::max);
        let distance = (reach * 2.0).max(1.0);
        // Off the normal a little, so that the camera never looks straight up
        // or down.
        let tilted = [n[0] + 0.35 * n[2].abs(), n[1] + 0.2 * n[2].abs(), n[2]];
        let from = tilted.map(|axis| axis / length(tilted));
        let clip = |side: f32| {
            let eye: [f32; 3] = std::array::from_fn(|k| center[k] + side * distance * from[k]);
            let look = from.map(|axis| -side * axis);
            let camera = FlyingCamera {
                position: engine_point(eye), yaw: look[1].atan2(look[0]), pitch: look[2].atan2(look[0].hypot(look[1])), ..FlyingCamera::default()
            };
            let view = camera.view(GameRules::of(Some(game)).camera, [640, 360]);
            triangle.map(|corner| view.clip(corner))
        };
        let unturned = if cull == CullKey::FRONT { CullKey::BACK } else { CullKey::FRONT };
        assert!(drawn(cull, clip(1.0)), "{A30_A}: seen from its front it is drawn with its pass's cull {cull:?}");
        assert!(!drawn(cull, clip(-1.0)), "{A30_A}: seen from behind it is culled");
        assert!(!drawn(unturned, clip(1.0)), "the control: the unturned cull hides its front");
    }
}
