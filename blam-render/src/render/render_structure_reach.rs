//! Reach's structure: what a part of a cluster or of an instance is drawn with,
//! where its baked light lies, and which sun or lamp shines on it
//! (`c_structure_renderer`, `render_cluster_mesh_part` Sapien 0x140B65910,
//! `update_cluster_instance_stream_and_determine_lighting_attributes`
//! 0x140B67CA0).
//!
//! - **Light.** A cluster's part flagged `per vertex lightmap part` reads the
//!   light of its cluster's vertices, every other one the lightmap; foliage
//!   (`rmfl`) on a cluster reads neither. An instance goes by its lightmap
//!   record: its vertices, a probe, coordinates of its own in the lightmap. What
//!   none of these lights draws `static_sh` under the light of its BSP's sky.
//! - **See-through.** A part whose method blends is transparent whatever its flag
//!   says (0x1407F1260, called from 0x14080BF10).
//! - **One light a row.** The game sets the analytical light for each subpart of a
//!   cluster's part. A row of ours has one, so what a second light shines on is a
//!   mesh and a row of its own (`split_by_light`).
//! - **Depth ahead of the picture.** An instance's part of 4,000 indices and more
//!   lays none (0x14080BF10), and sheets of an instance in one plane are kept
//!   apart (`coplanar`). Both are the same material in another dress
//!   (`dress_instances`).

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::sync::Arc;

use blam_sim::render::lighting_interface_reach::gel_sky;
use blam_sim::render::render_exposure::DEFAULT_DUAL_VMF;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_level_assembly_reach::{AnalyticalLight, ReachLevelAssembly};
use blam_sim::scenario::scenario_lightmap::BakedLight;
use blam_sim::scenario::scenario_lightmap_reach::{ReachBspLighting, ReachInstanceLighting, ReachSkyLighting, ReachVertexLight};
use blam_sim::scenario::scenario_sky::{REACH_BUILTIN_LIGHT, structure_sky_index};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::structure_lighting_info_reach::{AnalyticalLightIndex, SKY_ANALYTICAL_LIGHT};
use blam_tags::render_geometry::{BufferId, GeometryPiece, VertexRange, VertexStream};
use blam_tags::render_model::RenderMeshPart;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::render::render_instance::{Instance, InstanceLighting};
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart, PartKind, StreamDesc};
use crate::render::render_object_model::PrtKind;
use crate::render::render_objects_reach::surface_material;
use crate::render::render_scene::Scene;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_structure::{
    InstanceOrigin, LightKind, SceneOrigins, StructureDresser, StructureLayer, StructureMaterialRequest, StructurePart, StructureParts, StructurePiece,
    StructureRules,
};
use crate::render::render_surface_library::SurfaceKey;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render_methods::dressed::Dressed;
use crate::render_methods::engine_rows::{PieceLight, ReachPieceLight};
use crate::render_methods::gen3_entries::{REACH_STRUCTURE, Z_PREPASS};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, VertexKind};

mod coplanar;

use coplanar::{part_layers, raised_by};

/// The structure of a Reach level: the layer "structure" of its load.
pub fn reach_structure(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<StructureLayer, LoadError> {
    let assembly = cx.level.and_then(|level| level.assembly.reach());
    let mut layer = StructureDresser { rules: ReachStructureRules { level: assembly } }.dress(cx, sink)?;
    if let (Some(level), Some(assembly)) = (cx.level, assembly) {
        split_by_light(level, assembly, sink, &mut layer);
    }
    dress_instances(cx, sink, &mut layer)?;
    Ok(layer)
}

// ---------------------------------------------------------------- the rules

/// `shader_water`: the water's own passes draw it.
const WATER_GROUP: u32 = u32::from_be_bytes(*b"rmw ");
const FOLIAGE_GROUP: u32 = u32::from_be_bytes(*b"rmfl");

/// The structure rules of Reach. Only [`reach_structure`] makes them: the
/// dresser's rows are not finished without the two steps after it.
#[derive(Debug, Clone, Copy)]
pub struct ReachStructureRules<'a> {
    level: Option<&'a ReachLevelAssembly>,
}

impl StructureRules for ReachStructureRules<'_> {
    fn request(&self, request: &StructureMaterialRequest<'_>) -> Option<SurfaceKey> {
        if request.shader.is_none() || request.shader.group == Some(WATER_GROUP) {
            return None;
        }
        let place = StructurePlace { light: request.light, bsp: request.bsp };
        // As in a model, the key of the shader is the caller's to put in: no rule
        // set has the tags to name one.
        Some(SurfaceKey { shader: None, at: MethodPlace::Tag, place: place.number() })
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, inputs: SurfaceInputs) -> Option<MaterialEntry> {
        let place = StructurePlace::from_number(key.place);
        surface_material(cx, key, REACH_STRUCTURE, place.light, PrtKind::None, &inputs)
    }

    /// Per-pixel instances bind their placed UV stream; clusters bind the
    /// mesh's stream. The other lighting entries have no lightmap coordinates.
    fn streams(&self, piece: &StructurePiece<'_>) -> Vec<StreamDesc> {
        let BakedLight::PerPixel { uvs, .. } = piece.light else { return Vec::new() };
        let coordinates = match piece.instance {
            Some(_) => uvs.and_then(|uvs| packed_uvs(uvs, piece.geometry.vertex_count)),
            None => piece.geometry.stream(VertexStream::ReachLightmapUv).cloned(),
        };
        vec![StreamDesc::of(VertexStream::ReachLightmapUv, coordinates)]
    }

    fn lighting(&self, piece: &StructurePiece<'_>) -> InstanceLighting {
        let bsp = piece.bsp;
        let lighting = self.level.and_then(|level| level.bsp(bsp)).map(|assembly| &assembly.lighting);
        let of_vertices = lighting.and_then(|lighting| lighting.per_vertex.as_ref());
        match piece.light {
            BakedLight::None => InstanceLighting::None,
            BakedLight::PerPixel { page, .. } => InstanceLighting::PerPixel { bsp, page },
            // The game writes 0 for an instance, whatever its record says.
            BakedLight::PerVertex { block, offset } => {
                let stored = if piece.instance.is_some() { 0 } else { offset as i32 };
                of_vertices.and_then(|light| vertex_light(bsp, light, block as usize, stored)).unwrap_or(InstanceLighting::None)
            }
            BakedLight::Probe { probe } => InstanceLighting::Probe(probe),
        }
    }

    fn part_kind(&self, piece: &StructurePiece<'_>, material: &MaterialEntry) -> PartKind {
        let vertex = if piece.instance.is_some() { VertexKind::Rigid } else { VertexKind::World };
        match material.passes.pass(TRANSPARENT_ENTRY, vertex) {
            Some(_) => PartKind::Transparent,
            None => PartKind::Opaque,
        }
    }
}

/// Instance coordinates are stored as two floats. The shader's stream reads
/// two unsigned normalized shorts (Sapien 0x1405B8240).
fn packed_uvs(uvs: &VertexRange, vertices: u32) -> Option<VertexRange> {
    let (components, rest) = uvs.bytes().as_chunks::<4>();
    if !rest.is_empty() || components.len() != (vertices as usize).checked_mul(2)? {
        return None;
    }
    let bytes: Vec<_> = components.iter().flat_map(|component| {
        #[allow(clippy::manual_clamp, reason = "max then min sends NaN to the lower bound; clamp would keep it NaN")]
        let value = f32::from_le_bytes(*component).max(0.0).min(1.0);
        ((value * 65_535.0).floor() as u16).to_le_bytes()
    }).collect();
    Some(bytes.into())
}

/// Foliage bypasses the lightmap. A part flagged for vertex light uses a
/// built block of its own cluster; otherwise it takes the BSP's pixel maps.
pub(super) fn reach_cluster_light<'a>(
    lighting: &ReachBspLighting, cluster: u16, part: &RenderMeshPart, shader: Option<&TagReference>, baked: BakedLight<'a>,
) -> BakedLight<'a> {
    if shader.is_some_and(|shader| shader.group == Some(FOLIAGE_GROUP)) {
        return BakedLight::None;
    }
    if part.flags.per_vertex_lightmap_part
        && let Some(binding) = lighting.clusters.get(usize::from(cluster)).copied().flatten()
    {
        return BakedLight::PerVertex { block: u32::from(binding.block), offset: binding.offset as u32 };
    }
    if lighting.per_pixel.is_none() {
        return BakedLight::None;
    }
    match baked {
        BakedLight::PerPixel { .. } => baked,
        _ => BakedLight::PerPixel { page: 0, uvs: None },
    }
}

/// The instance's selected lighting path and its stream both belong to its
/// placement index in the BSP. Mesh-local coordinates are for clusters.
pub(super) fn reach_instance_light<'a>(
    lighting: &ReachBspLighting, coordinates: &'a [VertexRange], instance: u16, vertices: u32,
) -> BakedLight<'a> {
    let at = usize::from(instance);
    match lighting.instances.get(at) {
        Some((ReachInstanceLighting::PerVertex { block, .. }, _)) => BakedLight::PerVertex { block: u32::from(*block), offset: 0 },
        Some((ReachInstanceLighting::Probe { probe, .. }, _)) => BakedLight::Probe { probe: u32::from(*probe) },
        Some((ReachInstanceLighting::PerPixel, _)) if lighting.per_pixel.is_some() => {
            let Some(uvs) = coordinates.get(at).filter(|uvs| vertices != 0 && vertices.checked_mul(8) == Some(uvs.len))
            else { return BakedLight::None };
            BakedLight::PerPixel { page: 0, uvs: Some(uvs) }
        }
        _ => BakedLight::None,
    }
}

/// `per_vertex_lighting_offset` over the one buffer of a BSP. The shader reads
/// probe `SV_VertexID - offset` and the game binds each block alone with the
/// `stored` offset, so where the block starts is taken off: the offset is then
/// negative, kept as two's complement. `None`: the block has no light.
fn vertex_light(bsp: BspIndex, light: &ReachVertexLight, block: usize, stored: i32) -> Option<InstanceLighting> {
    let (start, end) = (*light.starts.get(block)?, *light.starts.get(block + 1)?);
    let scale = *light.hdr_scales.get(block)?;
    (start < end).then(|| InstanceLighting::PerVertex { bsp, offset: stored.wrapping_sub(start as i32) as u32, scale })
}

/// [`SurfaceKey::place`] of a structure material. The lightmap is bound in the
/// material, so each BSP has its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StructurePlace {
    light: LightKind,
    bsp: BspIndex,
}

impl StructurePlace {
    fn number(self) -> u32 {
        let light = match self.light {
            LightKind::None => 0,
            LightKind::PerPixel => 1,
            LightKind::PerVertex => 2,
            LightKind::Probe => 3,
        };
        light | (u32::from(self.bsp) << 8)
    }

    /// Only [`Self::number`] makes the numbers.
    fn from_number(place: u32) -> Self {
        let light = match place & 3 {
            1 => LightKind::PerPixel,
            2 => LightKind::PerVertex,
            3 => LightKind::Probe,
            _ => LightKind::None,
        };
        Self { light, bsp: (place >> 8) as BspIndex }
    }
}

// ------------------------------------------------- the sun or lamp of a part

/// The analytical lights that the structure of one BSP can name.
struct BspLights<'a> {
    assembly: &'a ReachLevelAssembly,
    /// The id of the BSP's sky ([`structure_sky_index`]): what a part takes that
    /// names no light of its own (0x140B65910), and an instance that nothing
    /// baked lights (the end of 0x140B67CA0).
    own: i32,
}

impl<'a> BspLights<'a> {
    fn of(level: &LoadedLevel, assembly: &'a ReachLevelAssembly, bsp: BspIndex) -> Self {
        let sky = structure_sky_index(level, bsp).unwrap_or(0);
        Self { assembly, own: sky_id(sky as u8) }
    }

    /// The scenario's sky that a sky id with the low byte `number` means:
    /// 0x140B7BD50 takes the number modulo the count.
    fn sky(&self, number: u8) -> Option<&'a ReachSkyLighting> {
        let at = usize::from(number).checked_rem(self.assembly.skies.len())?;
        self.assembly.skies.get(at)
    }

    /// The id of a subpart as the game reads it: no light is sky 0 (0x140B7DAC0
    /// goes on with the low byte), and two numbers of one sky are one id.
    fn subpart(&self, stored: i32) -> i32 {
        let number = match AnalyticalLightIndex::from_raw(stored) {
            AnalyticalLightIndex::None => 0,
            AnalyticalLightIndex::Sky(number) => number,
            AnalyticalLightIndex::Uber { .. } => return stored,
        };
        sky_id(usize::from(number).checked_rem(self.assembly.skies.len()).unwrap_or(0) as u8)
    }

    /// What `id` shines with. `None`: 0, which binds a light without intensity. A
    /// lamp that no loaded BSP has is the sky of its low byte (0x140B7C180).
    fn light(&self, id: i32) -> Option<AnalyticalLight> {
        let sun = |number: u8| {
            let (vector, color) = self.sky(number).and_then(|sky| sky.sun).unwrap_or(REACH_BUILTIN_LIGHT);
            AnalyticalLight { vector, color, directional: true }
        };
        match AnalyticalLightIndex::from_raw(id) {
            AnalyticalLightIndex::None => None,
            AnalyticalLightIndex::Sky(number) => Some(sun(number)),
            AnalyticalLightIndex::Uber { .. } => Some(self.assembly.analytical_light(id).unwrap_or_else(|| sun(id as u8))),
        }
    }

    /// The row of a piece under `id`. `probe`: its own terms; else the lobes are
    /// the BSP's sky's `default dual vmf`, as the tag has them. The light is not
    /// blended toward the lobes as an object's is (0x140B7C990). The rain, which
    /// dims lamps and suns alike there, is the view's.
    fn row(&self, probe: Option<[[f32; 4]; 4]>, id: i32) -> ReachPieceLight {
        let of_the_sky = || self.sky(self.own as u8).and_then(|sky| sky.dual_vmf).unwrap_or(DEFAULT_DUAL_VMF);
        let light = self.light(id);
        ReachPieceLight {
            dual_vmf: probe.unwrap_or_else(of_the_sky),
            direction: light.map_or([0.0, 0.0, 1.0], |light| light.vector),
            color: light.map_or([0.0; 3], |light| light.color),
            directional: light.is_none_or(|light| light.directional),
            gel_sky: gel_sky(id, self.assembly.skies.len()),
        }
    }
}

fn sky_id(number: u8) -> i32 {
    (SKY_ANALYTICAL_LIGHT | u32::from(number)) as i32
}

/// The lights over the indices of one drawn part, in their order.
fn part_runs(part: Range<u32>, piece: &GeometryPiece, lights: &BspLights<'_>) -> Vec<(Range<u32>, i32)> {
    let holds = |start: u32, count: u32| start <= part.start && part.start - start < count;
    let stored = piece.parts.iter().position(|of| holds(of.index_start, of.index_count) && of.flags.subparts_has_uberlights_info);
    let of_the_part = piece.subparts.iter().zip(&piece.subpart_lights).filter(|(subpart, _)| Some(subpart.part_index as usize) == stored);
    let named = of_the_part.map(|(subpart, light)| {
        let end = subpart.index_start.saturating_add(subpart.index_count);
        (subpart.index_start..end, lights.subpart(*light))
    });
    runs(part.clone(), named, lights.own)
}

/// Every index of `part` in one run: under the light of the subpart that has it,
/// else under `own`. Neighbors under one light are one run.
fn runs(part: Range<u32>, subparts: impl Iterator<Item = (Range<u32>, i32)>, own: i32) -> Vec<(Range<u32>, i32)> {
    let mut lit: Vec<_> = subparts.collect();
    lit.sort_by_key(|(range, _)| range.start);
    let mut out: Vec<(Range<u32>, i32)> = Vec::new();
    let mut add = |range: Range<u32>, light: i32| {
        if range.is_empty() {
            return;
        }
        match out.last_mut() {
            Some((last, of)) if *of == light => last.end = range.end,
            _ => out.push((range, light)),
        }
    };
    let mut at = part.start;
    for (range, light) in lit {
        let (start, end) = (range.start.clamp(at, part.end), range.end.clamp(at, part.end));
        add(at..start, own);
        add(start..end, light);
        at = end;
    }
    add(at..part.end, own);
    out
}

/// Consecutive draws under one light, cut where a subpart changes it. An
/// earlier draw stays in front of a nonadjacent draw under that same light.
fn by_light(parts: &[MeshPart], piece: &GeometryPiece, lights: &BspLights<'_>) -> Vec<Vec<(usize, MeshPart)>> {
    let mut groups: Vec<(i32, Vec<(usize, MeshPart)>)> = Vec::new();
    for (number, part) in parts.iter().enumerate() {
        for (range, light) in part_runs(part.index_start..part.index_start + part.index_count, piece, lights) {
            let run = MeshPart { index_start: range.start, index_count: range.end - range.start, ..part.clone() };
            match groups.last_mut() {
                Some((of, runs)) if *of == light => runs.push((number, run)),
                _ => groups.push((light, vec![(number, run)])),
            }
        }
    }
    groups.into_iter().map(|(_, parts)| parts).collect()
}

/// Gives each cluster a row for every light that shines on it, all over the same
/// vertices. An instance has one light for the whole of it.
fn split_by_light(level: &LoadedLevel, assembly: &ReachLevelAssembly, sink: &mut SceneSink, layer: &mut StructureLayer) {
    let base = sink.base;
    let mut metadata: Vec<Box<[StructurePart]>> = (base.mesh..).zip(&sink.scene.meshes)
        .map(|(mesh, entry)| {
            (0..entry.desc.parts.len()).map(|part| {
                layer.origins.part(MeshId(mesh), part).copied().unwrap_or(StructurePart { number: part as u16, bounds: None })
            }).collect()
        }).collect();
    // Only looked up.
    let mut split: HashMap<MeshId, Vec<MeshId>> = HashMap::new();
    for cluster in &mut layer.clusters {
        let lights = BspLights::of(level, assembly, cluster.cluster.bsp);
        for slot in std::mem::take(&mut cluster.parts) {
            cluster.parts.push(slot);
            let at = (slot - base.instance) as usize;
            let (Some(row), Some(origin)) = (sink.scene.instances.get(at).cloned(), layer.origins.instances.get(at).copied()) else { continue };
            let others = match split.entry(row.mesh) {
                Entry::Occupied(known) => known.into_mut(),
                Entry::Vacant(new) => new.insert(split_mesh(level, &lights, sink, &mut layer.origins, &mut metadata, row.mesh)),
            };
            for &mesh in others.iter() {
                cluster.parts.push(sink.instance(Instance { mesh, ..row.clone() }));
                layer.origins.instances.push(origin);
            }
        }
    }
    layer.origins.parts = Arc::new(StructureParts::new(metadata));
}

/// Leaves in `mesh` what its first light shines on. Returns a mesh for each
/// other one.
fn split_mesh(
    level: &LoadedLevel, lights: &BspLights<'_>, sink: &mut SceneSink, origins: &mut SceneOrigins, metadata: &mut Vec<Box<[StructurePart]>>, mesh: MeshId,
) -> Vec<MeshId> {
    let at = (mesh.0 - sink.base.mesh) as usize;
    let (Some(origin), Some(entry)) = (origins.meshes.get(at).copied(), sink.scene.meshes.get_mut(at)) else { return Vec::new() };
    let bsp = level.bsp(origin.bsp);
    let Some(piece) = bsp.and_then(|bsp| matching_piece(bsp.geometry.mesh(usize::from(origin.mesh))?, &entry.desc)) else { return Vec::new() };
    let mut groups = by_light(&entry.desc.parts, piece, lights).into_iter();
    let Some(first) = groups.next().filter(|_| groups.len() > 0) else {
        return Vec::new();
    };
    let source = std::mem::take(&mut metadata[at]);
    let prepare = |runs: Vec<(usize, MeshPart)>| {
        let (parts, origin): (Vec<_>, Vec<_>) = runs.into_iter().map(|(number, part)| (part, source[number])).unzip();
        (parts, origin.into_boxed_slice())
    };
    let (parts, rows) = prepare(first);
    entry.desc.parts = parts;
    metadata[at] = rows;
    let whole = entry.desc.clone();
    groups
        .map(|runs| {
            let (parts, rows) = prepare(runs);
            metadata.push(rows);
            origins.meshes.push(origin);
            sink.mesh(MeshDesc { parts, ..whole.clone() })
        })
        .collect()
}

fn matching_piece<'a>(mesh: &'a blam_tags::render_geometry::GeometryMesh, desc: &MeshDesc) -> Option<&'a GeometryPiece> {
    mesh.pieces.iter().find(|piece| {
        piece.vertices.buffer.id() == desc.vertices.buffer.id()
            && piece.vertices.offset == desc.vertices.offset
            && piece.vertices.len == desc.vertices.len
            && piece.indices.buffer.id() == desc.indices.buffer.id()
            && piece.indices.first == desc.indices.first
            && piece.indices.count == desc.indices.count
    })
}

/// The light of every cluster and instance, by its slot: the rows of a level's
/// [`PieceLights`](crate::render_methods::engine_rows::PieceLights).
/// `scene`: with the structure as its first layer, so that a number of the layer
/// is the scene's.
pub fn reach_piece_lights(cx: &LoadCx<'_>, scene: &Scene, origins: &SceneOrigins) -> Vec<(u32, PieceLight)> {
    let Some(level) = cx.level else { return Vec::new() };
    let Some(assembly) = level.assembly.reach() else { return Vec::new() };
    let mut out = Vec::new();
    for ((slot, row), origin) in (0u32..).zip(&scene.instances).zip(&origins.instances) {
        let light = match *origin {
            InstanceOrigin::Cluster { bsp, .. } => {
                let lights = BspLights::of(level, assembly, bsp);
                let id = mesh_light(level, &lights, scene, origins, row.mesh).unwrap_or(lights.own);
                lights.row(None, id)
            }
            InstanceOrigin::Instance { bsp, index } => {
                let lights = BspLights::of(level, assembly, bsp);
                let record = assembly.bsp(bsp).and_then(|assembly| assembly.lighting.instances.get(usize::from(index)));
                let (probe, id) = match (row.lighting, record) {
                    (InstanceLighting::Probe(_), Some((ReachInstanceLighting::Probe { terms, .. }, id))) => (Some(*terms), *id),
                    (InstanceLighting::PerVertex { .. } | InstanceLighting::PerPixel { .. }, Some((_, id))) => (None, *id),
                    _ => (None, lights.own),
                };
                lights.row(probe, id)
            }
            InstanceOrigin::Layer { .. } => continue,
        };
        out.push((slot, PieceLight::Reach(light)));
    }
    out
}

/// The light on a mesh of a cluster: that of its first part, because
/// [`split_by_light`] left it no other.
fn mesh_light(level: &LoadedLevel, lights: &BspLights<'_>, scene: &Scene, origins: &SceneOrigins, mesh: MeshId) -> Option<i32> {
    let at = mesh.0 as usize;
    let origin = origins.meshes.get(at)?;
    let desc = &scene.meshes.get(at)?.desc;
    let piece = matching_piece(level.bsp(origin.bsp)?.geometry.mesh(usize::from(origin.mesh))?, desc)?;
    let part = desc.parts.first()?;
    let (_, light) = part_runs(part.index_start..part.index_start + part.index_count, piece, lights).into_iter().next()?;
    Some(light)
}

// --------------------------------------------------- the parts of instances

/// An instance's part of this many indices and more lays no depth ahead of the
/// picture (0x14080BF10). A cluster's has no such limit.
const Z_PREPASS_INDICES: u32 = 4000;

/// No material draws this.
const NOTHING: EntryName = EntryName("nothing");

/// A material as one part of an instance wears it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Twin {
    material: MaterialId,
    /// How many sheets lie under the part in its plane.
    layer: u8,
    /// It lays no depth, though its material would.
    without_depth: bool,
}

impl Twin {
    /// `None`: the part wears the material as it is.
    fn of(part: &MeshPart, layer: u8, lays_depth: bool) -> Option<Self> {
        let without_depth = lays_depth && part.index_count >= Z_PREPASS_INDICES;
        (layer > 0 || without_depth).then_some(Self { material: part.material, layer, without_depth })
    }

    fn entry(self, material: &MaterialEntry) -> MaterialEntry {
        let mut dressed = Dressed::new(Arc::clone(&material.passes));
        if self.without_depth {
            dressed.entries = Box::new([(Z_PREPASS, NOTHING)]);
        }
        if self.layer > 0 {
            dressed.state = Some(raised_by(self.layer));
        }
        MaterialEntry { passes: dressed.build(), ..material.clone() }
    }
}

/// Puts the parts of placed instances into the twins they need.
fn dress_instances(cx: &LoadCx<'_>, sink: &mut SceneSink, layer: &mut StructureLayer) -> Result<(), LoadError> {
    let base = sink.base;
    // The drawn meshes of one mesh of the tag differ in light and coordinates
    // alone, so one of them answers for all.
    let mut groups = HashMap::<(BspIndex, u16, BufferId, u32), usize>::new();
    let mut drawn = Vec::<BTreeSet<usize>>::new();
    for (row, origin) in sink.scene.instances.iter().zip(&layer.origins.instances) {
        let at = (row.mesh.0 - base.mesh) as usize;
        if let (InstanceOrigin::Instance { .. }, Some(mesh), Some(entry)) = (origin, layer.origins.meshes.get(at), sink.scene.meshes.get(at)) {
            let indices = &entry.desc.indices;
            let group = *groups.entry((mesh.bsp, mesh.mesh, indices.buffer.id(), indices.first)).or_insert_with(|| {
                drawn.push(BTreeSet::new());
                drawn.len() - 1
            });
            drawn[group].insert(at);
        }
    }
    let lays_depth: Vec<bool> = sink.scene.materials.iter().map(|material| material.passes.pass(Z_PREPASS, VertexKind::Rigid).is_some()).collect();
    let solid = |part: &MeshPart| lays_depth.get((part.material.0 - base.material) as usize).copied().unwrap_or(false);
    let meshes = &sink.scene.meshes;
    let layers = cx.map(&drawn, |drawn| {
        let first = drawn.first().and_then(|at| meshes.get(*at));
        Ok(first.map_or_else(Vec::new, |mesh| part_layers(&mesh.desc, solid)))
    })?;

    // Only looked up; a twin's number comes from the order of the parts.
    let mut twins: HashMap<Twin, MaterialId> = HashMap::new();
    for (at, layers) in drawn.iter().zip(&layers).flat_map(|(drawn, layers)| drawn.iter().map(move |at| (*at, layers))) {
        let Some(mesh) = sink.scene.meshes.get_mut(at) else { continue };
        let mut parts = std::mem::take(&mut mesh.desc.parts);
        for (number, part) in parts.iter_mut().enumerate() {
            let Some(twin) = Twin::of(part, layers.get(number).copied().unwrap_or(0), solid(part)) else { continue };
            part.material = match twins.entry(twin) {
                Entry::Occupied(known) => *known.get(),
                Entry::Vacant(new) => {
                    let of = (part.material.0 - base.material) as usize;
                    let Some(entry) = sink.scene.materials.get(of).map(|material| twin.entry(material)) else { continue };
                    layer.origins.materials.push(layer.origins.materials.get(of).copied().flatten());
                    *new.insert(sink.material(entry))
                }
            };
        }
        if let Some(mesh) = sink.scene.meshes.get_mut(at) {
            mesh.desc.parts = parts;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::render_geometry::GeometryBuffer;

    #[test]
    fn instance_lightmap_coordinates_use_unorm16() {
        let raw = [-1.0f32, 0.5, 1.0, 2.0].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>().into();
        let packed = packed_uvs(&raw, 2).expect("two UV pairs");
        assert_eq!(packed.bytes(), &[0, 0, 255, 127, 255, 255, 255, 255]);
        assert!(packed_uvs(&raw, 1).is_none());
    }

    #[test]
    fn per_pixel_instances_require_coordinates_from_their_own_placement() {
        let lighting = ReachBspLighting {
            per_pixel: Some((TagReference::default(), TagReference::default(), 2.0)),
            instances: vec![(ReachInstanceLighting::PerPixel, 0); 3],
            ..Default::default()
        };
        let coordinates = [vec![0; 16].into(), vec![1; 16].into(), vec![2; 8].into()];
        let BakedLight::PerPixel { uvs: Some(selected), .. } = reach_instance_light(&lighting, &coordinates, 1, 2) else {
            panic!("the second placement has coordinates for both vertices");
        };
        assert!(std::ptr::eq(selected, &coordinates[1]));
        assert!(matches!(reach_instance_light(&lighting, &coordinates, 2, 2), BakedLight::None));
    }

    /// Two suns; sky 1's lobes are its own, sky 0 has none.
    fn two_skies() -> ReachLevelAssembly {
        let sky = |sun, dual_vmf| ReachSkyLighting { dual_vmf, sun: Some((sun, [3.0, 2.0, 1.0])) };
        ReachLevelAssembly { skies: vec![sky([0.0, 0.0, 1.0], None), sky([1.0, 0.0, 0.0], Some([[0.5; 4]; 4]))], ..ReachLevelAssembly::default() }
    }

    /// A material is made from the number in its key alone.
    #[test]
    fn a_place_names_its_light_and_its_bsp() {
        for light in [LightKind::None, LightKind::PerPixel, LightKind::PerVertex, LightKind::Probe] {
            for bsp in [0, 1, 15, 255] {
                let place = StructurePlace { light, bsp };
                assert_eq!(StructurePlace::from_number(place.number()), place);
            }
        }
    }

    /// The shader reads probe `vertex - offset`: vertex 40 of a mesh whose light
    /// starts at vertex 40 of its block reads the block's first probe.
    #[test]
    fn the_light_of_a_vertex_counts_from_its_blocks_start() {
        let data = GeometryBuffer::from(vec![0u8; 4]);
        let light = ReachVertexLight { data, starts: [0, 100, 100, 160].into(), hdr_scales: [1.0, 1.0, 2.0].into() };
        let probe = |block: usize, stored: i32, vertex: i32| match vertex_light(3, &light, block, stored) {
            Some(InstanceLighting::PerVertex { bsp: 3, offset, scale }) => Some((vertex - offset as i32, scale)),
            _ => None,
        };
        assert_eq!(probe(0, 40, 40), Some((0, 1.0)));
        assert_eq!(probe(2, 0, 0), Some((100, 2.0)));
        assert_eq!(probe(2, 40, 45), Some((105, 2.0)));
        assert_eq!(probe(1, 0, 0), None, "a block without light");
        assert_eq!(probe(3, 0, 0), None, "no such block");
    }

    #[test]
    fn every_index_of_a_part_is_under_one_light() {
        let cut = |subparts: &[(Range<u32>, i32)]| runs(10..100, subparts.iter().cloned(), 7);
        assert_eq!(cut(&[]), [(10..100, 7)]);
        assert_eq!(cut(&[(10..40, 1), (40..70, 1), (70..100, 2)]), [(10..70, 1), (70..100, 2)]);
        assert_eq!(cut(&[(40..70, 1)]), [(10..40, 7), (40..70, 1), (70..100, 7)]);
        assert_eq!(cut(&[(70..200, 2), (0..40, 1)]), [(10..40, 1), (40..70, 7), (70..100, 2)], "in any order, cut to the part");
        assert_eq!(cut(&[(10..60, 1), (30..80, 2)]), [(10..60, 1), (60..80, 2), (80..100, 7)], "the first of two");
        assert_eq!(cut(&[(200..300, 1), (0..5, 2)]), [(10..100, 7)], "of another part");
    }

    /// No light is sky 0, and "no sky" is sky `255 % count`.
    #[test]
    fn a_subparts_light_is_read_as_the_game_reads_it() {
        let assembly = two_skies();
        let lights = BspLights { assembly: &assembly, own: sky_id(1) };
        assert_eq!(lights.subpart(0), sky_id(0));
        assert_eq!(lights.subpart(-1), sky_id(1));
        assert_eq!(lights.subpart(sky_id(4)), sky_id(0));
        let lamp = 0xFF00_0005_u32 as i32;
        assert_eq!(lights.subpart(lamp), lamp);
        let missing = lights.light(lamp).map(|light| light.vector);
        assert_eq!(missing, Some([1.0, 0.0, 0.0]), "a lamp that is not there: sky 5 % 2");
        let none = ReachLevelAssembly::default();
        let lights = BspLights { assembly: &none, own: sky_id(0) };
        assert_eq!(lights.light(lights.own).map(|light| (light.vector, light.color)), Some(REACH_BUILTIN_LIGHT));
    }

    /// The sky's light and lobes as they are; id 0 leaves the probe alone.
    #[test]
    fn a_piece_takes_its_skys_sun_unblended() {
        let assembly = two_skies();
        let lights = BspLights { assembly: &assembly, own: sky_id(1) };
        let row = lights.row(None, lights.own);
        assert_eq!((row.direction, row.color, row.directional), ([1.0, 0.0, 0.0], [3.0, 2.0, 1.0], true));
        assert_eq!((row.dual_vmf, row.gel_sky), ([[0.5; 4]; 4], Some(1)));
        let other = lights.row(Some([[0.25; 4]; 4]), 0);
        assert_eq!((other.dual_vmf, other.color, other.gel_sky), ([[0.25; 4]; 4], [0.0; 3], None));
        let first = BspLights { assembly: &assembly, own: sky_id(0) };
        assert_eq!(first.row(None, first.own).dual_vmf, DEFAULT_DUAL_VMF, "a sky without lobes");
    }

    /// Only what lays depth is told not to, and only from 4,000 indices on.
    #[test]
    fn a_large_part_of_an_instance_lays_no_depth() {
        let twin = |indices, layer, lays_depth| Twin::of(&MeshPart::new(0, indices, MaterialId(3)), layer, lays_depth);
        assert_eq!(twin(3999, 0, true), None);
        assert_eq!(twin(4000, 0, true), Some(Twin { material: MaterialId(3), layer: 0, without_depth: true }));
        assert_eq!(twin(4000, 0, false), None);
        assert_eq!(twin(30, 2, true), Some(Twin { material: MaterialId(3), layer: 2, without_depth: false }));
    }
}
