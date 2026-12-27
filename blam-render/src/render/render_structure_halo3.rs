//! Which parts of a cluster's mesh Halo 3 and ODST draw. The walk reaches a
//! cluster through volumes (portals seen through portals), and a cluster seen
//! through a doorway draws only what the doorway shows: the mesh's tag has a
//! tree over the boxes of its parts, which is asked with each volume. Placed
//! instances are never narrowed by it.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use blam_sim::geometry::geometry_definitions::GeometrySource;
use blam_sim::render::lighting_interface::lightmap_probes;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::scenario::scenario_lightmap::{BakedLight, LightmapBsp, ScenarioLightmapInfo, scenario_lightmap_read};
use blam_sim::scenario::scenario_zone_state::{Level, LoadedBsp, LoadedLevel};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_instance_group_visibility_reach::{MoppCode, MoppHits, MoppVariant, mopp_query_planes};
use blam_sim::tag_files::Tags;
use blam_sim::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_sim::visibility::visibility_projections_and_volumes::VisibilityVolume;
use blam_tags::game::GameId;
use blam_tags::{TagLoadError, TagReferenceAt, TagStruct};
use blam_tags::render_geometry::{LevelVertexLayout, VertexStream};
use blam_tags::render_method::GlobalRenderMethodFlags;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_mesh::{PartKind, StreamDesc, layout_id_with};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene::Scene;
use crate::render::render_structure::{InstanceOrigin, LightKind, SceneOrigins, StructureCluster, StructureMaterialRequest, StructurePiece, StructureRules};
use crate::render::render_surface_library::SurfaceKey;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_visibility::VisibleLevel;
use crate::render_methods::engine_rows::PieceLight;
use crate::render_methods::gen3_entries::{EntrySpec, HALO3_STRUCTURE, ODST_STRUCTURE};
use crate::render_methods::gen3_material::{Gen3Material, unmade};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, Unmade, made_or_stand_in};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{MaterialEntry, VertexKind};

#[derive(Debug, Clone, Copy)]
pub struct Halo3StructureRules {
    pub odst: bool,
}

impl StructureRules for Halo3StructureRules {
    fn request(&self, request: &StructureMaterialRequest<'_>) -> Option<SurfaceKey> {
        const WATER: u32 = u32::from_be_bytes(*b"rmw ");
        if request.shader.group == Some(WATER) {
            return None;
        }
        let light = match request.light {
            LightKind::None => 0,
            LightKind::PerPixel => 1,
            LightKind::PerVertex => 2,
            LightKind::Probe => 3,
        };
        let wide = request.halo3_stream == Some(VertexStream::Halo3LightWide);
        let transfer = match request.halo3_prt {
            PrtKind::Ambient if request.light == LightKind::Probe => 1,
            PrtKind::Linear if request.light == LightKind::Probe => 2,
            PrtKind::Quadratic if request.light == LightKind::Probe => 3,
            PrtKind::None | PrtKind::Halo2 | PrtKind::Ambient | PrtKind::Linear | PrtKind::Quadratic => 0,
        };
        Some(SurfaceKey {
            shader: None,
            at: MethodPlace::Tag,
            place: light | (u32::from(wide) << 2) | (transfer << 3) | (u32::from(request.bsp) << 8),
        })
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, inputs: SurfaceInputs) -> Option<MaterialEntry> {
        let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
        let shader = surface_shader(cx.tags, slot);
        let light = match key.place & 3 {
            1 => LightKind::PerPixel,
            2 => LightKind::PerVertex,
            3 => LightKind::Probe,
            _ => LightKind::None,
        };
        let transfer = match (key.place >> 3) & 3 {
            1 => PrtKind::Ambient,
            2 => PrtKind::Linear,
            3 => PrtKind::Quadratic,
            _ => PrtKind::None,
        };
        let entries = structure_entries(self.odst, key.place & 4 != 0);
        // A shader we fail to make draws its group's stand-in, as the game
        // draws one it can't load.
        made_or_stand_in(cx, key.shader.as_ref(), &shader, |shader| {
            let wants_scope_camera = match shader {
                SurfaceShader::Method(form) => form.method.flags.contains(GlobalRenderMethodFlags::CalculateZCamera),
                SurfaceShader::Failed { .. } => return Err(Unmade::Nothing),
                SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) => false,
            };
            let passes = unmade(cx, Gen3Material::new(cx, shader, entries, light, transfer, inputs.clone()))?;
            let origin = key.shader.clone().map(|shader| MaterialOrigin { shader, place: key.at.clone() });
            Ok(MaterialEntry { passes, origin, wants_scope_camera })
        })
    }

    fn streams(&self, piece: &StructurePiece<'_>) -> Vec<StreamDesc> {
        match piece.light {
            BakedLight::PerPixel { uvs, .. } => {
                let uvs = uvs.or_else(|| piece.geometry.stream(VertexStream::LightmapUv));
                vec![StreamDesc::of(VertexStream::LightmapUv, uvs.cloned())]
            }
            BakedLight::PerVertex { .. } => piece.halo3_light.iter()
                .map(|(kind, data)| StreamDesc::of(*kind, Some(data.clone()))).collect(),
            BakedLight::None => Vec::new(),
            BakedLight::Probe { .. } => {
                let transfer = match piece.halo3_prt {
                    PrtKind::Ambient => VertexStream::PrtAmbient,
                    PrtKind::Linear => VertexStream::PrtLinear,
                    PrtKind::Quadratic => VertexStream::PrtQuadratic,
                    PrtKind::None | PrtKind::Halo2 => return Vec::new(),
                };
                vec![StreamDesc::of(transfer, piece.geometry.stream(transfer).cloned())]
            }
        }
    }

    fn lighting(&self, piece: &StructurePiece<'_>) -> InstanceLighting {
        let bsp = piece.bsp;
        match piece.light {
            BakedLight::None => InstanceLighting::None,
            BakedLight::PerPixel { page, .. } => InstanceLighting::PerPixel { bsp, page },
            BakedLight::PerVertex { .. } => InstanceLighting::PerVertex { bsp, offset: 0, scale: 1.0 },
            BakedLight::Probe { probe } => InstanceLighting::Probe(probe),
        }
    }

    fn part_kind(&self, piece: &StructurePiece<'_>, material: &MaterialEntry) -> PartKind {
        let vertex = if piece.instance.is_some() { VertexKind::Rigid } else { VertexKind::World };
        if material.passes.pass(TRANSPARENT_ENTRY, vertex).is_some() { PartKind::Transparent } else { PartKind::Opaque }
    }
}

/// Wide streams have the same shader inputs and values but a different GPU
/// declaration; all passes of the piece must name that declaration.
fn structure_entries(odst: bool, wide: bool) -> &'static [EntrySpec] {
    static HALO3_WIDE: OnceLock<Box<[EntrySpec]>> = OnceLock::new();
    static ODST_WIDE: OnceLock<Box<[EntrySpec]>> = OnceLock::new();
    let (entries, wide_entries) = if odst { (ODST_STRUCTURE, &ODST_WIDE) } else { (HALO3_STRUCTURE, &HALO3_WIDE) };
    if !wide {
        return entries;
    }
    wide_entries.get_or_init(|| {
        let vertices = VertexLayout::of(LevelVertexLayout::World);
        let stream = StreamDesc::of(VertexStream::Halo3LightWide, None);
        let layout = layout_id_with(&vertices, [&stream]);
        entries.iter().map(|entry| EntrySpec { layout, ..*entry }).collect()
    })
}

/// Single probes are local to the BSP that holds their instance record.
pub fn halo3_piece_lights(level: &LoadedLevel, scene: &Scene, origins: &SceneOrigins) -> Vec<(u32, PieceLight)> {
    let probes: HashMap<_, _> = level.bsps.iter().filter_map(|bsp| Some((bsp.index, lightmap_probes(bsp.lightmap.as_deref()?)))).collect();
    (0u32..).zip(&scene.instances).zip(&origins.instances).filter_map(|((slot, row), origin)| {
        let InstanceOrigin::Instance { bsp, index } = *origin else { return None };
        if !matches!(row.lighting, InstanceLighting::Probe(_)) {
            return None;
        }
        let probe = level.bsp(bsp)?.lightmap.as_ref()?.instances.get(usize::from(index))?.probe_block?;
        Some((slot, PieceLight::Halo3(*probes.get(&bsp)?.get(usize::from(probe))?)))
    }).collect()
}

/// Halo 3 and ODST: the parts of a cluster's mesh that the walk's volumes reach
/// (`0x180251A40`, ODST `0x140832870`). Placed instances are never narrowed.
pub struct ClusterParts {
    clusters: HashMap<ClusterReference, Cluster>,
}

struct Cluster {
    trees: Arc<ClusterPartTrees>,
    mesh: usize,
    /// Each scene slot that draws a share of the cluster, with the tag part of
    /// each part of its mesh.
    slots: Vec<(u32, Box<[u16]>)>,
}

impl ClusterParts {
    /// `parts_of` gives the tag part of each drawn part of a cluster's slot.
    /// `None`: another game, or no cluster has a tree.
    pub fn build(cx: &LoadCx<'_>, clusters: &[StructureCluster], parts_of: impl Fn(u32) -> Box<[u16]>) -> Option<Self> {
        match cx.game? {
            GameId::Halo3 | GameId::Halo3Odst => {}
            GameId::HaloCe
            | GameId::Halo2
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => return None,
        }
        let level = cx.level?;
        let lightmaps = level.scenario.settings.lightmap.as_ref().and_then(|tag| cx.tags.noted(cx.tags.tag(tag)));
        let lightmaps = lightmaps.map(|tag| scenario_lightmap_read(&tag, level.scenario.game)).unwrap_or_default();
        let trees = level.bsps.iter().map(|bsp| (bsp.index, drawn_trees(cx.tags, level, bsp, &lightmaps)));
        let trees: HashMap<_, _> = trees.collect();
        let cluster = |cluster: &StructureCluster| {
            let at = cluster.cluster;
            let trees = trees.get(&at.bsp)?.clone()?;
            let mesh = usize::from(level.bsp(at.bsp)?.structure.clusters.get(usize::from(at.cluster))?.mesh?);
            let count = trees.meshes.get(mesh)?.as_ref()?.order.len();
            let slots: Vec<_> = cluster.parts.iter().map(|&slot| (slot, parts_of(slot))).collect();
            // A tree over other parts than those drawn names the wrong ones.
            let fits = slots.iter().flat_map(|(_, parts)| parts.iter()).all(|part| usize::from(*part) < count);
            fits.then_some((at, Cluster { trees, mesh, slots }))
        };
        let clusters: HashMap<_, _> = clusters.iter().filter_map(cluster).collect();
        (!clusters.is_empty()).then_some(Self { clusters })
    }

    /// In `GameFrame::visible`, right after the walk: writes the parts of partly
    /// seen clusters into `visible.set.parts`. A cluster without volumes or with
    /// a damaged tree stays whole, and so does everything where nothing was
    /// walked.
    pub fn narrow(&self, visible: &mut VisibleLevel) {
        let Some(walk) = visible.walk.clone() else { return };
        let mut narrowed = Vec::new();
        for reached in &walk.region.clusters {
            let Some(cluster) = self.clusters.get(&reached.cluster) else { continue };
            let volumes = walk.region.cluster_volumes(reached);
            let tree = cluster.trees.meshes.get(cluster.mesh).and_then(Option::as_ref);
            let Some(seen) = tree.and_then(|tree| tree.visible_parts(volumes)) else { continue };
            for (slot, parts) in &cluster.slots {
                let before = visible.set.parts_of(*slot);
                let mut overrides = before.map(|parts| parts.iter().copied());
                let mut all = (0u16..=u16::MAX).take(parts.len());
                let drawn = std::iter::from_fn(|| match &mut overrides {
                    Some(overrides) => overrides.next(),
                    None => all.next(),
                }).filter(|&row| {
                    parts.get(usize::from(row)).and_then(|&part| seen.get(usize::from(part))).is_none_or(|seen| *seen)
                }).collect::<Vec<_>>();
                if drawn.len() < before.map_or(parts.len(), |parts| parts.len()) {
                    narrowed.push((*slot, Arc::<[u16]>::from(drawn)));
                }
            }
        }
        for (slot, parts) in narrowed {
            match visible.set.parts.binary_search_by_key(&slot, |(slot, _)| *slot) {
                Ok(at) => visible.set.parts[at].1 = parts,
                Err(at) => visible.set.parts.insert(at, (slot, parts)),
            }
        }
    }
}

/// The trees over the meshes that `bsp` draws, from the tag they are drawn from.
fn drawn_trees(tags: &Tags, level: &Level, bsp: &LoadedBsp, lightmaps: &ScenarioLightmapInfo) -> Option<Arc<ClusterPartTrees>> {
    let index = usize::from(bsp.index);
    let trees = match bsp.geometry.source {
        GeometrySource::Structure => tags.runtime::<ClusterPartTrees>(level.scenario.bsps.get(index)?.structure.as_ref()?, &()),
        GeometrySource::LightmapCopy | GeometrySource::PerVertexSet => {
            // The level chose the BSP's lightmap by a rule of its own. The
            // reference whose form it holds is the one it took, and that is
            // nearly always the BSP's own in one of the two lists.
            let taken = bsp.lightmap.as_ref()?;
            let lists = [&lightmaps.per_pixel, &lightmaps.per_vertex];
            let own = lists.into_iter().filter_map(|list| list.get(index)?.as_ref());
            let all = lists.into_iter().flatten().flatten();
            let is_it = |tag: &&TagReference| tags.runtime::<LightmapBsp>(*tag, &()).is_ok_and(|form| Arc::ptr_eq(&form, taken));
            tags.runtime::<ClusterPartTrees>(own.chain(all).find(is_it)?, &())
        }
    };
    tags.noted(trees)
}

/// `per mesh mopp` of the tag whose meshes are drawn (`LevelGeometry::source`:
/// `render geometry` of the `sbsp`, `imported geometry` of the `Lbsp`): second
/// code, `mopp reorder table`. By mesh; `None`: no usable tree.
pub struct ClusterPartTrees {
    meshes: Box<[Option<PartMopp>]>,
}

impl RuntimeTag for ClusterPartTrees {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own_skim()?;
        Ok(Self { meshes: read_trees(&tag.root()) })
    }

    fn heap_bytes(&self) -> usize {
        let of_tree = |tree: &PartMopp| tree.code.data.len() + size_of::<usize>() * (tree.order.len() + tree.reorder.len());
        size_of_val(&*self.meshes) + self.meshes.iter().flatten().map(of_tree).sum::<usize>()
    }
}

fn read_trees(root: &TagStruct<'_>) -> Box<[Option<PartMopp>]> {
    let geometry = ["imported geometry", "render geometry"].into_iter().find_map(|name| root.field(name)?.as_struct());
    let Some(geometry) = geometry else { return Box::default() };
    let block = |name: &str| geometry.field(name)?.as_block();
    let (Some(trees), Some(meshes)) = (block("per mesh mopp"), block("meshes")) else { return Box::default() };
    let tree = |mesh: usize| {
        let row = meshes.element(mesh)?;
        let count = |name: &str| row.field(name).and_then(|field| field.as_block()).map_or(0, |block| block.len());
        PartMopp::read(&trees.element(mesh)?, count("parts"), count("subparts"))
    };
    (0..meshes.len()).map(tree).collect()
}

/// The tree over the parts of one mesh.
struct PartMopp {
    code: MoppCode,
    /// The parts in the order of the tree's leaves, and the place of each part
    /// in it.
    order: Vec<usize>,
    reorder: Vec<usize>,
}

impl PartMopp {
    fn read(row: &TagStruct<'_>, part_count: usize, subpart_count: usize) -> Option<Self> {
        if part_count == 0 || subpart_count == 0 {
            return None;
        }
        let table = row.field("mopp reorder table")?.as_block()?;
        let start = 2 * subpart_count;
        let map = |start| {
            (start..start + part_count).map(|i| usize::try_from(table.element(i)?.read_int_any("index")?).ok()).collect::<Option<Vec<_>>>()
        };
        let order = map(start)?;
        let reorder = map(start + part_count)?;
        if order.iter().enumerate().any(|(index, &part)| reorder.get(part) != Some(&index)) {
            return None;
        }
        let code = second_code(row.field("mopp code")?.as_data()?)?;

        // A loose tag may contain unsupported bytecode or a stale/partial
        // part tree. Enumerate a fully contained tree once and only narrow
        // rendering if every original part has a terminal.
        let mut hits = MoppHits::default();
        mopp_query_planes(&code, &[[0.0, 0.0, 0.0, 1.0]], MoppVariant::Flat, &mut hits).ok()?;
        let mut ids = hits.whole;
        ids.extend(hits.partial);
        ids.sort_unstable();
        if !ids.into_iter().eq(0..u32::try_from(part_count).ok()?) {
            return None;
        }
        Some(Self { code, order, reorder })
    }

    /// By tag part: whether one of `volumes` reaches it. `None`: nothing to ask
    /// with, or the tree does not answer.
    fn visible_parts(&self, volumes: &[VisibilityVolume]) -> Option<Vec<bool>> {
        if volumes.is_empty() {
            return None;
        }
        let mut hits = MoppHits::default();
        for volume in volumes {
            let planes = volume.planes.map(|plane| [plane.i, plane.j, plane.k, plane.d]);
            if !planes.iter().flatten().all(|value| value.is_finite()) {
                return None;
            }
            mopp_query_planes(&self.code, &planes, MoppVariant::Ranges, &mut hits).ok()?;
        }
        let mut visible = vec![false; self.order.len()];
        // MCC 0x180251A40 (ODST tag_test 0x140832870): ranges are endpoints in
        // tree order; partial keys are direct part IDs.
        for [first, last] in hits.ranges {
            let first = *self.reorder.get(first as u16 as usize)?;
            let last = *self.reorder.get(last as u16 as usize)?;
            for &part in self.order.get(first..=last)? {
                *visible.get_mut(part)? = true;
            }
        }
        for part in hits.partial {
            *visible.get_mut(part as usize)? = true;
        }
        Some(visible)
    }
}

/// MCC `0x180251BB4`: a 48-byte `hkMoppCode` header, then bytecode,
/// with the next header starting on a 16-byte boundary. The header's
/// offset/scale and byte count are stored little-endian in MCC loose tags.
fn second_code(data: &[u8]) -> Option<MoppCode> {
    const HEADER_BYTES: usize = 48;
    fn word(data: &[u8], at: usize) -> Option<u32> {
        Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
    }
    if word(data, 4)? & 0xffff != HEADER_BYTES as u32 {
        return None;
    }
    let first_end = HEADER_BYTES.checked_add(word(data, 40)? as usize)?;
    let second_at = first_end.checked_add(15)? & !15;
    let second = data.get(second_at..)?;
    if word(second, 4)? & 0xffff != HEADER_BYTES as u32 {
        return None;
    }
    let bytes = word(second, 40)? as usize;
    let offset = [f32::from_bits(word(second, 16)?), f32::from_bits(word(second, 20)?), f32::from_bits(word(second, 24)?)];
    let scale = f32::from_bits(word(second, 28)?);
    if bytes == 0 || !offset.iter().all(|v| v.is_finite()) || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    Some(MoppCode { offset, scale, data: second.get(HEADER_BYTES..HEADER_BYTES.checked_add(bytes)?)?.to_vec() })
}

#[cfg(test)]
mod tests {
    use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
    use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
    use blam_tags::math::{RealPlane3d, RealPoint3d, RealVector3d};

    use super::*;
    use crate::render::render_visibility::Walk;

    /// A volume that `plane` alone bounds.
    fn beyond([i, j, k, d]: [f32; 4]) -> VisibilityVolume {
        VisibilityVolume { planes: [RealPlane3d { i, j, k, d }; 6], ..VisibilityVolume::default() }
    }

    #[test]
    fn wide_light_passes_bind_the_wide_vertex_layout() {
        use crate::render_methods::gen3_entries::mesh_layout;
        let vertex = VertexLayout::of(LevelVertexLayout::World);
        let expected = layout_id_with(&vertex, [&StreamDesc::of(VertexStream::Halo3LightWide, None)]);
        for odst in [false, true] {
            let normal = structure_entries(odst, false);
            let wide = structure_entries(odst, true);
            assert_eq!(normal.len(), wide.len());
            for (normal, wide) in normal.iter().zip(wide) {
                assert_eq!(normal.entry, wide.entry);
                assert_eq!(normal.vertex, wide.vertex);
                assert_ne!(mesh_layout(normal.layout, LightKind::PerVertex, PrtKind::None), expected);
                assert_eq!(mesh_layout(wide.layout, LightKind::PerVertex, PrtKind::None), expected);
            }
        }
    }

    #[test]
    fn halo3_second_mopp_is_aligned_and_little_endian() {
        let mut blob = [0u8; 128];
        // The first 5-byte code occupies 64 padded bytes. Only the second
        // header's scale and offsets belong to the cluster part tree.
        blob[4..8].copy_from_slice(&0x0080_0030u32.to_le_bytes());
        blob[40..44].copy_from_slice(&5u32.to_le_bytes());
        blob[64 + 4..64 + 8].copy_from_slice(&0x0080_0030u32.to_le_bytes());
        for (offset, value) in [(16, -40.0f32), (20, 60.0), (24, -80.0), (28, 65536.0)] {
            blob[64 + offset..68 + offset].copy_from_slice(&value.to_le_bytes());
        }
        blob[104..108].copy_from_slice(&3u32.to_le_bytes());
        blob[112..115].copy_from_slice(&[0x30, 0x31, 0x32]);
        let code = second_code(&blob).unwrap();
        assert_eq!(code.offset, [-40.0, 60.0, -80.0]);
        assert_eq!(code.scale, 65536.0);
        assert_eq!(code.data, [0x30, 0x31, 0x32]);
        assert!(second_code(&blob[..64]).is_none());
        assert!(second_code(&blob[..114]).is_none());
    }

    fn four_parts() -> PartMopp {
        // Split at x=128, then 64/192. The tree orders tag parts 2, 0, 3, 1.
        PartMopp {
            code: MoppCode {
                offset: [0.0; 3],
                scale: 65_536.0,
                data: vec![16, 128, 128, 6, 16, 64, 64, 1, 50, 48, 16, 192, 192, 1, 51, 49],
            },
            order: vec![2, 0, 3, 1],
            reorder: vec![1, 3, 0, 2],
        }
    }

    /// A view that reached cluster 0 through `volumes`.
    fn seen_through(volumes: Vec<VisibilityVolume>) -> VisibleLevel {
        let cluster = ClusterReference { bsp: 0, cluster: 0 };
        let clusters = vec![VisibleCluster { cluster, first_volume: 0, volume_count: volumes.len() as u16 }];
        let projection = VisibilityProjection {
            position: RealPoint3d::default(),
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0; 2],
            z_near: 0.1,
            z_far: None,
        };
        let walk = Walk { region: VisibilityRegion { clusters, volumes, overflowed: false }, projection, far: None, roots: Vec::new(), casters: Vec::new(), listed: Vec::new() };
        VisibleLevel { walk: Some(Arc::new(walk)), ..VisibleLevel::default() }
    }

    #[test]
    fn halo3_cluster_parts_union_ranges_and_partial_hits() {
        // The first volume admits tag parts 2 (whole) and 0 (partial); the
        // second admits 1 (partial). Tag part 2 is not a drawn part.
        let volumes = vec![beyond([1.0, 0.0, 0.0, 100.0]), beyond([-1.0, 0.0, 0.0, -220.0])];
        let tree = four_parts();
        assert_eq!(tree.visible_parts(&volumes).unwrap(), [true, true, true, false]);
        assert_eq!(tree.visible_parts(&volumes[..1]).unwrap(), [true, false, true, false]);
        assert!(tree.visible_parts(&[]).is_none(), "without a volume there is nothing to ask");

        let trees = Arc::new(ClusterPartTrees { meshes: Box::new([Some(tree)]) });
        let slots: Vec<(u32, Box<[u16]>)> = vec![(7, Box::new([0, 1, 3])), (4, Box::new([0, 1]))];
        let cluster = Cluster { trees, mesh: 0, slots };
        let parts = ClusterParts { clusters: HashMap::from([(ClusterReference { bsp: 0, cluster: 0 }, cluster)]) };
        let narrowed = |mut visible: VisibleLevel| {
            parts.narrow(&mut visible);
            visible.set.parts.iter().map(|(slot, parts)| (*slot, parts.to_vec())).collect::<Vec<_>>()
        };
        assert_eq!(narrowed(seen_through(volumes.clone())), [(7, vec![0, 1])], "slot 4 is seen whole");
        assert_eq!(narrowed(seen_through(volumes[..1].to_vec())), [(4, vec![0]), (7, vec![0])], "in slot order");
        assert!(narrowed(seen_through(Vec::new())).is_empty());
        assert!(narrowed(VisibleLevel::default()).is_empty(), "nothing was walked");
    }

    #[test]
    fn kit_halo3_and_odst_imported_geometry_contains_cluster_part_mopps() {
        for (game, path, mesh, part_count, code_bytes) in [
            (GameId::Halo3, r"levels\multi\s3d_avalanche\s3d_avalanche", 318, 3, 35),
            (GameId::Halo3Odst, r"levels\atlas\sc110\sc110_000", 57, 6, 53),
        ] {
            let Some(kit) = blam_sim::tag_files::test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let trees = tags.runtime::<ClusterPartTrees>((b"Lbsp", path), &()).expect("stock lightmap BSP data");
            let tree = trees.meshes[mesh].as_ref().expect("stock cluster part MOPP");
            assert_eq!((tree.order.len(), tree.code.data.len()), (part_count, code_bytes), "{game:?}");
            assert_eq!(tree.visible_parts(&[beyond([0.0, 0.0, 0.0, 1.0])]).unwrap(), vec![true; part_count], "{game:?}");
            assert_eq!(tree.visible_parts(&[beyond([0.0, 0.0, 0.0, -1.0])]).unwrap(), vec![false; part_count], "{game:?}");
        }
    }
}
