//! A structure BSP's metadata: clusters, instances and their definitions,
//! materials, leaves and markers (Ares `structures/structures.cpp`). Decoded
//! per block; geometry is read by `geometry::geometry_definitions`. Halo 3
//! onward; Halo CE and Halo 2 in their own files. Owned by package E-B.
//!
//! Metadata blocks (clusters, render-geometry mesh records, instances,
//! materials, markers, environment objects) decode through the generated
//! types, one block at a time ([`decode_block`]). Blocks whose elements hold
//! bulk data are read field by field instead: instance definitions carry
//! their collision BSP (package E-C reads it through `collision_codec`), and
//! leaves are two bytes each (Halo 2 BSPs reach 274 clusters), tens of thousands of them.

use blam_tags::game::GameId;
use blam_tags::math::{RealBounds, RealMatrix4x3, RealPoint3d, RealQuaternion, RealRgbColor};
use blam_tags::render_model::{MeshVertexType, PrtVertexType};
use blam_tags::typed_enums::SchemaEnum;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::geometry::geometry_definitions::Mesh as MeshRecord;
use blam_tags_definitions::geometry::geometry_definitions_new::GeometryMaterial;
use blam_tags_definitions::runtime::{FlagStorage, TagFlags, TagOptionList, TagReference, TypedTagBlock};
use blam_tags_definitions::structures::instanced_geometry_definitions::StructureInstancedGeometryInstance;
use blam_tags_definitions::structures::structure_bsp_definitions::{
    StructureCluster, StructureEnvironmentObject, StructureEnvironmentObjectPaletteEntry, StructureMarker as MarkerRecord,
};

use crate::scenario::scenario_constants::BspIndex;
use crate::tag_files::{TagLoadError, TagRef, decode_block};

/// A structure BSP's metadata, owned and `Send`.
#[derive(Debug, Clone)]
pub struct StructureBspModel {
    pub game: GameId,
    pub import_checksum: u32,
    /// Mesh, portal indices, sky index, stored atmosphere, camera fx and
    /// weather, flags, instance buckets, decorator groups, seam indices.
    pub clusters: Vec<StructureClusterInfo>,
    /// Definition, transform and scale, flags, lightmapping policy, lightmap
    /// texcoord block, cubemap index, world sphere, fade pixels, name.
    pub instances: Vec<InstanceInfo>,
    /// Mesh, compression index, bounds.
    pub definitions: Vec<InstanceDefinitionInfo>,
    pub materials: Vec<TagRef>,
    /// Leaf to cluster; [`NO_CLUSTER`] for a leaf in none (or past 254).
    pub leaves: Vec<u16>,
    pub markers: Vec<StructureMarker>,
    pub environment_objects: Vec<EnvironmentObject>,
    pub water: Vec<WaterPartRef>,
    /// The structure's own render-geometry mesh records (no vertices): vertex
    /// and PRT type, flags, lighting policy and part count, by mesh index.
    /// Halo CE and Halo 2 fill one per cluster and instance definition.
    pub meshes: Vec<MeshInfo>,
    /// The structure's render-geometry `compression info` count (Halo 4's
    /// lightmap validity compares it, 1-h4 §3.2 check 5).
    pub compression_info_count: u32,
    /// Halo 4 `Instance Geometry Tag Instance Count` (sbsp +680), written by
    /// the prefab merge (1-h4 §3.2 check 4); `None` where the game has no
    /// such field.
    pub instance_geometry_tag_instance_count: Option<i32>,
    /// Halo 4 `external references` (prefab bodies to merge, 1-h4 §10.2).
    /// The merge is the Phase 5 extension point
    /// (`scenario::structure_meta_halo4`); until it runs, a Halo 4 BSP with
    /// any is read without them.
    pub external_reference_count: u32,
    /// The scenario BSP index this structure was loaded as. The readers know
    /// only the tag, so they leave it `None`; the level loader sets it. Tool
    /// picks a BSP's `scenario cluster data` element by this index
    /// (`structure_bsp_build_cluster_data_from_scenario` `0x140938200`).
    pub bsp_index: Option<BspIndex>,
    /// Halo 2 `water definitions`: only element 0 is drawn, and only when
    /// its `fov` is non-zero (`render_water` M `0x6B77A0`, 1-h2 §8). Empty
    /// for the other games, whose water is cluster parts ([`Self::water`]).
    pub water_definitions: Vec<WaterDefinition>,
}

/// A Halo 2 water definition. Its surface is a grid the game builds around
/// the camera at run time (water mesh update M `0x6B84F0`): the `section`
/// block is empty in every kit tag read, so none of it is geometry here.
/// When a tag does hold a section, it is read as a mesh after the clusters'
/// and definitions' ones and its parts are listed in
/// [`StructureBspModel::water`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaterDefinition {
    pub shader: Option<TagRef>,
    /// The section's mesh, when the tag holds one.
    pub mesh: Option<u16>,
    /// `fov`: zero turns the water off.
    pub fov: f32,
    /// The plane the sky-only reflection mirrors about (`z = height`).
    pub height: f32,
    pub horizon_color: RealRgbColor,
    pub sun_spot_color: RealRgbColor,
    pub reflection_tint: RealRgbColor,
    pub refraction_tint: RealRgbColor,
    pub sun_specular_power: f32,
    pub reflection_bump_scale: f32,
    pub refraction_bump_scale: f32,
    pub fresnel_scale: f32,
    pub fog_near: f32,
    pub fog_far: f32,
}

impl WaterDefinition {
    /// Whether the game draws the definition at `index`: element 0, with a
    /// non-zero `fov`.
    pub fn drawn(&self, index: usize) -> bool {
        index == 0 && self.fov != 0.0
    }
}

/// [`StructureBspModel::leaves`]' value for a leaf with no cluster.
pub const NO_CLUSTER: u16 = u16::MAX;

/// One cluster.
#[derive(Debug, Clone, Default)]
pub struct StructureClusterInfo {
    /// `mesh index` into the render geometry; `None` when NONE. Halo CE and
    /// Halo 2 meshes are one per cluster, so theirs is the cluster index.
    pub mesh: Option<u16>,
    /// Indices into the structure's `cluster portals`.
    pub portals: Vec<u16>,
    /// `scenario sky index` (Halo 2: `scenario sky index`; Halo CE: `sky`).
    pub sky: Option<i16>,
    /// Halo 2's `scenario visible sky index`.
    pub visible_sky: Option<i16>,
    /// Stored `atmosphere index` (−1 in every loose gen3 kit sbsp, 1-h3 §2.7;
    /// rebuilt by Phase 2's cluster-palette builder).
    pub atmosphere: Option<i16>,
    pub camera_fx: Option<i16>,
    /// Weather palette index.
    pub weather: Option<i16>,
    pub flags: ClusterFlagsByName,
    /// The cluster mesh's `instance buckets` (gen3): each a definition and
    /// the instances placed of it that this cluster lists.
    pub instance_buckets: Vec<InstanceBucket>,
    pub decorator_group_count: u16,
    /// `cluster cubemaps`: scenario cubemap index and bitmap index.
    pub cubemaps: Vec<(i16, i16)>,
    /// `seam indices`, as stored.
    pub seam_indices: Vec<i8>,
    pub bounds: [RealBounds; 3],
    /// Halo CE: runs of this cluster's mesh parts holding surfaces that
    /// other clusters' subclusters name too. Each such surface sits in one
    /// mesh only (its lowest naming cluster's), and draws when any cluster
    /// naming it is visible. Empty for the other games.
    pub shared_parts: Vec<SharedParts>,
}

/// Halo CE: a run of a cluster mesh's parts whose surfaces several
/// clusters' subclusters name. The game sets each visible cluster's
/// subcluster surfaces in one bit vector (`environment_surface_flags`) and
/// draws the set surfaces once a frame (`structure_render_preprocess`
/// `0x8940F0`, 5-ce §A.3), so a surface two visible clusters name draws once.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SharedParts {
    /// Part indices in the owning cluster's mesh.
    pub parts: std::ops::Range<u16>,
    /// Every cluster naming these surfaces, ascending (the owning cluster
    /// first).
    pub clusters: Vec<u16>,
}

/// A cluster's flags, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClusterFlagsByName {
    pub is_the_sky: bool,
    pub decorators_are_lit: bool,
}

/// One instance bucket of a cluster mesh.
#[derive(Debug, Clone, Default)]
pub struct InstanceBucket {
    pub mesh: Option<u16>,
    pub definition: Option<u16>,
    pub instances: Vec<u16>,
}

/// How the lightmapper lit an instance, by option name (the union over the
/// games: Halo 3 `per-pixel seperate`/`per-vertex`/`single-probe`/`per-pixel
/// shared`, Reach and Halo 4 add `exclude` and the AO policies). The MCC
/// renderers read it only for Halo 3's single-probe PRT test (1-h3 §2.3) and
/// Halo 2's per-pixel/per-vertex choice (1-h2 §2.4); everything else follows
/// the lightmap record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LightmappingPolicy {
    #[default]
    PerPixelShared,
    PerPixelSeparate,
    PerPixel,
    PerVertex,
    SingleProbe,
    Exclude,
    PerPixelAo,
    PerVertexAo,
    /// An option name this reader doesn't know; the name is in the report.
    Other,
}

impl LightmappingPolicy {
    pub fn from_name(name: &str) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "per-pixel shared" => Self::PerPixelShared,
            "per-pixel seperate" | "per-pixel separate" => Self::PerPixelSeparate,
            "per-pixel" | "per pixel" => Self::PerPixel,
            "per-vertex" | "per vertex" => Self::PerVertex,
            "single-probe" | "single probe" => Self::SingleProbe,
            "exclude" => Self::Exclude,
            "per-pixel ao" => Self::PerPixelAo,
            "per-vertex ao" => Self::PerVertexAo,
            _ => Self::Other,
        }
    }
}

/// One placed instance of an instance definition.
#[derive(Debug, Clone, Default)]
pub struct InstanceInfo {
    pub definition: Option<u16>,
    /// Scale, forward, left, up, position as stored.
    pub transform: RealMatrix4x3,
    pub flags: InstanceFlagsByName,
    pub lightmapping_policy: LightmappingPolicy,
    /// Halo 3 / ODST `lightmap texcoord block index` into the lightmap
    /// geometry's `per_instance_lightmap_texcoords` (Reach and Halo 4 index
    /// that block by instance).
    pub lightmap_texcoord_block: Option<u16>,
    /// `cubemap 0 bitmap index` (Halo 3, ODST, Halo 4) or Reach's `cubemap
    /// sample 0` bitmap index.
    pub cubemap_index: Option<i16>,
    pub world_sphere_center: RealPoint3d,
    pub world_sphere_radius: f32,
    /// `fade pixels start`, `fade pixels end` (Halo 3 / ODST).
    pub fade_pixels: (i16, i16),
    /// Reach and Halo 4 store the mesh and compression index on the instance
    /// as well as on its definition.
    pub mesh: Option<u16>,
    pub compression_index: Option<u16>,
    pub imposter_transition_distance: f32,
    pub name: String,
}

/// An instance's flags, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InstanceFlagsByName {
    /// MCC-only; the instance is never drawn (MCC `0x1802807EC`, 1-h3 §2.6).
    pub not_for_render: bool,
    pub render_only: bool,
    pub collidable: bool,
    pub not_in_lightprobes: bool,
    /// Halo 4 family (`cinema only`, bit 11 of the instance's flags +54):
    /// drawn only during a cinematic. The per-instance visibility loop skips
    /// it outside one (MCC H2AMP `halo2a_tag_test` 0x140775960 and
    /// 0x1407761A0: `!cinematic && flags & 0x800`; Halo 4 M 0x14077E7D0).
    pub cinema_only: bool,
    /// Halo 4 family (`exclude from cinema`, bit 12): skipped during a
    /// cinematic (the same loops: `cinematic && flags & 0x1000`).
    pub exclude_from_cinema: bool,
}

/// One instance definition.
#[derive(Debug, Clone, Default)]
pub struct InstanceDefinitionInfo {
    pub mesh: Option<u16>,
    pub compression_index: Option<u16>,
    pub bounding_sphere_center: RealPoint3d,
    pub bounding_sphere_radius: f32,
    /// The compression bounds `compression_index` names: position min, max;
    /// texcoord min, max.
    pub position_bounds: [RealPoint3d; 2],
    pub texcoord_bounds: [[f32; 2]; 2],
    pub checksum: i32,
}

/// One render-geometry mesh record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshInfo {
    pub vertex_type: MeshVertexType,
    pub prt_vertex_type: PrtVertexType,
    pub part_count: u32,
    pub has_vertex_color: bool,
    pub has_per_instance_lighting: bool,
    /// Halo 4 mesh flag `mesh has no lightmap` (0x4000, 1-h4 §2.4).
    pub has_no_lightmap: bool,
    /// Reach / Halo 4 mesh `lighting policy` byte (0 vertex colour, 1 single
    /// probe, 2 PRT ambient); `None` before Reach.
    pub lighting_policy: Option<i8>,
}

/// One structure marker.
#[derive(Debug, Clone, Default)]
pub struct StructureMarker {
    pub name: String,
    pub rotation: RealQuaternion,
    pub position: RealPoint3d,
    /// Reach / Halo 4 `marker type` option name.
    pub marker_type: Option<String>,
    pub parameter: String,
}

/// One environment object with its palette entry resolved.
#[derive(Debug, Clone, Default)]
pub struct EnvironmentObject {
    pub name: String,
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub scale: f32,
    pub definition: Option<TagRef>,
    pub model: Option<TagRef>,
    pub unique_id: i32,
}

/// A part drawn as water: gen3 cluster parts flagged `is water surface`
/// (1-h3 B), Halo 2's `water definitions` sections (1-h2 §8).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaterPartRef {
    pub mesh: u16,
    pub part: u16,
}

/// Why a structure, its geometry or its lightmap couldn't be read. Variants
/// beyond these: E-B.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructureError {
    Tag(TagLoadError),
    /// A block or field the reader needs is missing.
    Missing(String),
    /// The reader was handed a game it doesn't read (`structure_bsp_read` is
    /// Halo 3 onward; Halo CE and Halo 2 have their own).
    WrongGame(GameId),
    /// The geometry decoder refused the tag.
    Geometry(String),
}

impl std::fmt::Display for StructureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StructureError::Tag(e) => write!(f, "{e}"),
            StructureError::Missing(what) => write!(f, "missing {what}"),
            StructureError::WrongGame(game) => write!(f, "not read for {}", game.as_str()),
            StructureError::Geometry(e) => write!(f, "geometry: {e}"),
        }
    }
}

/// Where gen3 keeps instance definitions: inside the structure's raw
/// resource (Halo 3 through Halo 4).
pub(crate) const INSTANCE_DEFINITIONS: &str = "resource interface/raw_resources[0]/raw_items/instanced geometries definitions";

/// Whether `game` reads through the gen3 structure path.
pub(crate) fn is_gen3(game: GameId) -> bool {
    !matches!(game, GameId::HaloCe | GameId::Halo2)
}

/// A generated tag reference as a [`TagRef`] with its group's name; `None`
/// for an empty reference.
pub(crate) fn tag_ref(reference: &TagReference) -> Option<TagRef> {
    if reference.path.is_empty() {
        return None;
    }
    let group = reference.group.and_then(blam_tags::paths::group_tag_to_extension).unwrap_or_default();
    Some(TagRef { group: group.to_owned(), path: reference.path.clone() })
}

/// A raw tag reference field as a [`TagRef`]; `None` for an empty one.
pub(crate) fn tag_ref_field(s: &TagStruct<'_>, name: &str) -> Option<TagRef> {
    let (group, path) = s.read_tag_ref_with_group(name)?;
    if path.is_empty() {
        return None;
    }
    let group = blam_tags::paths::group_tag_to_extension(group).unwrap_or_default();
    // Classic tags spell the extension into the path; references don't.
    let path = match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case(group) => stem.to_owned(),
        _ => path,
    };
    Some(TagRef { group: group.to_owned(), path })
}

/// Whether the option named `name` is set, by its display name.
pub(crate) fn flag_named<E: TagOptionList, S: FlagStorage>(flags: &TagFlags<E, S>, name: &str) -> bool {
    flags.iter().any(|v| E::NAMES.get(v.index() as usize).is_some_and(|n| n.eq_ignore_ascii_case(name)))
}

/// A signed index as `Option<u16>`: negative (NONE) is `None`.
pub(crate) fn index16(v: impl Into<i64>) -> Option<u16> {
    u16::try_from(v.into()).ok().filter(|&v| v != u16::MAX)
}

/// An optional signed byte index: absent or negative is `None`.
pub(crate) fn signed8(v: Option<i8>) -> Option<i16> {
    v.filter(|&v| v >= 0).map(i16::from)
}

/// A raw integer field as an index; NONE and a missing field are `None`.
pub(crate) fn field_index(s: &TagStruct<'_>, name: &str) -> Option<u16> {
    s.read_int_any(name).and_then(|v| u16::try_from(v).ok()).filter(|&v| v != u16::MAX)
}

/// An element's first field as an integer (single-field index blocks).
pub(crate) fn first_int(e: &TagStruct<'_>) -> Option<i128> {
    let name = e.fields().next()?.name();
    e.read_int_any(name)
}

/// An element's first field as a real.
pub(crate) fn first_real(e: &TagStruct<'_>) -> Option<f32> {
    let name = e.fields().next()?.name();
    e.read_real(name)
}

/// The leaf → cluster table, read field by field (`leaves[i]/cluster`).
pub(crate) fn read_leaves(root: &TagStruct<'_>) -> Vec<u16> {
    let Some(block) = root.field_path("leaves").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|leaf| match leaf.read_int_any("cluster") {
            Some(c) if (0..i128::from(NO_CLUSTER)).contains(&c) => c as u16,
            _ => NO_CLUSTER,
        })
        .collect()
}

/// A mesh record's metadata, by option name.
fn mesh_info(mesh: &MeshRecord) -> MeshInfo {
    MeshInfo {
        vertex_type: mesh.vertex_type.name().and_then(MeshVertexType::from_schema_name).unwrap_or_default(),
        prt_vertex_type: mesh.transfer_vector_vertex_type.name().and_then(PrtVertexType::from_schema_name).unwrap_or_default(),
        part_count: mesh.parts.len() as u32,
        has_vertex_color: flag_named(&mesh.flags, "mesh has vertex color"),
        has_per_instance_lighting: flag_named(&mesh.flags, "mesh has per-instance lighting (do not modify)"),
        has_no_lightmap: flag_named(&mesh.flags, "mesh has no lightmap"),
        lighting_policy: mesh.lighting_policy.as_ref().and_then(|p| p.name().map(|_| p.value)),
    }
}

/// A structure BSP's metadata, Halo 3 onward.
pub fn structure_bsp_read(sbsp: &TagFile, game: GameId) -> Result<StructureBspModel, StructureError> {
    if !is_gen3(game) {
        return Err(StructureError::WrongGame(game));
    }
    let root = sbsp.root();
    let import_checksum = root
        .read_int_any("import info checksum")
        .or_else(|| root.read_int_any("Checksum from Structure BSP"))
        .ok_or_else(|| StructureError::Missing("import info checksum".into()))? as u32;

    let (mesh_records, _) = decode_block::<MeshRecord>(root, "render geometry/meshes", game);
    let meshes: Vec<MeshInfo> = mesh_records.iter().map(mesh_info).collect();
    let mut water = Vec::new();
    for (mesh_index, mesh) in mesh_records.iter().enumerate() {
        for (part_index, part) in mesh.parts.iter().enumerate() {
            if flag_named(&part.flags, "is water surface") {
                water.push(WaterPartRef { mesh: mesh_index as u16, part: part_index as u16 });
            }
        }
    }

    let (cluster_records, _) = decode_block::<StructureCluster>(root, "clusters", game);
    let seam_block = root.field_path("clusters").and_then(|f| f.as_block());
    let clusters = cluster_records
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            let mesh = c.mesh_index.and_then(index16);
            let instance_buckets = mesh
                .and_then(|m| mesh_records.get(m as usize))
                .map(|m| {
                    m.instance_buckets
                        .iter()
                        .map(|b| InstanceBucket {
                            mesh: index16(b.mesh_index),
                            definition: index16(b.definition_index),
                            instances: b.instances.iter().filter_map(|i| index16(i.instance_index)).collect(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            // `seam indices` is a block of chars in the tags and a data field
            // in the merged type: read it from the tag.
            let seam_indices = seam_block
                .as_ref()
                .and_then(|b| b.element(ci))
                .and_then(|e| e.field("seam indices").and_then(|f| f.as_block()))
                .map(|b| b.iter().filter_map(|s| first_int(&s)).map(|v| v as i8).collect())
                .unwrap_or_default();
            StructureClusterInfo {
                mesh,
                portals: c.portal_indices.iter().filter_map(|p| p.portal_index.or(p.portal).and_then(index16)).collect(),
                sky: signed8(c.scenario_sky_palette_index),
                visible_sky: None,
                atmosphere: signed8(c.atmosphere_palette_index),
                camera_fx: signed8(c.camera_fx_palette_index),
                weather: c.weather.and_then(|w| w.index).map(|w| w as i16).or_else(|| signed8(c.weather_palette_index)),
                flags: ClusterFlagsByName {
                    is_the_sky: c.flags.as_ref().is_some_and(|f| flag_named(f, "is the sky")),
                    decorators_are_lit: c.flags.as_ref().is_some_and(|f| flag_named(f, "decorators are lit")),
                },
                instance_buckets,
                decorator_group_count: c.decorator_blocks.as_ref().map_or(0, Vec::len) as u16,
                cubemaps: c.cubemaps.iter().flatten().map(|m| (m.scenario_cubemap_index, m.cubemap_bitmap_index)).collect(),
                seam_indices,
                bounds: [c.bounds_x.unwrap_or_default(), c.bounds_y.unwrap_or_default(), c.bounds_z.unwrap_or_default()],
                shared_parts: Vec::new(),
            }
        })
        .collect();

    let definitions = read_instance_definitions(&root);

    let (instance_records, _) = decode_block::<StructureInstancedGeometryInstance>(root, "instanced geometry instances", game);
    let instances = instance_records
        .iter()
        .map(|i| InstanceInfo {
            definition: i.definition_block_index.index.and_then(|d| u16::try_from(d).ok()),
            transform: RealMatrix4x3 { scale: i.scale, forward: i.forward, left: i.left, up: i.up, position: i.position },
            flags: InstanceFlagsByName {
                not_for_render: flag_named(&i.flags, "not for render"),
                render_only: flag_named(&i.flags, "render only"),
                collidable: flag_named(&i.flags, "collidable"),
                not_in_lightprobes: flag_named(&i.flags, "not in lightprobes"),
                cinema_only: flag_named(&i.flags, "cinema only"),
                exclude_from_cinema: flag_named(&i.flags, "exclude from cinema"),
            },
            lightmapping_policy: i.lightmapping_policy.name().map(LightmappingPolicy::from_name).unwrap_or_default(),
            lightmap_texcoord_block: i.lightmap_texcoord_block_index.and_then(index16),
            cubemap_index: i.cubemap_sample_0.as_ref().map(|s| s.bitmap_index).or(i.cubemap_0_bitmap_index),
            world_sphere_center: i.world_bounding_sphere_center.unwrap_or_default(),
            world_sphere_radius: i.world_bounding_sphere_radius.unwrap_or(0.0),
            fade_pixels: (i.fade_screen_pixels_start.unwrap_or(0), i.fade_screen_pixels_end.unwrap_or(0)),
            mesh: i.mesh_index.and_then(index16),
            compression_index: i.compression_index.and_then(index16),
            imposter_transition_distance: i.imposter_transition_complete_distance.unwrap_or(0.0),
            name: i.name.0.clone(),
        })
        .collect();

    let (materials, _) = decode_block::<GeometryMaterial>(root, "materials", game);
    let materials = materials.iter().map(|m| m.render_method.as_ref().and_then(tag_ref).unwrap_or_default()).collect();

    let (marker_records, _) = decode_block::<MarkerRecord>(root, "markers", game);
    let markers = marker_records
        .into_iter()
        .map(|m| StructureMarker {
            name: m.name.unwrap_or_default(),
            rotation: m.rotation,
            position: m.position,
            marker_type: m.marker_type.and_then(|t| t.name()).map(str::to_owned),
            parameter: m.marker_parameter.unwrap_or_default(),
        })
        .collect();

    let environment_objects = read_environment_objects(&root, game);

    let compression_info_count =
        root.field_path("render geometry/compression info").and_then(|f| f.as_block()).map_or(0, |b| b.len() as u32);
    let instance_geometry_tag_instance_count = root.read_int_any("Instance Geometry Tag Instance Count").map(|v| v as i32);
    let external_reference_count =
        root.field_path("external references").and_then(|f| f.as_block()).map_or(0, |b| b.len() as u32);

    Ok(StructureBspModel {
        game,
        import_checksum,
        clusters,
        instances,
        definitions,
        materials,
        leaves: read_leaves(&root),
        markers,
        environment_objects,
        water,
        meshes,
        compression_info_count,
        instance_geometry_tag_instance_count,
        external_reference_count,
        bsp_index: None,
        water_definitions: Vec::new(),
    })
}

/// Instance definitions, field by field: each element holds its collision
/// BSP, which only package E-C reads.
fn read_instance_definitions(root: &TagStruct<'_>) -> Vec<InstanceDefinitionInfo> {
    let Some(block) = root.field_path(INSTANCE_DEFINITIONS).and_then(|f| f.as_block()) else { return Vec::new() };
    let compression = root.field_path("render geometry/compression info").and_then(|f| f.as_block());
    block
        .iter()
        .map(|d| {
            let compression_index = field_index(&d, "compression index");
            let bounds = compression_index.and_then(|ci| compression.as_ref()?.element(ci as usize));
            let point2 = |b: &TagStruct<'_>, name: &str| {
                let p = b.read_point2d(name);
                [p.x, p.y]
            };
            InstanceDefinitionInfo {
                mesh: field_index(&d, "mesh index"),
                compression_index,
                bounding_sphere_center: d.read_point3d("bounding sphere center"),
                bounding_sphere_radius: d.read_real("bounding sphere radius").unwrap_or(0.0),
                position_bounds: bounds
                    .as_ref()
                    .map(|b| [b.read_point3d("position bounds 0"), b.read_point3d("position bounds 1")])
                    .unwrap_or_default(),
                texcoord_bounds: bounds
                    .as_ref()
                    .map(|b| [point2(b, "texcoord bounds 0"), point2(b, "texcoord bounds 1")])
                    .unwrap_or_default(),
                checksum: d.read_int_any("checksum").unwrap_or(0) as i32,
            }
        })
        .collect()
}

/// Environment objects with their palette entries resolved.
pub(crate) fn read_environment_objects(root: &TagStruct<'_>, game: GameId) -> Vec<EnvironmentObject> {
    let (palette, _) = decode_block::<StructureEnvironmentObjectPaletteEntry>(*root, "environment object palette", game);
    let (objects, _) = decode_block::<StructureEnvironmentObject>(*root, "environment objects", game);
    objects
        .into_iter()
        .map(|o| {
            let entry = TypedTagBlock::new(&palette).get(o.palette_index);
            EnvironmentObject {
                name: o.name,
                rotation: o.rotation,
                translation: o.translation,
                scale: o.scale.filter(|&s| s != 0.0).unwrap_or(1.0),
                definition: entry.and_then(|e| tag_ref(&e.definition)),
                model: entry.and_then(|e| tag_ref(&e.model)),
                unique_id: o.unique_id,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The camera outside the BSP (Ares `render/old_render_debug.cpp`'s
// `render_debug_lost_camera` and `debug_structure_automatic`): the engine's
// own tests; the drawing is blam-render's `render_debug_structure`.

/// Whether Sapien would call the camera at `eye` lost: Halo CE and Halo 2
/// when the point is in no leaf (`structure_bsp_leaf_index_from_point`,
/// Halo 2 `render_structure_find_camera`), Halo 3 on when it is in no
/// cluster (`c_world_view::get_starting_cluster`).
pub fn camera_lost(level: &crate::scenario::scenario_zone_state::Level, eye: [f32; 3]) -> bool {
    use crate::physics::collisions::LeafLocator as _;
    let p = RealPoint3d { x: eye[0], y: eye[1], z: eye[2] };
    match level.scenario.game {
        GameId::HaloCe | GameId::Halo2 => level.collision.leaf_at(level.active, p).is_none(),
        _ => level.collision.cluster_at(level.active, p).is_none(),
    }
}

/// Whether `game`'s Sapien fills the invisible collision surfaces (Halo CE
/// `0x53CEF5`, Halo 2 MCC `render_debug_polygon` `0x7FF360`).
pub fn fills_invisible_surfaces(game: GameId) -> bool {
    matches!(game, GameId::HaloCe | GameId::Halo2)
}

/// Whether `game`'s Sapien writes depth with the lost camera's lines (Halo 2
/// only: `render_debug_begin` → `rasterizer_debug_begin(1)`).
pub fn lines_write_depth(game: GameId) -> bool {
    game == GameId::Halo2
}

/// The structure tags of `level`'s active BSPs.
pub fn active_structures(level: &crate::scenario::scenario_zone_state::Level) -> Vec<TagRef> {
    level
        .bsps
        .iter()
        .filter(|b| level.active.contains(b.index))
        .filter_map(|b| level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.clone()))
        .collect()
}

/// The union of `structures`' `world bounds`; `None` when none reads or
/// the union holds no x extent (Halo 3's `world_bounds.x1 > x0`).
pub fn world_bounds(structures: &[TagRef], provider: &crate::tag_files::BackendTags) -> Option<blam_tags::math::real_math::Aabb> {
    use blam_tags::math::real_math::Aabb;
    let mut union = Aabb::EMPTY;
    for r in structures {
        let Ok(tag) = provider.read_tag(&r.group, &r.path) else { continue };
        let root = tag.root();
        let [x, y, z] = ["world bounds x", "world bounds y", "world bounds z"].map(|name| root.read_real_bounds(name));
        union = union.union(Aabb { min: [x.lower, y.lower, z.lower], max: [x.upper, y.upper, z.upper] });
    }
    (union.max[0] > union.min[0]).then_some(union)
}

/// The cluster holding `p` among the level's active BSPs (the camera's,
/// for the PVS debug).
pub fn cluster_at(level: &crate::scenario::scenario_zone_state::Level, p: [f32; 3]) -> Option<crate::structures::structure_bsp_constants::ClusterReference> {
    use crate::physics::collisions::LeafLocator as _;
    level.collision.cluster_at(level.active, blam_tags::math::RealPoint3d { x: p[0], y: p[1], z: p[2] })
}
