//! A structure BSP without its vertices: clusters, instances and their
//! definitions, materials, leaves, markers, collision surfaces and everything
//! else that a later reader would open the tag for once more (Ares
//! `structures/structures.cpp`). One form a tag, whoever asks:
//! [`StructureBspModel`]. The drawn vertices are the tag's `RenderGeometry`.
//! Halo 3 onward here; Halo CE and Halo 2 in their own files.
//!
//! Metadata blocks (clusters, instances, materials, markers, environment
//! objects) decode through the generated types, one block at a time
//! ([`decode_block`]). Blocks whose rows hold bulk data are read field by
//! field instead: the mesh records of Halo 4 hold one `vertex keys` row a
//! vertex, instance definitions carry their collision BSP (which is
//! [`StructureParts::collision`]'s), and leaves are two bytes each, tens of
//! thousands of them.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::{RealBounds, RealMatrix4x3, RealPlane3d, RealPoint3d, RealQuaternion, RealRgbColor};
use blam_tags::paths::{group_tag_to_extension, strip_extension_ignore_ascii_case};
use blam_tags::render_model::{MeshVertexType, PrtVertexType};
use blam_tags::typed_enums::SchemaEnum;
use blam_tags::{Column, Reads, TagBlock, TagField, TagFile, TagReferenceAt, TagStruct, Want};
use blam_tags_definitions::geometry::geometry_definitions_new::GeometryMaterial;
use blam_tags_definitions::runtime::{TagReference, TypedTagBlock};
use blam_tags_definitions::structures::instanced_geometry_definitions::StructureInstancedGeometryInstance;
use blam_tags_definitions::structures::structure_bsp_definitions::{
    StructureCluster, StructureEnvironmentObject, StructureEnvironmentObjectPaletteEntry, StructureMarker as MarkerRecord,
};

use crate::geometry::geometry_sampling::CollisionMaterialInfo;
use crate::geometry::geometry_sampling_halo2::RenderLeaves;
use crate::geometry::render_geometry::{game_of, not_usable};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::LightmapBsp;
use crate::structures::structure_instance_groups_halo4::{InstanceGroups, structure_instance_groups_read};
use crate::structures::structure_parts::{StructurePartContext, StructureParts};
use crate::structures::structure_prefabs_halo4::{MeshBudget, PrefabMergeInputs};
use crate::structures::structures_halo1::{Halo1DrawnBsp, Halo1ReceiverBsp, Halo1SurfaceVisibility, structure_bsp_read_halo1};
use crate::structures::structures_halo2::structure_bsp_read_halo2;
use crate::tag_files::runtime_tag::{BuildContext, Keep, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, decode_block};

/// A structure BSP without its vertices. Beside this form and its parts only
/// the drawn geometry, Halo CE's lightmap and water look into the raw tag.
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
    pub materials: Vec<TagReference>,
    /// Leaf to cluster; [`NO_CLUSTER`] for a leaf in none (or past 254).
    pub leaves: Vec<u16>,
    pub markers: Vec<StructureMarker>,
    pub environment_objects: Vec<EnvironmentObject>,
    pub water: Vec<WaterPartRef>,
    /// The structure's own render-geometry mesh records (no vertices): vertex
    /// and PRT type, flags and part count, by mesh index.
    /// Halo CE and Halo 2 fill one per cluster and instance definition.
    pub meshes: Vec<MeshInfo>,
    /// The structure's render-geometry `compression info` count (Halo 4's
    /// lightmap validity compares it, 1-h4 §3.2 check 5).
    pub compression_info_count: u32,
    /// Halo 4 `Instance Geometry Tag Instance Count` (sbsp +680), written by
    /// the prefab merge (1-h4 §3.2 check 4); `None` where the game has no
    /// such field.
    pub instance_geometry_tag_instance_count: Option<i32>,
    /// Halo 4 `external references`: prefab bodies that
    /// `structure_prefab_merge_halo4` appends; 0 once it has.
    pub external_reference_count: u32,
    /// The scenario BSP index this structure was loaded as. The readers know
    /// only the tag, so they leave it `None`; the level loader sets it. Tool
    /// picks a BSP's `scenario cluster data` element by this index
    /// (`structure_bsp_build_cluster_data_from_scenario` `0x140938200`).
    pub bsp_index: Option<BspIndex>,
    /// Halo 2 `water definitions`: the game reads element 0 alone
    /// (`render_water` M `0x6B77A0`); its `fov` gates only the grid. Empty
    /// for the other games, whose water is cluster parts ([`Self::water`]).
    pub water_definitions: Vec<WaterDefinition>,
    /// `world bounds x`, `y`, `z` as `[min, max]`.
    pub world_bounds: [[f32; 3]; 2],
    /// `flags`, as stored: the options' bits are the game's.
    pub flags: u32,
    /// Halo 4 and Halo 2 Anniversary `structure lighting_info`.
    pub lighting_info: Option<TagReference>,
    /// `instance imposters` (Reach on).
    pub instance_imposters: Option<TagReference>,
    /// The render geometry's `compression info`, every element.
    pub compression: Vec<CompressionBounds>,
    /// The tag holds drawn geometry of its own, which is drawn when no
    /// lightmap fits.
    pub has_render_geometry: bool,
    /// The structure's collision surfaces and the triangles each was built
    /// from. [`remap_surfaces`] moves them to the lightmap's copy of the
    /// meshes.
    pub surfaces: SurfaceTriangles,
    /// By collision material: the render material.
    pub collision_materials: Vec<CollisionMaterialInfo>,
    /// The groups of instances the tag stores; a prefab merge rebuilds them.
    pub instance_groups: Option<Arc<InstanceGroups>>,
    /// Parallel to [`Self::markers`]; empty when the tag has no
    /// `marker light palette`.
    pub marker_lights: Vec<MarkerLight>,
    /// What other areas keep of the tag. Their types and readers.
    pub parts: StructureParts,
    /// What only one game has.
    pub own: StructureOwn,
    /// What a prefab merge needs of this tag, as a level or as a prefab.
    /// Empty but for Halo 4 and Halo 2 Anniversary.
    pub(crate) merge_inputs: Arc<PrefabMergeInputs>,
}

/// What only one game's structure has.
#[derive(Debug, Clone, Default)]
pub enum StructureOwn {
    #[default]
    None,
    Halo1(Halo1Structure),
    Halo2(Halo2Structure),
}

/// Halo CE: made in the one walk over surfaces, materials, leaves and
/// clusters that also makes the meshes.
#[derive(Debug, Clone)]
pub struct Halo1Structure {
    /// The drawn surfaces of each leaf and subcluster.
    pub visibility: Arc<Halo1SurfaceVisibility>,
    /// The surfaces a decal or a shadow falls on. Empty without
    /// [`StructureParts::collision`].
    pub receivers: Arc<Halo1ReceiverBsp>,
    /// `lightmap bitmaps`.
    pub lightmap: Option<TagReference>,
    /// Keeps the shared surface walk alive while the BSP is loaded.
    pub(super) _drawn: Option<Arc<Halo1DrawnBsp>>,
}

/// Halo 2.
#[derive(Debug, Clone)]
pub struct Halo2Structure {
    /// The structure's `leaves` and `surface references`: for rays on drawn
    /// triangles.
    pub leaves: Arc<RenderLeaves>,
    /// The same of each instance definition: its `render leaves`.
    pub definition_leaves: Arc<[RenderLeaves]>,
    /// `transparent planes` by `(section, part)`.
    pub transparent_planes: HashMap<(i16, i16), RealPlane3d>,
}

/// The render triangles each collision surface was built from.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceTriangles {
    /// `starts[s]..starts[s + 1]` into [`Self::triangles`] for surface `s`.
    pub starts: Box<[u32]>,
    /// `(mesh, triangle)`.
    pub triangles: Box<[(u16, u32)]>,
}

impl SurfaceTriangles {
    /// The triangles of collision surface `surface`, in the tag's order.
    pub fn of(&self, surface: usize) -> &[(u16, u32)] {
        let bound = |at: Option<usize>| at.and_then(|at| self.starts.get(at)).map(|&start| start as usize);
        match (bound(Some(surface)), bound(surface.checked_add(1))) {
            (Some(start), Some(end)) => self.triangles.get(start..end).unwrap_or_default(),
            _ => &[],
        }
    }

    /// From each surface's run `(first, count)` of `rows`, the mapping rows
    /// as triangles; a row without one is left out.
    fn from_runs(runs: impl Iterator<Item = (u32, u32)>, rows: &[Option<(u16, u32)>]) -> Self {
        let (mut starts, mut triangles) = (vec![0], Vec::with_capacity(rows.len()));
        for (first, count) in runs {
            let first = first as usize;
            let end = first.saturating_add(count as usize).min(rows.len());
            triangles.extend(rows.get(first..end).unwrap_or_default().iter().copied().flatten());
            starts.push(triangles.len() as u32);
        }
        Self { starts: starts.into(), triangles: triangles.into() }
    }

    /// Every triangle `t` of mesh `m` becomes `table[m][t]`; one past the
    /// table is left alone ("lightmapper: invalid triangle index").
    fn remap(&mut self, table: &[Vec<u32>]) {
        for (mesh, triangle) in self.triangles.iter_mut() {
            if let Some(&moved) = table.get(usize::from(*mesh)).and_then(|mesh| mesh.get(*triangle as usize)) {
                *triangle = moved;
            }
        }
    }
}

/// One `compression info` element, each axis `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressionBounds {
    pub position: [[f32; 2]; 3],
    pub texcoord: [[f32; 2]; 2],
}

/// The light of one structure marker.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerLight {
    pub name: String,
    pub light: Option<TagReference>,
    pub position: [f32; 3],
    /// `i, j, k, w`.
    pub rotation: [f32; 4],
}

/// A Halo 2 water definition. Its surface is a grid the game builds around
/// the camera at run time (water mesh update M `0x6B84F0`): the `section`
/// block is empty in every kit tag read, so none of it is geometry here.
/// When a tag does hold a section, it is read as a mesh after the clusters'
/// and definitions' ones and its parts are listed in
/// [`StructureBspModel::water`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaterDefinition {
    pub shader: Option<TagReference>,
    /// The section's mesh, when the tag holds one.
    pub mesh: Option<u16>,
    /// `fov`: at zero the game builds no grid (MCC Sapien `0x811869`); the
    /// water sections still take the definition's rows (`0xAA8213`).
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
    pub imposter_policy: ImposterPolicy,
    pub imposter_brightness: f32,
    /// `Light Channels` (Halo 4 family); every bit in the games without them.
    pub light_channels: u32,
    /// `checksum` of the instance's transform.
    pub checksum: i32,
    pub name: String,
}

/// How an instance is replaced by its imposter in the distance, by its number
/// in the tag: the options' names differ between the games.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ImposterPolicy {
    /// 0, `polygon default`.
    #[default]
    Default,
    /// 5: Reach's `never`, Halo 4's `rainbow box (runtime only)`. The instance
    /// itself stays drawn to a distance of 400 times its radius.
    Never,
    Always,
    Other(u8),
}

impl ImposterPolicy {
    /// The stored number of [`Self::Never`].
    const NEVER: u8 = 5;

    pub(super) fn from_stored(stored: i64) -> Self {
        match stored as u8 {
            0 => Self::Default,
            Self::NEVER => Self::Never,
            other => Self::Other(other),
        }
    }

    /// The number the tag stores for it; no tag stores one for
    /// [`Self::Always`], which counts as the default.
    pub(super) fn stored(self) -> u8 {
        match self {
            Self::Default | Self::Always => 0,
            Self::Never => Self::NEVER,
            Self::Other(stored) => stored,
        }
    }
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
    /// Halo 4 family: bit 13 at +54, read by the four-point object light
    /// sampler (Halo 4 Sapien `0x1405996D2`).
    pub disallow_object_lighting_samples: bool,
}

/// The bits that hold [`InstanceFlagsByName`]'s options in one tag's instance
/// `flags`: they move between the games, and an option the game does not have
/// has none. A prefab's flags are merged as bits and named afterwards.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct InstanceFlagBits([Option<u32>; 7]);

impl InstanceFlagBits {
    /// In the order [`Self::named`] takes them.
    const NAMES: [&'static str; 7] =
        ["not for render", "render only", "collidable", "not in lightprobes", "cinema only", "exclude from cinema", "disallow object lighting samples"];

    pub(super) fn of(flags: Option<TagField<'_>>) -> Self {
        Self(Self::NAMES.map(|name| flags.as_ref().and_then(|flags| flags.option_index(name))))
    }

    /// `bits` by option name.
    pub(super) fn named(&self, bits: u64) -> InstanceFlagsByName {
        let [not_for_render, render_only, collidable, not_in_lightprobes, cinema_only, exclude_from_cinema, disallow_object_lighting_samples] =
            self.0.map(|bit| bit.is_some_and(|bit| bits.checked_shr(bit).is_some_and(|bits| bits & 1 == 1)));
        InstanceFlagsByName { not_for_render, render_only, collidable, not_in_lightprobes, cinema_only, exclude_from_cinema, disallow_object_lighting_samples }
    }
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
    /// The definition's own collision surfaces, all of its one mesh.
    pub surfaces: SurfaceTriangles,
    /// The definition has a `render bsp`: its surfaces take no decals (Ares
    /// `decals.cpp:1336`).
    pub has_render_bsp: bool,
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
    pub definition: Option<TagReference>,
    pub model: Option<TagReference>,
    pub unique_id: i32,
}

/// A part drawn as water: gen3 cluster parts flagged `is water surface`
/// (1-h3 B), Halo 2's `water definitions` sections (1-h2 §8).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaterPartRef {
    pub mesh: u16,
    pub part: u16,
}

/// Why a structure, its geometry or its lightmap couldn't be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructureError {
    Tag(TagLoadError),
    /// A block or field the reader needs is missing.
    Missing(String),
    /// The reader was handed a game it doesn't read.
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

/// Where gen3 keeps instance definitions and collision: inside the
/// structure's raw resource (Halo 3 through Halo 4).
const RAW_ITEMS: &str = "resource interface/raw_resources[0]/raw_items";

impl RuntimeTag for StructureBspModel {
    type Params = ();
    const LAYER: u8 = layer::GEOMETRY;
    const KEEP: Keep = Keep::WhileHeld;

    /// The tag is read whole and never skimmed: the parts' readers walk large
    /// plain blocks (collision nodes, surfaces, leaves), and a block that a
    /// skim passed over looks empty to them.
    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let game = game_of(cx)?;
        let tag = cx.own_raw()?;
        let drawn = if game == GameId::HaloCe { Some(cx.runtime::<Halo1DrawnBsp>(cx.file_name(), &())?) } else { None };
        let root = tag.root();
        let mut model = Self::read_root(&root, game, drawn).map_err(|error| match error {
            StructureError::Tag(error) => error,
            error => not_usable(cx, error.to_string()),
        })?;
        model.parts = StructureParts::read(
            &root,
            &StructurePartContext { game, rules: cx.rules(), clusters: &model.clusters, notes: cx.report() },
        );
        if let StructureOwn::Halo1(own) = &mut model.own {
            own.receivers = Arc::new(Halo1ReceiverBsp::read(&root, &model.parts.collision));
        }
        Ok(model)
    }

    fn heap_bytes(&self) -> usize {
        let clusters: usize = self
            .clusters
            .iter()
            .map(|c| c.instance_buckets.iter().map(|b| size_of_val(b) + size_of_val(&*b.instances)).sum::<usize>())
            .sum();
        let definitions: usize = self.definitions.iter().map(|d| d.surfaces.heap_bytes()).sum();
        let own = match &self.own {
            StructureOwn::None => 0,
            StructureOwn::Halo1(own) => own.visibility.heap_bytes() + own.receivers.heap_bytes(),
            StructureOwn::Halo2(own) => {
                let bytes = |leaves: &RenderLeaves| size_of_val(leaves) + size_of_val(&*leaves.leaves) + size_of_val(&*leaves.references);
                bytes(&own.leaves) + own.definition_leaves.iter().map(bytes).sum::<usize>()
            }
        };
        size_of_val(&*self.clusters)
            + clusters
            + size_of_val(&*self.instances)
            + size_of_val(&*self.definitions)
            + definitions
            + size_of_val(&*self.leaves)
            + size_of_val(&*self.markers)
            + size_of_val(&*self.environment_objects)
            + size_of_val(&*self.meshes)
            + self.surfaces.heap_bytes()
            + self.parts.collision.heap_bytes()
            + self.parts.visibility.collision_seam_edges.heap_bytes()
            + own
            + self.merge_inputs.heap_bytes()
    }

    // `same` is not written: the collision, visibility, palette and decorator
    // parts have no equality, so a BSP read again counts as changed. Its
    // `RenderGeometry` is a form of its own and keeps its buffers.
}

impl StructureBspModel {
    /// A BSP tag of `game` without its [`Self::parts`], and so without Halo
    /// CE's [`Halo1Structure::receivers`]: for tests and tools without a kit.
    pub fn read(sbsp: &TagFile, game: GameId) -> Result<Self, StructureError> {
        Self::read_root(&sbsp.root(), game, None)
    }

    fn read_root(root: &TagStruct<'_>, game: GameId, drawn: Option<Arc<Halo1DrawnBsp>>) -> Result<Self, StructureError> {
        let mut model = match game {
            GameId::HaloCe => structure_bsp_read_halo1(root, drawn)?,
            GameId::Halo2 => structure_bsp_read_halo2(root)?,
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => structure_bsp_read_gen3(root, game)?,
        };
        let [x, y, z] = ["world bounds x", "world bounds y", "world bounds z"].map(|name| root.bounds(name));
        model.world_bounds = [[x[0], y[0], z[0]], [x[1], y[1], z[1]]];
        model.flags = root.int("flags") as u32;
        Ok(model)
    }

    /// An empty BSP model for readers and synthetic fixtures to populate.
    pub fn empty(game: GameId, import_checksum: u32) -> Self {
        Self {
            game,
            import_checksum,
            clusters: Vec::new(),
            instances: Vec::new(),
            definitions: Vec::new(),
            materials: Vec::new(),
            leaves: Vec::new(),
            markers: Vec::new(),
            environment_objects: Vec::new(),
            water: Vec::new(),
            meshes: Vec::new(),
            compression_info_count: 0,
            instance_geometry_tag_instance_count: None,
            external_reference_count: 0,
            bsp_index: None,
            water_definitions: Vec::new(),
            world_bounds: [[0.0; 3]; 2],
            flags: 0,
            lighting_info: None,
            instance_imposters: None,
            compression: Vec::new(),
            has_render_geometry: false,
            surfaces: SurfaceTriangles::default(),
            collision_materials: Vec::new(),
            instance_groups: None,
            marker_lights: Vec::new(),
            parts: StructureParts::default(),
            own: StructureOwn::None,
            merge_inputs: Arc::default(),
        }
    }
}

/// The tag a reference names, owned. A few classic tags spell the group's
/// extension into the path; references don't.
pub(super) fn owned(reference: TagReferenceAt<'_>) -> TagReference {
    let extension = group_tag_to_extension(reference.group).unwrap_or_default();
    let path = strip_extension_ignore_ascii_case(reference.name, extension);
    TagReference { group: Some(reference.group), path: path.to_owned() }
}

/// A generated tag reference, `None` when empty.
fn filled(reference: &TagReference) -> Option<TagReference> {
    (!reference.path.is_empty()).then(|| reference.clone())
}

/// A signed index as `Option<u16>`: negative (NONE) is `None`.
fn index16(v: impl Into<i64>) -> Option<u16> {
    u16::try_from(v.into()).ok().filter(|&v| v != u16::MAX)
}

/// An optional signed byte index: absent or negative is `None`.
fn signed8(v: Option<i8>) -> Option<i16> {
    v.filter(|&v| v >= 0).map(i16::from)
}

/// A raw integer field as an index; NONE and a missing field are `None`.
pub(super) fn field_index(s: &TagStruct<'_>, name: &str) -> Option<u16> {
    s.index(name).and_then(|v| u16::try_from(v).ok()).filter(|&v| v != u16::MAX)
}

/// The block at `path`; `None` when there is none or it is empty.
pub(super) fn filled_block<'a>(s: &TagStruct<'a>, path: &str) -> Option<TagBlock<'a>> {
    s.field_path(path)?.as_block().filter(|block| !block.is_empty())
}

/// How many elements the block at `path` has.
pub(super) fn block_len(s: &TagStruct<'_>, path: &str) -> usize {
    filled_block(s, path).map_or(0, |block| block.len())
}

/// The one integer of every row of an index block (`instance indices`,
/// `seam indices`): its field has another name in every block.
pub(super) fn index_rows(s: &TagStruct<'_>, path: &str) -> Vec<i64> {
    let Some(block) = filled_block(s, path) else { return Vec::new() };
    let Some(name) = block.element(0).and_then(|row| row.fields().next().map(|field| field.name().to_owned())) else {
        return Vec::new();
    };
    block.iter().map(|row| row.int_or(&name, -1)).collect()
}

/// The first integer that `R` wants, of every row of the block at `path`; -1
/// where a row has none.
pub(super) fn int_rows<R: Reads>(s: &TagStruct<'_>, path: &str) -> Vec<i64> {
    let Some(block) = filled_block(s, path) else { return Vec::new() };
    let plan = block.plan::<R>();
    match block.column(&plan, 0) {
        Some(column) => (0..column.len()).map(|row| column.int(row)).collect(),
        None => block.iter().map(|row| row.planned(&plan, 0).and_then(|field| field.value()?.int_any()).map_or(-1, |v| v as i64)).collect(),
    }
}

struct LeafFields;

impl Reads for LeafFields {
    const FIELDS: &'static [Want] = &[Want::new("cluster")];
}

/// The leaf to cluster table (`leaves[i]/cluster`).
pub(super) fn read_leaves(root: &TagStruct<'_>) -> Vec<u16> {
    int_rows::<LeafFields>(root, "leaves").into_iter().map(|cluster| u16::try_from(cluster).unwrap_or(NO_CLUSTER)).collect()
}

/// What the readers take of a gen3 part.
struct PartFields;

impl Reads for PartFields {
    const FIELDS: &'static [Want] = &[
        Want::options("part flags", &["is water surface"]),
        Want::new("index count"),
        Want::new("budget vertex count"),
    ];
}

/// The render geometry's mesh records, without their vertices.
#[derive(Default)]
struct MeshRecords {
    meshes: Vec<MeshInfo>,
    /// Per mesh, its `instance buckets`.
    buckets: Vec<Vec<InstanceBucket>>,
    budgets: Vec<MeshBudget>,
    water: Vec<WaterPartRef>,
}

/// `render geometry/meshes`, only the fields that are wanted: a record's
/// other blocks grow with the vertices.
fn read_meshes(root: &TagStruct<'_>) -> MeshRecords {
    let mut out = MeshRecords::default();
    let Some(meshes) = filled_block(root, "render geometry/meshes") else { return out };
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        let flags = mesh.field("mesh flags");
        let flag = |name: &str| flags.as_ref().and_then(|flags| flags.flag(name)).is_some_and(|flag| flag.is_set());
        let parts = filled_block(&mesh, "parts");
        let mut budget = MeshBudget::default();
        if let Some(parts) = &parts {
            let plan = parts.plan::<PartFields>();
            let (part_flags, indices, vertices) = (parts.column(&plan, 0), parts.column(&plan, 1), parts.column(&plan, 2));
            for part in 0..parts.len() {
                if part_flags.is_some_and(|flags| flags.bits(part) & 1 == 1) {
                    out.water.push(WaterPartRef { mesh: mesh_index as u16, part: part as u16 });
                }
                let sum = |column: Option<Column<'_>>| column.map_or(0, |column| column.int(part));
                budget.index_count = budget.index_count.wrapping_add(sum(indices) as u32);
                budget.budget_vertex_count = budget.budget_vertex_count.wrapping_add(u32::from(sum(vertices) as u16));
            }
        }
        out.meshes.push(MeshInfo {
            vertex_type: MeshVertexType::of_mesh(&mesh).unwrap_or_default(),
            prt_vertex_type: mesh.read_enum_name("PRT vertex type").and_then(|name| PrtVertexType::from_schema_name(&name)).unwrap_or_default(),
            part_count: parts.map_or(0, |parts| parts.len() as u32),
            has_vertex_color: flag("mesh has vertex color"),
            has_per_instance_lighting: flag("mesh has per-instance lighting (do not modify)"),
            has_no_lightmap: flag("mesh has no lightmap"),
        });
        out.budgets.push(budget);
        out.buckets.push(
            mesh.elements("instance buckets")
                .iter()
                .map(|bucket| InstanceBucket {
                    mesh: field_index(bucket, "mesh index"),
                    definition: field_index(bucket, "definition index"),
                    instances: index_rows(bucket, "instances").into_iter().filter_map(index16).collect(),
                })
                .collect(),
        );
    }
    out
}

/// A structure BSP of Halo 3 onward.
fn structure_bsp_read_gen3(root: &TagStruct<'_>, game: GameId) -> Result<StructureBspModel, StructureError> {
    let import_checksum = root
        .read_int_any("import info checksum")
        .or_else(|| root.read_int_any("Checksum from Structure BSP"))
        .ok_or_else(|| StructureError::Missing("import info checksum".into()))? as u32;
    let MeshRecords { meshes, buckets, budgets, water } = read_meshes(root);

    let (cluster_records, _) = decode_block::<StructureCluster>(*root, "clusters", game);
    let cluster_block = filled_block(root, "clusters");
    let clusters: Vec<StructureClusterInfo> = cluster_records
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            let mesh = c.mesh_index.and_then(index16);
            let row = cluster_block.as_ref().and_then(|block| block.element(ci));
            let flag = |name| row.as_ref().is_some_and(|row| row.has_flag("flags", name));
            // `seam indices` is a block of chars in the tags and a data field
            // in the merged type: read it from the tag.
            let seam_indices = row
                .as_ref()
                .map(|cluster| index_rows(cluster, "seam indices").into_iter().map(|seam| seam as i8).collect())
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
                    is_the_sky: flag("is the sky"),
                    decorators_are_lit: flag("decorators are lit"),
                },
                instance_buckets: mesh.and_then(|m| buckets.get(usize::from(m))).cloned().unwrap_or_default(),
                decorator_group_count: c.decorator_blocks.as_ref().map_or(0, Vec::len) as u16,
                cubemaps: c.cubemaps.iter().flatten().map(|m| (m.scenario_cubemap_index, m.cubemap_bitmap_index)).collect(),
                seam_indices,
                bounds: [c.bounds_x.unwrap_or_default(), c.bounds_y.unwrap_or_default(), c.bounds_z.unwrap_or_default()],
                shared_parts: Vec::new(),
            }
        })
        .collect();

    let (instance_records, _) = decode_block::<StructureInstancedGeometryInstance>(*root, "instanced geometry instances", game);
    let instance_block = filled_block(root, "instanced geometry instances");
    let flag_bits =
        InstanceFlagBits::of(instance_block.as_ref().and_then(|block| block.element(0)).and_then(|instance| instance.field("flags")));
    let instances = instance_records
        .iter()
        .enumerate()
        .map(|(index, i)| {
            // Numbers and bits that are merged or compared as stored: the
            // generated types move them to their own order.
            let row = instance_block.as_ref().and_then(|block| block.element(index));
            let stored = |name: &str| row.as_ref().and_then(|row| row.read_int_any(name));
            InstanceInfo {
                definition: i.definition_block_index.index.and_then(|d| u16::try_from(d).ok()),
                transform: RealMatrix4x3 { scale: i.scale, forward: i.forward, left: i.left, up: i.up, position: i.position },
                flags: flag_bits.named(stored("flags").unwrap_or(0) as u64),
                lightmapping_policy: i.lightmapping_policy.name().map(LightmappingPolicy::from_name).unwrap_or_default(),
                lightmap_texcoord_block: i.lightmap_texcoord_block_index.and_then(index16),
                cubemap_index: i.cubemap_sample_0.as_ref().map(|s| s.bitmap_index).or(i.cubemap_0_bitmap_index),
                world_sphere_center: i.world_bounding_sphere_center.unwrap_or_default(),
                world_sphere_radius: i.world_bounding_sphere_radius.unwrap_or(0.0),
                fade_pixels: (i.fade_screen_pixels_start.unwrap_or(0), i.fade_screen_pixels_end.unwrap_or(0)),
                mesh: i.mesh_index.and_then(index16),
                compression_index: i.compression_index.and_then(index16),
                imposter_transition_distance: i.imposter_transition_complete_distance.unwrap_or(0.0),
                imposter_policy: ImposterPolicy::from_stored(stored("imposter policy").unwrap_or(0) as i64),
                imposter_brightness: i.imposter_brightness.unwrap_or(0.0),
                light_channels: stored("Light Channels").map_or(u32::MAX, |channels| channels as u32),
                checksum: i.transform_checksum,
                name: i.name.0.clone(),
            }
        })
        .collect();

    let (materials, _) = decode_block::<GeometryMaterial>(*root, "materials", game);
    let materials = materials.iter().map(|m| m.render_method.as_ref().and_then(filled).unwrap_or_default()).collect();

    let (marker_records, _) = decode_block::<MarkerRecord>(*root, "markers", game);
    let markers: Vec<StructureMarker> = marker_records
        .into_iter()
        .map(|m| StructureMarker {
            name: m.name.unwrap_or_default(),
            rotation: m.rotation,
            position: m.position,
            marker_type: m.marker_type.and_then(|t| t.name()).map(str::to_owned),
            parameter: m.marker_parameter.unwrap_or_default(),
        })
        .collect();

    let surfaces = SurfaceBlocks {
        small: "structure surfaces",
        large: "large structure surfaces",
        mapping: "structure surface to triangle mapping",
    }
    .read(root, has_large_collision(root), |section| clusters.get(usize::from(section))?.mesh);
    let compression = read_compression(root);

    Ok(StructureBspModel {
        definitions: read_instance_definitions(root),
        marker_lights: read_marker_lights(root, &markers),
        materials,
        leaves: read_leaves(root),
        markers,
        environment_objects: read_environment_objects(root, game),
        water,
        meshes,
        compression_info_count: compression.len() as u32,
        instance_geometry_tag_instance_count: root.read_int_any("Instance Geometry Tag Instance Count").map(|count| count as i32),
        external_reference_count: block_len(root, "external references") as u32,
        lighting_info: root.reference("structure lighting_info").map(owned),
        instance_imposters: root.reference("instance imposters").map(owned),
        compression,
        has_render_geometry: block_len(root, "render geometry/meshes") > 0
            && root.elements("render geometry/per mesh temporary").iter().any(|mesh| block_len(mesh, "raw vertices") > 0),
        surfaces,
        collision_materials: root
            .elements("collision materials")
            .iter()
            .map(|material| CollisionMaterialInfo {
                render_method: material.reference("render method").map(owned),
                runtime_global_material: material.int_or("runtime global material index", -1) as i16,
                seam_mapping: field_index(material, "seam mapping index"),
                is_seam: material.field("flags").and_then(|flags| flags.flag("is seam")).is_some_and(|flag| flag.is_set()),
            })
            .collect(),
        instance_groups: structure_instance_groups_read(root).map(Arc::new),
        merge_inputs: match game {
            GameId::Halo4 | GameId::Halo2Amp => Arc::new(PrefabMergeInputs::read(root, flag_bits, budgets)),
            GameId::HaloCe
            | GameId::Halo2
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => Arc::default(),
        },
        clusters,
        instances,
        ..StructureBspModel::empty(game, import_checksum)
    })
}

/// Whether the structure's collision is the large one: its small `collision
/// bsp` is not there.
fn has_large_collision(root: &TagStruct<'_>) -> bool {
    block_len(root, &format!("{RAW_ITEMS}/collision bsp")) != 1 && block_len(root, &format!("{RAW_ITEMS}/large collision bsp")) > 0
}

/// Where a structure or an instance definition keeps its surfaces.
struct SurfaceBlocks {
    small: &'static str,
    large: &'static str,
    mapping: &'static str,
}

/// A surface's run of mapping rows.
struct SurfaceRunFields;

impl Reads for SurfaceRunFields {
    const FIELDS: &'static [Want] = &[
        Want::new("first_structure_surface_to_triangle_mapping_index"),
        Want::new("structure_surface_to_triangle_mapping_count"),
    ];
}

/// A mapping row: the last index of its triangle in the mesh's index buffer
/// and, for the structure, the cluster whose mesh it is (Ares
/// `structure_bsp_definitions.h:174-185`; the tag names the first field
/// `triangle_index`). Reach and later keep both in one dword.
struct MappingFields;

impl Reads for MappingFields {
    const FIELDS: &'static [Want] = &[Want::new("triangle_index"), Want::new("section_index"), Want::new("manual byteswarp1")];
}

impl SurfaceBlocks {
    /// `large`: the collision these surfaces number is the large one.
    /// `mesh_of`: the mesh of a mapping row's section.
    fn read(&self, s: &TagStruct<'_>, large: bool, mesh_of: impl Fn(u16) -> Option<u16>) -> SurfaceTriangles {
        let (small, big) = (filled_block(s, self.small), filled_block(s, self.large));
        let (Some(surfaces), Some(mapping)) = (if large { big.or(small) } else { small.or(big) }, filled_block(s, self.mapping)) else {
            return SurfaceTriangles::default();
        };
        let plan = mapping.plan::<MappingFields>();
        let columns = [0, 1, 2].map(|field| mapping.column(&plan, field));
        let rows: Vec<Option<(u16, u32)>> = (0..mapping.len())
            .map(|row| {
                let stored = |field: usize| columns[field].map(|column| column.int(row));
                let (last, section) = match stored(0) {
                    Some(last) => (u32::from(last as u16), stored(1).unwrap_or(-1) as u16),
                    None => unpack_surface_triangle_mapping(stored(2).unwrap_or(-1) as u32),
                };
                let triangle = (last.wrapping_add(1) / 3).checked_sub(1)?;
                Some((mesh_of(section)?, triangle))
            })
            .collect();
        let plan = surfaces.plan::<SurfaceRunFields>();
        let columns = [0, 1].map(|field| surfaces.column(&plan, field));
        // The small rows hold two unsigned words that the tag calls signed.
        let wide = surfaces.element_size() >= 8;
        let runs = (0..surfaces.len()).map(|row| {
            let [first, count] = columns.map(|column| {
                let stored = column.map_or(0, |column| column.int(row));
                if wide { u32::try_from(stored).unwrap_or(0) } else { u32::from(stored as u16) }
            });
            (first, count)
        });
        SurfaceTriangles::from_runs(runs, &rows)
    }
}

impl SurfaceTriangles {
    fn heap_bytes(&self) -> usize {
        size_of_val(&*self.starts) + size_of_val(&*self.triangles)
    }
}

/// A Reach-layout mapping dword as `(last triangle index, section)`: the
/// triangle from bits 12 to 31, the section from bits 0 to 11, 0xFFF for none
/// (`convert_structure_surface_to_triangle_mapping_v1_to_v2`, Halo 4 Xbox 360
/// 0x82FF3F20).
fn unpack_surface_triangle_mapping(dword: u32) -> (u32, u16) {
    let section = (dword & 0xFFF) as u16;
    (dword >> 12, if section == 0xFFF { u16::MAX } else { section })
}

/// The collision surfaces moved to the triangles of the drawn copy in the
/// lightmap, which keeps each mesh's triangles in another order (Reach
/// 0x14016D900, Halo 4 0x14018EFF0, Halo 2 Anniversary 0x14018A610). Halo 4
/// and Halo 2 Anniversary move the structure's surfaces only, Reach those of
/// the instance definitions too; the other games have no mapping. Nothing is
/// done when the lightmap was made from another import of the structure, or
/// when the tag stores its mapping moved already. `lightmap` must be valid
/// for `model`: the structure's own meshes are drawn otherwise.
pub fn remap_surfaces(model: &mut StructureBspModel, lightmap: &LightmapBsp) {
    /// `surface to triangle mapping remapped`, the same bit in all three.
    const REMAPPED: u32 = 1 << 1;
    let definitions_too = match model.game {
        GameId::HaloReach => true,
        GameId::Halo4 | GameId::Halo2Amp => false,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return,
    };
    if lightmap.import_checksum != model.import_checksum || model.flags & REMAPPED != 0 {
        return;
    }
    model.surfaces.remap(&lightmap.triangle_mapping);
    if definitions_too {
        for definition in &mut model.definitions {
            definition.surfaces.remap(&lightmap.triangle_mapping);
        }
    }
}

/// Every `compression info` of the structure's render geometry.
fn read_compression(root: &TagStruct<'_>) -> Vec<CompressionBounds> {
    root.elements("render geometry/compression info")
        .iter()
        .map(|info| {
            // Six floats in a row, `min, max` by axis, in two fields that the
            // definitions call points.
            let (first, second) = (info.read_point3d("position bounds 0"), info.read_point3d("position bounds 1"));
            let (u, v) = (info.read_point2d("texcoord bounds 0"), info.read_point2d("texcoord bounds 1"));
            CompressionBounds {
                position: [[first.x, first.y], [first.z, second.x], [second.y, second.z]],
                texcoord: [[u.x, u.y], [v.x, v.y]],
            }
        })
        .collect()
}

/// Each marker's light, parallel to `markers`; empty without a palette.
fn read_marker_lights(root: &TagStruct<'_>, markers: &[StructureMarker]) -> Vec<MarkerLight> {
    let palette: Vec<Option<TagReference>> =
        root.elements("marker light palette").iter().map(|entry| entry.reference("light tag").map(owned)).collect();
    if palette.is_empty() {
        return Vec::new();
    }
    let indices = root.elements("marker light palette index");
    markers
        .iter()
        .enumerate()
        .map(|(marker, at)| MarkerLight {
            name: at.name.clone(),
            light: indices.get(marker).and_then(|entry| entry.index("palette index")).and_then(|light| palette.get(light)?.clone()),
            position: [at.position.x, at.position.y, at.position.z],
            rotation: [at.rotation.i, at.rotation.j, at.rotation.k, at.rotation.w],
        })
        .collect()
}

/// Instance definitions, field by field: each element holds its collision
/// BSP, which only [`StructureParts::collision`] reads.
fn read_instance_definitions(root: &TagStruct<'_>) -> Vec<InstanceDefinitionInfo> {
    let compression = filled_block(root, "render geometry/compression info");
    root.elements(&format!("{RAW_ITEMS}/instanced geometries definitions"))
        .iter()
        .map(|d| {
            let mesh = field_index(d, "mesh index");
            let compression_index = field_index(d, "compression index");
            let bounds = compression_index.and_then(|ci| compression.as_ref()?.element(usize::from(ci)));
            let point2 = |b: &TagStruct<'_>, name: &str| {
                let p = b.read_point2d(name);
                [p.x, p.y]
            };
            InstanceDefinitionInfo {
                mesh,
                compression_index,
                bounding_sphere_center: d.read_point3d("bounding sphere center"),
                bounding_sphere_radius: d.real("bounding sphere radius"),
                position_bounds: bounds
                    .as_ref()
                    .map(|b| [b.read_point3d("position bounds 0"), b.read_point3d("position bounds 1")])
                    .unwrap_or_default(),
                texcoord_bounds: bounds
                    .as_ref()
                    .map(|b| [point2(b, "texcoord bounds 0"), point2(b, "texcoord bounds 1")])
                    .unwrap_or_default(),
                checksum: d.int("checksum") as i32,
                surfaces: SurfaceBlocks { small: "surfaces", large: "large surfaces", mapping: "surface to triangle mapping" }
                    .read(d, false, |_| mesh),
                has_render_bsp: block_len(d, "render bsp") > 0,
            }
        })
        .collect()
}

/// Environment objects with their palette entries resolved.
pub(super) fn read_environment_objects(root: &TagStruct<'_>, game: GameId) -> Vec<EnvironmentObject> {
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
                definition: entry.and_then(|e| filled(&e.definition)),
                model: entry.and_then(|e| filled(&e.model)),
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
        GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => level.collision.cluster_at(level.active, p).is_none(),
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
