//! Schema-faithful walker for the `render_model` (mode) tag.
//!
//! This module mirrors the `definitions/halo3_mcc/render_model.json`
//! schema **1:1**: every block/struct/field in the schema maps to a
//! field on the public type tree below, with the same nesting. Type
//! names are PascalCase with the `_block`/`_struct`/`_definition`
//! suffixes stripped (`render_model_region_block` -> [`Region`]); field
//! names are snake_case.
//!
//! On top of the faithful tree, a **render-oriented derived layer**
//! ([`RenderMesh`] + [`RenderVertex`]) is provided via
//! [`RenderModel::derive_render_meshes`] and the `extract_*` free
//! functions. The derived layer does what a renderer actually needs and
//! the raw schema tree does not: decompress vertex positions/texcoords
//! through the per-mesh compression bounds, decode triangle strips to
//! triangle lists (per-subpart when a part declares subparts), and
//! resolve each part's transparent sort position. It carries only what a
//! caller reads: water, PRT and the other per-mesh signals stay on the
//! faithful tree. The derived layer is also reusable on
//! `scenario_structure_bsp` (sbsp) and the per-BSP lightmap tag, since
//! all three share the `s_render_geometry` schema.
//!
//! Targets H3 / Reach MCC tags where every render mesh stores its
//! buffers inline under `render geometry/per mesh temporary[i]`.

use crate::tag_files::read_plan::{Reads, Want};
use crate::tag_files::tag_groups::{TagBlock, TagStruct};
use crate::tag_files::tag_fields::TagFieldData;
use crate::tag_files::single_tag_file::TagFile;
use crate::game::Game;
use crate::geometry::{
    h2_part_triangles, read_compression_bounds, read_mesh_indices, read_mesh_strip_indices, strip_to_list,
    strip_to_list_u32, CompressionBounds,
};
use crate::math::{RealOrientation, RealPlane3d, RealPoint2d, RealPoint3d, RealQuaternion, RealVector3d};
use crate::render_geometry::convert::{
    Gen3VertexRows, MeshFault, NodeIndexField, Row, RowFields, RowReader, Rows, StripIndexField, WordField, decompress,
    halo2_influences, halo2_vertex, halo2_vertex_rows, of_halo2_vertex, through_node_map, weighted_first,
};
use crate::render_geometry::VertexIn;
use crate::render_model_speartest::{SpeartestPart, SpeartestPartError};
use crate::typed_enums::{Enum, Flags};

//================================================================================
// Typed enums / flags (variants superset the schema option lists).
//================================================================================

/// `render_model_flags_definition` (word_flags).
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u16)]
pub enum RenderModelFlags {
    #[strum(serialize = "UNUSED")] Unused = 0,
    #[strum(serialize = "UNUSED2")] Unused2 = 1,
    #[strum(serialize = "has node maps")] HasNodeMaps = 2,
    // Reach/H4 union (on-disk bit comes from each tag's schema; discriminants
    // here are just canonical indices appended past the H3 set).
    #[strum(serialize = "sun as vmf light")] SunAsVmfLight = 3,
    #[strum(serialize = "this is supposed to be a sky")] ThisIsSupposedToBeASky = 4,
    #[strum(serialize = "has fur shader")] HasFurShader = 5,
    #[strum(serialize = "is hologram")] IsHologram = 6,
}

/// `render_geometry_flags` (long_flags). Runtime-only (`*!`) bits whose
/// layout diverged across engines: H3 stops at bit 2 ("version 2"), while
/// Reach/H4 use on-disk bit 2 for "has valid budgets (really)" and add bits
/// 3-5. Both names are distinct variants; on-disk bit positions come from
/// each tag's own schema (the variant discriminant is only a canonical index
/// for the typed view), so `Version2` and `HasValidBudgets` coexisting at
/// different discriminants despite sharing on-disk bit 2 is intentional.
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u32)]
pub enum RenderGeometryFlags {
    #[strum(serialize = "processed")] Processed = 0,
    #[strum(serialize = "available")] Available = 1,
    #[strum(serialize = "version 2")] Version2 = 2,
    #[strum(serialize = "manual resource creation")] ManualResourceCreation = 3,
    #[strum(serialize = "keep raw geometry")] KeepRawGeometry = 4,
    #[strum(serialize = "dont use compressed vertex positions")] DontUseCompressedVertexPositions = 5,
    #[strum(serialize = "has valid budgets (really)")] HasValidBudgets = 6,
}

/// `part_flags` (byte_flags).
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u8)]
pub enum PartFlags {
    #[strum(serialize = "dislikes photons")] DislikesPhotons = 0,
    #[strum(serialize = "ignored by lightmapper")] IgnoredByLightmapper = 1,
    #[strum(serialize = "has transparent sorting plane")] HasTransparentSortingPlane = 2,
    #[strum(serialize = "is water surface")] IsWaterSurface = 3,
    #[strum(serialize = "is hologram")] IsHologram = 4,
    // Reach/H4 union (on-disk bit comes from each tag's schema; discriminants
    // here are just canonical indices appended past the H3 set). Reach and H4
    // drift on a few names ("transparent"/"is transparent", "cannot render
    // single pass render"/"cannot single pass render", etc.) — both kept.
    #[strum(serialize = "per vertex lightmap part")] PerVertexLightmapPart = 5,
    #[strum(serialize = "debug flag instance part")] DebugFlagInstancePart = 6,
    #[strum(serialize = "subparts has uberlights info")] SubpartsHasUberlightsInfo = 7,
    #[strum(serialize = "draw cull distance medium")] DrawCullDistanceMedium = 8,
    #[strum(serialize = "draw cull distance close")] DrawCullDistanceClose = 9,
    #[strum(serialize = "draw cull rendering shields")] DrawCullRenderingShields = 10,
    #[strum(serialize = "cannot render single pass render")] CannotRenderSinglePassRender = 11,
    #[strum(serialize = "transparent")] Transparent = 12,
    #[strum(serialize = "cannot render two pass")] CannotRenderTwoPass = 13,
    #[strum(serialize = "cannot single pass render")] CannotSinglePassRender = 14,
    #[strum(serialize = "is transparent")] IsTransparent = 15,
    #[strum(serialize = "cannot two pass")] CannotTwoPass = 16,
    #[strum(serialize = "transparent should output depth for DoF")] TransparentShouldOutputDepthForDof = 17,
    #[strum(serialize = "do not include in static lightmap")] DoNotIncludeInStaticLightmap = 18,
    #[strum(serialize = "do not include in PVS generation")] DoNotIncludeInPvsGeneration = 19,
    #[strum(serialize = "draw cull rendering active camo")] DrawCullRenderingActiveCamo = 20,
}

/// `e_geometry_part_type` (Ares `geometry_definitions_new.h:25`). Stored
/// per render-geometry part as a `char_integer` (not a schema enum), so
/// it's decoded value→variant here rather than via the by-name
/// `Enum<T,U>` machinery. Drives per-part render-pass routing in the
/// engine's `c_structure_renderer::submit_visibility`:
///   - `part_is_renderable @ 0x18069eb90` skips `LightmapOnly` parts
///     entirely (invisible `z_invis_lightquad` surfaces baked only to
///     feed the offline lightmapper).
///   - the remainder route by `is_transparent ? Transparent : (type & 3)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(i8)]
pub enum GeometryPartType {
    #[default]
    #[strum(serialize = "opaque not drawn")] OpaqueNotDrawn = 0,
    #[strum(serialize = "opaque shadow only")] OpaqueShadowOnly = 1,
    #[strum(serialize = "opaque shadow casting")] OpaqueShadowCasting = 2,
    #[strum(serialize = "opaque non shadowing")] OpaqueNonShadowing = 3,
    #[strum(serialize = "transparent")] Transparent = 4,
    #[strum(serialize = "lightmap only")] LightmapOnly = 5,
    /// ODST's second kind of part made for the lightmapper alone: the
    /// `light_blocker` slabs that keep a level's light out of the bake. The
    /// name is ours.
    #[strum(serialize = "light blocker")] LightBlocker = 6,
}

impl GeometryPartType {
    /// Decode the raw `char_integer`. Out-of-spec values (Halo only ever
    /// emits 0..=5, ODST 6 too) fall back to `OpaqueNotDrawn` — the safe "has geometry
    /// but don't draw in the opaque passes" default.
    pub fn from_raw(v: i8) -> Self {
        <Self as num_traits::FromPrimitive>::from_i8(v).unwrap_or(Self::OpaqueNotDrawn)
    }

    /// Whether `game` keeps the part for its lightmapper and never draws it.
    /// Halo 3 Sapien 0x14082D410 refuses type 5; ODST Sapien 0x1408BA090
    /// refuses 5 and 6.
    pub fn is_for_lightmapper(self, game: crate::game::GameId) -> bool {
        match self {
            Self::LightmapOnly => true,
            Self::LightBlocker => game == crate::game::GameId::Halo3Odst,
            _ => false,
        }
    }
}

/// `mesh_flags` (byte_flags). Shared global render-geometry mesh flags.
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u8)]
pub enum MeshFlags {
    #[strum(serialize = "mesh has vertex color")] MeshHasVertexColor = 0,
    #[strum(serialize = "use region index for sorting")] UseRegionIndexForSorting = 1,
    #[strum(serialize = "use vertex buffers for indices")] UseVertexBuffersForIndices = 2,
    #[strum(serialize = "mesh has per-instance lighting (do not modify)")] MeshHasPerInstanceLighting = 3,
    #[strum(serialize = "mesh is unindexed (do not modify)")] MeshIsUnindexed = 4,
    // Reach/H4 union (on-disk bit comes from each tag's schema; discriminants
    // here are just canonical indices appended past the H3 set).
    #[strum(serialize = "subpart were merged")] SubpartWereMerged = 5,
    #[strum(serialize = "mesh has fur")] MeshHasFur = 6,
    #[strum(serialize = "mesh has decal")] MeshHasDecal = 7,
    #[strum(serialize = "mesh doesnt use compressed position")] MeshDoesntUseCompressedPosition = 8,
    #[strum(serialize = "use uncompressed vertex format")] UseUncompressedVertexFormat = 9,
    #[strum(serialize = "mesh is PCA")] MeshIsPca = 10,
    #[strum(serialize = "mesh compression determined")] MeshCompressionDetermined = 11,
    #[strum(serialize = "mesh has authored lightmap texture coords")] MeshHasAuthoredLightmapTexcoords = 12,
    #[strum(serialize = "mesh has a useful set of second texture coords")] MeshHasUsefulSecondTexcoords = 13,
    #[strum(serialize = "mesh has no lightmap")] MeshHasNoLightmap = 14,
    #[strum(serialize = "per vertex lighting")] PerVertexLighting = 15,
}

/// `compression_flags` (word_flags).
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u16)]
pub enum CompressionFlags {
    #[strum(serialize = "compressed position")] CompressedPosition = 0,
    #[strum(serialize = "compressed texcoord")] CompressedTexcoord = 1,
    // Reach/H4 union.
    #[strum(serialize = "compression optimized")] CompressionOptimized = 2,
}

/// `per_mesh_raw_data_flags` (long_flags).
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u32)]
pub enum PerMeshRawDataFlags {
    #[strum(serialize = "indices are triangle strips")] IndicesAreTriangleStrips = 0,
    #[strum(serialize = "indices are triangle lists")] IndicesAreTriangleLists = 1,
    #[strum(serialize = "indices are quad lists")] IndicesAreQuadLists = 2,
}

/// `mesh_vertex_type_definition` (char_enum): the union of every game's
/// options. The one vertex-type enum in the crate: the GPU buffer decoder
/// ([`crate::render_geometry::decode_vertex_buffer`]) dispatches on it too, and
/// [`crate::render_geometry::MeshVertexType`] is this type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(i8)]
pub enum MeshVertexType {
    #[default]
    #[strum(serialize = "world")] World = 0,
    #[strum(serialize = "rigid")] Rigid = 1,
    #[strum(serialize = "skinned")] Skinned = 2,
    #[strum(serialize = "particle_model")] ParticleModel = 3,
    #[strum(serialize = "flat world")] FlatWorld = 4,
    #[strum(serialize = "flat rigid")] FlatRigid = 5,
    #[strum(serialize = "flat skinned")] FlatSkinned = 6,
    #[strum(serialize = "screen")] Screen = 7,
    #[strum(serialize = "debug")] Debug = 8,
    #[strum(serialize = "transparent")] Transparent = 9,
    #[strum(serialize = "particle")] Particle = 10,
    #[strum(serialize = "contrail")] Contrail = 11,
    #[strum(serialize = "light_volume")] LightVolume = 12,
    #[strum(serialize = "chud_simple")] ChudSimple = 13,
    #[strum(serialize = "chud_fancy")] ChudFancy = 14,
    #[strum(serialize = "decorator")] Decorator = 15,
    #[strum(serialize = "position only")] PositionOnly = 16,
    #[strum(serialize = "patchy_fog")] PatchyFog = 17,
    #[strum(serialize = "water")] Water = 18,
    #[strum(serialize = "ripple")] Ripple = 19,
    #[strum(serialize = "implicit geometry")] ImplicitGeometry = 20,
    #[strum(serialize = "beam")] Beam = 21,
    // Reach/H4 union. Discriminants 22-53 match the on-disk option index; the
    // few Reach/H4 name drifts (29, 30) are aliased, and H4's `unused0`/`unused1`
    // (on-disk 11/21, where H3 has contrail/beam) get appended indices. The
    // preview never reads this value (vertices decode from the buffer format),
    // so the only requirement is that resolve-by-name finds a variant.
    #[strum(serialize = "world_tessellated")] WorldTessellated = 22,
    #[strum(serialize = "rigid_tessellated")] RigidTessellated = 23,
    #[strum(serialize = "skinned_tessellated")] SkinnedTessellated = 24,
    #[strum(serialize = "shader_cache")] ShaderCache = 25,
    #[strum(serialize = "structure_instance_imposter")] StructureInstanceImposter = 26,
    #[strum(serialize = "object_instance_imposter")] ObjectInstanceImposter = 27,
    #[strum(serialize = "rigid compressed")] RigidCompressed = 28,
    #[strum(serialize = "skinned uncompressed")] SkinnedUncompressed = 29,
    #[strum(serialize = "light volume precompiled", serialize = "light_volume_precompiled")] LightVolumePrecompiled = 30,
    #[strum(serialize = "blendshape_rigid")] BlendshapeRigid = 31,
    #[strum(serialize = "blendshape_rigid_blendshaped")] BlendshapeRigidBlendshaped = 32,
    #[strum(serialize = "rigid_blendshaped")] RigidBlendshaped = 33,
    #[strum(serialize = "blendshape_skinned")] BlendshapeSkinned = 34,
    #[strum(serialize = "blendshape_skinned_blendshaped")] BlendshapeSkinnedBlendshaped = 35,
    #[strum(serialize = "skinned_blendshaped")] SkinnedBlendshaped = 36,
    #[strum(serialize = "VirtualGeometryHWtess")] VirtualGeometryHwTess = 37,
    #[strum(serialize = "VirtualGeometryMemexport")] VirtualGeometryMemexport = 38,
    #[strum(serialize = "position_only")] PositionOnlyUnderscore = 39,
    #[strum(serialize = "VirtualGeometryDebug")] VirtualGeometryDebug = 40,
    #[strum(serialize = "blendshapeRigidCompressed")] BlendshapeRigidCompressed = 41,
    #[strum(serialize = "skinnedUncompressedBlendshaped")] SkinnedUncompressedBlendshaped = 42,
    #[strum(serialize = "blendshapeSkinnedCompressed")] BlendshapeSkinnedCompressed = 43,
    #[strum(serialize = "tracer")] Tracer = 44,
    #[strum(serialize = "polyart")] Polyart = 45,
    #[strum(serialize = "vectorart")] Vectorart = 46,
    #[strum(serialize = "rigid_boned")] RigidBoned = 47,
    #[strum(serialize = "rigid_boned_2uv")] RigidBoned2Uv = 48,
    #[strum(serialize = "blendshape_skinned_2uv")] BlendshapeSkinned2Uv = 49,
    #[strum(serialize = "blendshape_skinned_2uv_blendshaped")] BlendshapeSkinned2UvBlendshaped = 50,
    #[strum(serialize = "skinned_2uv_blendshaped")] Skinned2UvBlendshaped = 51,
    #[strum(serialize = "polyartUV")] PolyartUv = 52,
    #[strum(serialize = "blendshape_skinned_uncompressed_blendshaped")] BlendshapeSkinnedUncompressedBlendshaped = 53,
    #[strum(serialize = "unused0")] Unused0 = 54,
    #[strum(serialize = "unused1")] Unused1 = 55,
    // Reach, Halo 4 and H2A end the list with `bink` (on-disk 54 in Halo 4).
    #[strum(serialize = "bink")] Bink = 56,
    // A `RigidCompressed` vertex with four bone indices and four weights
    // appended, 24 bytes: Reach's vehicles and bipeds use it where MCC's own
    // tags use `skinned`. Its own format, not an alias of `skinned
    // uncompressed`; the buffer decoder depends on telling them apart.
    #[strum(serialize = "skinned compressed")] SkinnedCompressed = 57,
}

/// A mesh's `vertex type` (the generated `vertex_type`, every gen3 game's
/// list merged) by its option name. Every option has a variant; one a later
/// definition adds is an [`UnmappedOption`](blam_tags_definitions::runtime::UnmappedOption).
impl TryFrom<blam_tags_definitions::geometry::geometry_definitions::MeshVertexType> for MeshVertexType {
    type Error = blam_tags_definitions::runtime::UnmappedOption;

    fn try_from(option: blam_tags_definitions::geometry::geometry_definitions::MeshVertexType) -> Result<Self, Self::Error> {
        use blam_tags_definitions::runtime::TagOptionList;
        option.name().parse().map_err(|_| blam_tags_definitions::runtime::UnmappedOption(option.name()))
    }
}

impl MeshVertexType {
    /// A vertex type whose mesh is bound whole to its `rigid node index`,
    /// its raw vertices' influences palette-local rather than the node to
    /// bind to.
    ///
    /// Halo 4's `render_model_build_skinning` (360 `midnight_tag_debug`,
    /// the assert at 0x82A6FA44, `model_skinning.cpp:350`; MCC
    /// `halo4_tag_test.exe` `sub_140793D80`) asserts that a mesh with a
    /// rigid node has a vertex type in {`world`, `rigid`, `unused0` (the
    /// engine's `rigid_2uv`), `rigid compressed`}; `rigid_boned` and
    /// `rigid_boned_2uv` are not in it and take their per-vertex nodes as a
    /// skinned mesh does. `flat rigid` is kept for the older games. Whether
    /// a mesh is rigid at all is its rigid node, as `mesh_rigid_node`
    /// decides: Halo 3's `world` meshes have none.
    pub fn is_rigid(self) -> bool {
        matches!(self, Self::World | Self::Rigid | Self::FlatRigid | Self::Unused0 | Self::RigidCompressed)
    }

    /// A mesh's `vertex type`, resolved by option name.
    pub fn of_mesh(mesh: &TagStruct<'_>) -> Option<Self> {
        use crate::typed_enums::SchemaEnum;
        mesh.read_enum_name("vertex type").and_then(|name| Self::from_schema_name(&name))
    }
}

/// `mesh_transfer_vertex_type_definition` (char_enum). Selects which
/// PRT entry point the engine remaps to at `render_mesh_part_default @
/// 0x18069EBC0` via `entry_point_remapping_0[transfer_vector_vertex_type]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(i8)]
pub enum PrtVertexType {
    #[default]
    #[strum(serialize = "No PRT")] None = 0,
    #[strum(serialize = "PRT Ambient")] Ambient = 1,
    #[strum(serialize = "PRT Linear")] Linear = 2,
    #[strum(serialize = "PRT Quadratic")] Quadratic = 3,
}

impl PrtVertexType {
    pub fn is_some(self) -> bool { !matches!(self, Self::None) }
}

/// `mesh_index_buffer_type_definition` (char_enum).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(i8)]
pub enum MeshIndexBufferType {
    #[default]
    #[strum(serialize = "DEFAULT")] Default = 0,
    #[strum(serialize = "line list")] LineList = 1,
    #[strum(serialize = "line strip")] LineStrip = 2,
    #[strum(serialize = "triangle list")] TriangleList = 3,
    #[strum(serialize = "triangle fan")] TriangleFan = 4,
    #[strum(serialize = "triangle strip")] TriangleStrip = 5,
    #[strum(serialize = "quad list")] QuadList = 6,
    // Reach, Halo 4 and H2A add `rect list` after `quad list`.
    #[strum(serialize = "rect list")] RectList = 7,
}

/// `geometry_material_property_type` (short_enum) — 9 options.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(i16)]
pub enum GeometryMaterialPropertyType {
    #[default]
    #[strum(serialize = "lightmap resolution")] LightmapResolution = 0,
    #[strum(serialize = "lightmap power")] LightmapPower = 1,
    #[strum(serialize = "lightmap half life")] LightmapHalfLife = 2,
    #[strum(serialize = "lightmap diffuse scale")] LightmapDiffuseScale = 3,
    #[strum(serialize = "lightmap photon fidelity")] LightmapPhotonFidelity = 4,
    #[strum(serialize = "lightmap translucency tint color")] LightmapTranslucencyTintColor = 5,
    #[strum(serialize = "lightmap transparency override")] LightmapTransparencyOverride = 6,
    #[strum(serialize = "lightmap additive transparency")] LightmapAdditiveTransparency = 7,
    #[strum(serialize = "lightmap ignore default res scale")] LightmapIgnoreDefaultResScale = 8,
}

//================================================================================
// Error
//================================================================================

/// Errors from render_model extraction.
#[derive(Debug)]
pub enum RenderModelError {
    /// A required field was missing from the tag — schema mismatch or
    /// the field was empty in the instance. Carries the dotted field path.
    MissingField(&'static str),
    /// As `MissingField`, for a path built at run time: the geometry
    /// readers serve several roots (`render geometry`, `imported
    /// geometry`, ...), and the error names the one actually read.
    MissingPath(String),
    /// The streams of a geometry part do not agree with each other.
    Malformed(String),
}

impl std::fmt::Display for RenderModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingField(p) => write!(f, "render_model is missing required field: {p}"),
            Self::MissingPath(p) => write!(f, "render_model is missing required field: {p}"),
            Self::Malformed(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for RenderModelError {}

//================================================================================
// Schema-faithful public type tree (mirrors render_model.json 1:1).
//================================================================================

/// Root `render_model_block_struct`.
///
/// NOTE: the schema's `errors` block (`global_error_report_categories_block`)
/// is intentionally NOT mirrored here — it is authoring-only error/warning
/// reporting data with no runtime/render meaning.
#[derive(Debug, Clone, Default)]
pub struct RenderModel {
    pub name: String,
    pub flags: Flags<RenderModelFlags, u16>,
    pub regions: Vec<Region>,
    pub instance_placements: Vec<InstancePlacement>,
    /// The mesh whose subparts [`Self::instance_placements`] draw, one each.
    pub instance_mesh_index: Option<usize>,
    pub nodes: Vec<Node>,
    pub marker_groups: Vec<MarkerGroup>,
    pub materials: Vec<Material>,
    /// The raw `render geometry` tree. Empty from [`Self::from_tag`], which
    /// does not decode it; see [`Self::read_raw_geometry`].
    pub render_geometry: Geometry,
    pub sky_lights: Vec<SkyLight>,
    pub default_lightprobe: Option<DefaultLightprobe>,
    pub volume_samples: Vec<VolumeSample>,
    /// `runtime node orientations!` block — tool.exe-baked bind-pose
    /// snapshot (one [`NodeOrientation`] per node). Empty for extracted
    /// tags that strip runtime blocks.
    pub default_node_orientations: Vec<NodeOrientation>,
}

/// `render_model_region_block`.
#[derive(Debug, Clone)]
pub struct Region {
    pub name: String,
    pub permutations: Vec<Permutation>,
}

/// `render_model_permutation_block`.
#[derive(Debug, Clone)]
pub struct Permutation {
    pub name: String,
    pub mesh_index: i16,
    pub mesh_count: i16,
    /// `instance mask 0-31 / 32-63 / 64-95 / 96-127` long_flags packed
    /// as a 128-bit mask (each entry is one u32 word).
    pub instance_mask: [u32; 4],
}

/// `global_render_model_instance_placement_block`.
#[derive(Debug, Clone)]
pub struct InstancePlacement {
    pub name: String,
    pub node_index: i16,
    pub scale: f32,
    pub forward: RealVector3d,
    pub left: RealVector3d,
    pub up: RealVector3d,
    pub position: RealPoint3d,
}

/// `render_model_node_block`. Field order follows the schema's
/// "Old Mistakes Die Hard" explanation: the on-disk inverse layout is
/// `inverse forward / left / up / position` then `inverse scale`.
#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub parent_node: i16,
    pub first_child_node: i16,
    pub next_sibling_node: i16,
    pub default_translation: RealPoint3d,
    pub default_rotation: RealQuaternion,
    pub inverse_forward: RealVector3d,
    pub inverse_left: RealVector3d,
    pub inverse_up: RealVector3d,
    pub inverse_position: RealPoint3d,
    pub inverse_scale: f32,
    pub distance_from_parent: f32,
}

/// `render_model_marker_group_block`.
#[derive(Debug, Clone)]
pub struct MarkerGroup {
    pub name: String,
    pub markers: Vec<Marker>,
}

/// `render_model_marker_block`.
#[derive(Debug, Clone, Copy)]
pub struct Marker {
    pub region_index: i8,
    pub permutation_index: i8,
    /// The node the marker hangs from, `0..=255`. The engine stores it as an
    /// `unsigned char` with no NONE value (Ares `render_model_marker`,
    /// `models/render_model_definitions.h`; `models/render_models.cpp` reads
    /// it unsigned and asserts it is a valid node), so nodes 128-255 are
    /// those nodes whether the schema types the byte `char_integer` or
    /// `byte_integer`. `-1` only where the field is absent.
    pub node_index: i16,
    pub translation: RealPoint3d,
    pub rotation: RealQuaternion,
    pub scale: f32,
}

/// `global_geometry_material_block`.
#[derive(Debug, Clone)]
pub struct Material {
    /// `render method` tag_reference — Halo-style relative path (no
    /// extension). Empty when the tag_ref was null.
    pub render_method: String,
    /// Group FOURCC of the `render method` tag_reference (`rmsh`, `rmtr`,
    /// `rmw `, …). Zero when the tag_ref was null.
    pub render_method_group: u32,
    pub properties: Vec<MaterialProperty>,
    pub imported_material_index: i32,
    pub breakable_surface_index: i8,
}

impl Material {
    /// File extension matching [`Self::render_method_group`] — e.g.
    /// `"shader_terrain"` for `rmtr`. Pair with [`Self::render_method`]
    /// and `paths::resolve_tag_path` to locate the on-disk tag file.
    pub fn shader_extension(&self) -> &'static str {
        crate::paths::group_tag_to_extension(self.render_method_group).unwrap_or("shader")
    }

    /// Shader basename (filename without extension/directory). Stable
    /// for dedupe / default-material keying.
    pub fn shader_name(&self) -> String {
        crate::geometry::tag_path_basename(&self.render_method).unwrap_or("default").to_owned()
    }
}

/// `global_geometry_material_property_block`.
#[derive(Debug, Clone, Copy)]
pub struct MaterialProperty {
    pub property_type: Enum<GeometryMaterialPropertyType, i16>,
    pub int_value: i16,
    pub long_value: i32,
    pub real_value: f32,
}

/// `global_render_geometry_struct`.
///
/// Schema blocks NOT mirrored here (decode skipped; see field docs):
/// - `user data` (`user_data_block`) — authoring PRT-info user-data blob.
/// - `per mesh mopp` (`per_mesh_mopp_block`) — collision MOPP codes.
/// - `per mesh subpart visibility` (`per_mesh_subpart_visibility_block`) —
///   per-subpart bounding spheres for runtime culling.
/// - `api resource` (`render_geometry_api_resource_definition`) — the
///   cache-only packed vertex/index buffer resource (loose tags carry
///   the raw data under `per mesh temporary` instead).
#[derive(Debug, Clone, Default)]
pub struct Geometry {
    pub flags: Flags<RenderGeometryFlags, u32>,
    pub meshes: Vec<Mesh>,
    pub compression_info: Vec<CompressionInfo>,
    pub part_sorting_position: Vec<SortingPosition>,
    pub per_mesh_temporary: Vec<PerMeshTemporary>,
    /// `per mesh node map` — one `Vec<u8>` (node-index list) per mesh.
    pub per_mesh_node_map: Vec<Vec<u8>>,
    pub per_mesh_prt_data: Vec<PerMeshPrtData>,
    pub per_instance_lightmap_texcoords: Vec<PerInstanceLightmapTexcoords>,
}

/// `global_mesh_block`.
///
/// `instance buckets` (`global_instance_bucket_block`) is decoded into
/// [`Self::instance_buckets`].
#[derive(Debug, Clone)]
pub struct Mesh {
    pub parts: Vec<Part>,
    pub subparts: Vec<Subpart>,
    pub vertex_buffer_indices: [u16; 8],
    pub index_buffer_index: i16,
    pub index_buffer_tessellation: i16,
    /// Held in the canonical index space (Reach and H4 name bits past 7),
    /// not the H3 byte the field is stored in.
    pub mesh_flags: Flags<MeshFlags, u32>,
    /// The node the mesh is bound to whole, as stored: the byte read
    /// unsigned, so nodes 128-255 keep their index, and `None` for NONE
    /// (`0xFF`) or an absent field. Not checked against the vertex type;
    /// [`RenderMesh::rigid_node_index`] is the decoded answer.
    pub rigid_node_index: Option<i16>,
    pub vertex_type: Enum<MeshVertexType, i8>,
    pub prt_vertex_type: Enum<PrtVertexType, i8>,
    pub index_buffer_type: Enum<MeshIndexBufferType, i8>,
    pub instance_buckets: Vec<InstanceBucket>,
    pub water_indices_start: Vec<u16>,
}

/// `global_instance_bucket_block`.
#[derive(Debug, Clone)]
pub struct InstanceBucket {
    pub mesh_index: i16,
    pub definition_index: i16,
    pub instances: Vec<u16>,
}

/// `part_block`.
#[derive(Debug, Clone)]
pub struct Part {
    pub render_method_index: i16,
    pub transparent_sorting_index: i16,
    pub index_start: i16,
    pub index_count: i16,
    pub subpart_start: i16,
    pub subpart_count: i16,
    pub part_type: GeometryPartType,
    /// Held in the canonical index space (bits up to 20), not the byte the
    /// field is stored in on H3.
    pub part_flags: Flags<PartFlags, u32>,
    pub budget_vertex_count: i16,
}

/// `subpart_block`.
#[derive(Debug, Clone, Copy)]
pub struct Subpart {
    pub index_start: i16,
    pub index_count: i16,
    pub part_index: i16,
    pub budget_vertex_count: i16,
}

/// `compression_info_block`. `position_bounds` / `texcoord_bounds` are
/// stored mislabeled in the schema as `real_point_*` pairs — the actual
/// packing is `[xmin,xmax,ymin] [ymax,zmin,zmax]` for position and
/// `[xmin,xmax] [ymin,ymax]` for texcoord (see schema WARNING). We read
/// them verbatim into the two-element arrays as authored.
#[derive(Debug, Clone)]
pub struct CompressionInfo {
    pub flags: Flags<CompressionFlags, u16>,
    pub position_bounds: [RealPoint3d; 2],
    pub texcoord_bounds: [RealPoint2d; 2],
}

/// `sorting_position_block`. `node_weights` is the schema's implicit
/// 3-element array (4th weight = 1 - sum).
#[derive(Debug, Clone, Copy)]
pub struct SortingPosition {
    pub plane: RealPlane3d,
    pub position: RealPoint3d,
    pub radius: f32,
    pub node_indices: [u8; 4],
    pub node_weights: [f32; 3],
}

/// `per_mesh_raw_data_block`.
#[derive(Debug, Clone, Default)]
pub struct PerMeshTemporary {
    pub raw_vertices: Vec<RawVertex>,
    pub raw_indices: Vec<u16>,
    pub raw_water_data: Option<RawWaterDataSchema>,
    pub parameterized_texture_width: i16,
    pub parameterized_texture_height: i16,
    pub flags: Flags<PerMeshRawDataFlags, u32>,
}

/// `raw_vertex_block`. Values are read VERBATIM (no compression-bounds
/// decompress) — the decompressed/render-ready form lives in the derived
/// [`RenderVertex`].
#[derive(Debug, Clone, Copy)]
pub struct RawVertex {
    pub position: RealPoint3d,
    pub texcoord: RealPoint2d,
    pub normal: RealVector3d,
    pub binormal: RealVector3d,
    pub tangent: RealVector3d,
    pub lightmap_texcoord: RealPoint2d,
    pub node_indices: [u8; 4],
    pub node_weights: [f32; 4],
    pub vertex_color: RealVector3d,
}

/// `raw_water_block` — schema-faithful form (parallel index + append
/// pools, unresolved).
#[derive(Debug, Clone, Default)]
pub struct RawWaterDataSchema {
    pub indices: Vec<u16>,
    pub vertices: Vec<RawWaterAppend>,
}

/// `raw_water_append_block` (36 bytes) — three `real_point_3d` fields
/// read by the water VS.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawWaterAppend {
    /// `local_info` — feeds foam height + paint sampling. `.x` is the
    /// scenario-wide wave amplitude scale; `.y` is per-vertex water depth.
    pub local_info: RealPoint3d,
    /// `water_velocity` — flow-direction sampling for animated waves.
    pub water_velocity: RealPoint3d,
    /// `base_texcoord` — UV for watercolor / foam / global_shape textures.
    pub base_texcoord: RealPoint3d,
}

/// `per_mesh_prt_data_block`.
///
/// The nested `per instance prt data` (`per_instance_prt_data_block`)
/// sub-block is NOT decoded — it carries the same per-instance PCA blob
/// and is unused by the render path.
#[derive(Debug, Clone, Default)]
pub struct PerMeshPrtData {
    pub mesh_pca_data: Vec<u8>,
}

/// `per_instance_lightmap_texcoords_block`.
#[derive(Debug, Clone, Default)]
pub struct PerInstanceLightmapTexcoords {
    pub texture_coordinates: Vec<RawVertex>,
    pub vertex_buffer_index: i16,
}

/// `sky_lights_block` (28 bytes). Mirrors `s_sky_gen_light`.
#[derive(Debug, Clone, Copy)]
pub struct SkyLight {
    /// World-space direction TO the light.
    pub direction: RealVector3d,
    /// Linear-space radiant intensity per channel (HDR).
    pub intensity: RealVector3d,
    /// Solid angle (steradians).
    pub solid_angle: f32,
}

/// The three `default lightprobe r/g/b` arrays (16 `default_lightprobe`
/// structs each, each holding one `coefficient` real). We keep the full
/// 16-coefficient on-disk form (the trailing 7 past SH3's 9 are zero).
#[derive(Debug, Clone)]
pub struct DefaultLightprobe {
    pub r: [f32; 16],
    pub g: [f32; 16],
    pub b: [f32; 16],
}

/// `volume_samples_block`.
#[derive(Debug, Clone)]
pub struct VolumeSample {
    pub position: RealVector3d,
    /// `radiance transfer matrix` — 9x9 = 81 reals.
    pub radiance_transfer: [f32; 81],
}

/// `default_node_orientations_block` (the `runtime node orientations!`
/// block). One parent-relative TRS per node.
#[derive(Debug, Clone, Copy)]
pub struct NodeOrientation {
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub scale: f32,
}

//================================================================================
// Render-oriented derived layer (decompressed, strip-decoded, water/PRT
// resolved). Reusable on render_model / sbsp / lightmap render geometry.
//================================================================================

/// One mesh from `render geometry/meshes[i]`, decoded for a renderer:
/// vertices decompressed through the compression bounds, strips decoded
/// to triangle lists. Index in the parent vec aligns 1:1 with the tag's
/// `meshes[i]` order. The one CPU mesh every game's geometry decodes into:
/// models, Halo 2 sections, Halo CE gbxmodel geometries and level meshes
/// (Ares `geometry/geometry_definitions`).
#[derive(Debug, Clone, Default)]
pub struct RenderMesh {
    pub vertices: Vec<RenderVertex>,
    /// Triangle-list indices into [`Self::vertices`]. For triangle-list
    /// (BSP cluster/instance) meshes this is the RAW tag index buffer in its
    /// original order, so `structure_surface_to_triangle_mapping.triangle_index`
    /// (the geometry sampler's collision-hit → render-triangle lookup) indexes
    /// it directly; [`RenderMeshPart::index_start`]/`index_count` are raw spans.
    /// For strip meshes this is the de-stripped list (no surface mapping uses
    /// it), with parts reassembled into contiguous draw ranges.
    pub indices: Vec<u32>,
    pub parts: Vec<RenderMeshPart>,
    /// Each subpart's span of [`Self::indices`], in the tag's order. An
    /// instance mesh draws one of these per placement. Empty for meshes read
    /// from a format with no subparts.
    pub subparts: Vec<RenderMeshSubpart>,
    /// For rigid meshes, the single bone all vertices bind to. `None` for
    /// skinned meshes whose vertices carry per-vertex weights.
    pub rigid_node_index: Option<i16>,
    /// `mesh->flags & _mesh_use_region_index_for_sorting_bit` (MeshFlags bit 1).
    /// When set, the engine sorts this transparent mesh by REGION INDEX
    /// (constant `global_origin3d` centroid + `region*0.1` offset) instead of
    /// its authored sort centroid — keeps co-located transparent layers (e.g.
    /// a waterfall's liquid/sheet/mist) composited in a fixed, view-independent
    /// order. Engine `submit_object_mesh_parts @ 0x1806E1BF0` checks `& 2`.
    pub use_region_index_for_sorting: bool,
    /// `mesh->flags & _mesh_has_vertex_color_bit` (MeshFlags bit 0): the
    /// mesh carries a baked per-vertex colour ([`RenderVertex::vert_color`]),
    /// and an object part drawn with the static-lighting entry takes
    /// `_entry_point_vertex_color_lighting` (`static_per_vertex_color`)
    /// instead (Ares `render/render_mesh.cpp:536`,
    /// `draw_bundle_recorder.cpp:429`).
    pub has_vertex_color: bool,
    /// The mesh's `vertex type` (`e_vertex_type`): which vertex stage draws
    /// it. World where the format stores none (Halo 2 and Halo CE meshes
    /// and the model readers here, which leave it to the caller).
    pub vertex_type: MeshVertexType,
}

impl RenderMesh {
    /// A mesh from a format with no subparts or mesh flags: every derived
    /// field at its empty or false default.
    pub fn new(
        vertices: Vec<RenderVertex>,
        indices: Vec<u32>,
        parts: Vec<RenderMeshPart>,
        rigid_node_index: Option<i16>,
    ) -> Self {
        Self {
            subparts: Vec::new(),
            vertices,
            indices,
            parts,
            rigid_node_index,
            use_region_index_for_sorting: false,
            has_vertex_color: false,
            vertex_type: MeshVertexType::World,
        }
    }
}

/// Decompressed render vertex. UV is **unflipped**.
/// `node_indices`/`node_weights` are zero-padded to 4. A level mesh's
/// vertices leave the node fields unread.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RenderVertex {
    pub position: RealPoint3d,
    pub texcoord: RealPoint2d,
    pub normal: RealVector3d,
    pub tangent: RealVector3d,
    pub binormal: RealVector3d,
    pub node_indices: [u8; 4],
    pub node_weights: [f32; 4],
    /// `raw_vertex.lightmap texcoord`.
    pub lightmap_texcoord: RealPoint2d,
    /// `raw_vertex.vertex color` — per-vertex baked color (sky meshes).
    pub vert_color: RealVector3d,
    /// `raw_vertex.texcoord1`, the second UV (Halo 4 and H2AMP), decompressed
    /// by the mesh's UV bounds as `texcoord` is: the vertex shader runs
    /// `DecompressTexcoord` on both (`deform.fxh`). Zero where the raw vertex
    /// has none.
    pub texcoord1: RealPoint2d,
}

/// One subpart's range within a [`RenderMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderMeshSubpart {
    /// Index into [`RenderMesh::parts`].
    pub part_index: u32,
    pub index_start: u32,
    pub index_count: u32,
}

/// One draw range within a [`RenderMesh`]. `material_index` indexes
/// [`RenderModel::materials`].
#[derive(Debug, Clone, Copy)]
pub struct RenderMeshPart {
    pub material_index: u16,
    pub index_start: u32,
    pub index_count: u32,
    /// `e_geometry_part_type` — drives per-part render-pass routing /
    /// the `part_is_renderable` gate. See [`GeometryPartType`].
    pub part_type: GeometryPartType,
    /// The [`SortingPosition`] the part's `transparent sorting index` names
    /// in the geometry's `part sorting position` block (`None` when the
    /// index is NONE or out of range: opaque parts, or transparent parts the
    /// tool emitted no position for). The engine feeds
    /// `position` (centroid) + `plane` to `c_transparency_renderer::add_element`
    /// as the transparent sort key. Carried here so the render-ready
    /// [`RenderMesh`] is self-contained — no second walk of the raw
    /// `Geometry.part_sorting_position` block needed.
    pub sort_position: Option<SortingPosition>,
    /// The part's flags, where its format has some; else none is set.
    pub flags: MeshPartFlags,
}

/// A mesh part's `flags` (`part flags`, by name: the bits move between
/// games), as the level renderers read them.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshPartFlags {
    /// Halo CE gbxmodel's two signed part-link bytes.
    pub ce_links: CePartLinks,
    pub is_water_surface: bool,
    pub per_vertex_lightmap_part: bool,
    /// Reach / Halo 4 `transparent` (`is transparent`).
    pub transparent: bool,
    pub cannot_render_single_pass: bool,
    pub cannot_render_two_pass: bool,
    pub subparts_has_uberlights_info: bool,
    pub has_transparent_sorting_plane: bool,
    pub ignored_by_lightmapper: bool,
    /// Halo 2 `override triangle list` (every kit structure part has it,
    /// 5-h2 §C1).
    pub override_triangle_list: bool,
    /// Reach / Halo 4 `draw cull distance medium`: the object renderer
    /// leaves the part out once the object's midrange detail alpha is 0.
    pub draw_cull_distance_medium: bool,
    /// Reach / Halo 4 `draw cull distance close`: likewise by the close
    /// detail alpha.
    pub draw_cull_distance_close: bool,
    /// Halo 4 / H2AMP `transparent should output depth for DoF`: an object's
    /// blended part with it goes to the sorted transparents whatever its
    /// material's `Transparent Shadow Policy`
    /// (`c_object_renderer::add_transparent_mesh_part`, X360 `0x83B211B0`,
    /// reads it as the part's flag word bit 10, `0x400`).
    pub transparent_should_output_depth_for_dof: bool,
}

// Baked models use the debug representation for reproducibility checks.
// Preserve their field list when there is no classic link metadata.
impl std::fmt::Debug for MeshPartFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut flags = f.debug_struct("MeshPartFlags");
        if self.ce_links != CePartLinks::default() {
            flags.field("ce_links", &self.ce_links);
        }
        flags
            .field("is_water_surface", &self.is_water_surface)
            .field("per_vertex_lightmap_part", &self.per_vertex_lightmap_part)
            .field("transparent", &self.transparent)
            .field("cannot_render_single_pass", &self.cannot_render_single_pass)
            .field("cannot_render_two_pass", &self.cannot_render_two_pass)
            .field("subparts_has_uberlights_info", &self.subparts_has_uberlights_info)
            .field("has_transparent_sorting_plane", &self.has_transparent_sorting_plane)
            .field("ignored_by_lightmapper", &self.ignored_by_lightmapper)
            .field("override_triangle_list", &self.override_triangle_list)
            .field("draw_cull_distance_medium", &self.draw_cull_distance_medium)
            .field("draw_cull_distance_close", &self.draw_cull_distance_close)
            .field("transparent_should_output_depth_for_dof", &self.transparent_should_output_depth_for_dof)
            .finish()
    }
}

impl MeshPartFlags {
    /// The `part flags` of Halo 3 to Halo 2 Anniversary. Two names for one flag
    /// are Reach's and Halo 4's.
    fn of(flags: Flags<PartFlags, u32>) -> Self {
        use PartFlags as F;
        Self {
            ce_links: CePartLinks::default(),
            is_water_surface: flags.contains(F::IsWaterSurface),
            per_vertex_lightmap_part: flags.contains(F::PerVertexLightmapPart),
            transparent: flags.test_any(&[F::Transparent, F::IsTransparent]),
            cannot_render_single_pass: flags.test_any(&[F::CannotRenderSinglePassRender, F::CannotSinglePassRender]),
            cannot_render_two_pass: flags.test_any(&[F::CannotRenderTwoPass, F::CannotTwoPass]),
            subparts_has_uberlights_info: flags.contains(F::SubpartsHasUberlightsInfo),
            has_transparent_sorting_plane: flags.contains(F::HasTransparentSortingPlane),
            ignored_by_lightmapper: flags.contains(F::IgnoredByLightmapper),
            override_triangle_list: false,
            draw_cull_distance_medium: flags.contains(F::DrawCullDistanceMedium),
            draw_cull_distance_close: flags.contains(F::DrawCullDistanceClose),
            transparent_should_output_depth_for_dof: flags.contains(F::TransparentShouldOutputDepthForDof),
        }
    }
}

/// Halo CE's authored links into the same geometry part block. Zero and
/// negative values do not name a linked part (MCC Sapien 0x581D20).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CePartLinks {
    pub previous: i8,
    pub next: i8,
}

impl CePartLinks {
    pub fn read(part: &TagStruct<'_>) -> Self {
        // The model submission skips stripped parts before it opens their shaders.
        if part.read_int_any("flags").is_some_and(|flags| flags & 1 != 0) {
            return Self::default();
        }
        let byte = |field| part.read_int_any(field).and_then(|value| i8::try_from(value).ok()).unwrap_or(-1);
        Self { previous: byte("prev filthy part index"), next: byte("next filthy part index") }
    }

    /// Previous-only parts enter the lookup, but only `next` creates an edge.
    pub fn participates(self) -> bool {
        self.previous > 0 || self.next > 0
    }

    pub fn next_part(self) -> Option<u8> {
        (self.next > 0).then_some(self.next as u8)
    }
}

/// What is drawn of a mesh's triangles.
#[derive(Debug, Clone, Default)]
pub(crate) struct MeshDraws {
    pub parts: Vec<RenderMeshPart>,
    pub subparts: Vec<RenderMeshSubpart>,
    /// By subpart, its `analytical light index` (-1: none); empty where the
    /// format has none.
    pub subpart_lights: Vec<i32>,
}

impl MeshDraws {
    /// Cuts every range to an index buffer of this length.
    pub(crate) fn keep_to(&mut self, indices: usize) {
        let parts = self.parts.iter_mut().map(|part| (&mut part.index_start, &mut part.index_count));
        let subparts = self.subparts.iter_mut().map(|subpart| (&mut subpart.index_start, &mut subpart.index_count));
        for (start, count) in parts.chain(subparts) {
            (*start, *count) = span_within(indices, *start as usize, *count as usize);
        }
    }
}

/// A range of a buffer of `indices`, cut to it.
fn span_within(indices: usize, start: usize, count: usize) -> (u32, u32) {
    let start = start.min(indices);
    (start as u32, count.min(indices - start) as u32)
}

/// The parts and subparts of one mesh of Halo 3 to Halo 2 Anniversary as the
/// tag has them, over indices that may still be a strip.
#[derive(Default)]
pub(crate) struct MeshParts {
    parts: Vec<StoredPart>,
    subparts: Vec<StoredSubpart>,
}

struct StoredPart {
    /// Its range is the part's own.
    part: RenderMeshPart,
    subparts: std::ops::Range<usize>,
}

#[derive(Clone, Copy)]
struct StoredSubpart {
    start: usize,
    count: usize,
    light: i32,
}

struct PartFields;

impl PartFields {
    const MATERIAL: usize = 0;
    const SORTING: usize = 1;
    const INDEX_START: usize = 2;
    const INDEX_COUNT: usize = 3;
    const SUBPART_START: usize = 4;
    const SUBPART_COUNT: usize = 5;
    const TYPE: usize = 6;
    const FLAGS: usize = 7;
    /// The names of [`PartFlags`], in its order.
    const FLAG_NAMES: &'static [&'static str] = &[
        "dislikes photons",
        "ignored by lightmapper",
        "has transparent sorting plane",
        "is water surface",
        "is hologram",
        "per vertex lightmap part",
        "debug flag instance part",
        "subparts has uberlights info",
        "draw cull distance medium",
        "draw cull distance close",
        "draw cull rendering shields",
        "cannot render single pass render",
        "transparent",
        "cannot render two pass",
        "cannot single pass render",
        "is transparent",
        "cannot two pass",
        "transparent should output depth for DoF",
        "do not include in static lightmap",
        "do not include in PVS generation",
        "draw cull rendering active camo",
    ];
}

impl Reads for PartFields {
    const FIELDS: &'static [Want] = &[
        Want::new("render method index"),
        Want::new("transparent sorting index"),
        Want::new("index start"),
        Want::new("index count"),
        Want::new("subpart start"),
        Want::new("subpart count"),
        Want::new("part type"),
        Want::options("part flags", Self::FLAG_NAMES),
    ];
}

impl RowFields for PartFields {}

struct SubpartFields;

impl SubpartFields {
    const INDEX_START: usize = 0;
    const INDEX_COUNT: usize = 1;
    const LIGHT: usize = 2;
}

impl Reads for SubpartFields {
    const FIELDS: &'static [Want] =
        &[Want::new("index start"), Want::new("index count"), Want::new("analytical light index")];
}

impl RowFields for SubpartFields {}

impl MeshParts {
    /// `sorting`: the geometry's `part sorting position`.
    pub(crate) fn read(
        parts: &Rows<'_>,
        subparts: Option<&Rows<'_>>,
        sorting: &[SortingPosition],
    ) -> Result<Self, MeshFault> {
        let reader = RowReader::new::<PartFields>(parts);
        reader.check()?;
        let parts = reader.rows().map(|row| StoredPart::read(row, sorting)).collect();
        let subparts = match subparts {
            Some(subparts) => {
                let reader = RowReader::new::<SubpartFields>(subparts);
                reader.check()?;
                reader.rows().map(StoredSubpart::read).collect()
            }
            None => Vec::new(),
        };
        Ok(Self { parts, subparts })
    }

    fn subparts_of(&self, part: &StoredPart) -> &[StoredSubpart] {
        let end = part.subparts.end.min(self.subparts.len());
        self.subparts.get(part.subparts.start..end).unwrap_or_default()
    }

    /// Over a triangle list of `indices`, whose order stays as it is:
    /// `structure_surface_to_triangle_mapping.triangle_index` counts in it.
    ///
    /// A part is the span of its subparts, which stand one after the other: its
    /// own `index count` is a short in Halo 3, too small for a large mesh. Tags
    /// from before subparts were filled leave them zeroed; there the part's own
    /// range counts.
    pub(crate) fn of_list(&self, indices: usize) -> MeshDraws {
        let mut draws = MeshDraws::default();
        for (number, stored) in (0..).zip(&self.parts) {
            let subparts = self.subparts_of(stored);
            let start = subparts.iter().map(|subpart| subpart.start).min();
            let count: usize = subparts.iter().map(|subpart| subpart.count).sum();
            let (start, count) = match start.filter(|_| count > 0) {
                Some(start) => (start, count),
                None => (stored.part.index_start as usize, stored.part.index_count as usize),
            };
            let (index_start, index_count) = span_within(indices, start, count);
            draws.parts.push(RenderMeshPart { index_start, index_count, ..stored.part });
            for subpart in subparts {
                draws.subparts.push(RenderMeshSubpart {
                    part_index: number,
                    index_start: index_of(subpart.start),
                    index_count: index_of(subpart.count),
                });
                draws.subpart_lights.push(subpart.light);
            }
        }
        draws
    }

    /// Over a triangle strip, which becomes a list in the order of the parts.
    ///
    /// Each subpart counts its odd triangles from its own start, where the game
    /// counts from the part's: the same while every subpart starts an even
    /// number of indices in, as every kit's do (`strip_parity_tests`). A part
    /// whose subparts give nothing is its own range, as in [`Self::of_list`].
    pub(crate) fn of_strip(&self, strip: &[u32]) -> (Vec<u32>, MeshDraws) {
        let mut list = Vec::new();
        let mut draws = MeshDraws::default();
        let add = |list: &mut Vec<u32>, start: usize, count: usize| {
            let end = start.saturating_add(count).min(strip.len());
            if let Some(range) = strip.get(start..end) {
                list.extend(strip_to_list_u32(range).into_iter().flat_map(|(a, b, c)| [a, b, c]));
            }
        };
        for (number, stored) in (0..).zip(&self.parts) {
            let part_start = list.len();
            for subpart in self.subparts_of(stored) {
                let start = list.len();
                add(&mut list, subpart.start, subpart.count);
                draws.subparts.push(RenderMeshSubpart {
                    part_index: number,
                    index_start: start as u32,
                    index_count: (list.len() - start) as u32,
                });
                draws.subpart_lights.push(subpart.light);
            }
            if list.len() == part_start {
                add(&mut list, stored.part.index_start as usize, stored.part.index_count as usize);
            }
            draws.parts.push(RenderMeshPart {
                index_start: part_start as u32,
                index_count: (list.len() - part_start) as u32,
                ..stored.part
            });
        }
        (list, draws)
    }
}

/// A place in an index buffer; one that no buffer reaches stays past its end.
fn index_of(at: usize) -> u32 {
    u32::try_from(at).unwrap_or(u32::MAX)
}

impl StoredPart {
    fn read(row: Row<'_, '_>, sorting: &[SortingPosition]) -> Self {
        let first = usize::try_from(row.int(PartFields::SUBPART_START, 0));
        let count = usize::try_from(row.int(PartFields::SUBPART_COUNT, 0));
        Self {
            part: RenderMeshPart {
                material_index: row.int(PartFields::MATERIAL, 0).max(0) as u16,
                index_start: index_of(row.count(PartFields::INDEX_START)),
                index_count: index_of(row.count(PartFields::INDEX_COUNT)),
                part_type: GeometryPartType::from_raw(row.int(PartFields::TYPE, 0) as i8),
                sort_position: usize::try_from(row.int(PartFields::SORTING, -1))
                    .ok()
                    .and_then(|at| sorting.get(at))
                    .copied(),
                flags: MeshPartFlags::of(row.flags(PartFields::FLAGS)),
            },
            subparts: match (first, count) {
                (Ok(first), Ok(count)) => first..first + count,
                _ => 0..0,
            },
        }
    }
}

impl StoredSubpart {
    fn read(row: Row<'_, '_>) -> Self {
        Self {
            start: row.count(SubpartFields::INDEX_START),
            count: row.count(SubpartFields::INDEX_COUNT),
            light: row.int(SubpartFields::LIGHT, -1) as i32,
        }
    }
}

/// Per-subpart triangle-list geometry, decorator-specific. Each subpart
/// is strip-decoded independently. Returned by [`extract_decorator_subparts`].
#[derive(Debug, Clone, Default)]
pub struct DecoratorSubpartGeometry {
    pub vertices: Vec<RenderVertex>,
    /// Per-subpart triangle-list (each `u32` is a vertex index).
    pub subpart_indices: Vec<Vec<u32>>,
}

//================================================================================
// from_tag — schema-faithful walk
//================================================================================

impl RenderModel {
    /// Walk a parsed `render_model` (mode) tag into the schema-faithful
    /// type tree. Use [`Self::derive_render_meshes`] for renderer-ready
    /// (decompressed, strip-decoded) geometry.
    ///
    /// [`Self::render_geometry`] is left empty; [`Self::read_raw_geometry`]
    /// decodes the raw tree for a caller that wants it.
    pub fn from_tag(tag: &TagFile) -> Result<Self, RenderModelError> {
        // Halo CE is a `gbxmodel` (mod2) — a different layout (geometries/parts,
        // a `shaders` block, LOD geometry indices). Synthesize the super-type.
        if matches!(Game::of(tag), Game::Halo1) {
            return Self::from_gbxmodel_tag(tag);
        }
        let root = tag.root();
        // Halo 2 ships the same `render_model` super-type (regions / nodes /
        // marker groups / materials), but stores geometry in `sections` (not
        // `render geometry`), references shaders via `shader` (not `render
        // method`), and selects per-permutation geometry by `L1..L6 section
        // index` rather than `mesh index`/`mesh count`. Handle those three
        // deltas here; everything else reuses the H3 readers.
        let game = Game::of(tag);
        Ok(Self {
            name: root.read_string_id("name").unwrap_or_default(),
            flags: root.flags_named("flags").unwrap_or_default(),
            regions: read_regions(&root, game)?,
            instance_placements: read_instance_placements(&root),
            instance_mesh_index: usize::try_from(root.read_int_any("instance mesh index").unwrap_or(-1)).ok(),
            nodes: read_nodes(&root)?,
            marker_groups: read_marker_groups(&root),
            materials: read_materials(&root)?,
            // Left empty: decoding it walks every raw vertex, index, PRT blob
            // and lightmap texcoord, and every reader goes through
            // `derive_render_meshes` instead, so each vertex was walked twice
            // for nothing. `read_raw_geometry` decodes it on request.
            render_geometry: Geometry::default(),
            sky_lights: read_sky_lights(&root),
            default_lightprobe: read_default_lightprobe(&root),
            volume_samples: read_volume_samples(&root),
            default_node_orientations: read_default_node_orientations(&root),
        })
    }

    /// The raw `render geometry` tree (every mesh, raw vertex, index, PRT
    /// blob and lightmap texcoord), schema-faithful. [`Self::from_tag`] does
    /// not decode it, because nothing renders from it; this is the opt-in.
    /// Halo 2 and Halo CE keep their geometry elsewhere and give an empty one.
    pub fn read_raw_geometry(tag: &TagFile) -> Result<Geometry, RenderModelError> {
        if matches!(Game::of(tag), Game::Halo1 | Game::Halo2) {
            return Ok(Geometry::default());
        }
        read_geometry(&tag.root())
    }

    /// Decode every mesh into the renderer-facing [`RenderMesh`] layer
    /// (decompressed vertices, triangle-list indices, resolved water/PRT).
    /// Uses the per-mesh `index buffer type` enum for strip-vs-list. H2 decodes
    /// from `sections` (one [`RenderMesh`] per section); H3 from `render geometry`.
    pub fn derive_render_meshes(tag: &TagFile) -> Result<Vec<RenderMesh>, RenderModelError> {
        match Game::of(tag) {
            Game::Halo1 if tag.speartest_name().is_some() => return derive_render_meshes_speartest(tag),
            Game::Halo1 => return derive_render_meshes_gbxmodel(tag),
            Game::Halo2 => return derive_render_meshes_h2(tag),
            Game::Halo3 => {}
        }
        let root = tag.root();
        let bounds = read_compression_bounds(&root);
        read_meshes_per_mesh(&root, |_| bounds, IndexFormatPolicy::PerMeshSchema)
    }

    /// Synthesize the cross-game [`RenderModel`] super-type (+ its
    /// [`RenderMesh`]es) from Halo: Campaign Evolved's UE5 render geometry —
    /// the CampaignEvolved analog of `Self::from_gbxmodel_tag`. Geometry
    /// (positions/UVs/normals/skin) comes from one or more UE
    /// [`SkeletalMesh`](crate::iostore::asset::skeletal_mesh::SkeletalMesh)es (a
    /// character's body/head/armor pieces); the node skeleton, markers, and
    /// region/permutation names come from the classic `skeleton_model`
    /// (`skel`) — which reuses the same node/marker readers as a
    /// `render_model`. Each UE bone binds to a skeleton_model node by name
    /// (case-insensitive); UE's extra `World` root (and any unmatched bone)
    /// falls back to node 0. `RenderVertex` caps skinning at 4 influences
    /// (the classic Halo limit), so the top-4-by-weight are kept and
    /// renormalized — fine for preview/render (lossless skin export goes
    /// through [`crate::JmsFile::from_ue_skeletal_meshes`]). UE is
    /// centimeters + left-handed; the classic pipeline is world-units +
    /// right-handed, so positions/normals are ×(1/304.8) and Y-negated to
    /// share space with the tag skeleton.
    #[cfg(feature = "iostore")]
    pub fn from_ue_skeletal_meshes(
        parts: &[crate::jms::UeMeshPart<'_>],
        skeleton_model: &TagFile,
    ) -> Result<(Self, Vec<RenderMesh>), RenderModelError> {
        Self::from_ue_meshes(parts, &[], &[], skeleton_model)
    }

    /// As [`Self::from_ue_skeletal_meshes`], but also fuses rigid `UStaticMesh`
    /// pieces (`static_parts`) — vehicle/weapon parts attached to a bone. Each
    /// piece is baked into object space at its bone's rest transform (the
    /// preview renders bind-pose positions directly, so no runtime skinning is
    /// needed). Meshes sharing a `(region, permutation)` are emitted
    /// consecutively so the permutation's `mesh_count` covers them all.
    /// `world_parts` are MetaHuman `Face`/hair meshes posed in component space on
    /// a foreign rig — baked straight to tag space and bound rigidly to one node
    /// (see [`crate::jms::UeWorldPart`]).
    #[cfg(feature = "iostore")]
    pub fn from_ue_meshes(
        parts: &[crate::jms::UeMeshPart<'_>],
        static_parts: &[crate::jms::UeStaticPart<'_>],
        world_parts: &[crate::jms::UeWorldPart<'_>],
        skeleton_model: &TagFile,
    ) -> Result<(Self, Vec<RenderMesh>), RenderModelError> {
        use crate::iostore::bake::{BakeSkeleton, BakedBinding, BakedRange, UE_CM_TO_WORLD, bake_ue_parts};
        use std::collections::{BTreeMap, HashMap};

        /// Read the skeleton_model's `regions[]` → `permutations[]` names.
        fn read_skeleton_regions(root: &TagStruct<'_>) -> Vec<(String, Vec<String>)> {
            let Some(block) = root.field_path("regions").and_then(|f| f.as_block()) else {
                return Vec::new();
            };
            (0..block.len())
                .filter_map(|i| {
                    let e = block.element(i)?;
                    let name = e.read_string_id("name")?;
                    let perms = e
                        .field_path("permutations")
                        .and_then(|f| f.as_block())
                        .map(|pb| {
                            (0..pb.len())
                                .filter_map(|j| pb.element(j))
                                .filter_map(|p| p.read_string_id("name"))
                                .collect()
                        })
                        .unwrap_or_default();
                    Some((name, perms))
                })
                .collect()
        }

        /// Match a UE mesh basename to a skeleton_model (region, permutation):
        /// region from a body-part token in the name, permutation = the
        /// longest region-permutation name contained in the mesh name.
        fn match_region_permutation(
            name: &str,
            hint: &str,
            regions: &[(String, Vec<String>)],
        ) -> (String, String) {
            let n = name.to_ascii_lowercase();
            let token = region_token(&n);
            let region = regions
                .iter()
                .map(|(r, _)| r)
                .find(|r| r.eq_ignore_ascii_case(token))
                .or_else(|| regions.iter().map(|(r, _)| r).find(|r| r.eq_ignore_ascii_case(hint)))
                .cloned()
                .unwrap_or_else(|| {
                    regions.first().map(|(r, _)| r.clone()).unwrap_or_else(|| hint.to_string())
                });
            let perms =
                regions.iter().find(|(r, _)| *r == region).map(|(_, p)| p.as_slice()).unwrap_or(&[]);
            let perm = perms
                .iter()
                .filter(|p| !p.is_empty() && n.contains(p.as_str()))
                .max_by_key(|p| p.len())
                .cloned()
                .or_else(|| perms.iter().find(|p| p.eq_ignore_ascii_case("default")).cloned())
                .or_else(|| perms.first().cloned())
                .unwrap_or_else(|| "base".to_string());
            (region, perm)
        }

        let root = skeleton_model.root();
        let nodes = read_nodes(&root)?;
        let marker_groups = read_marker_groups(&root);

        // Object-space rest transform of each node (wu), by forward kinematics
        // over the parent-local `default_translation`/`default_rotation` — the
        // skeleton the bake places every part on.
        let node_world: Vec<(RealQuaternion, RealVector3d)> = {
            let mut w = vec![(RealQuaternion::IDENTITY, RealVector3d::ZERO); nodes.len()];
            for (i, n) in nodes.iter().enumerate() {
                let lr = n.default_rotation.normalized();
                let lt = RealVector3d {
                    i: n.default_translation.x,
                    j: n.default_translation.y,
                    k: n.default_translation.z,
                };
                let p = n.parent_node;
                w[i] = if p < 0 || p as usize >= i {
                    (lr, lt)
                } else {
                    let (pr, pt) = w[p as usize];
                    ((pr * lr).normalized(), pt + pr.rotate(lt))
                };
            }
            w
        };
        let mut skeleton = BakeSkeleton::new(nodes.iter().map(|n| n.name.as_str()), node_world);
        skeleton.shoulders = ["shoulder_l", "shoulder_r"].map(|name| {
            let (_, t) = skeleton.find(name).and_then(|i| skeleton.world(i))?;
            Some([t.i, t.j, t.k])
        });
        let baked = bake_ue_parts(parts, static_parts, world_parts, &skeleton, UE_CM_TO_WORLD)
            .map_err(|_| RenderModelError::MissingField("nodes"))?;

        // Authoritative region/permutation taxonomy from the skeleton_model
        // (names only — the mesh→permutation binding comes from name-matching).
        let skel_regions = read_skeleton_regions(&root);

        let mut materials: Vec<Material> = Vec::new();
        let mut material_slot: HashMap<String, u16> = HashMap::new();

        /// Resolve a material name to a slot index, creating it on first use.
        fn material_of(
            name: String,
            materials: &mut Vec<Material>,
            slot: &mut HashMap<String, u16>,
        ) -> u16 {
            *slot.entry(name.clone()).or_insert_with(|| {
                materials.push(Material {
                    render_method: name,
                    render_method_group: 0,
                    properties: Vec::new(),
                    imported_material_index: -1,
                    breakable_surface_index: -1,
                });
                (materials.len() - 1) as u16
            })
        }

        // One (region, perm, RenderMesh) per part; grouped-emitted below.
        // `RenderVertex` holds four `u8` node indices: a skinned vertex keeps
        // its top four influences by weight, renormalized; a rigid one its
        // node at weight 1. The preview renders bind-pose positions directly,
        // so a rigid part bound to its one node is right at rest.
        let mut items: Vec<(String, String, RenderMesh)> = Vec::with_capacity(baked.len());
        for part in baked {
            let vertices: Vec<RenderVertex> = part
                .vertices
                .iter()
                .map(|v| {
                    let mut node_indices = [0u8; 4];
                    let mut node_weights = [0.0f32; 4];
                    if part.binding == BakedBinding::Skinned {
                        let mut infl: Vec<(u8, f32)> =
                            v.influences.iter().map(|&(node, weight)| (node as u8, weight)).collect();
                        infl.sort_by(|a, b| b.1.total_cmp(&a.1));
                        infl.truncate(4);
                        for (k, (ni, w)) in infl.iter().enumerate() {
                            node_indices[k] = *ni;
                            node_weights[k] = *w;
                        }
                        let s: f32 = node_weights.iter().sum();
                        if s > 0.0 {
                            for w in &mut node_weights {
                                *w /= s;
                            }
                        }
                    } else if let Some(&(node, weight)) = v.influences.first() {
                        node_indices[0] = node as u8;
                        node_weights[0] = weight;
                    }
                    RenderVertex {
                        position: RealPoint3d { x: v.position[0], y: v.position[1], z: v.position[2] },
                        texcoord: RealPoint2d { x: v.uv[0], y: v.uv[1] },
                        normal: RealVector3d { i: v.normal[0], j: v.normal[1], k: v.normal[2] },
                        tangent: RealVector3d { i: 0.0, j: 0.0, k: 0.0 },
                        binormal: RealVector3d { i: 0.0, j: 0.0, k: 0.0 },
                        node_indices,
                        node_weights,
                        lightmap_texcoord: RealPoint2d { x: 0.0, y: 0.0 },
                        vert_color: RealVector3d { i: 0.0, j: 0.0, k: 0.0 },
                        texcoord1: RealPoint2d::ZERO,
                    }
                })
                .collect();
            let mesh_parts: Vec<RenderMeshPart> = part
                .sections
                .into_iter()
                .map(|section| {
                    let (index_start, index_count) = match section.range {
                        BakedRange::Section { base_index, num_triangles } => (base_index, num_triangles * 3),
                        BakedRange::Whole => (0, part.indices.len() as u32),
                    };
                    RenderMeshPart {
                        material_index: material_of(section.material, &mut materials, &mut material_slot),
                        index_start,
                        index_count,
                        part_type: GeometryPartType::OpaqueNonShadowing,
                        sort_position: None,
                        flags: MeshPartFlags::default(),
                    }
                })
                .collect();
            let rigid_node_index = match part.binding {
                BakedBinding::Static(node) => Some(i16::from(node as u8)),
                BakedBinding::Skinned | BakedBinding::World(_) => None,
            };
            let mesh = RenderMesh::new(vertices, part.indices.to_vec(), mesh_parts, rigid_node_index);
            // Prefer the caller's authoritative (region, permutation) — from the
            // hlmt variant data — falling back to name-matching when unset. A
            // MetaHuman world part always carries its own.
            let (region, perm) = if part.permutation.is_empty() && !matches!(part.binding, BakedBinding::World(_)) {
                match_region_permutation(part.name, part.region, &skel_regions)
            } else {
                (part.region.to_owned(), part.permutation.to_owned())
            };
            items.push((region, perm, mesh));
        }

        // Group items by (region, perm), preserving first-seen key order, and
        // emit each group's meshes consecutively so a permutation's mesh_count
        // covers all of them (e.g. a vehicle's skeletal body + many static parts).
        let mut key_order: Vec<(String, String)> = Vec::new();
        let mut groups: HashMap<(String, String), Vec<usize>> = HashMap::new();
        for (i, (r, p, _)) in items.iter().enumerate() {
            let key = (r.clone(), p.clone());
            groups
                .entry(key.clone())
                .or_insert_with(|| {
                    key_order.push(key.clone());
                    Vec::new()
                })
                .push(i);
        }
        let mut render_meshes: Vec<RenderMesh> = Vec::with_capacity(items.len());
        let mut slots: Vec<Option<RenderMesh>> = items.into_iter().map(|(_, _, m)| Some(m)).collect();
        // (region, perm) → (first mesh index, mesh count).
        let mut bindings: HashMap<(String, String), (i16, i16)> = HashMap::new();
        // region → (first, count) of its first group (default-perm fallback).
        let mut region_first: HashMap<String, (i16, i16)> = HashMap::new();
        for key in &key_order {
            let first = render_meshes.len() as i16;
            for &i in &groups[key] {
                if let Some(m) = slots[i].take() {
                    render_meshes.push(m);
                }
            }
            let count = render_meshes.len() as i16 - first;
            bindings.insert(key.clone(), (first, count));
            region_first.entry(key.0.clone()).or_insert((first, count));
        }

        // Build regions/permutations from the skeleton_model, binding each
        // permutation to its matched mesh (unmatched perms get mesh_count 0).
        let regions: Vec<Region> = if skel_regions.is_empty() {
            let mut m: BTreeMap<String, Vec<Permutation>> = BTreeMap::new();
            // In first-seen order: `bindings` is a hash map, and walking it
            // would change which permutation is a region's first (its
            // default) from run to run.
            for key in &key_order {
                let (region, perm) = key;
                let (mesh_index, mesh_count) = &bindings[key];
                m.entry(region.clone()).or_default().push(Permutation {
                    name: perm.clone(),
                    mesh_index: *mesh_index,
                    mesh_count: *mesh_count,
                    instance_mask: [0; 4],
                });
            }
            m.into_iter().map(|(name, permutations)| Region { name, permutations }).collect()
        } else {
            skel_regions
                .iter()
                .map(|(region, perms)| Region {
                    name: region.clone(),
                    permutations: perms
                        .iter()
                        .enumerate()
                        .map(|(pi, perm)| {
                            // The first (default) perm falls back to the
                            // region's first loaded group, so the default view
                            // always renders even when the loaded meshes carry
                            // a specific permutation name.
                            let binding = bindings
                                .get(&(region.clone(), perm.clone()))
                                .copied()
                                .or_else(|| {
                                    (pi == 0).then(|| region_first.get(region).copied()).flatten()
                                });
                            let (mesh_index, mesh_count) = binding.unwrap_or((-1, 0));
                            Permutation {
                                name: perm.clone(),
                                mesh_index,
                                mesh_count,
                                instance_mask: [0; 4],
                            }
                        })
                        .collect(),
                })
                .collect()
        };

        let model = Self {
            name: root.read_string_id("name").unwrap_or_default(),
            flags: Flags::default(),
            regions,
            instance_placements: Vec::new(),
            instance_mesh_index: None,
            nodes,
            marker_groups,
            materials,
            render_geometry: Geometry::default(),
            sky_lights: Vec::new(),
            default_lightprobe: None,
            volume_samples: Vec::new(),
            default_node_orientations: Vec::new(),
        };
        Ok((model, render_meshes))
    }

    /// Synthesize the [`RenderModel`] super-type from a Halo CE `gbxmodel`:
    /// regions/permutations (LOD geometry index → `mesh_index`, since
    /// `derive_render_meshes` emits one [`RenderMesh`] per geometry), materials
    /// from the `shaders` block, nodes for marker placement. Geometry lives in
    /// `geometries` (decoded by `derive_render_meshes`), so `render_geometry`
    /// stays empty. CE markers, which live under each region's
    /// permutations rather than in a top-level block, are grouped by name
    /// into `marker_groups` ([`read_gbxmodel_markers`]).
    fn from_gbxmodel_tag(tag: &TagFile) -> Result<Self, RenderModelError> {
        let root = tag.root();
        let geometry_count = root
            .field("geometries")
            .and_then(|f| f.as_block())
            .map(|b| b.len())
            .unwrap_or(0);
        Ok(Self {
            name: root.read_string_id("name").unwrap_or_default(),
            flags: Flags::default(),
            regions: read_gbxmodel_regions(&root, geometry_count)?,
            instance_placements: Vec::new(),
            instance_mesh_index: None,
            // CE nodes carry none of the H3 inverse-bind fields, so they need
            // their own reader. They provide the bind pose that places markers.
            nodes: read_gbxmodel_nodes(&root),
            marker_groups: read_gbxmodel_markers(&root),
            materials: read_gbxmodel_materials(&root),
            render_geometry: Geometry::default(),
            sky_lights: Vec::new(),
            default_lightprobe: None,
            volume_samples: Vec::new(),
            default_node_orientations: Vec::new(),
        })
    }

    /// Bind-pose [`RealOrientation`] per node.
    ///
    /// Returns [`Self::default_node_orientations`] verbatim when populated
    /// (cache loads carry the tool.exe-baked block), otherwise derives one
    /// entry per node from `default_translation` + `default_rotation` with
    /// `scale = 1.0`. Empty when the model has no nodes.
    pub fn node_bind_pose(&self) -> Vec<RealOrientation> {
        if !self.default_node_orientations.is_empty() {
            return self
                .default_node_orientations
                .iter()
                .map(|o| RealOrientation {
                    rotation: o.rotation,
                    translation: o.translation,
                    scale: o.scale,
                })
                .collect();
        }
        self.nodes
            .iter()
            .map(|n| RealOrientation {
                rotation: n.default_rotation,
                translation: n.default_translation,
                scale: 1.0,
            })
            .collect()
    }
}

//--------------------------------------------------------------------------------
// Small typed scalar readers (mirroring the api.rs reader style).
//--------------------------------------------------------------------------------

fn read_i16(s: &TagStruct<'_>, name: &str) -> i16 {
    s.read_int_any(name).unwrap_or(0) as i16
}

fn read_i8(s: &TagStruct<'_>, name: &str) -> i8 {
    s.read_int_any(name).unwrap_or(0) as i8
}

fn read_i32(s: &TagStruct<'_>, name: &str) -> i32 {
    s.read_int_any(name).unwrap_or(0) as i32
}

/// Read a `long_flags` field as a raw u32 word (for the 128-bit instance
/// mask, which is four parallel long_flags fields without a typed enum).
fn read_u32_flags_word(s: &TagStruct<'_>, name: &str) -> u32 {
    s.read_int_any(name).unwrap_or(0) as u32
}

/// Read a block of `indices_word_block` (one `word*` per element) into a
/// flat `Vec<u16>`.
fn read_word_block(parent: &TagStruct<'_>, field: &str) -> Vec<u16> {
    let block = parent.field(field).and_then(|f| f.as_block());
    block.map_or_else(Vec::new, |block| {
        Rows::of(block).integers::<WordField, _>(|word| word as u16).unwrap_or_default()
    })
}

/// Read an N-element `array` of single-field elements into a Vec via a
/// per-element reader.
fn read_array_with<T>(
    parent: &TagStruct<'_>,
    field: &str,
    mut read_elem: impl FnMut(&TagStruct<'_>) -> T,
) -> Vec<T> {
    let Some(arr) = parent.field(field).and_then(|f| f.as_array()) else {
        return Vec::new();
    };
    (0..arr.len())
        .filter_map(|k| arr.element(k))
        .map(|e| read_elem(&e))
        .collect()
}

/// First scalar field of a single-field array element, as i128.
fn elem_scalar_i128(e: &TagStruct<'_>) -> i128 {
    e.fields()
        .next()
        .and_then(|f| f.value())
        .and_then(|v| v.int_any())
        .unwrap_or(0)
}

/// Whether a Halo 2 section's classification binds it whole to its `rigid
/// node`: `worldspace` or `rigid`, by option name, against `rigid boned` and
/// `skinned`, which remap each vertex's own bones. `None` when the field is
/// absent or names no option.
pub(crate) fn h2_section_is_rigid(section: &TagStruct<'_>) -> Option<bool> {
    let class = section.read_enum_option("global_geometry_classification_enum_definition")?;
    Some(matches!(class.as_str(), "worldspace" | "rigid"))
}

/// A raw vertex's `node indices` element as the node byte it stores.
///
/// H3/Reach type the index `char_integer`, H4/H2A `byte_integer`. Either way
/// it is a byte of a `u8` node map, so a signed one keeps its bit pattern:
/// nodes 128-255 read back negative there, and sign-extending or clamping
/// them bound them to a negative node or the root.
pub(crate) fn node_index_byte(value: &TagFieldData) -> Option<u8> {
    match *value {
        TagFieldData::CharInteger(c) => Some(c.to_ne_bytes()[0]),
        TagFieldData::ByteInteger(b) => Some(b),
        _ => None,
    }
}

/// The node a mesh is bound to whole, or `None` for a mesh whose vertices
/// carry their own nodes.
///
/// The engine decides by the mesh's `rigid node index` alone: rigid when it
/// is not NONE (`0xFF`, whether the schema types the byte signed or not),
/// as Ares `model_skinning.cpp` (`mesh->rigid_node_index !=
/// k_render_model_section_invalid`) and Halo 4's `render_model_build_skinning`
/// both test, asserting the vertex type agrees. The vertex type is checked
/// here too ([`MeshVertexType::is_rigid`]), so a mesh whose two fields
/// disagree keeps its per-vertex nodes.
pub(crate) fn mesh_rigid_node(mesh: &TagStruct<'_>) -> Option<i16> {
    if !crate::geometry::mesh_vertex_type(mesh).is_some_and(MeshVertexType::is_rigid) {
        return None;
    }
    rigid_node_index_field(mesh)
}

/// A mesh's `rigid node index` as stored, with no check against its vertex
/// type: the node byte read unsigned ([`node_index_byte`]), `None` for NONE
/// (`0xFF`) or an absent field. A wider field reads as it stands, negative
/// meaning none.
fn rigid_node_index_field(mesh: &TagStruct<'_>) -> Option<i16> {
    let value = mesh.field("rigid node index")?.value()?;
    match node_index_byte(&value) {
        Some(0xFF) => None,
        Some(byte) => Some(i16::from(byte)),
        None => value.int_any().map(|v| v as i16).filter(|&v| v >= 0),
    }
}

/// A marker's `node index`, read as the unsigned byte the engine keeps it
/// as; a wider field (CE's short) as it stands. `-1` when absent. The
/// engine has no NONE for it (see [`Marker::node_index`]), so a byte of
/// `0xFF` is node 255, which a model's node count then shows invalid.
pub(crate) fn marker_node_index(marker: &TagStruct<'_>) -> i16 {
    match marker.field("node index").and_then(|f| f.value()) {
        Some(value) => match node_index_byte(&value) {
            Some(byte) => i16::from(byte),
            None => value.int_any().map_or(-1, |v| v as i16),
        },
        None => -1,
    }
}

/// First scalar field of a single-field array element, as f32.
fn elem_scalar_f32(e: &TagStruct<'_>) -> f32 {
    e.fields()
        .next()
        .and_then(|f| f.value())
        .and_then(|v| if let TagFieldData::Real(r) = v { Some(r) } else { None })
        .unwrap_or(0.0)
}

//--------------------------------------------------------------------------------
// Block readers
//--------------------------------------------------------------------------------

fn read_regions(root: &TagStruct<'_>, game: Game) -> Result<Vec<Region>, RenderModelError> {
    let block = root
        .field_path("regions")
        .and_then(|f| f.as_block())
        .ok_or(RenderModelError::MissingField("regions"))?;
    // H2 maps a permutation to geometry by an LOD section index, and
    // `derive_render_meshes_h2` emits one `RenderMesh` per section (section i ->
    // mesh i). For the preview we want the HIGHEST-detail section.
    let section_count = root
        .field("sections")
        .and_then(|f| f.as_block())
        .map(|b| b.len())
        .unwrap_or(0);
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let r = block.element(i).unwrap();
        let name = r.read_string_id("name").unwrap_or_default();
        let mut permutations = Vec::new();
        if let Some(perms) = r.field("permutations").and_then(|f| f.as_block()) {
            for j in 0..perms.len() {
                let p = perms.element(j).unwrap();
                let (mesh_index, mesh_count) = if matches!(game, Game::Halo2) {
                    (h2_permutation_section(&p, section_count), 1)
                } else {
                    (
                        p.read_int_any("mesh index").unwrap_or(-1) as i16,
                        p.read_int_any("mesh count").unwrap_or(0) as i16,
                    )
                };
                permutations.push(Permutation {
                    name: p.read_string_id("name").unwrap_or_default(),
                    mesh_index,
                    mesh_count,
                    instance_mask: [
                        read_u32_flags_word(&p, "instance mask 0-31"),
                        read_u32_flags_word(&p, "instance mask 32-63"),
                        read_u32_flags_word(&p, "instance mask 64-95"),
                        read_u32_flags_word(&p, "instance mask 96-127"),
                    ],
                });
            }
        }
        out.push(Region { name, permutations });
    }
    Ok(out)
}

/// Resolve an H2 permutation to its highest-detail section: the last in-range
/// `L1..L6 section index`, scanning L6 first.
///
/// L6 is the high-detail end. The owning `model` (hlmt) states the ladder as
/// `reduce to L1..L5` DISTANCES — the distance at which the object drops to
/// that level — and those run strictly DOWNWARD (e.g. mongoose 36.1, 32.1,
/// 20.0, 18.0, 0.0). L1 is therefore what you see farthest away, L6 what you
/// see up close, which is what a preview should draw. Verified over the whole
/// H2 kit: descending in all 224 models that state more than one distinct
/// distance, ascending in none.
///
/// Returns the section index (= the `RenderMesh` index from
/// `derive_render_meshes_h2`), or `-1` for an FX/empty permutation.
fn h2_permutation_section(p: &TagStruct<'_>, section_count: usize) -> i16 {
    ["L6 section index", "L5 section index", "L4 section index",
     "L3 section index", "L2 section index", "L1 section index"]
        .iter()
        .find_map(|f| {
            p.read_int_any(f)
                .map(|v| v as i64)
                .filter(|&v| v >= 0 && (v as usize) < section_count)
        })
        .map(|v| v as i16)
        .unwrap_or(-1)
}

/// Decode H2 geometry: one [`RenderMesh`] per `sections[i]`, so a permutation's
/// resolved section index ([`h2_permutation_section`]) directly indexes the
/// result. H2 `raw vertices` are full-precision floats in object space (the
/// per-section compression bounds are vestigial X360 metadata) — no
/// dequantization or node transform is needed for a bind-pose preview, and UVs
/// are already V-down (no flip), matching [`RenderVertex`].
fn derive_render_meshes_h2(tag: &TagFile) -> Result<Vec<RenderMesh>, RenderModelError> {
    let root = tag.root();
    let sections = root
        .field("sections")
        .and_then(|f| f.as_block())
        .ok_or(RenderModelError::MissingField("sections"))?;
    Ok((0..sections.len())
        .map(|si| read_h2_section(&sections.element(si).unwrap()))
        .collect())
}

/// How a Halo 2 section binds its vertices to the skeleton: the one rule
/// the preview and the JMS exporter both resolve skinning by, so an exported
/// JMS binds each vertex to the bones the preview shows.
pub(crate) struct H2SectionSkin {
    /// Worldspace (0) and rigid (1) sections draw every vertex on the
    /// section's `rigid node`.
    rigid: bool,
    /// Already a global index (1,969 of the 1,975 mapped rigid sections in
    /// halo2_mcc carry `node map == [rigid node]`).
    rigid_node: Option<i16>,
    /// Skinned vertex indices are LOCAL to the section; `node map` takes
    /// them to skeleton nodes. Empty means the indices are already global.
    node_map: Vec<i16>,
}

impl H2SectionSkin {
    /// Read from an H2 `sections[i]` element.
    pub(crate) fn read(section: &TagStruct<'_>) -> Self {
        let rigid_node = section
            .read_int_any("rigid node")
            .map(|v| v as i16)
            .filter(|&v| v >= 0);
        let node_map: Vec<i16> = section
            .field("section data")
            .and_then(|f| f.as_block())
            .and_then(|b| b.element(0))
            .and_then(|e| e.field("node map").and_then(|f| f.as_block()))
            .map(|b| {
                (0..b.len())
                    .filter_map(|k| b.element(k))
                    .map(|e| e.read_int_any("node index").unwrap_or(-1) as i16)
                    .collect()
            })
            .unwrap_or_default();
        Self { rigid: h2_section_is_rigid(section).unwrap_or(false), rigid_node, node_map }
    }

    /// The one node all vertices follow; `None`: each has its own.
    pub(crate) fn whole_node(&self) -> Option<i16> {
        self.rigid.then(|| self.rigid_node.unwrap_or(0))
    }

    /// One raw vertex's `(global node, weight)` influences, each usable
    /// (a node, a positive weight); a vertex of a rigid section, or one with
    /// no usable influence, is the rigid node at full weight.
    pub(crate) fn influences(&self, v: &TagStruct<'_>) -> Vec<(i32, f32)> {
        let mut influences = self.resolve(of_halo2_vertex(v, halo2_influences)).to_vec();
        influences.retain(|(_, weight)| *weight > 0.0);
        influences
    }

    /// [`Self::influences`] of a vertex's stored pairs: the usable ones first,
    /// then places of no weight.
    pub(crate) fn resolve(&self, stored: [(i32, f32); 4]) -> [(i32, f32); 4] {
        const UNUSED: (i32, f32) = (-1, 0.0);
        let mut found = [UNUSED; 4];
        let mut used = 0;
        if !self.rigid {
            let usable = stored.map(|(index, weight)| (self.global_node(index), weight));
            for influence in usable.into_iter().filter(|&(node, weight)| node >= 0 && weight > 0.0) {
                found[used] = influence;
                used += 1;
            }
        }
        if used == 0 {
            found[0] = (i32::from(self.rigid_node.unwrap_or(0)), 1.0);
        }
        found
    }

    /// A raw vertex's four `(global node, weight)` slots as Halo 2's vertex
    /// buffer holds them (Halo 2 MCC Sapien 0x61B0F0, the fill that also
    /// rounds the weights through 0xA94610): in their stored order, each
    /// weight as stored, and a NONE index read as the section's first node,
    /// local index 0 (the fill writes byte 0 for it and asserts, fatally,
    /// `point->node_weights[node_num]==0.0f`). A rigid section's vertex is the
    /// rigid node at full weight.
    pub(crate) fn slots(&self, stored: [(i32, f32); 4]) -> [(i32, f32); 4] {
        if self.rigid {
            const UNUSED: (i32, f32) = (-1, 0.0);
            return [(i32::from(self.rigid_node.unwrap_or(0)), 1.0), UNUSED, UNUSED, UNUSED];
        }
        stored.map(|(index, weight)| (self.global_node(if index == -1 { 0 } else { index }), weight))
    }

    /// A stored index as a node of the model, -1 for one outside the section's
    /// map.
    fn global_node(&self, index: i32) -> i32 {
        match usize::try_from(index) {
            Ok(at) if !self.node_map.is_empty() => self.node_map.get(at).map_or(-1, |&node| i32::from(node)),
            _ => index,
        }
    }
}

/// Decode one H2 `sections[i]` element into a [`RenderMesh`]. Returns an empty
/// mesh (no vertices/parts) when the section carries no geometry, preserving the
/// section↔mesh index alignment.
fn read_h2_section(section: &TagStruct<'_>) -> RenderMesh {
    let skin = H2SectionSkin::read(section);
    let body = section
        .field("section data")
        .and_then(|f| f.as_block())
        .and_then(|b| b.element(0))
        .and_then(|e| e.field("section").and_then(|f| f.as_struct()));
    let Some(body) = body else { return RenderMesh::new(Vec::new(), Vec::new(), Vec::new(), skin.rigid_node) };
    let vertices = body.field("raw vertices").and_then(|f| f.as_block()).map_or_else(Vec::new, |block| {
        let rows = Rows::of(block);
        let reader = halo2_vertex_rows(&rows);
        let vertices = reader.rows().map(|row| {
            let (node_indices, node_weights) = pack_node_influences(skin.resolve(halo2_influences(row)), 0);
            RenderVertex { node_indices, node_weights, ..h2_render_vertex(&halo2_vertex(row)) }
        });
        vertices.collect()
    });
    let strip = body.field("strip indices").and_then(|f| f.as_block()).map_or_else(Vec::new, |block| {
        Rows::of(block).integers::<StripIndexField, _>(|index| index as u16).unwrap_or_default()
    });
    let (indices, draws) = h2_model_draws(&body, &strip);
    RenderMesh::new(vertices, indices, draws.parts, skin.rigid_node)
}

/// The triangles and parts of a model's section over its `strip indices`. Each
/// part reads its range as a strip (0xFFFF restarts) or a list, as
/// [`h2_part_triangles`] says.
pub(crate) fn h2_model_draws(section: &TagStruct<'_>, strip: &[u16]) -> (Vec<u32>, MeshDraws) {
    let mut indices: Vec<u32> = Vec::new();
    let mut draws = MeshDraws::default();
    if let Some(parts) = section.field("parts").and_then(|f| f.as_block()) {
        for part in parts.iter() {
            let index_start = indices.len() as u32;
            for (a, b, c) in h2_part_triangles(&part, strip) {
                indices.extend([a, b, c].map(u32::from));
            }
            draws.parts.push(RenderMeshPart {
                material_index: part.read_int_any("material").unwrap_or(0).max(0) as u16,
                index_start,
                index_count: indices.len() as u32 - index_start,
                part_type: GeometryPartType::from_raw(part.read_int_any("type").unwrap_or(0) as i8),
                sort_position: None,
                flags: MeshPartFlags::default(),
            });
        }
    }
    (indices, draws)
}

/// Up to four `(global node, weight)` influences into a [`RenderVertex`]'s
/// fixed slots: unusable entries dropped (negative node, non-positive
/// weight), heaviest kept, weights renormalized to 1. No usable influence at
/// all binds the vertex to `fallback` at full weight.
fn pack_node_influences(
    influences: impl IntoIterator<Item = (i32, f32)>,
    fallback: i32,
) -> ([u8; 4], [f32; 4]) {
    let kept = heaviest_four_influences(influences);
    if kept.is_empty() {
        return ([fallback.clamp(0, u8::MAX as i32) as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    let mut node_indices = [0u8; 4];
    let mut node_weights = [0.0f32; 4];
    for (slot, (node, weight)) in kept.into_iter().enumerate() {
        node_indices[slot] = node;
        node_weights[slot] = weight;
    }
    (node_indices, node_weights)
}

/// The influences a vertex can carry: unusable entries dropped (a node
/// outside `0..=255`, a non-positive weight), the heaviest four kept, and
/// their weights renormalized to sum to 1. Empty when none is usable.
/// [`pack_node_influences`] and the JMS render importer both take
/// influences through this, so a fifth influence never just vanishes and
/// leaves the weights summing short.
pub(crate) fn heaviest_four_influences(influences: impl IntoIterator<Item = (i32, f32)>) -> Vec<(u8, f32)> {
    let mut kept: Vec<(u8, f32)> = influences
        .into_iter()
        .filter(|&(node, weight)| (0..=u8::MAX as i32).contains(&node) && weight > 0.0)
        .map(|(node, weight)| (node as u8, weight))
        .collect();
    kept.sort_by(|a, b| b.1.total_cmp(&a.1));
    kept.truncate(4);
    let total: f32 = kept.iter().map(|&(_, weight)| weight).sum();
    if !total.is_finite() {
        return Vec::new();
    }
    for (_, weight) in &mut kept {
        *weight /= total;
    }
    kept
}

/// One H2 `raw vertices[i]` element → [`RenderVertex`]. Full-float object-space
/// position; authored tangent/binormal basis; UV unflipped. Skinning is filled
/// by the caller, which knows the section's classification and node map; the
/// lightmap fields are left zero (a level section's reader fills them).
pub fn read_h2_render_vertex(v: &TagStruct<'_>) -> RenderVertex {
    h2_render_vertex(&of_halo2_vertex(v, halo2_vertex))
}

fn h2_render_vertex(vertex: &VertexIn) -> RenderVertex {
    RenderVertex {
        node_weights: [1.0, 0.0, 0.0, 0.0],
        lightmap_texcoord: RealPoint2d::ZERO,
        vert_color: RealVector3d::ZERO,
        ..render_vertex(vertex)
    }
}

/// The vertex as the readers of every format hand it over.
fn render_vertex(vertex: &VertexIn) -> RenderVertex {
    let point = |[x, y, z]: [f32; 3]| RealPoint3d { x, y, z };
    let vector = |[i, j, k]: [f32; 3]| RealVector3d { i, j, k };
    RenderVertex {
        position: point(vertex.position),
        texcoord: vertex.texcoord.into(),
        normal: vector(vertex.normal),
        tangent: vector(vertex.tangent),
        binormal: vector(vertex.binormal),
        node_indices: vertex.nodes,
        node_weights: vertex.weights,
        lightmap_texcoord: vertex.lightmap_texcoord.into(),
        vert_color: vector(vertex.color),
        texcoord1: vertex.texcoord1.into(),
    }
}

/// CE `gbxmodel` regions → [`Region`]s. A permutation's geometry is the
/// highest-detail valid LOD (`super high` → `super low`); store it as
/// `mesh_index` (= the geometry index, which equals the `RenderMesh` index from
/// `derive_render_meshes_gbxmodel`), `mesh_count = 1`.
fn read_gbxmodel_regions(
    root: &TagStruct<'_>,
    geometry_count: usize,
) -> Result<Vec<Region>, RenderModelError> {
    let block = root
        .field("regions")
        .and_then(|f| f.as_block())
        .ok_or(RenderModelError::MissingField("regions"))?;
    let mut out = Vec::with_capacity(block.len());
    for ri in 0..block.len() {
        let r = block.element(ri).unwrap();
        let name = r.read_string("name").unwrap_or_default();
        let mut permutations = Vec::new();
        if let Some(perms) = r.field("permutations").and_then(|f| f.as_block()) {
            for pi in 0..perms.len() {
                let p = perms.element(pi).unwrap();
                let geo = ["super high", "high", "medium", "low", "super low"]
                    .iter()
                    .find_map(|f| {
                        p.read_int_any(f)
                            .map(|v| v as i32)
                            .filter(|&v| v >= 0 && (v as usize) < geometry_count)
                    })
                    .map(|v| v as i16)
                    .unwrap_or(-1);
                permutations.push(Permutation {
                    name: p.read_string("name").unwrap_or_default(),
                    mesh_index: geo,
                    mesh_count: 1,
                    instance_mask: [0; 4],
                });
            }
        }
        out.push(Region { name, permutations });
    }
    Ok(out)
}

/// CE `gbxmodel` nodes → [`Node`]s. CE carries none of the H3 inverse-bind
/// fields; only the hierarchy + default pose are needed to place markers, so
/// the inverse-bind fields are left zeroed.
fn read_gbxmodel_nodes(root: &TagStruct<'_>) -> Vec<Node> {
    let Some(block) = root.field("nodes").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let n = block.element(i).unwrap();
        let t = n.read_point3d("default translation");
        // CE stores each node's `default rotation` as the INVERSE of its
        // parent-relative bind rotation (General-101's toolset applies
        // `.inverted()` on Halo 1 only — H2/H3 use it directly). Conjugate
        // it here so forward-chaining reproduces the object-space bind pose
        // the vertices are baked in.
        let r = n.read_quat("default rotation");
        out.push(Node {
            name: n.read_string("name").unwrap_or_default(),
            parent_node: n.read_block_index("parent node index"),
            first_child_node: n.read_block_index("first child node index"),
            next_sibling_node: n.read_block_index("next sibling node index"),
            default_translation: t,
            default_rotation: r.conjugate(),
            inverse_forward: RealVector3d { i: 0.0, j: 0.0, k: 0.0 },
            inverse_left: RealVector3d { i: 0.0, j: 0.0, k: 0.0 },
            inverse_up: RealVector3d { i: 0.0, j: 0.0, k: 0.0 },
            inverse_position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            inverse_scale: 1.0,
            distance_from_parent: n.read_real("node distance from parent").unwrap_or(0.0),
        });
    }
    out
}

/// CE `gbxmodel` markers → [`MarkerGroup`]s. CE has no top-level marker block;
/// each marker lives under `regions[i]/permutations[j]/markers[k]` (name, node
/// index, local transform). Walk the region/permutation grid and group
/// instances by marker name into the H3 `marker groups` shape the preview
/// consumes, stamping each instance with its region/permutation indices.
fn read_gbxmodel_markers(root: &TagStruct<'_>) -> Vec<MarkerGroup> {
    let Some(regions) = root.field("regions").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut groups: Vec<MarkerGroup> = Vec::new();
    for ri in 0..regions.len() {
        let region = regions.element(ri).unwrap();
        let Some(perms) = region.field("permutations").and_then(|f| f.as_block()) else {
            continue;
        };
        for pi in 0..perms.len() {
            let perm = perms.element(pi).unwrap();
            let Some(markers) = perm.field("markers").and_then(|f| f.as_block()) else {
                continue;
            };
            for mi in 0..markers.len() {
                let m = markers.element(mi).unwrap();
                let name = m.read_string("name").unwrap_or_default();
                let marker = Marker {
                    region_index: ri as i8,
                    permutation_index: pi as i8,
                    node_index: marker_node_index(&m),
                    translation: m.read_point3d("translation"),
                    // A gbxmodel stores the conjugate, as it does for a
                    // node's default rotation; turned here so nodes and
                    // markers share the H2/H3 convention.
                    rotation: m.read_quat("rotation").conjugate(),
                    scale: 1.0,
                };
                match groups.iter_mut().find(|g| g.name == name) {
                    Some(g) => g.markers.push(marker),
                    None => groups.push(MarkerGroup {
                        name,
                        markers: vec![marker],
                    }),
                }
            }
        }
    }
    groups
}

/// CE `gbxmodel` `shaders[]` → [`Material`]s. Material `i` ↔ `shaders[i]`; a
/// part's `shader index` is its material index directly.
///
/// The `materials` of the 1999 tools' model are whole ones in the model itself:
/// each gives a [`Material`] that names no shader, so the numbers hold.
fn read_gbxmodel_materials(root: &TagStruct<'_>) -> Vec<Material> {
    let block = |name: &str| root.field(name).and_then(|f| f.as_block());
    let Some(block) = block("shaders").or_else(|| block("materials")) else {
        return Vec::new();
    };
    (0..block.len())
        .filter_map(|i| block.element(i))
        .map(|s| {
            let (group, path) = s
                .read_tag_ref_with_group("shader")
                .unwrap_or((0, String::new()));
            Material {
                render_method: path,
                render_method_group: group,
                properties: Vec::new(),
                imported_material_index: -1,
                breakable_surface_index: -1,
            }
        })
        .collect()
}

/// Decode CE geometry: one [`RenderMesh`] per `geometries[i]`, so a permutation's
/// resolved geometry index directly indexes the result. Each `geometries[i]`
/// holds `parts[]` with their own `uncompressed vertices` pool + `triangles`
/// (3-index chunks, `-1`/`0xFFFF` restart). CE has no authored tangent basis.
fn derive_render_meshes_gbxmodel(tag: &TagFile) -> Result<Vec<RenderMesh>, RenderModelError> {
    let root = tag.root();
    // Model-level base-map UV scale the engine multiplies into every texcoord
    // (0 → "no scale" → 1.0). Without it, tiled-UV models (warthog 2x/3x) smear.
    let uv_scale = [
        root.read_real("base map u-scale").filter(|&s| s > 0.0).unwrap_or(1.0),
        root.read_real("base map v-scale").filter(|&s| s > 0.0).unwrap_or(1.0),
    ];
    let geometries = root
        .field("geometries")
        .and_then(|f| f.as_block())
        .ok_or(RenderModelError::MissingField("geometries"))?;
    let local_nodes = gbxmodel_parts_have_local_nodes(&root);
    Ok((0..geometries.len())
        .map(|gi| read_gbxmodel_geometry(&geometries.element(gi).unwrap(), uv_scale, local_nodes))
        .collect())
}

/// [`derive_render_meshes_gbxmodel`] for the 1999 tools' `mode` tag.
fn derive_render_meshes_speartest(tag: &TagFile) -> Result<Vec<RenderMesh>, RenderModelError> {
    let geometries = tag
        .root()
        .field("geometries")
        .and_then(|field| field.as_block())
        .ok_or(RenderModelError::MissingField("geometries"))?;
    geometries.iter().map(|geometry| read_speartest_geometry(&geometry)).collect()
}

fn read_speartest_geometry(geometry: &TagStruct<'_>) -> Result<RenderMesh, RenderModelError> {
    let (mut vertices, mut indices, mut parts) = (Vec::new(), Vec::new(), Vec::new());
    for part in geometry.field("parts").and_then(|field| field.as_block()).iter().flat_map(|parts| parts.iter()) {
        let part = SpeartestPart::read(&part).map_err(|error| match error {
            SpeartestPartError::MissingField(field) => RenderModelError::MissingField(field),
            SpeartestPartError::Malformed(why) => RenderModelError::Malformed(why),
        })?;
        let (first, index_start) = (vertices.len() as u32, indices.len() as u32);
        vertices.extend(part.vertices.iter().map(|vertex| {
            let RealPoint3d { x, y, z } = vertex.position;
            let RealVector3d { i, j, k } = vertex.normal;
            let nodes = vertex.nodes.into_iter().flatten().map(|(node, weight)| (i32::from(node), weight));
            let (nodes, weights) = pack_node_influences(nodes, 0);
            render_vertex(&VertexIn {
                position: [x, y, z],
                normal: [i, j, k],
                texcoord: vertex.texcoord,
                nodes,
                weights,
                ..VertexIn::default()
            })
        }));
        indices.extend(part.triangles.iter().flatten().map(|&vertex| first + u32::from(vertex)));
        parts.push(speartest_mesh_part(&part, index_start, indices.len() as u32 - index_start));
    }
    Ok(RenderMesh::new(vertices, indices, parts, None))
}

/// `part` as a mesh part that draws these indices. The tag stores no sorting
/// position; the part's middle on its main node stands in for one, as tool
/// makes a gbxmodel part's of its centroid.
pub fn speartest_mesh_part(part: &SpeartestPart, index_start: u32, index_count: u32) -> RenderMeshPart {
    RenderMeshPart {
        material_index: part.material.max(0) as u16,
        index_start,
        index_count,
        part_type: GeometryPartType::OpaqueNonShadowing,
        sort_position: Some(SortingPosition {
            plane: RealPlane3d::default(),
            position: part.center(),
            radius: 0.0,
            node_indices: [part.main_node().max(0) as u8, 0, 0, 0],
            node_weights: [1.0, 0.0, 0.0],
        }),
        flags: MeshPartFlags::default(),
    }
}

/// Whether a gbxmodel's `flags` has `parts have local nodes` set, by option
/// name: its parts then index a per-part node table rather than the model's
/// nodes.
pub(crate) fn gbxmodel_parts_have_local_nodes(root: &TagStruct<'_>) -> bool {
    root.field("flags")
        .and_then(|f| f.flag("parts have local nodes"))
        .is_some_and(|f| f.is_set())
}

/// A CE part's local node table: the first `num_nodes` entries of its
/// `local_node_table`, each a global node. Vertex node indices in a part of
/// a `parts have local nodes` model index this table — the engine uploads
/// matrix `table[i]` to skinning slot `i` (`rasterizer_model_setupnodeparts`,
/// CE Anniversary X360). All 265 such parts in haloce_mcc stay within it.
pub(crate) fn gbxmodel_part_local_nodes(part: &TagStruct<'_>) -> Vec<i32> {
    let count = part.read_int_any("num_nodes").unwrap_or(0).max(0) as usize;
    let Some(table) = part.field("local_node_table").and_then(|f| f.as_array()) else {
        return Vec::new();
    };
    (0..table.len().min(count))
        .filter_map(|i| table.element(i)?.read_int_any("node index"))
        .map(|node| node as i32)
        .collect()
}

/// A row of a CE part's `uncompressed vertices`.
struct GbxmodelVertexFields;

impl GbxmodelVertexFields {
    const POSITION: usize = 0;
    const NORMAL: usize = 1;
    const TEXCOORD: usize = 2;
    /// Index and weight.
    const NODES: [(usize, usize); 2] = [(3, 4), (5, 6)];
}

impl Reads for GbxmodelVertexFields {
    const FIELDS: &'static [Want] = &[
        Want::new("position"),
        Want::new("normal"),
        Want::new("texture coords"),
        Want::new("node0 index"),
        Want::new("node0 weight"),
        Want::new("node1 index"),
        Want::new("node1 weight"),
    ];
}

impl RowFields for GbxmodelVertexFields {}

/// Three places of a CE part's strip.
struct GbxmodelTriangleFields;

impl Reads for GbxmodelTriangleFields {
    const FIELDS: &'static [Want] =
        &[Want::new("vertex0 index"), Want::new("vertex1 index"), Want::new("vertex2 index")];
}

impl RowFields for GbxmodelTriangleFields {}

/// A CE vertex's `node0`/`node1` and their weights as stored.
fn gbxmodel_stored_influences(row: Row<'_, '_>) -> [(i32, f32); 2] {
    GbxmodelVertexFields::NODES.map(|(node, weight)| {
        let [weight] = row.reals(weight);
        (row.int(node, -1) as i32, weight)
    })
}

/// A CE vertex's `node0`/`node1` influences as global nodes, through the
/// part's local node table when the model has one.
pub(crate) fn gbxmodel_vertex_influences(v: &TagStruct<'_>, local_nodes: Option<&[i32]>) -> Vec<(i32, f32)> {
    let plan = v.plan::<GbxmodelVertexFields>();
    gbxmodel_influences(Row::Element { element: *v, plan: &plan }, local_nodes)
}

fn gbxmodel_influences(row: Row<'_, '_>, local_nodes: Option<&[i32]>) -> Vec<(i32, f32)> {
    let global = |node: i32| match local_nodes {
        Some(table) => usize::try_from(node).ok().and_then(|at| table.get(at)).copied(),
        None => Some(node),
    };
    gbxmodel_stored_influences(row)
        .into_iter()
        .filter_map(|(node, weight)| Some((global(node)?, weight)))
        .collect()
}

/// A CE part's transparent sort position, as tool's model postprocess bakes it
/// (MCC `haloce_mcc_tool` 0x4A10C0); tags on disk leave the nodes zero. The
/// part's own `centroid`, carried by the two nodes its vertices weigh most by
/// their stored `node0`/`node1` indices, the weights shared out between them.
/// `render_model_parts` sorts by the centroid under the primary node alone.
fn gbxmodel_part_sort_position(part: &TagStruct<'_>, vertices: Option<&RowReader<'_>>) -> SortingPosition {
    const MOST_NODES: usize = 64;
    let mut totals = [0.0f32; MOST_NODES];
    for (node, weight) in vertices.iter().flat_map(|rows| rows.rows()).flat_map(gbxmodel_stored_influences) {
        if let Some(total) = usize::try_from(node).ok().and_then(|node| totals.get_mut(node)) {
            *total += weight;
        }
    }
    let (mut primary, mut secondary) = ((0, 0.0f32), (0, 0.0f32));
    for (node, total) in totals.into_iter().enumerate() {
        if total > primary.1 {
            secondary = primary;
            primary = (node, total);
        } else if total > secondary.1 {
            secondary = (node, total);
        }
    }
    let sum = primary.1 + secondary.1;
    let weights = if primary.1 == 0.0 { [1.0, 0.0, 0.0] } else { [primary.1 / sum, secondary.1 / sum, 0.0] };
    SortingPosition {
        plane: RealPlane3d::default(),
        position: part.read_point3d("centroid"),
        radius: 0.0,
        node_indices: [primary.0 as u8, secondary.0 as u8, 0, 0],
        node_weights: weights,
    }
}

/// Decode one CE `geometries[i]` into a [`RenderMesh`]. Each part appends its own
/// vertex pool (offsetting indices) and contributes one [`RenderMeshPart`].
fn read_gbxmodel_geometry(geo: &TagStruct<'_>, uv_scale: [f32; 2], local_nodes: bool) -> RenderMesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut parts = Vec::new();

    if let Some(pblock) = geo.field("parts").and_then(|f| f.as_block()) {
        for part in pblock.iter() {
            let material_index = part.read_int_any("shader index").unwrap_or(0).max(0) as u16;
            let vbase = vertices.len() as u32;
            let local_table = local_nodes.then(|| gbxmodel_part_local_nodes(&part));
            let raw = part.field("uncompressed vertices").and_then(|f| f.as_block()).map(Rows::of);
            let raw = raw.as_ref().map(RowReader::new::<GbxmodelVertexFields>);
            for row in raw.iter().flat_map(|rows| rows.rows()) {
                let influences = gbxmodel_influences(row, local_table.as_deref());
                let (node_indices, node_weights) = pack_node_influences(influences, 0);
                vertices.push(RenderVertex { node_indices, node_weights, ..gbxmodel_render_vertex(row, uv_scale) });
            }
            // Flatten the triangle chunks (each holds 3 vertex indices) into one
            // strip; `-1` becomes the 0xFFFF restart sentinel for strip_to_list.
            let mut strip: Vec<u16> = Vec::new();
            if let Some(chunks) = part.field("triangles").and_then(|f| f.as_block()).map(Rows::of) {
                for row in RowReader::new::<GbxmodelTriangleFields>(&chunks).rows() {
                    strip.extend([0, 1, 2].map(|corner| row.int(corner, -1) as u16));
                }
            }
            let index_start = indices.len() as u32;
            for (a, b, c) in strip_to_list(&strip) {
                // CE triangles wind opposite to their stored normals — reverse
                // (a, c, b) so winding agrees with the normals (matches the
                // General-101 toolset + the existing CE JMS path).
                indices.push(vbase + a as u32);
                indices.push(vbase + c as u32);
                indices.push(vbase + b as u32);
            }
            parts.push(RenderMeshPart {
                material_index,
                index_start,
                index_count: indices.len() as u32 - index_start,
                part_type: GeometryPartType::OpaqueNonShadowing,
                sort_position: Some(gbxmodel_part_sort_position(&part, raw.as_ref())),
                flags: MeshPartFlags { ce_links: CePartLinks::read(&part), ..MeshPartFlags::default() },
            });
        }
    }

    RenderMesh::new(vertices, indices, parts, None)
}

/// One CE `uncompressed vertices[i]` → [`RenderVertex`]. Full-float object-space
/// position; the model-level base-map UV scale folded into the texcoord; no
/// authored tangent basis (the preview derives one). UV is unflipped. Skinning
/// is filled by the caller, which knows the part's local node table.
fn gbxmodel_render_vertex(row: Row<'_, '_>, uv_scale: [f32; 2]) -> RenderVertex {
    let [u, v] = row.reals(GbxmodelVertexFields::TEXCOORD);
    render_vertex(&VertexIn {
        position: row.reals(GbxmodelVertexFields::POSITION),
        normal: row.reals(GbxmodelVertexFields::NORMAL),
        texcoord: [u * uv_scale[0], v * uv_scale[1]],
        ..VertexIn::default()
    })
}

fn read_instance_placements(root: &TagStruct<'_>) -> Vec<InstancePlacement> {
    let Some(block) = root.field_path("instance placements").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let Some(e) = block.element(i) else { continue };
        out.push(InstancePlacement {
            name: e.read_string_id("name").unwrap_or_default(),
            node_index: e.read_block_index("node_index"),
            scale: e.read_real("scale").unwrap_or(1.0),
            forward: e.read_vec3("forward"),
            left: e.read_vec3("left"),
            up: e.read_vec3("up"),
            position: e.read_point3d("position"),
        });
    }
    out
}

/// Re-sliced node inverse-bind (corrects the "Old Mistakes Die Hard"
/// 1-float shift, see [`read_nodes`]).
struct NodeInverseBind {
    scale: f32,
    fwd: RealVector3d,
    left: RealVector3d,
    up: RealVector3d,
    pos: RealPoint3d,
}

fn read_nodes(root: &TagStruct<'_>) -> Result<Vec<Node>, RenderModelError> {
    let block = root
        .field_path("nodes")
        .and_then(|f| f.as_block())
        .ok_or(RenderModelError::MissingField("nodes"))?;
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let n = block.element(i).unwrap();
        // Flatten the 13 inverse floats in labeled (= on-disk) order, then
        // re-slice past the 1-float "Old Mistakes Die Hard" shift (see below).
        let lf = n.read_vec3("inverse forward");
        let ll = n.read_vec3("inverse left");
        let lu = n.read_vec3("inverse up");
        let lp = n.read_point3d("inverse position");
        let ls = n.read_real("inverse scale").unwrap_or(0.0);
        let raw = [lf.i, lf.j, lf.k, ll.i, ll.j, ll.k, lu.i, lu.j, lu.k, lp.x, lp.y, lp.z, ls];
        let inv = NodeInverseBind {
            scale: if raw[0].abs() > 1e-6 { raw[0] } else { 1.0 },
            fwd: RealVector3d { i: raw[1], j: raw[2], k: raw[3] },
            left: RealVector3d { i: raw[4], j: raw[5], k: raw[6] },
            up: RealVector3d { i: raw[7], j: raw[8], k: raw[9] },
            pos: RealPoint3d { x: raw[10], y: raw[11], z: raw[12] },
        };
        out.push(Node {
            name: n.read_string_id("name").unwrap_or_default(),
            parent_node: n.read_block_index("parent node"),
            first_child_node: n.read_block_index("first child node"),
            next_sibling_node: n.read_block_index("next sibling node"),
            default_translation: n.read_point3d("default translation"),
            default_rotation: n.read_quat("default rotation"),
            // "Old Mistakes Die Hard" (schema explanation on this block): the
            // inverse-bind fields are stored SHIFTED by one float. The real
            // layout is [inverse_scale, inverse_forward(3), inverse_left(3),
            // inverse_up(3), inverse_position(3)] but they're LABELED
            // [forward, left, up, position, scale]. So labeled `inverse
            // forward`.i is actually inverse_scale, and labeled `inverse
            // scale` is actually inverse_position.z. Read all 13 floats in
            // labeled (= raw) order and re-slice into the true layout. The
            // engine (model_skinning_matrix_from_real_matrix4x3s) reads the
            // true layout; these inverse fields are the per-node bind-pose
            // inverse used to build the skinning palette node_world×inverse.
            inverse_forward: inv.fwd,
            inverse_left: inv.left,
            inverse_up: inv.up,
            inverse_position: inv.pos,
            inverse_scale: inv.scale,
            distance_from_parent: n.read_real("distance from parent").unwrap_or(0.0),
        });
    }
    Ok(out)
}

fn read_marker_groups(root: &TagStruct<'_>) -> Vec<MarkerGroup> {
    let Some(block) = root.field_path("marker groups").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let g = block.element(i).unwrap();
        let name = g.read_string_id("name").unwrap_or_default();
        let mut markers = Vec::new();
        if let Some(inner) = g.field("markers").and_then(|f| f.as_block()) {
            for j in 0..inner.len() {
                let m = inner.element(j).unwrap();
                markers.push(Marker {
                    region_index: m.read_int_any("region index").unwrap_or(-1) as i8,
                    permutation_index: m.read_int_any("permutation index").unwrap_or(-1) as i8,
                    node_index: marker_node_index(&m),
                    translation: m.read_point3d("translation"),
                    rotation: m.read_quat("rotation"),
                    scale: m.read_real("scale").unwrap_or(1.0),
                });
            }
        }
        out.push(MarkerGroup { name, markers });
    }
    out
}

fn read_materials(root: &TagStruct<'_>) -> Result<Vec<Material>, RenderModelError> {
    let Some(block) = root.field_path("materials").and_then(|f| f.as_block()) else {
        // `materials` is `*`-optional in the schema; some tags carry none.
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let m = block.element(i).unwrap();
        // H3 references the shader via `render method`; H2 via `shader`.
        let (group, path) = m
            .read_tag_ref_with_group("render method")
            .filter(|(_, p)| !p.is_empty())
            .or_else(|| m.read_tag_ref_with_group("shader"))
            .unwrap_or((0, String::new()));
        let mut properties = Vec::new();
        if let Some(props) = m.field("properties").and_then(|f| f.as_block()) {
            for j in 0..props.len() {
                let p = props.element(j).unwrap();
                properties.push(MaterialProperty {
                    property_type: p.enum_or_default("type"),
                    int_value: read_i16(&p, "int-value"),
                    long_value: read_i32(&p, "long-value"),
                    real_value: p.read_real("real-value").unwrap_or(0.0),
                });
            }
        }
        out.push(Material {
            render_method: path,
            render_method_group: group,
            properties,
            imported_material_index: read_i32(&m, "imported material index"),
            breakable_surface_index: read_i8(&m, "breakable surface index"),
        });
    }
    Ok(out)
}

pub(crate) fn read_geometry(root: &TagStruct<'_>) -> Result<Geometry, RenderModelError> {
    let geo = root
        .field("render geometry")
        .and_then(|f| f.as_struct())
        .ok_or(RenderModelError::MissingField("render geometry"))?;
    Ok(read_geometry_from(&geo))
}

/// Decode a `global_render_geometry_struct` from an already-resolved
/// struct (the caller has navigated to the geometry-bearing field).
fn read_geometry_from(geo: &TagStruct<'_>) -> Geometry {
    Geometry {
        flags: geo.flags_named("runtime flags").unwrap_or_default(),
        meshes: read_meshes_schema(geo),
        compression_info: read_compression_info(geo),
        part_sorting_position: read_sorting_positions(geo),
        per_mesh_temporary: read_per_mesh_temporary(geo),
        per_mesh_node_map: read_per_mesh_node_map(geo),
        per_mesh_prt_data: read_per_mesh_prt_data(geo),
        per_instance_lightmap_texcoords: read_per_instance_lightmap_texcoords(geo),
    }
}

fn read_meshes_schema(geo: &TagStruct<'_>) -> Vec<Mesh> {
    let Some(block) = geo.field("meshes").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let m = block.element(i).unwrap();
        let mut parts = Vec::new();
        if let Some(pb) = m.field("parts").and_then(|f| f.as_block()) {
            for j in 0..pb.len() {
                let p = pb.element(j).unwrap();
                parts.push(Part {
                    render_method_index: p.read_block_index("render method index"),
                    transparent_sorting_index: p.read_block_index("transparent sorting index"),
                    index_start: read_i16(&p, "index start"),
                    index_count: read_i16(&p, "index count"),
                    subpart_start: read_i16(&p, "subpart start"),
                    subpart_count: read_i16(&p, "subpart count"),
                    part_type: GeometryPartType::from_raw(read_i8(&p, "part type")),
                    part_flags: p.flags_named("part flags").unwrap_or_default(),
                    budget_vertex_count: read_i16(&p, "budget vertex count"),
                });
            }
        }
        let mut subparts = Vec::new();
        if let Some(sb) = m.field("subparts").and_then(|f| f.as_block()) {
            for j in 0..sb.len() {
                let s = sb.element(j).unwrap();
                subparts.push(Subpart {
                    index_start: read_i16(&s, "index start"),
                    index_count: read_i16(&s, "index count"),
                    part_index: s.read_block_index("part index"),
                    budget_vertex_count: read_i16(&s, "budget vertex count"),
                });
            }
        }
        let vbi_vec = read_array_with(&m, "vertex buffer indices", |e| elem_scalar_i128(e) as u16);
        let mut vertex_buffer_indices = [0u16; 8];
        for (k, v) in vbi_vec.iter().take(8).enumerate() {
            vertex_buffer_indices[k] = *v;
        }
        let mut instance_buckets = Vec::new();
        if let Some(ib) = m.field("instance buckets").and_then(|f| f.as_block()) {
            for j in 0..ib.len() {
                let b = ib.element(j).unwrap();
                instance_buckets.push(InstanceBucket {
                    mesh_index: read_i16(&b, "mesh index"),
                    definition_index: read_i16(&b, "definition index"),
                    instances: read_word_block(&b, "instances"),
                });
            }
        }
        out.push(Mesh {
            parts,
            subparts,
            vertex_buffer_indices,
            index_buffer_index: read_i16(&m, "index buffer index"),
            index_buffer_tessellation: read_i16(&m, "index buffer tessellation"),
            mesh_flags: m.flags_named("mesh flags").unwrap_or_default(),
            rigid_node_index: rigid_node_index_field(&m),
            vertex_type: m.enum_or_default("vertex type"),
            prt_vertex_type: m.enum_or_default("PRT vertex type"),
            index_buffer_type: m.enum_or_default("index buffer type"),
            instance_buckets,
            water_indices_start: read_word_block(&m, "water indices start"),
        });
    }
    out
}

fn read_compression_info(geo: &TagStruct<'_>) -> Vec<CompressionInfo> {
    let Some(block) = geo.field("compression info").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let c = block.element(i).unwrap();
        out.push(CompressionInfo {
            flags: c.flags_named("compression flags").unwrap_or_default(),
            position_bounds: [
                c.read_point3d("position bounds 0"),
                c.read_point3d("position bounds 1"),
            ],
            texcoord_bounds: [
                c.read_point2d("texcoord bounds 0"),
                c.read_point2d("texcoord bounds 1"),
            ],
        });
    }
    out
}

fn read_sorting_positions(geo: &TagStruct<'_>) -> Vec<SortingPosition> {
    let block = geo.field("part sorting position").and_then(|f| f.as_block());
    block.map_or_else(Vec::new, |block| read_sorting_rows(&Rows::of(block)).unwrap_or_default())
}

struct SortingFields;

impl SortingFields {
    const PLANE: usize = 0;
    const POSITION: usize = 1;
    const RADIUS: usize = 2;
    const NODE_INDICES: usize = 3;
    const NODE_WEIGHTS: usize = 4;
}

impl Reads for SortingFields {
    const FIELDS: &'static [Want] = &[
        Want::new("plane"),
        Want::new("position"),
        Want::new("radius"),
        Want::new("node indices"),
        Want::new("node weights"),
    ];
}

impl RowFields for SortingFields {
    const ARRAYS: &'static [(usize, usize)] = &[(Self::NODE_INDICES, 4), (Self::NODE_WEIGHTS, 12)];
}

/// The rows of a `part sorting position`.
pub(crate) fn read_sorting_rows(rows: &Rows<'_>) -> Result<Vec<SortingPosition>, MeshFault> {
    let reader = RowReader::new::<SortingFields>(rows);
    reader.check()?;
    let positions = reader.rows().map(|row| {
        let [i, j, k, d] = row.reals(SortingFields::PLANE);
        let [x, y, z] = row.reals(SortingFields::POSITION);
        let [radius] = row.reals(SortingFields::RADIUS);
        let [a, b, c, _] = row.words(SortingFields::NODE_WEIGHTS).map(f32::from_bits);
        SortingPosition {
            plane: RealPlane3d { i, j, k, d },
            position: RealPoint3d { x, y, z },
            radius,
            node_indices: row.node_bytes(SortingFields::NODE_INDICES),
            node_weights: [a, b, c],
        }
    });
    Ok(positions.collect())
}

fn read_raw_vertices(block: TagBlock<'_>) -> Vec<RawVertex> {
    let rows = Rows::of(block);
    let reader = Gen3VertexRows::new(&rows, true);
    let vertices = (0..rows.len()).map(|row| {
        let vertex = render_vertex(&reader.vertex(row));
        RawVertex {
            position: vertex.position,
            texcoord: vertex.texcoord,
            normal: vertex.normal,
            binormal: vertex.binormal,
            tangent: vertex.tangent,
            lightmap_texcoord: vertex.lightmap_texcoord,
            node_indices: vertex.node_indices,
            node_weights: vertex.node_weights,
            vertex_color: vertex.vert_color,
        }
    });
    vertices.collect()
}

fn read_per_mesh_temporary(geo: &TagStruct<'_>) -> Vec<PerMeshTemporary> {
    let Some(block) = geo.field("per mesh temporary").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let p = block.element(i).unwrap();
        let raw_vertices =
            p.field("raw vertices").and_then(|f| f.as_block()).map(read_raw_vertices).unwrap_or_default();
        let raw_indices = read_word_block(&p, "raw indices");
        let raw_water_data = p
            .field("raw water data")
            .and_then(|f| f.as_block())
            .filter(|b| !b.is_empty())
            .and_then(|b| b.element(0))
            .map(|e| RawWaterDataSchema {
                indices: read_word_block(&e, "raw water indices"),
                vertices: e
                    .field("raw water vertices")
                    .and_then(|f| f.as_block())
                    .map(|wb| {
                        (0..wb.len())
                            .filter_map(|k| wb.element(k))
                            .map(|w| RawWaterAppend {
                                local_info: w.read_point3d("local info"),
                                water_velocity: w.read_point3d("water velocity"),
                                base_texcoord: w.read_point3d("base texcoord"),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            });
        out.push(PerMeshTemporary {
            raw_vertices,
            raw_indices,
            raw_water_data,
            parameterized_texture_width: read_i16(&p, "parameterized texture width"),
            parameterized_texture_height: read_i16(&p, "parameterized texture height"),
            flags: p.flags_named("flags").unwrap_or_default(),
        });
    }
    out
}

pub(crate) fn read_per_mesh_node_map(geo: &TagStruct<'_>) -> Vec<Vec<u8>> {
    let Some(block) = geo.field("per mesh node map").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let e = block.element(i).unwrap();
        let map = e
            .field("node map")
            .and_then(|f| f.as_block())
            .map(|nodes| Rows::of(nodes).integers::<NodeIndexField, _>(|node| node as u8).unwrap_or_default())
            .unwrap_or_default();
        out.push(map);
    }
    out
}

fn read_per_mesh_prt_data(geo: &TagStruct<'_>) -> Vec<PerMeshPrtData> {
    let Some(block) = geo.field("per_mesh_prt_data").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let e = block.element(i).unwrap();
        let mesh_pca_data = e
            .field("mesh pca data")
            .and_then(|f| f.as_data())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        out.push(PerMeshPrtData { mesh_pca_data });
    }
    out
}

fn read_per_instance_lightmap_texcoords(geo: &TagStruct<'_>) -> Vec<PerInstanceLightmapTexcoords> {
    let Some(block) = geo
        .field("per_instance_lightmap_texcoords")
        .and_then(|f| f.as_block())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let e = block.element(i).unwrap();
        let texture_coordinates =
            e.field("texture coordinates").and_then(|f| f.as_block()).map(read_raw_vertices).unwrap_or_default();
        out.push(PerInstanceLightmapTexcoords {
            texture_coordinates,
            vertex_buffer_index: read_i16(&e, "vertex buffer index"),
        });
    }
    out
}

fn read_sky_lights(root: &TagStruct<'_>) -> Vec<SkyLight> {
    let Some(block) = root.field("sky lights").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let Some(e) = block.element(i) else { continue };
        out.push(SkyLight {
            direction: e.read_vec3("direction"),
            intensity: e.read_vec3("intensity"),
            solid_angle: e.read_real("solid angle").unwrap_or(0.0),
        });
    }
    out
}

fn read_default_lightprobe(root: &TagStruct<'_>) -> Option<DefaultLightprobe> {
    fn read_channel(root: &TagStruct<'_>, name: &str) -> Option<[f32; 16]> {
        let arr = root.field(name)?.as_array()?;
        let mut out = [0.0f32; 16];
        for (i, coefficient) in out.iter_mut().enumerate().take(arr.len().min(16)) {
            let e = arr.element(i)?;
            *coefficient = e.read_real("coefficient").unwrap_or(0.0);
        }
        Some(out)
    }
    Some(DefaultLightprobe {
        r: read_channel(root, "default lightprobe r")?,
        g: read_channel(root, "default lightprobe g")?,
        b: read_channel(root, "default lightprobe b")?,
    })
}

fn read_volume_samples(root: &TagStruct<'_>) -> Vec<VolumeSample> {
    let Some(block) = root.field("volume samples").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let e = block.element(i).unwrap();
        let rt = read_array_with(&e, "radiance transfer matrix", elem_scalar_f32);
        let mut radiance_transfer = [0f32; 81];
        for (k, v) in rt.iter().take(81).enumerate() {
            radiance_transfer[k] = *v;
        }
        out.push(VolumeSample {
            position: e.read_vec3("position"),
            radiance_transfer,
        });
    }
    out
}

fn read_default_node_orientations(root: &TagStruct<'_>) -> Vec<NodeOrientation> {
    let Some(block) = root.field("runtime node orientations").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let Some(e) = block.element(i) else { continue };
        out.push(NodeOrientation {
            rotation: e.read_quat("rotation"),
            translation: e.read_point3d("translation"),
            scale: e.read_real("scale").unwrap_or(1.0),
        });
    }
    out
}

//================================================================================
// Derived render-geometry decode (decompress + strip-decode + water/PRT).
// Reusable on render_model / sbsp / lightmap render geometry.
//================================================================================

/// Index-buffer interpretation policy. Halo 3 sbsp `render geometry`
/// stores all index buffers as triangle lists despite the schema's
/// `index buffer type` enum sometimes claiming "triangle strip". Pass
/// `PerMeshSchema` for `render_model` (mode) tags.
#[derive(Debug, Clone, Copy)]
pub enum IndexFormatPolicy {
    /// Use the per-mesh `index buffer type` enum (correct for `mode`).
    PerMeshSchema,
    /// Force triangle list (correct for `sbsp` / lightmap geometry).
    ForceTriangleList,
}

/// Decode every mesh from the `render geometry` block of an arbitrary
/// root struct (`render_model` or `scenario_structure_bsp`). Compression
/// bounds are auto-paired: mesh `i` uses `compression info[i]` when it
/// declares compression, else identity.
pub fn extract_render_geometry_meshes(
    root: &TagStruct<'_>,
) -> Result<Vec<RenderMesh>, RenderModelError> {
    read_meshes_per_mesh(
        root,
        |mi| {
            let bounds = crate::geometry::read_compression_bounds_at(root, mi);
            if bounds.pos_compressed || bounds.uv_compressed {
                bounds
            } else {
                crate::geometry::CompressionBounds::identity()
            }
        },
        IndexFormatPolicy::PerMeshSchema,
    )
}

/// Decode a model's render geometry held under another field than `render
/// geometry`: `imposter_model`'s is `geometry`. As
/// [`RenderModel::derive_render_meshes`] does for a `render_model`, every
/// mesh takes the geometry's first `compression info` entry.
pub fn extract_render_geometry_meshes_at(
    root: &TagStruct<'_>,
    geometry_path: &str,
) -> Result<Vec<RenderMesh>, RenderModelError> {
    let bounds = crate::geometry::read_compression_bounds_at_path(root, geometry_path, 0);
    read_meshes_at_path(root, geometry_path, |_| bounds, IndexFormatPolicy::PerMeshSchema)
}

/// Decode every mesh of the render geometry at `geometry_path` (a
/// `scenario_lightmap_bsp_data`'s `imported geometry`), mesh `i` decompressed
/// with `bounds_for(i)` and its indices read as `index_format` says. The
/// lightmap tag's copy of a structure's geometry shares its mesh indices, so
/// each instance definition's mesh takes the definition's own `compression
/// index` here as it does in the structure (Ares `render_structure.cpp:1224`,
/// `render_mesh_submit_compression(geometry.compression info[definition.compression index])`).
pub fn extract_render_geometry_meshes_at_with<F>(
    root: &TagStruct<'_>,
    geometry_path: &str,
    bounds_for: F,
    index_format: IndexFormatPolicy,
) -> Result<Vec<RenderMesh>, RenderModelError>
where
    F: Fn(usize) -> CompressionBounds,
{
    read_meshes_at_path(root, geometry_path, bounds_for, index_format)
}

/// sbsp-specific extractor: forces triangle-list interpretation on every
/// mesh (the schema enum lies about strip-vs-list for sbsp).
pub fn extract_sbsp_render_geometry_meshes<F>(
    root: &TagStruct<'_>,
    bounds_for: F,
) -> Result<Vec<RenderMesh>, RenderModelError>
where
    F: Fn(usize) -> CompressionBounds,
{
    read_meshes_per_mesh(root, bounds_for, IndexFormatPolicy::ForceTriangleList)
}

fn read_meshes_per_mesh<F>(
    root: &TagStruct<'_>,
    bounds_for: F,
    index_format: IndexFormatPolicy,
) -> Result<Vec<RenderMesh>, RenderModelError>
where
    F: Fn(usize) -> CompressionBounds,
{
    read_meshes_at_path(root, "render geometry", bounds_for, index_format)
}

fn read_meshes_at_path<F>(
    root: &TagStruct<'_>,
    path_prefix: &str,
    bounds_for: F,
    index_format: IndexFormatPolicy,
) -> Result<Vec<RenderMesh>, RenderModelError>
where
    F: Fn(usize) -> CompressionBounds,
{
    let pmt_path = format!("{path_prefix}/per mesh temporary");
    let meshes_path = format!("{path_prefix}/meshes");
    let pmt_block = root
        .field_path(&pmt_path)
        .and_then(|f| f.as_block())
        .ok_or_else(|| RenderModelError::MissingPath(pmt_path.clone()))?;
    let meshes_block = root
        .field_path(&meshes_path)
        .and_then(|f| f.as_block())
        .ok_or_else(|| RenderModelError::MissingPath(meshes_path.clone()))?;

    let geometry = root.field_path(path_prefix).and_then(|f| f.as_struct());
    // Where transparent parts lie; each names its entry with `transparent
    // sorting index`. The engine feeds them to
    // `c_transparency_renderer::add_element` as the back-to-front sort key.
    let sort_positions = geometry.as_ref().map(read_sorting_positions).unwrap_or_default();

    // Per-mesh node palettes. When a mesh has one, its raw vertices carry
    // palette-LOCAL blend indices — the engine uploads `map[local]`'s
    // transform, so global indices never appear in the vertex data. Halo 3
    // loose tags ship the block empty (their raw vertices are global);
    // Reach/H4 kits populate it on skinned meshes whenever the skeleton
    // outgrows one hardware palette. This is the one place the palette is
    // applied for the preview (`hydrate.rs` leaves the X360 packed buffers'
    // indices palette-local too, in the same form), so the meshes come out
    // with skeleton indices.
    let node_maps = geometry.as_ref().map(read_per_mesh_node_map).unwrap_or_default();

    let count = meshes_block.len();
    let mut out = Vec::with_capacity(count);
    for mi in 0..count {
        let mesh = meshes_block.element(mi).unwrap();
        let mut bounds = bounds_for(mi);

        // Rigid meshes store the single bone via the mesh-level `rigid
        // node index`; per-vertex node arrays are typically all zero.
        let vt = crate::geometry::mesh_vertex_type(&mesh);

        // Decompression is gated by the vertex format, not the `compression
        // flags` word (`CompressionBounds::for_vertex_type` says why, at the
        // dllcache addresses `extract_rigid_vertex_data @0x180490610`,
        // `render_mesh_submit_compression @0x18069DF90` and
        // `extract_world_vertex_data @0x180490a10`).
        bounds = bounds.for_vertex_type(vt);
        let vertex_type = vt.unwrap_or_default();

        let rigid_node_index = mesh_rigid_node(&mesh);

        let mesh_flags: Flags<MeshFlags, u32> = mesh.flags_named("mesh flags").unwrap_or_default();
        let use_region_index_for_sorting =
            mesh_flags.contains(MeshFlags::UseRegionIndexForSorting);
        let has_vertex_color = mesh_flags.contains(MeshFlags::MeshHasVertexColor);

        let empty_mesh = RenderMesh {
            rigid_node_index,
            use_region_index_for_sorting,
            has_vertex_color,
            vertex_type,
            ..RenderMesh::default()
        };
        let raw = pmt_block.element(mi).and_then(|pmt| {
            let vertices = pmt.field("raw vertices")?.as_block()?;
            Some((pmt, vertices))
        });
        let Some((pmt, raw_v)) = raw else {
            out.push(empty_mesh);
            continue;
        };

        let node_map = node_maps.get(mi).map_or(&[][..], Vec::as_slice);
        let vertices = read_gen3_vertices(raw_v, &bounds, rigid_node_index, node_map);

        let is_strip = match index_format {
            IndexFormatPolicy::ForceTriangleList => false,
            IndexFormatPolicy::PerMeshSchema => crate::geometry::mesh_is_triangle_strip(&mesh, &pmt),
        };
        // The 16-bit `raw indices`, or `raw indices32` for a mesh with more
        // vertices than 16 bits address (Reach, Halo 4 and Halo 2
        // Anniversary scenery such as m70's Infinity).
        let stored = if is_strip { read_mesh_strip_indices(&pmt) } else { read_mesh_indices(&pmt) }
            .unwrap_or_default();

        let parts_block = mesh
            .field("parts")
            .and_then(|f| f.as_block())
            .ok_or(RenderModelError::MissingField("meshes[i]/parts"))?;
        let subparts = mesh.field("subparts").and_then(|f| f.as_block()).map(Rows::of);
        // Rows of a tag that is in memory have all their fields.
        let parts = MeshParts::read(&Rows::of(parts_block), subparts.as_ref(), &sort_positions).unwrap_or_default();
        let (indices, draws) = if is_strip {
            parts.of_strip(&stored)
        } else {
            let draws = parts.of_list(stored.len());
            (stored, draws)
        };
        out.push(RenderMesh { vertices, indices, parts: draws.parts, subparts: draws.subparts, ..empty_mesh });
    }
    Ok(out)
}

/// `raw vertices` out of their bounds, on nodes of the model.
///
/// A rigid mesh rides one node: the mesh-level `rigid node index`, which is
/// global. Its raw vertices still carry an influence, but that index is
/// palette-LOCAL (Reach spartans' helmets say node 0 at full weight, and their
/// one-entry node map says local 0 is `b_helmet`), so it is never the node to
/// bind to.
fn read_gen3_vertices(
    raw: TagBlock<'_>,
    bounds: &CompressionBounds,
    rigid_node: Option<i16>,
    node_map: &[u8],
) -> Vec<RenderVertex> {
    let rows = Rows::of(raw);
    let reader = Gen3VertexRows::new(&rows, rigid_node.is_none());
    let second = reader.has_second_texcoord();
    let vertices = (0..rows.len()).map(|row| {
        let mut vertex = reader.vertex(row);
        match rigid_node {
            Some(node) => {
                vertex.nodes = [node as u8, 0, 0, 0];
                vertex.weights = [1.0, 0.0, 0.0, 0.0];
            }
            None => {
                weighted_first(&mut vertex);
                through_node_map(&mut vertex, node_map);
            }
        }
        decompress(&mut vertex, bounds, second);
        render_vertex(&vertex)
    });
    vertices.collect()
}

/// Decorator-specific extractor: per-subpart triangle-lists from
/// `render geometry/meshes[0]`.
pub fn extract_decorator_subparts(tag: &TagFile) -> Option<DecoratorSubpartGeometry> {
    let root = tag.root();
    let bounds = read_compression_bounds(&root);

    let pmt = root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block())?;
    let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block())?;
    if meshes.is_empty() || pmt.is_empty() {
        return None;
    }

    let mesh = meshes.element(0)?;
    let bounds = bounds.for_mesh(&mesh);
    let pmt0 = pmt.element(0)?;
    let raw_v = pmt0.field("raw vertices").and_then(|f| f.as_block())?;
    pmt0.field("raw indices").and_then(|f| f.as_block())?;

    let vertices = read_gen3_vertices(raw_v, &bounds, None, &[]);
    let raw_index_list = read_mesh_strip_indices(&pmt0).unwrap_or_default();

    let mut subpart_indices: Vec<Vec<u32>> = Vec::new();
    if let Some(subparts) = mesh.field("subparts").and_then(|f| f.as_block()) {
        for k in 0..subparts.len() {
            let Some(sp) = subparts.element(k) else { continue };
            let start = crate::geometry::index_start(sp.read_int_any("index start").unwrap_or(0));
            let count = crate::geometry::index_count(sp.read_int_any("index count").unwrap_or(0));
            // A subpart starting past the index buffer draws nothing rather
            // than slicing backwards.
            let end = start.saturating_add(count).min(raw_index_list.len());
            let Some(range) = raw_index_list.get(start..end).filter(|r| !r.is_empty()) else {
                subpart_indices.push(Vec::new());
                continue;
            };
            let tris = strip_to_list_u32(range);
            subpart_indices.push(tris.into_iter().flat_map(|(a, b, c)| [a, b, c]).collect());
        }
    } else {
        let tris = strip_to_list_u32(&raw_index_list);
        subpart_indices.push(tris.into_iter().flat_map(|(a, b, c)| [a, b, c]).collect());
    }

    Some(DecoratorSubpartGeometry { vertices, subpart_indices })
}

/// The region a lowercased UE mesh name's body-part token suggests.
/// `armor` contains `arm`, so it is tested first or no mesh would ever
/// reach it.
#[cfg(any(feature = "iostore", test))]
fn region_token(name: &str) -> &'static str {
    if name.contains("helmet") {
        "helmet"
    } else if name.contains("head") {
        "head"
    } else if name.contains("armor") {
        "armor"
    } else if name.contains("arm") {
        "arms"
    } else if name.contains("leg") {
        "legs"
    } else {
        "body"
    }
}

#[cfg(test)]
mod tests {
    /// Every generated mesh `vertex type` option converts to the one
    /// vertex-type enum by name.
    #[test]
    fn every_generated_vertex_type_option_converts_by_name() {
        use blam_tags_definitions::geometry::geometry_definitions::MeshVertexType as Generated;
        use blam_tags_definitions::runtime::{TagOptionList, UnmappedOption};
        let unmapped: Vec<&str> =
            Generated::VARIANTS.iter().filter_map(|&option| MeshVertexType::try_from(option).err().map(|UnmappedOption(name)| name)).collect();
        assert_eq!(unmapped, Vec::<&str>::new());
    }

    use super::*;
    use crate::math::{RealPoint3d, RealQuaternion};

    /// The Halo 2 skinning rule the preview and the JMS exporter share:
    /// tool's adjusted compound node wins, through the node map, and a rigid
    /// section's rigid node is global, not remapped.
    #[test]
    fn a_halo2_section_skins_by_the_compound_node_and_a_rigid_one_by_its_global_node() {
        use crate::tag_files::tag_fields::TagFieldData;
        let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("halo2_mcc/render_model.json")).unwrap();
        let classify = |tag: &mut crate::tag_files::single_tag_file::TagFile, class: &str| {
            let mut root = tag.root_mut();
            let mut sections = root.field_mut("sections").unwrap();
            let mut sections = sections.as_block_mut().unwrap();
            let mut section = sections.element_mut(0).unwrap();
            assert!(crate::tag_writer::try_set_option(&mut section, "global_geometry_classification_enum_definition", class));
        };
        {
            let mut root = tag.root_mut();
            let mut sections = root.field_mut("sections").unwrap();
            let mut sections = sections.as_block_mut().unwrap();
            let s = sections.add_element();
            let mut section = sections.element_mut(s).unwrap();
            section.field_mut("rigid node").unwrap().set(TagFieldData::ShortBlockIndex(5)).unwrap();
            let mut data = section.field_mut("section data").unwrap();
            let mut data = data.as_block_mut().unwrap();
            let d = data.add_element();
            let mut data = data.element_mut(d).unwrap();
            {
                let mut map = data.field_mut("node map").unwrap();
                let mut map = map.as_block_mut().unwrap();
                for node in [7i8, 8, 9] {
                    let m = map.add_element();
                    map.element_mut(m).unwrap().field_mut("node index").unwrap().set(TagFieldData::CharInteger(node)).unwrap();
                }
            }
            let mut geometry = data.field_mut("section").unwrap();
            let mut geometry = geometry.as_struct_mut().unwrap();
            let mut raw = geometry.field_mut("raw vertices").unwrap();
            let mut raw = raw.as_block_mut().unwrap();
            let v = raw.add_element();
            raw.element_mut(v).unwrap().field_mut("adjusted compound node index").unwrap().set(TagFieldData::LongInteger(2)).unwrap();
        }
        let influences = |tag: &crate::tag_files::single_tag_file::TagFile| {
            let root = tag.root();
            let section = root.field_path("sections").and_then(|f| f.as_block()).and_then(|b| b.element(0)).unwrap();
            let vertex = section
                .field_path("section data[0]/section/raw vertices")
                .and_then(|f| f.as_block())
                .and_then(|b| b.element(0))
                .unwrap();
            H2SectionSkin::read(&section).influences(&vertex)
        };
        classify(&mut tag, "skinned");
        assert_eq!(influences(&tag), vec![(9, 1.0)]);
        classify(&mut tag, "rigid");
        assert_eq!(influences(&tag), vec![(5, 1.0)]);
    }

    /// Five influences keep the heaviest four renormalized; a zero weight
    /// or a negative node takes no slot.
    #[test]
    fn influences_keep_the_heaviest_four_and_sum_to_one() {
        let kept = heaviest_four_influences([(1, 0.1), (2, 0.4), (3, 0.0), (-1, 0.5), (4, 0.2), (5, 0.2), (6, 0.1)]);
        let nodes: Vec<u8> = kept.iter().map(|&(n, _)| n).collect();
        assert_eq!(nodes.len(), 4);
        assert_eq!(nodes[0], 2);
        assert!(!nodes.contains(&3), "a zero weight took a slot");
        let total: f32 = kept.iter().map(|&(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-6, "{total}");
        assert!(heaviest_four_influences([(0, 0.0)]).is_empty());
    }

    /// A marker on node 200 reads as node 200 whether the schema types its
    /// `node index` signed (Halo 3) or unsigned (Halo 4), not as a negative
    /// "no node".
    #[test]
    fn a_marker_on_a_node_past_127_keeps_its_node() {
        for (game, value) in [
            ("halo3_mcc", TagFieldData::CharInteger(-56)),
            ("halo4_mcc", TagFieldData::ByteInteger(200)),
        ] {
            let mut tag = TagFile::new(crate::test_kits::definition(&format!("{game}/render_model.json"))).unwrap();
            {
                let mut root = tag.root_mut();
                let mut groups = root.field_mut("marker groups").unwrap();
                let mut groups = groups.as_block_mut().unwrap();
                let g = groups.add_element();
                let mut group = groups.element_mut(g).unwrap();
                let mut markers = group.field_mut("markers").unwrap();
                let mut markers = markers.as_block_mut().unwrap();
                let m = markers.add_element();
                markers.element_mut(m).unwrap().field_mut("node index").unwrap().set(value).unwrap();
            }
            let groups = read_marker_groups(&tag.root());
            assert_eq!(groups[0].markers[0].node_index, 200, "{game}");
        }
    }

    /// A flag whose canonical index is past 7 survives being read; a byte
    /// store truncated every Reach/H4 part and mesh flag above bit 7.
    #[test]
    fn a_part_flag_past_bit_seven_is_kept() {
        let flags = Flags::<PartFlags, u32>::resolve(["draw cull rendering active camo"]);
        assert!(flags.contains(PartFlags::DrawCullRenderingActiveCamo));
        let flags = Flags::<MeshFlags, u32>::resolve(["per vertex lighting"]);
        assert!(flags.contains(MeshFlags::PerVertexLighting));
    }

    #[test]
    fn a_node_index_past_127_reads_as_its_byte_in_every_typing() {
        assert_eq!(node_index_byte(&TagFieldData::CharInteger(-56)), Some(200));
        assert_eq!(node_index_byte(&TagFieldData::ByteInteger(200)), Some(200));
        assert_eq!(node_index_byte(&TagFieldData::CharInteger(7)), Some(7));
        assert_eq!(node_index_byte(&TagFieldData::Real(1.0)), None);
    }

    #[test]
    fn an_armor_mesh_maps_to_armor_not_arms() {
        assert_eq!(region_token("mc_armor_chest"), "armor");
        assert_eq!(region_token("mc_arm_left"), "arms");
        assert_eq!(region_token("mc_helmet"), "helmet");
        assert_eq!(region_token("mc_torso"), "body");
    }

    /// `from_tag` no longer decodes the raw geometry tree nobody reads; it is
    /// there on request.
    #[test]
    fn the_raw_geometry_tree_is_decoded_only_on_request() {
        let mut tag = TagFile::new("../definitions/halo3_mcc/render_model.json")
            .expect("a new Halo 3 render_model");
        tag.root_mut()
            .field_path_mut("render geometry/meshes")
            .and_then(|mut field| field.as_block_mut().map(|mut block| block.add_element()))
            .expect("a meshes block to add to");
        let model = RenderModel::from_tag(&tag).expect("the tag reads");
        assert!(model.render_geometry.meshes.is_empty(), "from_tag decoded the raw tree");
        let raw = RenderModel::read_raw_geometry(&tag).expect("the raw tree reads");
        assert_eq!(raw.meshes.len(), 1);
    }

    /// Reach's and Halo 4's last vertex and index buffer options resolve to a
    /// variant instead of falling back to the default.
    #[test]
    fn the_reach_and_halo4_only_buffer_options_resolve_by_name() {
        use crate::typed_enums::SchemaEnum;
        assert_eq!(MeshVertexType::from_schema_name("bink"), Some(MeshVertexType::Bink));
        // Rigid by option name, not by the on-disk numbers 1 and 5.
        assert!(MeshVertexType::from_schema_name("flat rigid").is_some_and(MeshVertexType::is_rigid));
        assert!(MeshVertexType::from_schema_name("rigid").is_some_and(MeshVertexType::is_rigid));
        assert!(!MeshVertexType::from_schema_name("skinned").is_some_and(MeshVertexType::is_rigid));
        assert_eq!(MeshIndexBufferType::from_schema_name("rect list"), Some(MeshIndexBufferType::RectList));
    }

    /// Halo 4's rigid vertex types bind to the rigid node and its boned ones
    /// do not; a rigid node of `0xFF` is none, and one past 127 is that node.
    #[test]
    fn halo4_rigid_vertex_types_bind_to_a_rigid_node_that_is_not_none() {
        use crate::typed_enums::SchemaEnum;
        for name in ["world", "rigid", "unused0", "rigid compressed"] {
            assert!(MeshVertexType::from_schema_name(name).is_some_and(MeshVertexType::is_rigid), "{name}");
        }
        for name in ["rigid_boned", "rigid_boned_2uv", "skinned"] {
            assert!(!MeshVertexType::from_schema_name(name).is_some_and(MeshVertexType::is_rigid), "{name}");
        }
        let mut tag = TagFile::new(crate::test_kits::definition("halo4_mcc/render_model.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut meshes = root.field_path_mut("render geometry/meshes").unwrap();
            let mut meshes = meshes.as_block_mut().unwrap();
            // Halo 4 types the rigid node `char_integer`: node 200, then NONE.
            for node in [-56i8, -1] {
                let i = meshes.add_element();
                let mut mesh = meshes.element_mut(i).unwrap();
                // `rigid compressed` is option 28 in Halo 4.
                mesh.field_mut("vertex type").unwrap().set(TagFieldData::CharEnum { value: 28, name: None }).unwrap();
                mesh.field_mut("rigid node index").unwrap().set(TagFieldData::CharInteger(node)).unwrap();
            }
        }
        let root = tag.root();
        let meshes = root.field_path("render geometry/meshes").unwrap().as_block().unwrap();
        assert_eq!(mesh_rigid_node(&meshes.element(0).unwrap()), Some(200));
        assert_eq!(mesh_rigid_node(&meshes.element(1).unwrap()), None);
    }

    fn node(tx: RealPoint3d, rot: RealQuaternion) -> Node {
        Node {
            name: "root".into(),
            parent_node: -1,
            first_child_node: -1,
            next_sibling_node: -1,
            default_translation: tx,
            default_rotation: rot,
            inverse_forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            inverse_left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            inverse_up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            inverse_position: RealPoint3d::ZERO,
            inverse_scale: 1.0,
            distance_from_parent: 0.0,
        }
    }

    /// `node_bind_pose` returns the tag block verbatim when populated.
    #[test]
    fn node_bind_pose_prefers_tag_block_when_present() {
        let baked = NodeOrientation {
            rotation: RealQuaternion { i: 0.1, j: 0.2, k: 0.3, w: 0.4 },
            translation: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            scale: 0.5,
        };
        let rm = RenderModel {
            nodes: vec![node(RealPoint3d::ZERO, RealQuaternion::IDENTITY)],
            default_node_orientations: vec![baked],
            ..Default::default()
        };
        let pose = rm.node_bind_pose();
        assert_eq!(pose.len(), 1);
        assert_eq!(pose[0].rotation, baked.rotation);
        assert_eq!(pose[0].translation, baked.translation);
        assert_eq!(pose[0].scale, baked.scale);
    }

    /// `node_bind_pose` derives from nodes when the tag block is empty.
    #[test]
    fn node_bind_pose_derives_from_nodes_when_tag_block_empty() {
        let tx = RealPoint3d { x: 4.0, y: 5.0, z: 6.0 };
        let rot = RealQuaternion { i: 0.1, j: 0.2, k: 0.3, w: 0.9 };
        let rm = RenderModel {
            nodes: vec![node(tx, rot)],
            default_node_orientations: Vec::new(),
            ..Default::default()
        };
        let pose = rm.node_bind_pose();
        assert_eq!(pose.len(), 1);
        assert_eq!(pose[0].rotation, rot);
        assert_eq!(pose[0].translation, tx);
        assert_eq!(pose[0].scale, 1.0, "derived bind-pose scale defaults to 1.0");
    }

    /// Each Halo 2 permutation gets the section its own `L1..L6 section index`
    /// slots name, high end first — not whichever section happens to be the
    /// largest or last.
    ///
    /// The rule this replaced resolved by vertex count, reading
    /// `total vertex count` off the section element root. That field lives one
    /// level down in `section info`, so the read returned `None` for all 3,289
    /// sections in the kit and every weight was 0. `max_by_key` keeps the LAST
    /// maximum, so a single-region model resolved EVERY permutation to the last
    /// section: h_turret_mp drew its 357-vertex `destroyed` LOD for both
    /// permutations, and no variant could look different from any other. 33
    /// regions across the kit collapsed that way.
    ///
    /// Needs the Halo 2 kit: set `BLAM_TEST_H2EK` to its root, as every other
    /// Halo 2 kit test reads it; the schema is the in-repo one.
    #[test]
    fn halo2_permutation_draws_the_section_its_own_lod_slots_name() {
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_H2EK") else { return };
        let path = tags.join("objects/weapons/fixed/h_turret_mp/h_turret_mp.render_model");
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/render_model.json"))
            .expect("render_model layout");
        let tag = crate::tag_files::tag_files_dx9::read_classic_tag_file(&bytes, layout).expect("decode h_turret_mp");

        let model = RenderModel::from_tag(&tag).expect("read model");
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");

        // The premise: one region, so the collapse had nothing to disambiguate.
        assert_eq!(model.regions.len(), 1, "h_turret_mp has a single region");
        let perms = &model.regions[0].permutations;
        assert_eq!(perms.len(), 2, "base and destroyed");

        // `base` L1..L6 = [0,0,0,2,4,4], `destroyed` = [1,1,1,3,5,5]. The high
        // end of each ladder is what the game draws up close.
        assert_eq!(perms[0].mesh_index, 4, "base resolves to its own L6 section");
        assert_eq!(perms[1].mesh_index, 5, "destroyed resolves to its own L6 section");
        assert_ne!(
            perms[0].mesh_index, perms[1].mesh_index,
            "two permutations that share a section render identically"
        );
        assert_eq!(meshes[4].vertices.len(), 865, "base is the full-detail gun");
        assert_eq!(meshes[5].vertices.len(), 357);

        // Every section this tag ships is named by some permutation, so nothing
        // needs to be recovered by guessing at sizes.
        let named: std::collections::BTreeSet<i16> =
            perms.iter().map(|p| p.mesh_index).collect();
        assert_eq!(named.len(), 2);
    }

    use crate::test_kits::kit_tags;

    fn read_kit_tag(tags: &std::path::Path, game: &str, relative: &str, group: &str) -> TagFile {
        let path = tags.join(relative);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let defs = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../definitions")
            .join(game)
            .join(format!("{group}.json"));
        let layout = crate::TagLayout::from_json(defs).expect("layout");
        crate::tag_files::tag_files_dx9::read_classic_tag_file(&bytes, layout)
            .unwrap_or_else(|e| panic!("decode {relative}: {e}"))
    }

    /// Bind-pose world position of every node, chained from the parent-local
    /// defaults `RenderModel` reads.
    fn bind_positions(nodes: &[Node]) -> Vec<RealPoint3d> {
        let mut world: Vec<(RealQuaternion, RealPoint3d)> = Vec::with_capacity(nodes.len());
        for node in nodes {
            let local = (node.default_rotation, node.default_translation);
            let placed = match usize::try_from(node.parent_node).ok().and_then(|p| world.get(p)) {
                Some(&(rotation, translation)) => {
                    let offset = rotation.rotate_point(local.1);
                    (
                        rotation * local.0,
                        RealPoint3d { x: translation.x + offset.x, y: translation.y + offset.y, z: translation.z + offset.z },
                    )
                }
                None => local,
            };
            world.push(placed);
        }
        world.into_iter().map(|(_, position)| position).collect()
    }

    fn median(mut values: Vec<f32>) -> f32 {
        values.sort_by(f32::total_cmp);
        values[values.len() / 2]
    }

    /// Median distance from each vertex to the bind position of the node its
    /// heaviest influence names. Skinned to the right bones, a vertex sits on
    /// its bone; skinned to the wrong ones, it is across the body.
    fn median_bone_distance(
        positions: &[RealPoint3d],
        vertices: impl Iterator<Item = (RealPoint3d, usize)>,
    ) -> f32 {
        median(
            vertices
                .map(|(p, node)| {
                    let b = positions[node];
                    ((p.x - b.x).powi(2) + (p.y - b.y).powi(2) + (p.z - b.z).powi(2)).sqrt()
                })
                .collect(),
        )
    }

    #[test]
    fn needler_gbxmodel_retains_both_signed_link_bytes() {
        let Some(tags) = kit_tags("BLAM_TEST_HCEEK") else { return };
        let tag = read_kit_tag(&tags, "haloce_mcc", "weapons/needler/fp/fp.gbxmodel", "gbxmodel");
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");
        assert_eq!(meshes[0].parts[2].flags.ce_links, CePartLinks { previous: -1, next: 3 });
        assert_eq!(meshes[0].parts[3].flags.ce_links, CePartLinks { previous: 2, next: -1 });
    }

    /// Every gbxmodel vertex used to arrive bound to node 0. The elite is one
    /// of the 18 haloce_mcc models whose parts carry local node tables, so its
    /// raw indices are part-local: read as global they land on the wrong
    /// bones, which the bone-distance comparison sees.
    #[test]
    fn gbxmodel_skinning_resolves_part_local_nodes() {
        let Some(tags) = kit_tags("BLAM_TEST_HCEEK") else {
            eprintln!("skipping gbxmodel_skinning_resolves_part_local_nodes: set BLAM_TEST_HCEEK");
            return;
        };
        let tag = read_kit_tag(&tags, "haloce_mcc", "characters/elite/elite.gbxmodel", "gbxmodel");
        let model = RenderModel::from_tag(&tag).expect("read model");
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");
        let positions = bind_positions(&model.nodes);

        // The counterfactual: the same vertices, their raw indices read as global.
        let root = tag.root();
        let geometries = root.field("geometries").and_then(|f| f.as_block()).unwrap();
        let mut resolved = Vec::new();
        let mut raw = Vec::new();
        for (gi, mesh) in meshes.iter().enumerate() {
            let geometry = geometries.element(gi).unwrap();
            let parts = geometry.field("parts").and_then(|f| f.as_block()).unwrap();
            let mut raw_nodes = Vec::new();
            for pi in 0..parts.len() {
                let vertices = parts.element(pi).unwrap().field("uncompressed vertices").and_then(|f| f.as_block()).unwrap();
                for k in 0..vertices.len() {
                    let influences = gbxmodel_vertex_influences(&vertices.element(k).unwrap(), None);
                    let heaviest = influences.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                    raw_nodes.push(heaviest.0 as usize);
                }
            }
            assert_eq!(raw_nodes.len(), mesh.vertices.len(), "geometry {gi} vertex order");
            for (vertex, raw_node) in mesh.vertices.iter().zip(raw_nodes) {
                assert!((vertex.node_indices[0] as usize) < model.nodes.len());
                resolved.push((vertex.position, vertex.node_indices[0] as usize));
                raw.push((vertex.position, raw_node));
            }
        }

        let distinct: std::collections::BTreeSet<usize> = resolved.iter().map(|&(_, n)| n).collect();
        assert!(distinct.len() > 10, "skinned across the skeleton, not bound to one node: {distinct:?}");
        let right = median_bone_distance(&positions, resolved.into_iter());
        let wrong = median_bone_distance(&positions, raw.into_iter());
        assert!(
            right < wrong * 0.5,
            "local-node skinning should sit vertices on their bones: {right} vs raw indices {wrong}"
        );
    }

    /// The other 451 gbxmodels index global nodes directly; the cyborg must
    /// skin to many nodes, each its vertex's own `node0`/`node1`.
    #[test]
    fn gbxmodel_skinning_reads_global_nodes_unchanged() {
        let Some(tags) = kit_tags("BLAM_TEST_HCEEK") else {
            eprintln!("skipping gbxmodel_skinning_reads_global_nodes_unchanged: set BLAM_TEST_HCEEK");
            return;
        };
        let tag = read_kit_tag(&tags, "haloce_mcc", "characters/cyborg/cyborg.gbxmodel", "gbxmodel");
        let model = RenderModel::from_tag(&tag).expect("read model");
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");
        let positions = bind_positions(&model.nodes);
        let skinned: Vec<(RealPoint3d, usize)> = meshes
            .iter()
            .flat_map(|mesh| mesh.vertices.iter())
            .map(|v| (v.position, v.node_indices[0] as usize))
            .collect();
        let distinct: std::collections::BTreeSet<usize> = skinned.iter().map(|&(_, n)| n).collect();
        assert!(distinct.len() > 10, "skinned across the skeleton: {distinct:?}");
        // Against everything bound to node 0, as before: a real binding is far tighter.
        let right = median_bone_distance(&positions, skinned.iter().copied());
        let unbound = median_bone_distance(&positions, skinned.iter().map(|&(p, _)| (p, 0)));
        assert!(right < unbound * 0.5, "{right} vs all-node-0 {unbound}");
        for mesh in &meshes {
            for v in &mesh.vertices {
                let total: f32 = v.node_weights.iter().sum();
                assert!((total - 1.0).abs() < 1e-4, "weights sum to 1, got {total}");
            }
        }
    }

    /// Every part of the scarab sets `override triangle list`: its indices
    /// are a list, so each decoded section holds exactly the section's
    /// `total triangle count`. Read as strips the same indices give ~2.7x
    /// that, the shards the preview drew.
    #[test]
    fn halo2_override_triangle_list_parts_decode_as_lists() {
        let Some(tags) = kit_tags("BLAM_TEST_H2EK") else {
            eprintln!("skipping halo2_override_triangle_list_parts_decode_as_lists: set BLAM_TEST_H2EK");
            return;
        };
        let tag = read_kit_tag(
            &tags,
            "halo2_mcc",
            "scenarios/objects/covenant/military/scarab/scarab.render_model",
            "render_model",
        );
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");
        let sections = tag.root().field("sections").and_then(|f| f.as_block()).unwrap();
        assert_eq!(meshes.len(), sections.len());
        for (si, mesh) in meshes.iter().enumerate() {
            let section = sections.element(si).unwrap();
            let expected = section
                .field("section info").and_then(|f| f.as_struct()).unwrap()
                .read_int_any("total triangle count").unwrap() as usize;
            let raw = section
                .field("section data").and_then(|f| f.as_block()).and_then(|b| b.element(0)).unwrap()
                .field("section").and_then(|f| f.as_struct()).unwrap();
            let parts = raw.field("parts").and_then(|f| f.as_block()).unwrap();
            let strip = raw.field("strip indices").and_then(|f| f.as_block()).unwrap();
            let indices: Vec<u16> = (0..strip.len())
                .map(|k| strip.element(k).unwrap().read_int_any("index").unwrap() as u16)
                .collect();
            let mut as_strips = 0;
            for pi in 0..parts.len() {
                let part = parts.element(pi).unwrap();
                let flag = part.field("flags").and_then(|f| f.flag("override triangle list")).unwrap();
                assert!(flag.is_set(), "section {si} part {pi} sets `override triangle list`");
                let start = part.read_int_any("strip start index").unwrap() as usize;
                let len = part.read_int_any("strip length").unwrap() as usize;
                as_strips += strip_to_list(&indices[start..start + len]).len();
            }
            assert_eq!(mesh.indices.len() / 3, expected, "section {si} decodes its total triangle count");
            assert_ne!(as_strips, expected, "section {si}: strip decoding would also have matched");
        }
    }

    /// H2 skinned sections index a per-section `node map`; read raw, the
    /// masterchief's vertices land on the wrong bones.
    #[test]
    fn halo2_skinning_resolves_the_section_node_map() {
        let Some(tags) = kit_tags("BLAM_TEST_H2EK") else {
            eprintln!("skipping halo2_skinning_resolves_the_section_node_map: set BLAM_TEST_H2EK");
            return;
        };
        let tag = read_kit_tag(
            &tags,
            "halo2_mcc",
            "objects/characters/masterchief/masterchief.render_model",
            "render_model",
        );
        let model = RenderModel::from_tag(&tag).expect("read model");
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");
        let positions = bind_positions(&model.nodes);

        let sections = tag.root().field("sections").and_then(|f| f.as_block()).unwrap();
        let (mut resolved, mut raw) = (Vec::new(), Vec::new());
        let mut skinned_sections = 0;
        for (si, mesh) in meshes.iter().enumerate() {
            let section = sections.element(si).unwrap();
            if h2_section_is_rigid(&section).unwrap_or(true) {
                continue;
            }
            skinned_sections += 1;
            let raw_vertices = section
                .field("section data").and_then(|f| f.as_block()).and_then(|b| b.element(0)).unwrap()
                .field("section").and_then(|f| f.as_struct()).unwrap()
                .field("raw vertices").and_then(|f| f.as_block()).unwrap();
            assert_eq!(raw_vertices.len(), mesh.vertices.len());
            for (k, vertex) in mesh.vertices.iter().enumerate() {
                let local = of_halo2_vertex(&raw_vertices.element(k).unwrap(), halo2_influences);
                let heaviest = local.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                assert!((vertex.node_indices[0] as usize) < model.nodes.len());
                resolved.push((vertex.position, vertex.node_indices[0] as usize));
                raw.push((vertex.position, (heaviest.0.max(0) as usize).min(model.nodes.len() - 1)));
            }
        }
        assert!(skinned_sections > 0, "the masterchief has skinned sections");
        let right = median_bone_distance(&positions, resolved.into_iter());
        let wrong = median_bone_distance(&positions, raw.into_iter());
        assert!(right < wrong * 0.5, "node-map skinning: {right} vs raw local indices {wrong}");
    }

    /// Reach rigid meshes carry a palette-local influence on every raw vertex
    /// (the spartans' helmet says node 0), which used to win over the mesh's
    /// `rigid node index` and pin helmets and decals to the root while the
    /// body animated.
    #[test]
    fn reach_rigid_meshes_bind_to_their_rigid_node() {
        let Some(tags) = kit_tags("BLAM_TEST_HREK") else {
            eprintln!("skipping reach_rigid_meshes_bind_to_their_rigid_node: set BLAM_TEST_HREK");
            return;
        };
        let path = tags.join("objects/characters/spartans/spartans.render_model");
        let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let model = RenderModel::from_tag(&tag).expect("read model");
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");

        let root = tag.root();
        let regions = root.field("regions").and_then(|f| f.as_block()).unwrap();
        let mesh_of = |region: &str, permutation: &str| -> usize {
            let region = (0..regions.len())
                .filter_map(|i| regions.element(i))
                .find(|r| r.read_string_id("name").as_deref() == Some(region))
                .unwrap();
            let permutations = region.field("permutations").and_then(|f| f.as_block()).unwrap();
            (0..permutations.len())
                .filter_map(|i| permutations.element(i))
                .find(|p| p.read_string_id("name").as_deref() == Some(permutation))
                .and_then(|p| p.read_int_any("mesh index"))
                .unwrap() as usize
        };
        let raw_vertices = root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block()).unwrap();

        for (region, node) in [("head", "b_helmet"), ("decals", "b_torso")] {
            let mi = mesh_of(region, "default");
            let mesh = &meshes[mi];
            let expected = model.nodes.iter().position(|n| n.name == node).unwrap();
            assert_eq!(mesh.rigid_node_index, Some(expected as i16), "{region} is rigid on {node}");
            // The counterfactual: the raw vertex names some other node.
            let raw = raw_vertices.element(mi).unwrap()
                .field("raw vertices").and_then(|f| f.as_block()).unwrap()
                .element(0).unwrap()
                .field("node indices").and_then(|f| f.as_array()).unwrap()
                .element(0).unwrap()
                .fields().next().and_then(|f| f.value());
            assert!(
                !matches!(raw, Some(TagFieldData::CharInteger(i)) if i as usize == expected),
                "{region}: raw influence already global ({raw:?}), the check proves nothing"
            );
            assert!(!mesh.vertices.is_empty());
            for v in &mesh.vertices {
                assert_eq!(v.node_indices[0] as usize, expected, "{region} vertex bound to {node}");
                assert_eq!(v.node_weights, [1.0, 0.0, 0.0, 0.0]);
            }
        }
    }

    /// An imposter keeps its render geometry under `geometry`, not `render
    /// geometry`, which only the path-taking extractor reads.
    #[test]
    fn reach_imposter_geometry_reads_at_its_own_path() {
        let Some(tags) = kit_tags("BLAM_TEST_HREK") else {
            eprintln!("skipping reach_imposter_geometry_reads_at_its_own_path: set BLAM_TEST_HREK");
            return;
        };
        let path = tags.join("objects/vehicles/covenant/banshee/banshee.imposter_model");
        let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let root = tag.root();
        assert!(extract_render_geometry_meshes(&root).is_err(), "no `render geometry` here");
        let meshes = extract_render_geometry_meshes_at(&root, "geometry").expect("derive meshes");
        assert!(!meshes.is_empty());
        let triangles: usize = meshes.iter().map(|mesh| mesh.indices.len() / 3).sum();
        assert!(triangles > 0, "the banshee imposter draws nothing");
        // Every mesh lies inside the banshee's bounds (about 2.4 by 2.6 by
        // 1.2 units) on both sides; that alone a mesh left in the unit cube
        // would pass. A per-mesh extent check against the bounds' width
        // would not hold either: an HREK run measured the 17 meshes at 0.010
        // to 0.997 of it. What every one of them does have is a vertex below
        // 0, outside the unit cube, which no mesh left compressed can have;
        // so each mesh is checked for a vertex outside [0, 1]^3, and a
        // regression that decompresses mesh 0 but not the rest fails here.
        let bounds = crate::geometry::read_compression_bounds_at_path(&root, "geometry", 0);
        assert!(bounds.pos_compressed);
        assert_eq!(meshes.len(), 17, "the banshee imposter's mesh count");
        for (mi, mesh) in meshes.iter().enumerate() {
            let min_x = mesh.vertices.iter().map(|v| v.position.x).fold(f32::MAX, f32::min);
            let max_x = mesh.vertices.iter().map(|v| v.position.x).fold(f32::MIN, f32::max);
            assert!(min_x >= bounds.px_min - 0.01, "mesh {mi} outside the bounds: {min_x}");
            assert!(max_x <= bounds.px_max + 0.01, "mesh {mi} outside the bounds: {max_x}");
            let outside_unit_cube = mesh.vertices.iter().any(|v| {
                let p = v.position;
                [p.x, p.y, p.z].iter().any(|&c| !(0.0..=1.0).contains(&c))
            });
            assert!(outside_unit_cube, "mesh {mi} still lies in the unit cube: left compressed");
        }
        let min_x = meshes
            .iter()
            .flat_map(|mesh| &mesh.vertices)
            .map(|v| v.position.x)
            .fold(f32::MAX, f32::min);
        assert!(min_x < -1.0, "positions still compressed: {min_x}");
    }

    /// A mesh past 16 bits of vertices keeps its indices in `raw indices32`
    /// and none in `raw indices`; read only the latter, m70's Infinity (93,891
    /// vertices) derived no triangles and the preview had nothing to draw.
    #[test]
    fn halo4_large_meshes_read_their_32_bit_indices() {
        let Some(tags) = kit_tags("BLAM_TEST_H4EK") else {
            eprintln!("skipping halo4_large_meshes_read_their_32_bit_indices: set BLAM_TEST_H4EK");
            return;
        };
        let path = tags.join("environments/solo/m70_liftoff/scenery/m70_infinity/m70_infinity.render_model");
        let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");
        let mesh = &meshes[0];
        assert_eq!(mesh.vertices.len(), 93_891);
        assert_eq!(mesh.indices.len(), 208_659, "raw indices32, as a triangle list");
        assert!(mesh.indices.iter().any(|&index| index > 65_535), "past what 16 bits address");
        assert!(mesh.indices.iter().all(|&index| (index as usize) < mesh.vertices.len()));
        assert!(mesh.parts.iter().all(|part| part.index_count > 0));
    }

    /// Halo 4 types a raw vertex's `node index` as `byte_integer` (Halo 3 and
    /// Reach say `char_integer`). Read as only the latter, every influence
    /// fell back to local 0, so each mesh rode its palette's first node: the
    /// masterchief skinned to 7 bones out of 120.
    #[test]
    fn halo4_skinning_reads_byte_node_indices() {
        let Some(tags) = kit_tags("BLAM_TEST_H4EK") else {
            eprintln!("skipping halo4_skinning_reads_byte_node_indices: set BLAM_TEST_H4EK");
            return;
        };
        let path = tags.join("objects/characters/storm_masterchief/storm_masterchief_solo.render_model");
        let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let model = RenderModel::from_tag(&tag).expect("read model");
        let meshes = RenderModel::derive_render_meshes(&tag).expect("derive meshes");
        let positions = bind_positions(&model.nodes);
        let skinned: Vec<(RealPoint3d, usize)> = meshes
            .iter()
            .flat_map(|mesh| mesh.vertices.iter())
            .map(|v| {
                let heaviest = (0..4).max_by(|&a, &b| v.node_weights[a].total_cmp(&v.node_weights[b])).unwrap();
                (v.position, v.node_indices[heaviest] as usize)
            })
            .collect();
        assert!(!skinned.is_empty());
        let distinct: std::collections::BTreeSet<usize> = skinned.iter().map(|&(_, n)| n).collect();
        assert!(distinct.len() > 50, "skinned across the skeleton: {} bones", distinct.len());
        let bound = median_bone_distance(&positions, skinned.iter().copied());
        let nearest = median(
            skinned
                .iter()
                .map(|&(p, _)| {
                    positions
                        .iter()
                        .map(|b| ((p.x - b.x).powi(2) + (p.y - b.y).powi(2) + (p.z - b.z).powi(2)).sqrt())
                        .fold(f32::MAX, f32::min)
                })
                .collect(),
        );
        assert!(bound < nearest * 2.0, "vertices sit on their bones: {bound} vs nearest {nearest}");
    }
}

#[cfg(test)]
mod mesh_parts_tests {
    use super::*;

    #[test]
    fn reach_subpart_reads_the_complete_signed_light_id() {
        let mut tag = TagFile::new(crate::test_kits::definition("haloreach_mcc/render_model.json")).unwrap();
        let ids = [0x0001_0007, 0, -1, 0xFFBE_EF02_u32 as i32];
        {
            let mut root = tag.root_mut();
            let mut meshes = root.field_path_mut("render geometry/meshes").unwrap();
            let mut meshes = meshes.as_block_mut().unwrap();
            let mesh = meshes.add_element();
            let mut mesh = meshes.element_mut(mesh).unwrap();
            let mut subparts = mesh.field_mut("subparts").unwrap();
            let mut subparts = subparts.as_block_mut().unwrap();
            for id in ids {
                let row = subparts.add_element();
                subparts.element_mut(row).unwrap().field_mut("analytical light index").unwrap().set(TagFieldData::LongInteger(id)).unwrap();
            }
        }
        let subparts = tag.root().field_path("render geometry/meshes[0]/subparts").unwrap().as_block().unwrap();
        let rows = Rows::of(subparts);
        let reader = RowReader::new::<SubpartFields>(&rows);
        assert_eq!(reader.rows().map(|row| StoredSubpart::read(row).light).collect::<Vec<_>>(), ids);
    }

    #[test]
    fn the_part_flag_names_are_those_of_the_enum_in_its_order() {
        use crate::typed_enums::SchemaEnum;
        let names: Vec<&str> = PartFlags::variants().iter().map(|flag| flag.schema_name()).collect();
        assert_eq!(PartFields::FLAG_NAMES, names);
        let indices: Vec<u32> = PartFlags::variants().iter().map(|flag| flag.to_index()).collect();
        assert_eq!(indices, (0..21).collect::<Vec<_>>());
    }

    /// Two parts of three and one subparts, one whose subparts are zeroed, one
    /// without any.
    fn stored() -> MeshParts {
        let part = |index_start: u32, index_count: u32, subparts| StoredPart {
            part: RenderMeshPart {
                material_index: 0,
                index_start,
                index_count,
                part_type: GeometryPartType::OpaqueShadowCasting,
                sort_position: None,
                flags: MeshPartFlags::default(),
            },
            subparts,
        };
        let subpart = |start, count, light| StoredSubpart { start, count, light };
        MeshParts {
            // Halo 3's count of the first part does not fit its short.
            parts: vec![part(0, 1, 0..3), part(9, 3, 3..4), part(12, 3, 4..5), part(15, 300, 9..11)],
            subparts: vec![subpart(0, 3, 0x0001_0007), subpart(3, 3, -1), subpart(6, 3, 8), subpart(9, 3, 9), subpart(0, 0, -1)],
        }
    }

    fn ranges(draws: &MeshDraws) -> Vec<(u32, u32)> {
        draws.parts.iter().map(|part| (part.index_start, part.index_count)).collect()
    }

    #[test]
    fn a_list_keeps_its_order_and_a_part_spans_its_subparts() {
        let draws = stored().of_list(18);
        assert_eq!(ranges(&draws), [(0, 9), (9, 3), (12, 3), (15, 3)]);
        let subparts: Vec<(u32, u32)> = draws.subparts.iter().map(|subpart| (subpart.part_index, subpart.index_start)).collect();
        assert_eq!(subparts, [(0, 0), (0, 3), (0, 6), (1, 9), (2, 0)]);
        assert_eq!(draws.subpart_lights, [0x0001_0007, -1, 8, 9, -1]);
    }

    #[test]
    fn a_strip_becomes_the_list_of_its_parts() {
        // Every three indices are a strip of one triangle.
        let strip: Vec<u32> = (0..18).collect();
        let (list, draws) = stored().of_strip(&strip);
        assert_eq!(ranges(&draws), [(0, 9), (9, 3), (12, 3), (15, 3)]);
        assert_eq!(list[..15], strip[..15]);
        assert_eq!(draws.subpart_lights, [0x0001_0007, -1, 8, 9, -1]);
        assert_eq!(draws.subparts[4], RenderMeshSubpart { part_index: 2, index_start: 12, index_count: 0 });
    }

    #[test]
    fn ranges_past_the_indices_are_cut() {
        let mut draws = stored().of_list(usize::MAX);
        draws.keep_to(10);
        assert_eq!(ranges(&draws), [(0, 9), (9, 1), (10, 0), (10, 0)]);
        assert_eq!((draws.subparts[3].index_start, draws.subparts[3].index_count), (9, 1));
    }

    /// Usable influences move to the front; without one the vertex follows the
    /// section's rigid node.
    #[test]
    fn a_halo2_vertex_keeps_its_usable_influences_first() {
        let skin = H2SectionSkin { rigid: false, rigid_node: Some(5), node_map: vec![7, 8, 9] };
        let stored = [(-1, 0.5), (2, 0.25), (1, 0.0), (0, 0.25)];
        assert_eq!(skin.resolve(stored), [(9, 0.25), (7, 0.25), (-1, 0.0), (-1, 0.0)]);
        assert_eq!(skin.resolve([(40, 1.0); 4])[0], (5, 1.0));
        assert_eq!(skin.whole_node(), None);
        let rigid = H2SectionSkin { rigid: true, ..skin };
        assert_eq!((rigid.resolve(stored)[0], rigid.whole_node()), ((5, 1.0), Some(5)));
    }

    /// The vertex buffer keeps the stored slots in their order, and a NONE
    /// index reads the section's first node with its weight as stored (Halo 2
    /// MCC Sapien 0x61B0F0), so a NONE first slot takes what the others leave.
    #[test]
    fn a_halo2_none_index_reads_the_sections_first_node_in_its_own_slot() {
        let skin = H2SectionSkin { rigid: false, rigid_node: Some(5), node_map: vec![7, 8, 9] };
        let stored = [(-1, 0.0), (2, 0.25), (-1, 0.0), (1, 0.25)];
        assert_eq!(skin.slots(stored), [(7, 0.0), (9, 0.25), (7, 0.0), (8, 0.25)]);
        // A node outside the map stays outside it.
        assert_eq!(skin.slots([(40, 1.0), (-1, 0.0), (-1, 0.0), (-1, 0.0)])[0], (-1, 1.0));
        // Drawn: the NONE first slot is node 7 with what slot 1 leaves.
        let mut vertex = VertexIn::default();
        crate::render_geometry::convert::halo2_skin(&mut vertex, &skin, [(-1, 0.0), (2, 0.25), (-1, 0.0), (-1, 0.0)]);
        assert_eq!(vertex.nodes, [7, 9, 7, 7]);
        assert_eq!(vertex.weights, [191.0, 64.0, 0.0, 0.0].map(|byte| byte / 255.0));
        let rigid = H2SectionSkin { rigid: true, ..skin };
        assert_eq!(rigid.slots(stored)[0], (5, 1.0));
    }
}

#[cfg(test)]
mod strip_parity_tests {
    use super::*;

    /// The gen3 strip decoders (`MeshParts::of_strip`, `ass.rs`, `jms/render.rs`) de-strip each subpart on its own, so a
    /// subpart's odd triangles count from the subpart's `index start`. The
    /// game draws a part's strip (or contiguous subparts merged) as one D3D11
    /// `TRIANGLESTRIP` (Ares `render_mesh_part_default`), counting parity from
    /// the start of that range (`ida_q2_strips.md`). The two agree while every
    /// subpart starts an even number of indices into its part, which the tools
    /// keep: over every Halo 3, ODST, Reach and Halo 4 kit render model and
    /// BSP (2026-12-16 census) no strip subpart starts at an odd offset, even
    /// where the gaps between subparts are odd, and no BSP mesh is a strip.
    /// This checks the invariant over the kits' `objects` render models.
    /// Control: the check counts the subparts it saw at a nonzero offset.
    #[test]
    fn every_strip_subpart_starts_at_even_parity_in_its_part() {
        let mut checked = (0usize, 0usize);
        for var in ["BLAM_TEST_H3EK", crate::test_kits::ODST_KIT, "BLAM_TEST_HREK", "BLAM_TEST_H4EK"] {
            let Some(tags) = crate::test_kits::kit_tags(var) else { continue };
            let mut folders = vec![tags.join("objects")];
            while let Some(folder) = folders.pop() {
                let Ok(entries) = std::fs::read_dir(&folder) else { continue };
                for path in entries.flatten().map(|e| e.path()) {
                    if path.is_dir() {
                        folders.push(path);
                        continue;
                    }
                    if !path.extension().is_some_and(|e| e == "render_model") {
                        continue;
                    }
                    let Ok(tag) = TagFile::read(&path) else { continue };
                    let root = tag.root();
                    let (Some(meshes), Some(pmts)) = (
                        root.field_path("render geometry/meshes").and_then(|f| f.as_block()),
                        root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block()),
                    ) else {
                        continue;
                    };
                    for mi in 0..meshes.len() {
                        let (Some(mesh), Some(pmt)) = (meshes.element(mi), pmts.element(mi)) else { continue };
                        if !crate::geometry::mesh_is_triangle_strip(&mesh, &pmt) {
                            continue;
                        }
                        let (Some(parts), Some(subparts)) =
                            (mesh.field("parts").and_then(|f| f.as_block()), mesh.field("subparts").and_then(|f| f.as_block()))
                        else {
                            continue;
                        };
                        for pi in 0..parts.len() {
                            let part = parts.element(pi).unwrap();
                            let part_start = crate::geometry::index_start(part.read_int_any("index start").unwrap_or(0));
                            let first = part.read_int_any("subpart start").unwrap_or(0).max(0) as usize;
                            let count = part.read_int_any("subpart count").unwrap_or(0).max(0) as usize;
                            for si in first..first + count {
                                let Some(subpart) = subparts.element(si) else { break };
                                let start = crate::geometry::index_start(subpart.read_int_any("index start").unwrap_or(0));
                                // A subpart outside its part (a few in Halo 3 and ODST) has no parity in it.
                                let Some(offset) = start.checked_sub(part_start) else { continue };
                                checked.0 += 1;
                                if offset != 0 {
                                    checked.1 += 1;
                                }
                                assert!(
                                    offset % 2 == 0,
                                    "{}: mesh {mi} part {pi} subpart {si} starts {offset} indices into its part",
                                    path.display()
                                );
                            }
                        }
                    }
                }
            }
        }
        println!("{} strip subparts, {} at a nonzero offset, all even", checked.0, checked.1);
        if checked.0 > 0 {
            assert!(checked.1 > 0, "control: subparts past their part's start were seen");
        }
    }
}
