//! # blam-tags
//!
//! A standalone Rust library for reading, writing, and manipulating
//! Halo tag files: Halo CE and Halo 2 classic tags, the MCC games from Halo 3
//! to Halo 4 and H2A, Campaign Evolved, and Halo 5's extracted tags. No ManagedBlam.dll, no .NET, no engine
//! required. Built around a byte-exact roundtrip read/write path
//! with a concept-oriented facade layered on top.
//!
//! ## Quick start
//!
//! ```no_run
//! use blam_tags::TagFile;
//!
//! let mut tag = TagFile::read("masterchief.biped").unwrap();
//!
//! // Read a field by `/`-separated path. Pattern-match on the
//! // returned `TagFieldData` to render the value — the library no
//! // longer ships a `Display` impl (callers own their UI).
//! let jump = tag.root().field_path("jump velocity").unwrap();
//! let value = jump.value().unwrap();
//! println!("{} ({}): {:?}", jump.name(), jump.type_name(), value);
//!
//! // Toggle a flag by name.
//! tag.root_mut()
//!     .field_path_mut("unit/flags").unwrap()
//!     .flag_mut("has_hull").unwrap()
//!     .toggle().unwrap();
//!
//! tag.write("masterchief.biped.edited").unwrap();
//! ```
//!
//! ## Module tour
//!
//! **High-level facade (start here):**
//!
//! The tag system is blam-tags-core's, re-exported here; its modules sit
//! under [`tag_files`], laid out as the tools' `tag_files/`.
//!
//! - [`tag_files::tag_groups`] — data-side facade: [`TagStruct`],
//!   [`TagField`], [`TagBlock`], [`TagArray`], [`TagFlag`],
//!   [`TagResource`], and their mutable counterparts. All reachable from
//!   [`TagFile`].
//! - [`tag_files::tag_group_definitions`] — schema-side facade:
//!   [`TagStructDefinition`], [`TagFieldDefinition`],
//!   [`TagBlockDefinition`], [`TagArrayDefinition`], reachable from
//!   [`TagFile::definitions`].
//! - [`tag_files::single_tag_file::TagFile`] — the fully parsed tag file
//!   (re-exported as [`TagFile`]).
//!
//! **Lower-level, used by the facade:**
//!
//! - [`tag_files::tag_fields`] — [`TagFieldType`] dispatch enum,
//!   [`TagFieldData`] per-field value enum, plus `deserialize_field` /
//!   `serialize_field`. No `Display` impl — UI rendering is the
//!   caller's responsibility (the shell crate has formatters).
//! - [`tag_files::tag_group_layout`] — [`TagLayout`] (the schema chunk)
//!   and all its record types, plus the binary `blay`-chunk read/write
//!   path.
//! - [`tag_files::tag_group_table`] — JSON schema import:
//!   [`TagSchemaError`], [`TagGroupMeta`], plus
//!   [`TagLayout::from_json`] and the parent-chain merge that powers it.
//! - [`error`] — [`TagReadError`] returned by every read-path entry
//!   point, plus internal helpers shared by the read-side modules.
//! - [`tag_files::tag_data`] — per-tag instance data storage (opaque;
//!   driven through the [`tag_files::tag_groups`] facade).
//! - [`tag_files::tag_group_stream_runtime`] — the `tag!` / `want` /
//!   `info` outer stream chunks.
//! - [`io`] — primitive readers/writers + 12-byte chunk header helpers.
//! - [`math`] — the tag maths types and the engines' maths: real, matrix and
//!   colour maths, halves and packed vectors.

pub mod collision_codec;
pub mod collision_import;
pub mod collision_verify;
pub mod prt;
pub mod convert;
pub mod tangent;
pub mod strip;
pub mod bitmap;
pub mod animation;
pub mod geometry;
pub mod jms;
pub use jms::parse as jms_parse;
pub use jms::split as jms_split;
pub use jms::generation as jms_generation;
pub mod gltf;
pub mod hull;
pub mod jmi;
pub mod ass;
pub mod ass_parse;
pub mod sbsp_import;
pub mod shader_collections;
pub mod particle_model;
pub mod physics_import;
pub mod extract;
pub mod render_geometry;
pub mod render_model;
pub mod render_model_speartest;
pub mod monolithic;
pub mod render_import;
pub mod render_method;
pub mod material;
pub mod models;
pub mod weld;
pub mod tag_file_backends;
pub mod objectives;
mod tag_writer;

// Both of these carry their own `//!` docs. An outer doc comment here would be

// The tag-system core (decision U-A), re-exported whole so `blam_tags::…`
// and `crate::…` paths to it keep resolving.
pub use blam_tags_core::*;

#[cfg(test)]
mod typed_enums_storage_tests;
#[cfg(test)]
mod tag_function_corpus_tests;
// *merged* with those, and rustdoc then resolves the merged text against the
// crate root — silently breaking every intra-doc link the module writes to its
// own children. Describe the module in the module.
#[cfg(feature = "audio")]
pub mod audio;

#[cfg(feature = "iostore")]
pub mod iostore;



// Facade re-exports — the recommended surface for editing tags.
pub use bitmap::{Bitmap, BitmapError, BitmapFormat, BitmapImage};
pub use jms::{
    JmsBox, JmsCapsule, JmsConvex, JmsError, JmsFile, JmsHinge, JmsMarker, JmsMaterial,
    JmsNode, JmsRagdoll, JmsSphere, JmsTriangle, JmsVertex,
};
pub use jmi::{JmiError, JmiFile, JMI_MIN_VERSION, JMI_VERSION};
pub use particle_model::{
    is_particle_model_group, particle_model_meshes, particle_model_strip, read_particle_model,
    ParticleModelObject, ParticleModelSource, ParticleModelStrip, ParticleObjectMesh, ParticleVertex,
};
pub use ass::{
    AssError, AssFile, AssInstance, AssLight, AssLightKind, AssMaterial, AssObject,
    AssObjectPayload, AssTriangle, AssVertex,
};
pub use render_model::{
    Geometry, Marker, MarkerGroup, Material, MaterialProperty, Mesh, Node, Part, Permutation, Region,
    RenderMesh, RenderMeshPart, RenderMeshSubpart, RenderModel, RenderModelError, RenderVertex, Subpart,
};
pub use tag_function::curve::{CurvePointMode, CurveSegmentType};
pub use tag_function::editor::{
    ExponentParams, FoundationMasterType, FunctionEditError, PeriodicParams, TagFunctionEditor,
    TransitionParams, PERIODIC_FUNCTIONS, TRANSITION_FUNCTIONS,
};
pub use animation::{
    Animation, AnimationClip, AnimationError, AnimationGroup, AnimationName, AnimationStateType,
    AnimationTracks, AnimatedStreamStatus, BitArray, Codec, JmaKind, MovementData, MovementFrame,
    MovementKind, NodeFlags, ObjectSpaceParentNode, OrientationComponents, OverlayDelta,
    PackedDataSizes, Pose, SizeLayout, Skeleton, SkeletonNode,
};
pub use animation::graph::ModelAnimationGraph;
pub use math::RealOrientation;
