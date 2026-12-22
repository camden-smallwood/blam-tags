//! `model_animation_graph` (jmad) animation extraction.
//!
//! `Animation::new(&tag)` walks the user-facing `definitions/animations`
//! block (or `resources/animations` for older inline-layout tags) and
//! pairs each entry with its `tag resource groups[r]/tag_resource/
//! group_members[m]` runtime payload. Each [`AnimationGroup`] carries
//! header metadata + the raw `animation_data` blob; call
//! [`AnimationGroup::decode`] to turn the blob into an
//! [`AnimationClip`] (static + animated tracks + flags + movement),
//! then [`AnimationClip::pose`] composes against a [`Skeleton`] and
//! [`Pose::write_jma`] emits a JMA-family text file.
//!
//! Inheriting jmads (zero local animations, parent reference set) are
//! a normal success: `Animation::len() == 0` with `parent()` non-null.
//!
//! [`Animation`] borrows a whole tag, for import, export and tools. Whoever
//! only plays a clip takes a [`ModelAnimationGraph`]: the same reading of the
//! same fields, but it holds no tag and leaves the clips' bytes where they are.
//!
//! The engine-specific blob layouts (H3 hardcoded vs Reach
//! cumulative-sum) are described on [`SizeLayout`] and in [`codec`],
//! with the binary references they were verified against.

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

pub mod byte_order;
pub mod classic;
pub mod resource;
pub mod codec;
pub mod graph;
pub mod jma;
pub mod name;
pub mod pose;

pub use codec::{decode_extended_block, Codec, ExtendedChannel};
pub use graph::{
    AnimationId, BlendScreenAxes, ClipData, GraphAction, GraphBlendScreen, GraphClip, GraphDamage,
    GraphFunctionOverlay, GraphIkChain, GraphIkEvent, GraphIkPoint, GraphIkSet, GraphMarkerIk, GraphMode,
    GraphObjectOverlay, GraphOverlayGroup, GraphSet, GraphSuspension, GraphTransition,
    GraphTransitionDestination, GraphWeaponClass, GraphWeaponType, InheritanceFlags, ModelAnimationGraph,
    ObjectSpaceRule, SharedStatic, SharedStaticPart, StoredClip,
};
pub use jma::{JmaHeader, JmaKind, JMA_ABSOLUTE_VERSION, JMA_FRAME_RATE, jma_version};
pub use name::{AnimationName, AnimationStateType};
pub use pose::{OverlayDelta, Pose, Skeleton, SkeletonNode};

use crate::game::Game;
use crate::tag_files::tag_groups::{TagField, TagStruct};
use crate::tag_files::tag_fields::TagFieldData;
use crate::tag_files::single_tag_file::TagFile;
use crate::math::{RealOrientation, RealPoint3d, RealQuaternion};

/// The games' reciprocal of `i16::MAX` (`0x38000100`, about 1/32767): Halo
/// CE's keyframe readers multiply by it (`x 0.000030518509`) and so does
/// Halo 3's `c_quantized_quaternion_8byte::decompress` (0x1804C8600).
const DEQUANTIZE_I16_SCALE: f32 = 0.000_030_518_51;

/// Decode one quantized quaternion component as the games do: the stored
/// `i16` times [`DEQUANTIZE_I16_SCALE`]. A multiply, not `v / 32767.0`,
/// which differs from it by an ulp for some inputs.
///
/// The result is not normalized here. What a reader does with an all-zero
/// quaternion is its own rule, and the games have no zero-to-identity rule.
#[inline]
pub(crate) fn dequantize_i16(v: i16) -> f32 {
    v as f32 * DEQUANTIZE_I16_SCALE
}

/// A rotation stored as four [`dequantize_i16`] components, normalized. One
/// without a length is the identity.
fn quantized_rotation(stored: [i16; 4]) -> RealQuaternion {
    let [i, j, k, w] = stored.map(dequantize_i16);
    let rotation = RealQuaternion { i, j, k, w };
    if rotation.length() <= 1e-6 { RealQuaternion::IDENTITY } else { rotation.normalized() }
}

/// Errors returned by [`Animation::new`] / [`AnimationGroup::decode`].
#[derive(Debug)]
pub enum AnimationError {
    /// Root struct doesn't expose the fields we expect from a jmad
    /// (no `definitions/animations` block).
    NotAnAnimationGraph,
    /// Animation has no codec payload (empty `animation_data` blob).
    /// Either the animation is inherited or the tag is malformed.
    NoCodecPayload,
    /// First byte of the codec stream isn't a recognized
    /// `e_animation_codec_types` value (0..=11).
    UnknownCodec(u8),
    /// Codec stream is shorter than the codec's required header bytes.
    TruncatedHeader { codec: Codec, want: usize, have: usize },
    /// A computed slice into the codec stream goes past the blob's
    /// end. Common cause: the codec header's offsets disagree with
    /// the engine's actual layout.
    TruncatedPayload { codec: Codec, want_end: usize, blob_size: usize },
    /// An extended block section (`ik_chain_*`) packed by a codec other
    /// than the curve streams this reads.
    UnsupportedExtendedCodec(u8),
    /// An extended block entry whose stream tag is none of `R`, `T`, `S`.
    UnknownExtendedChannel(u8),
    /// A `data sizes` field holds a negative byte count. The sizes place
    /// every section in the blob, so none can be trusted.
    NegativeDataSize { field: String, value: i64 },
    /// The clip takes its rest pose from the values its graph shares among all
    /// clips, and a skim passed those over
    /// ([`ModelAnimationGraph::unread_shared_static`]).
    SharedStaticNotRead,
    /// A Halo CE clip's static values or root movement are not in the form.
    ClassicDataNotRead,
}

impl std::fmt::Display for AnimationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAnAnimationGraph => write!(f, "tag is not a recognizable model_animation_graph (missing `definitions/animations`)"),
            Self::NoCodecPayload => write!(f, "animation has no codec payload (empty blob)"),
            Self::NegativeDataSize { field, value } => write!(f, "`data sizes` field `{field}` is negative ({value})"),
            Self::UnknownCodec(b) => write!(f, "unknown codec byte 0x{b:02x} (expected 0..=11)"),
            Self::TruncatedHeader { codec, want, have } =>
                write!(f, "{codec:?} header: need {want} bytes, blob has {have}"),
            Self::TruncatedPayload { codec, want_end, blob_size } =>
                write!(f, "{codec:?} payload: slice ends at {want_end} but blob is {blob_size} bytes"),
            Self::UnsupportedExtendedCodec(codec) => write!(f, "extended block codec {codec} not yet supported"),
            Self::SharedStaticNotRead => write!(f, "the graph's shared static values were not read"),
            Self::ClassicDataNotRead => write!(f, "the animation's default data or frame info was not read"),
            Self::UnknownExtendedChannel(tag) => write!(f, "extended block entry tagged 0x{tag:02x}, not R, T or S"),
        }
    }
}

impl std::error::Error for AnimationError {}

/// Per-animation `data sizes` breakdown — the engine's record of how
/// the `animation_data` blob is internally partitioned. Useful for
/// sanity-checking total length against the sum of subsections.
///
/// Held as a name/value list rather than a fixed struct because the
/// shape varies by engine. Every engine's struct is named
/// `packed_data_sizes_struct`: H3/ODST's is 16 bytes (7 mixed
/// i8/i16/i32 fields), Reach's 68 (17 i32 fields adding
/// `blend_screen_data`, `object_space_offset_data`, `ik_chain_*`,
/// `uncompressed_object_space_data`, …) and H4's 72 (adding
/// `compressed_static_pose`). All fields are byte counts and decode
/// losslessly to i64.
#[derive(Debug, Clone, Default)]
pub struct PackedDataSizes {
    pub fields: Vec<(String, i64)>,
}

impl PackedDataSizes {
    /// Sum of all subsection bytes — what the blob length should equal
    /// in a well-formed tag.
    pub fn total(&self) -> i64 {
        self.fields.iter().map(|(_, v)| *v).sum()
    }

    /// Lookup a named subsection size. Returns 0 if absent.
    pub fn get(&self, name: &str) -> i64 {
        self.fields.iter().find(|(n, _)| n == name).map(|(_, v)| *v).unwrap_or(0)
    }

    /// Where the section `name` lies in the blob, `None` for an absent or an
    /// empty one: the sections lie in the struct's order, each starting where
    /// those before it end (`c_animation_data_sizes::get_data_offset`).
    fn section(&self, name: &str) -> Option<std::ops::Range<usize>> {
        let mut offset = 0usize;
        for (field, size) in &self.fields {
            let end = offset.checked_add(usize::try_from(*size).ok()?)?;
            if field == name {
                return (end > offset).then_some(offset..end);
            }
            offset = end;
        }
        None
    }

    /// Bytes of the static codec stream: H3's `default_data`, or the first
    /// positional field in the Reach and Halo 2 layouts. Every reader of
    /// the static size goes through this, so the layouts cannot disagree.
    pub fn static_codec_size(&self, layout: SizeLayout) -> i64 {
        match layout {
            SizeLayout::H3 => self.get("default_data"),
            SizeLayout::Reach | SizeLayout::Halo2 => {
                self.fields.first().map(|(_, v)| *v).unwrap_or(0)
            }
        }
    }

    /// Which engine's `data sizes` struct this is. H3 uses
    /// `packed_data_sizes_struct` (0x10 bytes, 7 mixed-width fields);
    /// Reach's struct of the same name widens to 0x44 bytes (H4's 0x48), with
    /// 17 i32 fields adding `blend_screen_data`, `object_space_*`,
    /// `ik_chain_*`, `compressed_event_curve`, etc.). The presence of
    /// any of those Reach-only fields tells us we're reading a
    /// Reach-style blob, where the schema field NAMES are kept but
    /// their SEMANTICS shift (e.g. `static_node_flags` becomes the
    /// static-codec byte size, not the static-flag byte size).
    pub fn layout(&self) -> SizeLayout {
        // Halo 2 is built by `read_h2_data_sizes` with a leading
        // `h2_static_data` marker field; its sections are ordered
        // identically to Reach (codec/codec/flags/flags/movement/pill),
        // so the decoder treats it positionally like Reach.
        if self.fields.first().map(|(n, _)| n == "h2_static_data").unwrap_or(false) {
            return SizeLayout::Halo2;
        }
        let reach_only = ["blend_screen_data", "object_space_offset_data", "ik_chain_event_data"];
        if self.fields.iter().any(|(n, _)| reach_only.iter().any(|r| r == n)) {
            SizeLayout::Reach
        } else {
            SizeLayout::H3
        }
    }
}

/// Engine-version flavor of the `data sizes` struct. Determines how
/// the blob's sections are addressed: H3 packs the static codec
/// stream first then a single animated codec; Reach uses the same
/// names but with different meanings (the `static_node_flags` field
/// is repurposed to carry the static codec stream's byte size).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeLayout {
    /// Pre-Reach (H3, ODST). 7 fields, mixed widths.
    H3,
    /// Reach onward. 17 fields, all i32 (H4 adds an 18th,
    /// `compressed_static_pose`). Field names kept the same,
    /// but several now carry codec/flag sizes rather than what the
    /// names suggest — see the Reach arms of the size accessors below.
    Reach,
    /// Halo 2 (`jmad`). The on-disk `data sizes` are stored either as
    /// a 7-field unnamed struct (pool-block v1 onward) or as separate inline
    /// fields (pool-block v0); `read_h2_data_sizes` normalizes both to
    /// the positional order `[static_codec, animated_codec, static_flags,
    /// animated_flags, movement, pill]`. That order matches Reach's, so
    /// the codec decoder addresses Halo 2 with the same positional logic
    /// as [`Self::Reach`].
    Halo2,
}

/// One animation entry — header metadata from `animations[i]` joined
/// with the matching `group_members[m]` runtime payload.
#[derive(Debug)]
pub struct AnimationGroup<'a> {
    /// Index in `definitions/animations[]`.
    pub index: usize,
    /// Resolved `name` string-id.
    pub name: Option<String>,
    /// `animation type` (`base`, `overlay`, `replacement`, and on Reach
    /// onward `none`, which is kept as [`OptionName::Other`] and read as
    /// base by [`Self::kind`]). World-relative animations are base ones
    /// with [`Self::world_relative`] set.
    pub animation_type: Option<OptionName<AnimationType>>,
    /// `frame info type` from `animations[i]`. The matching resource
    /// group_member's `movement_data_type` should agree; disagreement is
    /// surfaced via [`Self::movement_type_mismatch`].
    pub frame_info_type: Option<OptionName<MovementKind>>,
    /// Engine-recorded `frame count` (from `animations[i]`).
    pub frame_count: i16,
    /// `loop frame index`: the frame a looping animation continues from
    /// after its last. The game restarts at frame 0 when it is 0.
    pub loop_frame_index: i16,
    /// Engine-recorded `node count` (from `animations[i]`). Unsigned: Halo 4
    /// stores it as a byte, so 128-255 nodes are real counts.
    pub node_count: u8,
    /// `node list checksum` from `animations[i]` — used to verify the
    /// jmad targets the same skeleton as the consuming render_model.
    pub node_list_checksum: i32,
    /// `(resource_group, resource_group_member)` pair from
    /// `animations[i]`. `(-1, -1)` is a valid sentinel meaning the
    /// animation has no local payload (inherited).
    pub resource_group: i16,
    pub resource_group_member: i16,
    /// `animation_checksum` from the matching group_member. `None` if
    /// the group_member couldn't be resolved.
    pub checksum: Option<i32>,
    /// `frame count*` from the matching group_member — the codec
    /// stream's frame count, which can differ from the animation's
    /// user-visible `frame_count` (notably for slot-8 BlendScreen
    /// animations, where the codec count is the number of variants
    /// in the screen, not the playback length). Falls back to
    /// `frame_count` when the group_member isn't resolved.
    pub codec_frame_count: Option<i16>,
    /// `movement_data_type` from the matching group_member.
    pub movement_type: Option<OptionName<MovementKind>>,
    /// `data sizes` struct from the matching group_member.
    pub data_sizes: Option<PackedDataSizes>,
    /// First byte of the `animation_data` blob — the codec enum value
    /// per `e_animation_codec_types` (0..=8 for Halo 3, 0..=11 for
    /// Reach+). `None` if blob is empty or missing.
    pub codec_byte: Option<u8>,
    /// Raw `animation_data` blob bytes. Empty slice if the
    /// group_member is missing or its data field is empty.
    pub blob: &'a [u8],
    /// `internal flags / world relative` (bit 1). When set on a
    /// `animation_type=base` animation, the export uses the JMW
    /// extension. The schema doesn't expose "world" as a type enum
    /// value; this bit is the only signal — same convention as
    /// TagTool's `GetAnimationExtension(..., worldRelative)` and
    /// Foundry's `internal_flags.TestBit("world relative")`.
    pub world_relative: bool,
    /// `object-space parent nodes` — per-overlay 3D pose-overlay data
    /// (empty for H3, common in Reach/H4). Each entry pins a node (and
    /// its descendants) to a fixed object-space orientation after overlay
    /// composition; applied by the JMA writer's object-space correction.
    /// Empty ⇒ not a 3D pose overlay (Foundry's `is_pose_overlay` false).
    pub object_space_parents: Vec<ObjectSpaceParentNode>,
    /// Halo 4 graph-level **shared static** value pool (`codec data/
    /// shared_static_codec`). The H4 static rest pose isn't in the
    /// per-animation blob — `SharedStatic` (codec 11) stores only int16
    /// indices into this graph-shared pool. Shared (cheap `Rc` clone)
    /// across all groups of one tag; `None` for non-H4 / tags without it.
    /// See [`AnimationGroup::decode`]'s shared-static path.
    pub shared_static: Option<std::sync::Arc<SharedStaticPool>>,
}

impl<'a> AnimationGroup<'a> {
    /// One section of a Reach-style blob, by its `data sizes` name
    /// (`blend_screen_data`, `ik_chain_event_data`, ...). None when it is
    /// empty.
    pub fn data_section(&self, name: &str) -> Option<&'a [u8]> {
        self.blob.get(self.data_sizes.as_ref()?.section(name)?)
    }

    /// A group standing for nothing but a blob, so it can be decoded on its own.
    ///
    /// The converter uses this to read a 360 animation back after turning it
    /// round: a blob that decodes into the tracks its header promises is the
    /// only check on the byte order short of playing it. Every field the
    /// decoder does not consult is left at nothing.
    pub fn for_blob(
        blob: &'a [u8],
        data_sizes: Option<PackedDataSizes>,
        frame_count: i16,
        node_count: i8,
        movement_type: Option<String>,
    ) -> Self {
        let movement_type = movement_type.map(OptionName::parse);
        Self {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: movement_type.clone(),
            frame_count,
            loop_frame_index: 0,
            // The converter's members carry the count as the H3 `char`; the
            // byte it stores is the count.
            node_count: node_count as u8,
            node_list_checksum: 0,
            resource_group: -1,
            resource_group_member: -1,
            checksum: None,
            codec_frame_count: Some(frame_count),
            movement_type,
            data_sizes,
            codec_byte: blob.first().copied(),
            blob,
            world_relative: false,
            object_space_parents: Vec::new(),
            shared_static: None,
        }
    }
}

/// Halo 4's graph-level shared-static value pool — decoded once from
/// `codec data/shared_static_codec/{rotations,translations,scale}` on the
/// `model_animation_graph`. The per-animation `compressed_static_pose`
/// codec stream (codec 11) holds int16 indices into these vectors.
/// Rotations are 4×int16/0x7FFF quaternions; translations/scales are
/// raw f32. RE'd from the H4 Xbox debug build (`c_shared_static_data_codec`).
#[derive(Debug, Clone, Default)]
pub struct SharedStaticPool {
    pub rotations: Vec<RealQuaternion>,
    pub translations: Vec<RealPoint3d>,
    pub scales: Vec<f32>,
}

/// One `object-space parent nodes` entry: a node whose object-space
/// orientation is pinned to `(translation, rotation, scale)` for a pose
/// overlay or a replacement. Rotation is dequantized from four int16s, each
/// times the games' reciprocal of `i16::MAX`.
/// Translation is in world units (metres) — the JMA `×100` happens at
/// write time. Mirrors Foundry's
/// `_object_space_parent_orientation_transform`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectSpaceParentNode {
    /// Skeleton node index this entry targets: in H2/H3/ODST the node
    /// whose orientation is stored (the parent of the animated nodes),
    /// in Reach/H4 an animated node whose parent's orientation is stored.
    pub node_index: i16,
    pub translation: RealPoint3d,
    pub rotation: RealQuaternion,
    pub scale: f32,
    /// Which nodes the entry corrects, and which of their components.
    pub rule: ObjectSpaceRule,
}

/// The components of an orientation that an entry's flags name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OrientationComponents {
    pub rotation: bool,
    pub translation: bool,
    pub scale: bool,
}

impl<'a> AnimationGroup<'a> {
    /// True when the per-animation `frame info type` and the
    /// group_member's `movement_data_type` disagree. Indicates the
    /// tag was authored against a different schema than what the
    /// consumer expects — usually benign but worth flagging in sweeps.
    pub fn movement_type_mismatch(&self) -> bool {
        match (&self.frame_info_type, &self.movement_type) {
            (Some(a), Some(b)) => a != b,
            _ => false,
        }
    }

    /// The `animation type`, resolved by option name. An absent or
    /// unrecognized name (Reach's `none` among them) is a base animation.
    pub fn kind(&self) -> AnimationType {
        self.animation_type.as_ref().and_then(OptionName::known).unwrap_or_default()
    }

    /// The `frame info type` alone, resolved by option name; an absent or
    /// unrecognized name is [`MovementKind::None`]. This is what picks the
    /// JMA-family extension ([`JmaKind::from_kinds`]).
    pub fn frame_info_kind(&self) -> MovementKind {
        self.frame_info_type.as_ref().and_then(OptionName::known).unwrap_or_default()
    }

    /// The root-movement kind the codec decodes: the group_member's
    /// `movement_data_type`, else the animation's `frame info type`.
    pub fn movement_kind(&self) -> MovementKind {
        self.movement_type
            .as_ref()
            .or(self.frame_info_type.as_ref())
            .and_then(OptionName::known)
            .unwrap_or_default()
    }

    /// Codec byte for the **animated** stream that follows the static
    /// rest-pose stream. Engine-aware: H3 reads `default_data` (the
    /// static codec stream's size = animated stream offset); Reach
    /// reads positional index 0 (= `static_node_flags` field, but
    /// semantically the static codec stream's size in Reach's
    /// repurposed field naming). When the offset is 0 there's no
    /// static stream at all, so the byte at offset 0 IS the animated
    /// codec — return that.
    pub fn animated_codec_byte(&self) -> Option<u8> {
        let sizes = self.data_sizes.as_ref()?;
        let off = usize::try_from(sizes.static_codec_size(sizes.layout())).ok()?;
        self.blob.get(off).copied()
    }
}

/// Whether the flags field `field` has its `flag` option set, by name.
pub(crate) fn flag_set(holder: &TagStruct<'_>, field: &str, flag: &str) -> bool {
    holder
        .field(field)
        .and_then(|f| f.flag(flag))
        .is_some_and(|f| f.is_set())
}

/// A `node count` read as the byte the tag stores. Halo 4 types it
/// `byte_integer` (0-255) and earlier games `char_integer`, where a count
/// past 127 reads back negative; both are the same byte.
fn node_count_byte(value: i128) -> u8 {
    u8::try_from(value)
        .ok()
        .or_else(|| i8::try_from(value).ok().map(|c| c.to_ne_bytes()[0]))
        .unwrap_or(0)
}

/// All animations in a jmad, paired with their per-animation payload
/// from the tag's resource groups. Construct via [`Animation::new`].
pub struct Animation<'a> {
    animations: Vec<AnimationGroup<'a>>,
    parent: Option<String>,
}

/// Top-level struct name varies by jmad layout version: newer tags
/// call it `definitions`, older ones (e.g. mongoose, layout version
/// ~4601) call it `resources`. Try both.
const TOP_LEVEL_NAMES: &[&str] = &["definitions", "resources"];

/// The one of [`TOP_LEVEL_NAMES`] that this graph has its `animations` in.
fn top_level(root: &TagStruct<'_>) -> Option<&'static str> {
    TOP_LEVEL_NAMES
        .iter()
        .copied()
        .find(|name| root.field_path(&format!("{name}/animations")).is_some())
}

/// `parent animation graph` of the struct `top`, for the inheritance case.
fn read_parent(root: &TagStruct<'_>, top: &str) -> Option<String> {
    root.descend(top)?.read_tag_ref_path("parent animation graph").filter(|parent| !parent.is_empty())
}

/// One entry of `animations` with its payload found, and what it was read from.
/// [`Animation`] keeps the group; [`ModelAnimationGraph`] takes what it needs of
/// all of it and keeps none.
struct ReadGroup<'a> {
    group: AnimationGroup<'a>,
    /// The entry.
    element: TagStruct<'a>,
    /// The struct with the counts, the flags and the events of the clip:
    /// Reach and later keep them in a nested `shared animation data[0]`,
    /// earlier games in the entry itself.
    metadata: TagStruct<'a>,
    /// The field that holds its bytes.
    data: Option<TagField<'a>>,
}

/// Every entry of a graph's `animations`, in order, joined with its payload.
fn read_groups<'a>(
    root: TagStruct<'a>,
    game: Game,
    shared_static: Option<&std::sync::Arc<SharedStaticPool>>,
) -> Result<Vec<ReadGroup<'a>>, AnimationError> {
    let animations_block = top_level(&root)
        .and_then(|top| root.field_path(&format!("{top}/animations")))
        .and_then(|f| f.as_block())
        .ok_or(AnimationError::NotAnAnimationGraph)?;
    let members = resource_members(&root);

    let mut animations = Vec::with_capacity(animations_block.len());
    for i in 0..animations_block.len() {
        let anim = match animations_block.element(i) {
            Some(a) => a,
            None => continue,
        };
        let name = anim.read_string_id("name");

        // Reach moved most per-animation codec metadata into a
        // nested `shared animation data[0]` block. H3-era tags keep
        // it on the outer `animations[i]` struct directly. Pick
        // whichever struct actually carries the metadata fields.
        let metadata = anim
            .field("shared animation data")
            .and_then(|f| f.as_block())
            .and_then(|b| b.element(0))
            .filter(|s| s.field("resource_group").is_some()
                     || s.field("frame count").is_some())
            .unwrap_or(anim);

        // Older layouts (e.g. mongoose, version ~4601) call this
        // field `type`; newer ones name it `animation type`.
        let animation_type = metadata.read_enum_name("animation type")
            .or_else(|| metadata.read_enum_name("type"))
            .map(OptionName::parse);
        let frame_info_type = metadata.read_enum_name("frame info type").map(OptionName::parse);
        let frame_count = metadata.read_int_any("frame count").unwrap_or(0) as i16;
        let loop_frame_index = metadata
            .read_int_any("loop frame index")
            .or_else(|| anim.read_int_any("loop frame index"))
            .unwrap_or(0) as i16;
        let node_count = metadata.read_int_any("node count").map_or(0, node_count_byte);
        let node_list_checksum = metadata.read_int_any("node list checksum").unwrap_or(0) as i32;
        let resource_group = metadata.read_int_any("resource_group").unwrap_or(-1) as i16;
        let resource_group_member = metadata.read_int_any("resource_group_member").unwrap_or(-1) as i16;
        // `internal flags / world relative`, by name. The schema's
        // `animation type` enum has base/overlay/replacement (and
        // `none`, read as base, from Reach on); JMW (world-relative base) is selected here, not from a
        // type enum value. Matches Foundry's `internal_flags
        // .TestBit("world relative")` lookup and TagTool's
        // `GetAnimationExtension(type, frame_info, worldRelative)`
        // boolean parameter.
        let world_relative = flag_set(&metadata, "internal flags", "world relative");

        let MemberPayload { mut checksum, mut codec_frame_count, mut movement_type, mut data_sizes, mut data } =
            resolve_member(&members, resource_group, resource_group_member);

        // Inline payload — older layouts skip the tgrc resource and
        // store `animation data` / `data sizes` directly on each
        // animation block element. Try inline only when the
        // resource lookup didn't find anything.
        if data_sizes.is_none() && data.and_then(|field| field.as_data()).is_none_or(<[u8]>::is_empty) {
            data = read_inline_animation_data(&metadata, game).or(data);
            // Halo 2 stores the section sizes either as an unnamed
            // 7-field `data sizes` struct (pool-block v1/v2) or as
            // separate inline fields (v0); both need positional/
            // explicit-name handling rather than the H3 named lookup.
            data_sizes = if game == Game::Halo2 {
                read_h2_data_sizes(&metadata)
            } else {
                read_packed_data_sizes(&metadata)
            };
            if movement_type.is_none() {
                movement_type.clone_from(&frame_info_type);
            }
            if checksum.is_none() {
                checksum = metadata.read_int_any("production checksum").map(|v| v as i32);
            }
            if codec_frame_count.is_none() {
                codec_frame_count = Some(frame_count);
            }
        }

        let object_space_parents = read_object_space_parents(&metadata);
        let blob = data.and_then(|field| field.as_data()).unwrap_or(&[]);

        let group = AnimationGroup {
            index: i,
            name,
            animation_type,
            frame_info_type,
            frame_count,
            loop_frame_index,
            node_count,
            node_list_checksum,
            resource_group,
            resource_group_member,
            checksum,
            codec_frame_count,
            movement_type,
            data_sizes,
            codec_byte: blob.first().copied(),
            blob,
            world_relative,
            object_space_parents,
            shared_static: shared_static.cloned(),
        };
        animations.push(ReadGroup { group, element: anim, metadata, data });
    }
    Ok(animations)
}

/// The payloads of a graph by (resource_group, resource_group_member): each of
/// `tag resource groups[]` is a `tag_resource` field whose `as_struct()`
/// exposes a `group_members` block, one element per animation. `None` for a
/// group that has none.
fn resource_members<'a>(root: &TagStruct<'a>) -> Vec<Option<Vec<TagStruct<'a>>>> {
    let Some(groups) = root.field_path("tag resource groups").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    (0..groups.len())
        .map(|group| {
            let resource = groups.element(group)?.field("tag_resource")?.as_resource()?;
            let members = resource.as_struct()?.field("group_members").and_then(|f| f.as_block());
            Some(members.map(|members| members.iter().collect()).unwrap_or_default())
        })
        .collect()
}

impl<'a> Animation<'a> {
    /// Walk a parsed `model_animation_graph` tag and pair each
    /// per-animation entry with its `tag resource groups[]` runtime
    /// payload. Inheriting tags (zero local animations + non-null
    /// `parent animation graph`) succeed with `len() == 0` and a
    /// non-`None` [`Self::parent`].
    pub fn new(tag: &'a TagFile) -> Result<Self, AnimationError> {
        let root = tag.root();
        let top = top_level(&root).ok_or(AnimationError::NotAnAnimationGraph)?;
        // Halo 4 graph-level shared-static value pool (read once; shared
        // across every animation in this tag via a cheap `Arc` clone).
        let shared_static = read_shared_static_pool(&root).map(std::sync::Arc::new);
        let animations = read_groups(root, Game::of(tag), shared_static.as_ref())?
            .into_iter()
            .map(|read| read.group)
            .collect();
        Ok(Self { animations, parent: read_parent(&root, top) })
    }

    /// Number of animations in `definitions/animations[]`. Zero on
    /// inheriting tags.
    pub fn len(&self) -> usize { self.animations.len() }

    /// `true` when there are no local animations (commonly because
    /// the tag inherits from [`Self::parent`]).
    pub fn is_empty(&self) -> bool { self.animations.is_empty() }

    /// Iterate every animation group in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = &AnimationGroup<'a>> {
        self.animations.iter()
    }

    /// Look up an animation by index into `definitions/animations[]`.
    pub fn get(&self, index: usize) -> Option<&AnimationGroup<'a>> {
        self.animations.get(index)
    }

    /// Look up an animation by its resolved string-id name.
    pub fn find(&self, name: &str) -> Option<&AnimationGroup<'a>> {
        self.animations.iter().find(|a| a.name.as_deref() == Some(name))
    }

    /// Path of `definitions/parent animation graph` if non-null.
    /// Inheriting jmads with `len() == 0` will typically have this set.
    pub fn parent(&self) -> Option<&str> { self.parent.as_deref() }

    /// Count of animations whose `(resource_group, resource_group_member)`
    /// didn't resolve. In a typical jmad this is 0; inheriting tags
    /// may have many.
    pub fn unresolved_count(&self) -> usize {
        self.animations.iter().filter(|a| a.checksum.is_none()).count()
    }

    /// Resolve the composition base pose for an overlay/replacement
    /// `group` — the first frame of the matching base animation the
    /// overlay's deltas were authored against. Returns `None` to mean
    /// "fall back to the rest/bind pose" (no scope, custom name, damage/
    /// transition state, `aim_spine` pose overlay, or no matching base
    /// found).
    ///
    /// Mirrors Foundry's `_get_base_animation_candidates` +
    /// `_build_animation(base).first_frame()`: parse the overlay's
    /// `(mode, weapon_class, weapon_type, state)` scope, walk its base states
    /// in priority order, and resolve each against the `actions` of `graph`,
    /// which is this tag's (see [`GraphClip::overlay_base`]; Halo's per-level
    /// `any` fallback included). The first base/none-type
    /// animation found is decoded and its frame 0 returned. Both TagTool
    /// and Foundry compose overlays/replacements onto this base, not the
    /// bind pose — composing onto the bind pose is what makes extracted
    /// overlays explode.
    pub fn overlay_base_pose(
        &self,
        graph: &ModelAnimationGraph,
        group: &AnimationGroup<'a>,
        skeleton: &Skeleton,
        defaults: &[RealOrientation],
    ) -> Option<Vec<RealOrientation>> {
        // A base that does not decode is passed over for the next.
        let base = graph
            .overlay_bases(group.index)
            .into_iter()
            .find_map(|base| self.get(base)?.decode().ok())?;
        // Frame 0 of the base, posed against the rest defaults.
        // Movement is irrelevant to frame 0 (it accumulates from 0).
        Some(base.pose_frame(skeleton, Some(defaults), 0))
    }
}

/// What a resource member says about one animation: all empty when the
/// member is not there.
#[derive(Default)]
struct MemberPayload<'a> {
    checksum: Option<i32>,
    codec_frame_count: Option<i16>,
    movement_type: Option<OptionName<MovementKind>>,
    data_sizes: Option<PackedDataSizes>,
    /// The field that holds the bytes.
    data: Option<TagField<'a>>,
}

fn resolve_member<'a>(
    table: &[Option<Vec<TagStruct<'a>>>],
    rg: i16,
    rgm: i16,
) -> MemberPayload<'a> {
    if rg < 0 || rgm < 0 {
        return MemberPayload::default();
    }
    let Some(Some(members)) = table.get(rg as usize) else {
        return MemberPayload::default();
    };
    let Some(member) = members.get(rgm as usize) else {
        return MemberPayload::default();
    };

    let checksum = member.read_int_any("animation_checksum").map(|v| v as i32);
    let codec_frame_count = member.read_int_any("frame count").map(|v| v as i16);
    let movement_type = member.read_enum_name("movement_data_type").map(OptionName::parse);
    let data_sizes = read_packed_data_sizes(member);
    let data = member.field("animation_data");

    MemberPayload { checksum, codec_frame_count, movement_type, data_sizes, data }
}

/// Inline `animation data` field on an `animations[i]` element —
/// the older layout's storage spot. Tries underscore and space
/// variants of the field name.
///
/// Halo 2 falls back to the element's sole `data`-typed field. The named
/// lookup succeeds against the current definitions, but the versioned-layout
/// generator emits the base `animation_pool_block` (pool-block v5) with this
/// field's name NULL, and it is the only `data` field on the element. (The
/// shipped def has the name patched back in — see the matching `data sizes`
/// note in `read_h2_data_sizes`.)
fn read_inline_animation_data<'a>(anim: &TagStruct<'a>, game: Game) -> Option<TagField<'a>> {
    let is_data = |field: &TagField<'a>| field.as_data().is_some();
    ["animation data", "animation_data"]
        .into_iter()
        .filter_map(|name| anim.field(name))
        .find(is_data)
        .or_else(|| anim.fields().find(is_data).filter(|_| game == Game::Halo2))
}

/// Parse the `object-space parent nodes` block from an animation's
/// metadata struct (Halo 3 replacements; Reach/H4 pose overlays and
/// replacements). Each element has a node index, flags
/// (which [`AnimationClip::retargeted_replacement_pose`] honours; the
/// export reconstruction applies the full orientation), and a quantized orientation
/// (int16 rotation x/y/z/w `/ 0x7FFF`, real translation, real scale).
///
/// The flags are `component flags` up to ODST and `flags` from Reach on, and
/// with the name changes what the entry's node is: [`ObjectSpaceRule`].
fn read_object_space_parents(metadata: &TagStruct<'_>) -> Vec<ObjectSpaceParentNode> {
    let Some(block) = metadata
        .field("object-space parent nodes")
        .and_then(|f| f.as_block())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let Some(elem) = block.element(i) else { continue };
        let node_index = elem
            .read_int_any("node_index")
            .or_else(|| elem.read_int_any("node index"))
            .unwrap_or(-1) as i16;
        let Some(orient) = elem
            .field("parent orientation")
            .or_else(|| elem.field("orientation"))
            .and_then(|f| f.as_struct())
        else {
            continue;
        };
        let rotation = quantized_rotation(
            ["rotation x", "rotation y", "rotation z", "rotation w"]
                .map(|name| orient.read_int_any(name).unwrap_or(0) as i16),
        );
        let components = |flags: &str| OrientationComponents {
            rotation: flag_set(&elem, flags, "rotation"),
            translation: flag_set(&elem, flags, "translation"),
            scale: flag_set(&elem, flags, "scale"),
        };
        let rule = if elem.field("component flags").is_some() {
            ObjectSpaceRule::Children(components("component flags"))
        } else {
            ObjectSpaceRule::Node {
                components: components("flags"),
                motion_root: flag_set(&elem, "flags", "motion root"),
            }
        };
        out.push(ObjectSpaceParentNode {
            node_index,
            translation: orient.read_point3d("default translation"),
            rotation,
            scale: orient.read_real("default scale").unwrap_or(1.0),
            rule,
        });
    }
    out
}

fn read_packed_data_sizes(member: &TagStruct<'_>) -> Option<PackedDataSizes> {
    let s = member.field("data sizes").and_then(|f| f.as_struct())?;
    let mut fields = Vec::new();
    for f in s.fields() {
        // The clean name: `get` and `layout` compare bare names, and the
        // schema marks these fields `!`.
        let name = f.clean_name().into_owned();
        if let Some(v) = s.read_int_any(&name) {
            fields.push((name, v as i64));
        }
    }
    Some(PackedDataSizes { fields })
}

/// Halo 4's and Halo 2 Anniversary's [`SharedStaticPool`] in the graph.
const SHARED_STATIC: &str = "codec data/shared_static_codec";

/// Read Halo 4's graph-level shared-static value pool from
/// `codec data/shared_static_codec/{rotations,translations,scale}`.
/// Returns `None` when the field is absent (non-H4 / no shared-static).
/// Rotations are read as 4×int16/0x7FFF quaternions, then normalized. The
/// schema names the element `c_quantized_quaternion_8byte_revised`; whether
/// the revised form decodes differently from `c_quantized_quaternion_8byte`
/// has not been checked against the engine. Translations are `(x,y,z)` f32,
/// scales are f32.
fn read_shared_static_pool(root: &TagStruct<'_>) -> Option<SharedStaticPool> {
    let base = SHARED_STATIC;
    let rotations = root
        .field_path(&format!("{base}/rotations"))
        .and_then(|f| f.as_block())?;
    let mut pool = SharedStaticPool::default();
    for i in 0..rotations.len() {
        let Some(e) = rotations.element(i) else { continue };
        let stored = ["i", "j", "k", "w"].map(|name| e.read_int_any(name).unwrap_or(0) as i16);
        pool.rotations.push(quantized_rotation(stored));
    }
    if let Some(b) = root.field_path(&format!("{base}/translations")).and_then(|f| f.as_block()) {
        for i in 0..b.len() {
            let Some(e) = b.element(i) else { continue };
            pool.translations.push(RealPoint3d {
                x: e.read_real("x").unwrap_or(0.0),
                y: e.read_real("y").unwrap_or(0.0),
                z: e.read_real("z").unwrap_or(0.0),
            });
        }
    }
    if let Some(b) = root.field_path(&format!("{base}/scale")).and_then(|f| f.as_block()) {
        for i in 0..b.len() {
            if let Some(e) = b.element(i) {
                pool.scales.push(e.read_real("scale").unwrap_or(1.0));
            }
        }
    }
    Some(pool)
}

/// Build the codec decoder's positional [`PackedDataSizes`] from a Halo 2
/// `animation_pool_block` element, normalizing the two on-disk shapes:
///
/// - **pool-block v1 onward** (v1-v4 and the base block) carry an unnamed
///   7-field `data sizes` struct in the order `StaticNodeFlags(b)
///   AnimatedNodeFlags(b) MovementData(s) PillOffsetData(s)
///   StaticDataSize(s) UncompressedDataSize(i) CompressedDataSize(i)`
///   (TagTool `Gen2.ModelAnimationGraph.PackedDataSizesStructBlock`);
/// - **pool-block v0** stores the same values as separate inline fields
///   (`static node flag data size`, `animated node flag data size`,
///   `movement_data size`, `default_data size`, `uncompressed_data size`,
///   `compressed_data size`).
///
/// Both are emitted by [`h2_positional_sizes`] in the order the codec
/// decoder expects for [`SizeLayout::Halo2`]: `[static_codec,
/// animated_codec, static_flags, animated_flags, movement, pill,
/// uncompressed_mirror]`, where `animated_codec` is `compressed`, or
/// `uncompressed` when there is no compressed block; the trailing
/// uncompressed mirror is not part of it. The leading `h2_static_data`
/// name is the marker [`PackedDataSizes::layout`] keys on. Blob section
/// order verified against TagTool's `AnimationResourceData.Read` (static
/// codec → animated codec → static flags → animated flags → movement).
fn read_h2_data_sizes(anim: &TagStruct<'_>) -> Option<PackedDataSizes> {

    // v1-v5: the `data sizes` struct, read positionally. The named
    // lookup works against the current def; the `find_map` fallback
    // guards against a re-dump — the versioned-layout generator emits
    // the base `animation_pool_block` (pool-block v5) with this struct's
    // name NULL (we patched the name back into the shipped def), and it
    // is the element's sole `struct`-typed field. (v0 has no struct
    // here; its sizes are separate inline fields, so the `find_map`
    // returns `None` and we drop to the v0 branch below.)
    if let Some(s) = anim.field("data sizes").and_then(|f| f.as_struct())
        .or_else(|| anim.fields().find_map(|f| f.as_struct()))
    {
        let vals: Vec<i64> = s.fields().filter_map(|f| int_value(&f.value()?)).collect();
        if let &[static_flags, animated_flags, movement, pill, static_data, uncompressed, compressed, ..] =
            vals.as_slice()
        {
            return Some(h2_positional_sizes(static_data, uncompressed, compressed,
                static_flags, animated_flags, movement, pill));
        }
    }

    // v0: separate inline size fields.
    let g = |n: &str| anim.read_int_any(n).map(|v| v as i64);
    let static_flags = g("static node flag data size")?;
    let animated_flags = g("animated node flag data size")?;
    let movement = g("movement_data size").unwrap_or(0);
    let static_data = g("default_data size").unwrap_or(0);
    let uncompressed = g("uncompressed_data size").unwrap_or(0);
    let compressed = g("compressed_data size").unwrap_or(0);
    Some(h2_positional_sizes(static_data, uncompressed, compressed,
        static_flags, animated_flags, movement, 0))
}

/// The positional Halo 2 sizes [`read_h2_data_sizes`] describes.
///
/// The animated codec stream that the engine plays (and TagTool
/// extracts) is the COMPRESSED block, laid out right after the static
/// block: `[static][compressed][static_flags][animated_flags][movement]
/// [pill][uncompressed]`. The trailing `uncompressed` block is an
/// unplayed lossless mirror — NOT part of the animated codec stream and
/// NOT counted toward the flag offset. So the positional "animated
/// data" size we hand the codec decoder is `compressed` alone (falling
/// back to `uncompressed` for the rare compressed-less animation, where
/// the uncompressed block takes the compressed block's slot). Summing
/// the two was the bug that put the flag offset 14 KB into the trailing
/// mirror, scrambling every node's transform. The mirror is kept as a
/// seventh entry after the ones the decoder addresses, so
/// [`PackedDataSizes::total`] still adds up to the blob.
fn h2_positional_sizes(
    static_data: i64,
    uncompressed: i64,
    compressed: i64,
    static_flags: i64,
    animated_flags: i64,
    movement: i64,
    pill: i64,
) -> PackedDataSizes {
    let (animated, mirror) = if compressed > 0 { (compressed, uncompressed) } else { (uncompressed, 0) };
    PackedDataSizes {
        fields: vec![
            ("h2_static_data".into(), static_data),
            ("h2_animated_data".into(), animated),
            ("h2_static_flags".into(), static_flags),
            ("h2_animated_flags".into(), animated_flags),
            ("h2_movement".into(), movement),
            ("h2_pill".into(), pill),
            ("h2_uncompressed_mirror".into(), mirror),
        ],
    }
}

/// Extract an integer from any integer-shaped [`TagFieldData`] variant.
/// Used to read the Halo 2 `data sizes` struct's *unnamed* fields by
/// position (where [`TagStruct::read_int_any`]'s name lookup can't help).
pub(crate) fn int_value(v: &TagFieldData) -> Option<i64> {
    Some(match *v {
        TagFieldData::CharInteger(x) => x as i64,
        TagFieldData::ShortInteger(x) => x as i64,
        TagFieldData::LongInteger(x) => x as i64,
        TagFieldData::Int64Integer(x) => x,
        TagFieldData::ByteInteger(x) => x as i64,
        TagFieldData::WordInteger(x) => x as i64,
        TagFieldData::DwordInteger(x) => x as i64,
        TagFieldData::QwordInteger(x) => x as i64,
        _ => return None,
    })
}


//================================================================================
// Decoded data types
//
// Produced by the codec module, consumed by the pose composer and the
// JMA writer. Public API surface, so they live here at the parent
// module rather than inside `codec`.
//================================================================================

/// One codec stream's worth of decoded transforms, indexed by
/// `[codec_node_index][frame_index]`. The outer index is the codec's
/// own node enumeration (as counted by `total_*_nodes` in the codec
/// header) — NOT the global skeleton node index. Composition with the
/// per-bone flag bitarrays maps back to skeleton nodes; that step
/// happens in [`AnimationClip::pose`].
///
/// Translations are in **codec-native units** (raw `real_point3d`
/// floats — no `×100` JMA convention applied here). Rotations are
/// normalized quaternions. Scales are raw f32. `frame_count` is `1`
/// for static codecs; it's the animation's frame count for animated
/// codecs.
#[derive(Debug, Clone)]
pub struct AnimationTracks {
    pub codec: Codec,
    pub frame_count: u16,
    pub rotations: Vec<Vec<RealQuaternion>>,
    pub translations: Vec<Vec<RealPoint3d>>,
    pub scales: Vec<Vec<f32>>,
}

/// Animated-stream decode outcome attached to [`AnimationClip`].
/// `Unsupported` carries a codec recognized but with no animated decoder
/// (`NoCompression`, `UncompressedStatic`, `SharedStatic` in the animated
/// slot); `Failed` one whose decoder refused the stream; `Unknown` the raw
/// byte when it didn't map to a known slot.
#[derive(Debug, Clone)]
pub enum AnimatedStreamStatus {
    /// No animated section: an empty one (Reach/H2 `sizes[1] == 0`), or
    /// none past the static stream in the blob. The animation is
    /// static-only. (In H3 a zero `default_data` means no *static*
    /// stream, and the whole blob goes to the animated decoder.)
    NoAnimatedStream,
    /// Decoded successfully — values live in `clip.animated_tracks`.
    Decoded,
    /// Recognized codec but no decoder yet.
    Unsupported(Codec),
    /// A codec with a decoder whose stream did not decode (truncated, or
    /// offsets past the blob), with the decoder's reason. Kept apart from
    /// `Unsupported` so a corrupt stream is not reported as a missing
    /// decoder.
    Failed(Codec, String),
    /// Codec byte ∉ 0..=11.
    Unknown(u8),
}

/// A fully-decoded animation. The blob's two codec streams come back
/// separately:
///
/// - [`static_tracks`](Self::static_tracks): the rest-pose / default
///   section, addressed by the *static* node-flag bitarrays (which
///   bones use this fixed transform). For most MCC animations this is
///   [`Codec::UncompressedStatic`].
/// - [`animated_tracks`](Self::animated_tracks): the per-frame
///   section, addressed by the *animated* node-flag bitarrays. `None`
///   when there is no animated section (the animation is purely a rest
///   pose with no per-frame motion) or it did not decode; see
///   [`AnimationClip::animated_status`]. The animated codec varies:
///   slot 3 (8-byte fullframe), slot 4/5/6/7 (keyframe), slot 8
///   (blend-screen) all common.
///
/// Combining the two via the bitarray flags into a single `(node,
/// frame) → transform` table happens in [`AnimationClip::pose`]; the
/// data model here keeps them separate so the JMA exporter, JSON
/// dump, and any future GUI can compose them differently.
#[derive(Debug, Clone)]
pub struct AnimationClip {
    pub frame_count: u16,
    pub static_tracks: AnimationTracks,
    pub animated_tracks: Option<AnimationTracks>,
    /// Why `animated_tracks` is what it is. `Decoded` when the animated
    /// codec was recognized and read; `NoAnimatedStream` for purely
    /// static animations; `Unsupported(_)` / `Unknown(_)` when the
    /// animated stream exists but couldn't be decoded — the static
    /// tracks are still valid in those cases (rest pose).
    pub animated_status: AnimatedStreamStatus,
    /// Per-component node-flag bitarrays for static and animated
    /// streams. `None` when the blob doesn't carry them (older inline
    /// layouts) — composition then falls back to "all bones use
    /// static_tracks" for static-only animations.
    pub node_flags: Option<NodeFlags>,
    /// Per-frame root-bone movement (dx/dy/dz/dyaw deltas). Empty
    /// when the animation has no movement (`frame info type = none`).
    pub movement: MovementData,
    /// Halo 4 and Halo 2 Anniversary overlays: the nodes that are laid over in
    /// the space of the object.
    pub object_space_offsets: Option<ObjectSpaceOffsets>,
}

/// `object space offset nodes` of an overlay, the section
/// `object_space_offset_data` (Halo 4 `0x14069DF20`): nodes that take the
/// place given here whatever their parents' overlays did.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectSpaceOffsets {
    pub nodes: Box<[u16]>,
    /// Node after node: `slot * frames + frame`.
    pub frames: Box<[RealOrientation]>,
}

/// Per-frame root-bone movement deltas, keyed by `frame_info_type`.
/// All values are **local-space** as stored on disk — JMA's
/// world-space convention is applied at export time only.
///
/// - [`DxDy`](MovementKind::DxDy): 2 f32 per frame (dx, dy).
/// - [`DxDyDyaw`](MovementKind::DxDyDyaw): 3 f32 per frame (dx, dy, dyaw radians).
/// - [`DxDyDzDyaw`](MovementKind::DxDyDzDyaw): 4 f32 (dx, dy, dz, dyaw radians).
/// - [`DxDyDzDangleAxis`](MovementKind::DxDyDzDangleAxis): 6 f32 (dx, dy, dz,
///   then an angle-axis rotation whose length is the angle).
/// - [`XyzAbsolute`](MovementKind::XyzAbsolute): 3 f32, an absolute root
///   position per frame.
///
/// Layout matches TagTool's `MovementData.Read` (per-frame, packed
/// little-endian floats).
#[derive(Debug, Clone, Default)]
pub struct MovementData {
    pub kind: MovementKind,
    pub frames: Vec<MovementFrame>,
}

/// An enum an [`OptionName`] can resolve: each value's schema option name,
/// and the value a name spells.
pub trait SchemaOption: Copy + Sized {
    /// The value whose schema option name is exactly `name`, if any.
    fn from_option_name(name: &str) -> Option<Self>;
    /// The schema option name.
    fn option_name(self) -> &'static str;
}

/// An enum field read by option name: the typed value when the name is one
/// [`K`](SchemaOption) knows, otherwise the name as the tag spelled it.
///
/// A name is [`Known`](Self::Known) only when it is exactly the value's
/// [`option_name`](SchemaOption::option_name), so [`name`](Self::name) always
/// gives back what the tag held: a listing or a JSON dump prints the same
/// text it did when these fields were strings, an option a later game adds
/// (Reach's `none` animation type) is kept rather than folded into a
/// default, and two readings compare equal exactly when their names do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OptionName<K> {
    /// A name `K` resolves.
    Known(K),
    /// A name `K` does not know, kept as read.
    Other(String),
}

impl<K: SchemaOption> OptionName<K> {
    /// Resolve a schema option name, keeping it when `K` does not know it.
    pub fn parse(name: String) -> Self {
        match K::from_option_name(&name) {
            Some(known) => Self::Known(known),
            None => Self::Other(name),
        }
    }

    /// The option name, as the tag spelled it.
    pub fn name(&self) -> &str {
        match self {
            Self::Known(known) => known.option_name(),
            Self::Other(name) => name,
        }
    }

    /// The typed value, or `None` for a name `K` does not know.
    pub fn known(&self) -> Option<K> {
        match self {
            Self::Known(known) => Some(*known),
            Self::Other(_) => None,
        }
    }
}

/// An animation's `animation type`, resolved by option name: `base`,
/// `overlay` or `replacement`. Reach onward adds `none`, which the game and
/// tool treat as base, so it (and any name this does not know) reads as
/// [`Self::Base`]. World-relative animations are base ones with
/// [`AnimationGroup::world_relative`] set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnimationType {
    #[default]
    Base,
    Overlay,
    Replacement,
}

impl AnimationType {
    /// Resolve a schema option name.
    pub fn from_schema_name(name: &str) -> Self {
        match name {
            "overlay" => Self::Overlay,
            "replacement" => Self::Replacement,
            _ => Self::Base,
        }
    }

    /// The schema option name.
    pub fn schema_name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Overlay => "overlay",
            Self::Replacement => "replacement",
        }
    }
}

impl SchemaOption for AnimationType {
    fn from_option_name(name: &str) -> Option<Self> {
        [Self::Base, Self::Overlay, Self::Replacement].into_iter().find(|kind| kind.schema_name() == name)
    }

    fn option_name(self) -> &'static str {
        self.schema_name()
    }
}

/// Kind of per-frame root movement encoded in the animation —
/// matches the schema's `frame_info_type_enum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MovementKind {
    #[default]
    None,
    DxDy,
    DxDyDyaw,
    DxDyDzDyaw,
    /// `DxDyDz + angle_axis` — Reach+ addition. The rotation is the full
    /// angle-axis 3-vector (magnitude = angle), decoded to a quaternion.
    DxDyDzDangleAxis,
    /// `x,y,z - absolute` — Halo 4 onward (H4, H2A, H5; Reach stops at
    /// `dx,dy,dz,dangle-axis`). The translation is an
    /// **absolute** root position per frame (not accumulated), no
    /// rotation. Used by some cinematic/scripted root paths.
    XyzAbsolute,
}

impl MovementKind {
    /// Bytes per frame on disk for this kind.
    pub fn bytes_per_frame(self) -> usize {
        match self {
            Self::None => 0,
            Self::DxDy => 8,
            Self::DxDyDyaw => 12,
            Self::DxDyDzDyaw => 16,
            Self::DxDyDzDangleAxis => 24,
            Self::XyzAbsolute => 12,
        }
    }

    /// `true` when this kind gives the root's movement as an absolute
    /// position per frame rather than as a per-frame delta. Movement frame
    /// `f` is the position at frame `f` (no one-frame lag, never
    /// accumulated); like a delta's running sum it is *added* to the root's
    /// own translation, as the game adds it to the object-space origin
    /// (H2A `sub_140E7ED80`).
    pub fn is_absolute(self) -> bool {
        matches!(self, Self::XyzAbsolute)
    }

    /// Resolve the `frame_info_type_enum` schema option name to a
    /// [`MovementKind`]. Unknown / missing names map to [`Self::None`].
    pub fn from_schema_name(name: &str) -> Self {
        match name {
            "dx,dy" => Self::DxDy,
            "dx,dy,dyaw" => Self::DxDyDyaw,
            "dx,dy,dz,dyaw" => Self::DxDyDzDyaw,
            "dx,dy,dz,dangle-axis" => Self::DxDyDzDangleAxis,
            "x,y,z - absolute" => Self::XyzAbsolute,
            _ => Self::None,
        }
    }

    /// The `frame_info_type_enum` schema option name.
    pub fn schema_name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DxDy => "dx,dy",
            Self::DxDyDyaw => "dx,dy,dyaw",
            Self::DxDyDzDyaw => "dx,dy,dz,dyaw",
            Self::DxDyDzDangleAxis => "dx,dy,dz,dangle-axis",
            Self::XyzAbsolute => "x,y,z - absolute",
        }
    }
}

impl SchemaOption for MovementKind {
    fn from_option_name(name: &str) -> Option<Self> {
        [Self::None, Self::DxDy, Self::DxDyDyaw, Self::DxDyDzDyaw, Self::DxDyDzDangleAxis, Self::XyzAbsolute]
            .into_iter()
            .find(|kind| kind.schema_name() == name)
    }

    fn option_name(self) -> &'static str {
        self.schema_name()
    }
}

/// One frame of root-bone movement. `(dx, dy, dz)` is a local-space
/// translation delta (or an absolute position for
/// [`MovementKind::XyzAbsolute`]); `rotation` is the per-frame rotation
/// **delta** (identity when the kind carries no rotation). All in
/// local space — JMA's world-space convention is applied at export.
#[derive(Debug, Clone, Copy)]
pub struct MovementFrame {
    pub dx: f32,
    pub dy: f32,
    pub dz: f32,
    /// Per-frame rotation delta. `DxDyDyaw`/`DxDyDzDyaw` carry a
    /// yaw-only quaternion; `DxDyDzDangleAxis` the full angle-axis
    /// rotation; the rest leave this at identity.
    pub rotation: RealQuaternion,
}

impl Default for MovementFrame {
    fn default() -> Self {
        Self { dx: 0.0, dy: 0.0, dz: 0.0, rotation: RealQuaternion::IDENTITY }
    }
}

/// Per-component node-flag bitarrays for static + animated codec
/// streams. Six BitArrays total (rotation, translation, scale × static,
/// animated). Bone N is "static-rotated" iff
/// `static_rotation.bit(N)` is set; in that case its codec_node_index
/// in `static_tracks.rotations` is `popcount(static_rotation[0..N])`.
#[derive(Debug, Clone, Default)]
pub struct NodeFlags {
    pub static_rotation: BitArray,
    pub static_translation: BitArray,
    pub static_scale: BitArray,
    pub animated_rotation: BitArray,
    pub animated_translation: BitArray,
    pub animated_scale: BitArray,
}

/// Tightly-packed bit array used by the animation flag tables. Stored
/// as `u32` words (matching how the engine writes them).
#[derive(Debug, Clone, Default)]
pub struct BitArray {
    /// Underlying u32 words, little-endian on disk.
    pub words: Vec<u32>,
}

impl BitArray {
    /// Build from a 64-bit mask (low word = bits 0–31, high = 32–63).
    /// Used by the Halo CE antr path, whose node-flag masks are two
    /// `long_integer`s.
    pub fn from_u64(mask: u64) -> Self {
        Self { words: vec![mask as u32, (mask >> 32) as u32] }
    }

    /// Parse a tightly packed flag bitarray from little-endian u32
    /// words. Trailing bytes that don't fill a full u32 are dropped.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let words = bytes
            .as_chunks::<4>().0.iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        Self { words }
    }

    /// Read a single bit. Returns `false` for indices past the end.
    pub fn bit(&self, index: usize) -> bool {
        let (w, b) = (index / 32, index % 32);
        self.words.get(w).copied().unwrap_or(0) & (1u32 << b) != 0
    }

    /// Number of set bits in `[0..bound)`. Used to translate a
    /// skeleton-bone index into the codec's own flat node enumeration.
    pub fn popcount_below(&self, bound: usize) -> usize {
        let full_words = bound / 32;
        let mut count = 0u32;
        for w in self.words.iter().take(full_words) {
            count += w.count_ones();
        }
        if let Some(&w) = self.words.get(full_words) {
            let trailing_bits = bound % 32;
            if trailing_bits > 0 {
                let mask = (1u32 << trailing_bits) - 1;
                count += (w & mask).count_ones();
            }
        }
        count as usize
    }
}

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "animation", 9);
    }
}

#[cfg(test)]
mod dequantize_tests {
    use super::{dequantize_i16, DEQUANTIZE_I16_SCALE};

    /// The scale is the games' constant bit for bit, and a component is the
    /// stored value times it, not divided by 32767: the two disagree by an
    /// ulp for some inputs, and the multiply is what the games do.
    #[test]
    fn a_component_is_the_stored_value_times_the_games_constant() {
        assert_eq!(DEQUANTIZE_I16_SCALE.to_bits(), 0x3800_0100);
        assert_eq!(dequantize_i16(0), 0.0);
        assert_eq!(dequantize_i16(i16::MAX), i16::MAX as f32 * f32::from_bits(0x3800_0100));
        let mut differs_from_division = false;
        for v in i16::MIN..=i16::MAX {
            assert_eq!(dequantize_i16(v).to_bits(), (v as f32 * f32::from_bits(0x3800_0100)).to_bits(), "{v}");
            differs_from_division |= dequantize_i16(v) != v as f32 / 32767.0;
        }
        assert!(differs_from_division, "the check must be able to tell a multiply from a division");
    }
}

#[cfg(test)]
mod option_name_tests {
    use super::{AnimationType, MovementKind, OptionName};

    /// A known name resolves and an unknown one is kept, and either way the
    /// name reads back exactly as the tag spelled it, which is what keeps the
    /// shell's listings unchanged.
    #[test]
    fn an_option_name_reads_back_as_spelled() {
        for name in ["base", "overlay", "replacement", "none", "Base", ""] {
            let parsed = OptionName::<AnimationType>::parse(name.to_owned());
            assert_eq!(parsed.name(), name);
            assert_eq!(parsed.known().is_some(), ["base", "overlay", "replacement"].contains(&name), "{name:?}");
        }
        for name in ["none", "dx,dy", "dx,dy,dyaw", "dx,dy,dz,dyaw", "dx,dy,dz,dangle-axis", "x,y,z - absolute"] {
            let parsed = OptionName::<MovementKind>::parse(name.to_owned());
            assert_eq!(parsed.name(), name);
            assert_eq!(parsed.known(), Some(MovementKind::from_schema_name(name)));
        }
        let unknown = OptionName::<MovementKind>::parse("dx,dy,dz".to_owned());
        assert_eq!(unknown, OptionName::Other("dx,dy,dz".to_owned()));
        assert_eq!(unknown.name(), "dx,dy,dz");
    }
}
