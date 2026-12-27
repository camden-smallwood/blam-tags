//! An animation graph parsed once: which clips there are, what plays when, and
//! where the bytes of each clip lie.
//!
//! The clips are most of a graph (up to 170 MB, against 1 to 3 MB for the
//! rest), and whoever shows an object plays one or two of them. So
//! [`ModelAnimationGraph::read`] takes everything but the clip bytes, keeps the
//! place of each ([`ClipData`]), and [`ModelAnimationGraph::decode`] turns the
//! bytes into an [`AnimationClip`] once somebody has read them.
//!
//! ## Which clip plays
//!
//! ```text
//! content
//!   modes[]                 // "any", "combat", "crouch"
//!     weapon class[]        // "any" or a class of weapons
//!       weapon type[]
//!         sets[]            // Reach and later
//!           actions[]           // "idle", "melee": label and clip
//!           overlay animations[]  // up to ODST: `overlays`
//!           death and damage[]  // label, directions, regions
//!           transitions[]
//! ```
//!
//! From Reach on every level may name an overlay group and an IK set; the most
//! specific level that names one decides.
//!
//! Halo CE keeps its slots in one block per kind of object, named by position;
//! [`super::classic`] brings them into the same form.
//!
//! The form is what a graph is after its own load step and before the graphs it
//! inherits from are merged into it: the ids are as stored, and
//! [`AnimationId::graph`] other than -1 names a parent.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use crate::game::GameId;
use crate::io::slice::{f32_at, i16_at};
use crate::io::Endian::Le;
use crate::math::{RealOrientation, RealPoint3d};
use crate::tag_files::tag_fields::TagFieldType;
use crate::tag_files::tag_groups::{TagBlock, TagField, TagStruct};
use crate::tag_files::tag_skim::TagDataAt;
use crate::TagFunction;

use super::classic::ClassicClip;
use super::codec::PackedClip;
use super::name::{base_state_candidates, AnimationName, AnimationStateType};
use super::{
    flag_set, quantized_rotation, read_groups, read_parent, top_level, AnimationClip, AnimationError, AnimationType,
    MovementKind, ObjectSpaceParentNode, OrientationComponents, PackedDataSizes, ReadGroup, SharedStaticPool, Skeleton,
    SkeletonNode, TOP_LEVEL_NAMES,
};

/// An animation graph parsed once, for every game. The clip bytes stay in the
/// tag ([`GraphClip::data`]).
///
/// As the game has it after the graph's own load step, before its parents are
/// merged.
#[derive(Debug, Clone)]
pub struct ModelAnimationGraph {
    pub nodes: Skeleton,
    /// What plays when.
    pub modes: Vec<GraphMode>,
    /// In the tag's order, which is what an [`AnimationId`] counts.
    pub clips: Vec<GraphClip>,
    /// The graph this one inherits from.
    pub parent: Option<String>,
    /// The `pcaa` tag for this graph's own clips in Halo 4 and Halo 2 Anniversary.
    pub pca_animation: Option<Box<str>>,
    pub inheritance: InheritanceFlags,
    /// Halo CE to ODST: `blend screens`. Reach and later: `NEW blend screens`,
    /// which is the block the overlay groups count.
    pub blend_screens: Vec<GraphBlendScreen>,
    /// `vehicle suspension`.
    pub suspensions: Vec<GraphSuspension>,
    /// Halo CE to ODST: `object overlays`.
    pub object_overlays: Vec<GraphObjectOverlay>,
    /// Reach and later: `NEW function overlays`, and the groups that name them.
    pub function_overlays: Vec<GraphFunctionOverlay>,
    pub overlay_groups: Vec<GraphOverlayGroup>,
    /// `node masks`, one flag per node of [`Self::nodes`]: whether an overlay
    /// that names the mask moves the node. The tag lists the nodes it leaves
    /// alone.
    pub node_masks: Vec<Arc<[bool]>>,
    pub ik_sets: Vec<GraphIkSet>,
    pub ik_chains: Vec<GraphIkChain>,
    /// `ik data`: what the points of [`Self::ik_sets`] are numbers of.
    pub ik_points: Vec<GraphIkPoint>,
    /// `functions`: what [`GraphBlendScreen::weight_function`] is a number of.
    /// `None`: a function that does not parse.
    pub functions: Vec<Option<TagFunction>>,
    /// `uses data driven animation`: the blend screens and overlay groups of
    /// Reach and later are used at all.
    pub data_driven: bool,
    /// The nodes with the model flag `left arm member`.
    pub left_arm: Vec<bool>,
    /// `z_pos` of the first node. A clip of a parent has its root's height
    /// scaled by this one's over the parent's.
    pub root_height: f32,
    /// `additional node data`, by node name, as the tag has it: relative to the
    /// parent node up to ODST, in the space of the object from Reach on.
    pub rest: Vec<(String, RealOrientation)>,
    /// Halo 4 and Halo 2 Anniversary: the rest values that all clips share.
    pub shared_static: SharedStatic,
}

/// A graph with nothing in it.
impl Default for ModelAnimationGraph {
    fn default() -> Self {
        Self {
            nodes: Skeleton { nodes: Vec::new() },
            modes: Vec::new(),
            clips: Vec::new(),
            parent: None,
            pca_animation: None,
            inheritance: InheritanceFlags::default(),
            blend_screens: Vec::new(),
            suspensions: Vec::new(),
            object_overlays: Vec::new(),
            function_overlays: Vec::new(),
            overlay_groups: Vec::new(),
            node_masks: Vec::new(),
            ik_sets: Vec::new(),
            ik_chains: Vec::new(),
            ik_points: Vec::new(),
            functions: Vec::new(),
            data_driven: false,
            left_arm: Vec::new(),
            root_height: 0.0,
            rest: Vec::new(),
            shared_static: SharedStatic::default(),
        }
    }
}

/// A clip by its number. `graph` -1: this graph; else the index in its list of
/// parents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnimationId {
    pub graph: i16,
    /// In that graph's [`ModelAnimationGraph::clips`]. -1: no clip.
    pub index: i16,
}

/// No clip, so that a slot whose `animation` struct is missing does not read as
/// this graph's clip 0.
impl Default for AnimationId {
    fn default() -> Self {
        Self { graph: -1, index: -1 }
    }
}

impl AnimationId {
    /// Clip `index` of this graph.
    pub(super) fn own(index: usize) -> Self {
        Self { graph: -1, index: i16::try_from(index).unwrap_or(-1) }
    }

    /// The number of the clip, if it is one of this graph's own.
    pub fn local(self) -> Option<usize> {
        if self.graph < 0 { usize::try_from(self.index).ok() } else { None }
    }

    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            graph: s.read_int_any("graph index").unwrap_or(-1) as i16,
            index: s.read_block_index("animation"),
        }
    }

    /// The `animation` struct of an element.
    fn of(element: &TagStruct<'_>) -> Self {
        element
            .field("animation")
            .and_then(|field| field.as_struct())
            .map(|animation| Self::from_struct(&animation))
            .unwrap_or_default()
    }
}

/// One clip: everything about it but its frames.
#[derive(Debug, Clone)]
pub struct GraphClip {
    pub name: String,
    pub kind: AnimationType,
    /// The root movement its data holds.
    pub movement: MovementKind,
    pub frame_count: u16,
    /// The frame a looping clip goes on from after its last.
    pub loop_frame: u16,
    pub world_relative: bool,
    /// The nodes it was made for. A Halo CE graph without nodes of its own
    /// animates the model's where the two checksums agree.
    pub node_count: u8,
    pub node_list_checksum: i32,
    /// False with the flag `do not inherit for player graphs`: a graph that
    /// inherits for use on the player does not take slots of this clip.
    pub inheritable: bool,
    /// Overlays and replacements: the clip of this graph whose first frame it
    /// was made over. `None`: the rest pose. Halo CE names none; its units lay
    /// everything over their idle.
    pub overlay_base: Option<AnimationId>,
    /// The next clip in the chain of variations, `None` at its end.
    ///
    /// Up to ODST as stored. From Reach on the load step throws the stored
    /// links away and joins `<name>`, then every `<name>:var...`, in the order
    /// of the block (Reach `0x1405911A0`; taken to be the same in Halo 4 and
    /// Halo 2 Anniversary).
    pub next: Option<AnimationId>,
    /// The running sum of the chain's weights divided by their total, 1 for the
    /// last: a roll takes the first clip of the chain whose weight is not below
    /// it. A clip without variations has 1.
    pub weight: f32,
    /// It has frame, sound or effect events. As a function overlay it is then
    /// laid before the blend screens (Reach `0x1409055D0`, Halo 4
    /// `0x14099E060`).
    pub has_events: bool,
    pub object_space_parents: Vec<ObjectSpaceParentNode>,
    pub data: ClipData,
    /// Halo 2 to ODST: its screen in [`ModelAnimationGraph::blend_screens`].
    pub blend_screen: Option<u16>,
    /// `disable weapon ik`.
    pub weapon_ik_off: bool,
    /// `force weapon ik on`, Halo 3 and later: weapon IK runs whatever else
    /// says.
    pub weapon_ik_forced: bool,
    /// `disable ik sets`, Reach and later.
    pub ik_sets_off: bool,
    /// `disable ik chains`, Reach and later.
    pub ik_chains_off: bool,
    /// `ik chain events`, Reach and later.
    pub ik_events: Vec<GraphIkEvent>,
    /// What [`ModelAnimationGraph::decode`] needs besides the bytes.
    pub stored: StoredClip,
}

/// A base clip by itself, with no data.
impl Default for GraphClip {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: AnimationType::Base,
            movement: MovementKind::None,
            frame_count: 0,
            loop_frame: 0,
            world_relative: false,
            node_count: 0,
            node_list_checksum: 0,
            inheritable: true,
            overlay_base: None,
            next: None,
            weight: 1.0,
            has_events: false,
            object_space_parents: Vec::new(),
            data: ClipData::default(),
            blend_screen: None,
            weapon_ik_off: false,
            weapon_ik_forced: false,
            ik_sets_off: false,
            ik_chains_off: false,
            ik_events: Vec::new(),
            stored: StoredClip::default(),
        }
    }
}

/// Where a clip's bytes are. Holds no tag.
#[derive(Debug, Clone, Default)]
pub struct ClipData {
    /// `None`: the clip has no bytes. It may be decoded from an empty slice
    /// all the same: a Halo CE clip whose nodes all stand still has none.
    pub at: Option<TagDataAt>,
    /// This clip's bytes in it.
    pub range: Range<u32>,
}

impl ClipData {
    /// The whole of a data field.
    pub(super) fn of(field: Option<TagField<'_>>) -> Self {
        let at = field.and_then(|field| field.data_at());
        let len = at.as_ref().map_or(0, |at| at.len());
        Self { at, range: 0..u32::try_from(len).unwrap_or(u32::MAX) }
    }

    /// The clip's part of `bytes`, or `bytes` where that is only the part.
    fn part<'b>(&self, bytes: &'b [u8]) -> &'b [u8] {
        bytes.get(self.range.start as usize..self.range.end as usize).unwrap_or(bytes)
    }
}

/// What decoding a clip needs besides its bytes; for
/// [`ModelAnimationGraph::decode`] alone.
#[derive(Debug, Clone, Default)]
pub struct StoredClip(StoredForm);

#[derive(Debug, Clone, Default)]
enum StoredForm {
    /// No data of its own.
    #[default]
    None,
    /// Halo 2 and later: packed by a codec.
    Packed(PackedForm),
    /// Halo CE.
    Classic(Box<ClassicClip>),
}

impl StoredClip {
    pub(super) fn classic(clip: ClassicClip) -> Self {
        Self(StoredForm::Classic(Box::new(clip)))
    }

    /// How a packed clip's sections lie.
    fn sizes(&self) -> Option<PackedDataSizes> {
        match &self.0 {
            StoredForm::Packed(form) => form.sizes(),
            StoredForm::None | StoredForm::Classic(_) => None,
        }
    }
}

type PackedSections = (Arc<[String]>, Box<[i64]>);

#[derive(Debug, Clone)]
struct PackedForm {
    frame_count: i16,
    codec_frame_count: Option<i16>,
    /// The names of the sections, one list for all clips, and their sizes.
    sections: Option<PackedSections>,
}

impl PackedForm {
    fn sizes(&self) -> Option<PackedDataSizes> {
        let (names, sizes) = self.sections.as_ref()?;
        Some(PackedDataSizes { fields: names.iter().cloned().zip(sizes.iter().copied()).collect() })
    }
}

/// Halo 4 and Halo 2 Anniversary keep the rest values of all clips in one place
/// in the graph, and a clip names them by number.
///
/// The bigger graphs have more than 64 KB of rotations, which a skim passes
/// over: see [`ModelAnimationGraph::unread_shared_static`].
#[derive(Debug, Clone, Default)]
pub struct SharedStatic {
    pool: Option<Arc<SharedStaticPool>>,
    pub(super) unread: Vec<(SharedStaticPart, TagDataAt)>,
}

/// Pose data outside the clip's primary payload that a skim can pass over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedStaticPart {
    Rotations,
    Translations,
    Scales,
    ClassicDefaults(usize),
    ClassicMovement(usize),
}

/// `inheritance flags`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InheritanceFlags(pub u32);

impl InheritanceFlags {
    /// `inherit root trans scale only`: of a parent's clip only the root takes
    /// its translation and scale, the other nodes keep this graph's.
    pub fn root_only(self) -> bool {
        self.0 & 0x1 != 0
    }

    /// `inherit for use on player`: slots of a clip that is not
    /// [`GraphClip::inheritable`] are not taken from a parent.
    pub fn for_use_on_player(self) -> bool {
        self.0 & 0x2 != 0
    }
}

/// One of `content/modes`: "any", "combat", "crouch". Halo CE: a unit seat, or
/// "any" for what an object without seats plays.
#[derive(Debug, Clone, Default)]
pub struct GraphMode {
    pub label: String,
    /// In [`ModelAnimationGraph::overlay_groups`]; Reach and later.
    pub overlay_group: Option<u16>,
    /// In [`ModelAnimationGraph::ik_sets`]; Reach and later.
    pub ik_set: Option<u16>,
    pub weapon_classes: Vec<GraphWeaponClass>,
    /// `mode ik`; Halo CE: the seat's `ik points`.
    pub mode_ik: Vec<GraphMarkerIk>,
}

#[derive(Debug, Clone, Default)]
pub struct GraphWeaponClass {
    pub label: String,
    pub overlay_group: Option<u16>,
    pub ik_set: Option<u16>,
    pub weapon_types: Vec<GraphWeaponType>,
    /// `weapon ik`; Halo CE: the weapon's `ik points`.
    pub weapon_ik: Vec<GraphMarkerIk>,
    /// Halo CE: the marker of the unit that the weapon is attached to.
    pub hand_marker: String,
    /// Halo CE: the marker of the weapon that goes there; empty: its origin.
    pub grip_marker: String,
}

/// A marker of the object held to a marker of what it holds or sits in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphMarkerIk {
    pub marker: String,
    pub attach_to: String,
}

#[derive(Debug, Clone, Default)]
pub struct GraphWeaponType {
    /// Halo CE: the label of the weapon held, empty for `unarmed`, and `any`
    /// for the slots of the class itself.
    pub label: String,
    pub overlay_group: Option<u16>,
    pub ik_set: Option<u16>,
    /// Up to ODST a weapon type holds its actions itself; they are one set
    /// `any` here.
    pub sets: Vec<GraphSet>,
}

/// The slots of a weapon type.
#[derive(Debug, Clone, Default)]
pub struct GraphSet {
    pub label: String,
    pub overlay_group: Option<u16>,
    pub ik_set: Option<u16>,
    pub actions: Vec<GraphAction>,
    pub overlays: Vec<GraphAction>,
    /// `death and damage`.
    pub damage: Vec<GraphDamage>,
    pub transitions: Vec<GraphTransition>,
}

/// A slot: a state and the clip it plays.
#[derive(Debug, Clone, Default)]
pub struct GraphAction {
    pub label: String,
    pub overlay_group: Option<u16>,
    pub ik_set: Option<u16>,
    pub animation: AnimationId,
}

/// What a hit plays: a clip per direction and region, in the tag's order.
/// Halo CE: front, left, right and back, each with gut, chest, head, then arm,
/// hand, leg and foot on the left and on the right.
#[derive(Debug, Clone, Default)]
pub struct GraphDamage {
    /// `h_ping`, `s_kill`; Halo CE `h-ping`, `s-kill`.
    pub label: String,
    /// `directions`, each with its `regions`.
    pub directions: Vec<Vec<AnimationId>>,
}

/// The transitions out of one state: clips such as "idle_to_run", one per
/// destination.
///
/// Halo 3 names the source state in a `state info` struct and a destination's
/// mode in `mode`; Reach and later put `state name` on the element itself and
/// call the mode `mode name`.
#[derive(Debug, Clone, Default)]
pub struct GraphTransition {
    /// The state the transition starts in.
    pub source_state: String,
    pub destinations: Vec<GraphTransitionDestination>,
}

/// One destination of a [`GraphTransition`].
#[derive(Debug, Clone, Default)]
pub struct GraphTransitionDestination {
    /// The mode the transition ends in.
    pub mode: String,
    /// The state the transition ends in.
    pub state: String,
    pub animation: AnimationId,
}

/// A clip with a frame per direction of aim.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphBlendScreen {
    /// Halo CE has no names; there it is the slot that plays the screen, such
    /// as `stand:rifle:any:aim-still`.
    pub name: String,
    /// Radians per frame to the right and to the left.
    pub yaw: [f32; 2],
    /// Radians per frame down and up.
    pub pitch: [f32; 2],
    /// Frames right, left, down and up of the middle one.
    pub frames: [u16; 4],
    pub data: BlendScreenAxes,
    /// Halo 2 to ODST: the first clip that names the screen
    /// ([`GraphClip::blend_screen`] has it for each).
    pub animation: Option<AnimationId>,
    /// `attempt piece-wise blending`.
    pub piecewise: bool,
    /// `active only when weapon down`.
    pub weapon_down_only: bool,
    /// `allow parent adjustment`.
    pub parent_adjustment: bool,
    /// `interpolation rate`; 0 and 1: at once.
    pub interpolation_rate: f32,
    /// The function in [`ModelAnimationGraph::functions`] that the weight goes
    /// through.
    pub weight_function: Option<u16>,
    /// Whether the names of yaw, pitch and weight in [`BlendScreenAxes`] are
    /// functions of the object.
    pub by_function: [bool; 3],
}

/// How the aim is found: up to ODST by the bounds above, from Reach on by
/// what is named here.
///
/// A name is an object function where [`GraphBlendScreen::by_function`] says
/// so, else one of the engine's own variables by its option name (`aim yaw`,
/// `velocity magnitude`). Empty: none.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum BlendScreenAxes {
    #[default]
    Bounds,
    Functions {
        yaw: String,
        pitch: String,
        weight: String,
        /// The screen's own `weight`.
        value: f32,
    },
}

/// One wheel: its clip runs from fully extended to fully compressed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphSuspension {
    /// Halo CE has no label; there it is the number of the wheel's mass point.
    pub label: String,
    pub animation: AnimationId,
    /// Reach and later: the vehicle's function that is the wheel's place.
    pub function: String,
    pub marker: String,
    /// Reach and later.
    pub contact_marker: String,
    /// Along the vehicle's up from the marker.
    pub mass_point_offset: f32,
    pub full_extension: f32,
    pub full_compression: f32,
}

/// Halo CE to ODST: an overlay that a function of the object drives.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphObjectOverlay {
    /// Halo CE has none; there it is the clip's name.
    pub label: String,
    pub animation: AnimationId,
    /// The function picks the frame. False: it scales the overlay.
    pub by_frame: bool,
    pub function: String,
    /// The function again where it scales, else empty.
    pub weight_function: String,
}

/// One of `NEW function overlays` (Reach and later). A name is a function of
/// the object, empty none. With both named the frame ratio wins; with neither
/// the clip runs at speed 1.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphFunctionOverlay {
    pub name: String,
    pub animation: AnimationId,
    /// The last and the first frame are never blended.
    pub strict_looping: bool,
    pub frame_ratio: String,
    pub playback_speed: String,
    pub blend_weight: String,
}

/// One of `overlay groups` (Reach and later). Items with the flag `disable`,
/// and those that name nothing, are left out.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphOverlayGroup {
    pub name: String,
    /// In [`ModelAnimationGraph::blend_screens`], and the item's mask in
    /// [`ModelAnimationGraph::node_masks`].
    pub screens: Vec<(u16, Option<u16>)>,
    /// In [`ModelAnimationGraph::function_overlays`].
    pub functions: Vec<u16>,
}

/// One of `ik sets` (Reach and later).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphIkSet {
    pub name: String,
    /// The number of the point in [`ModelAnimationGraph::ik_points`], and its
    /// flags here: 1 is `disable`.
    pub points: Vec<(u16, u16)>,
}

/// One of `ik data`: a marker of the object that is held to another.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphIkPoint {
    pub name: String,
    pub source_marker: String,
    /// Whose marker the destination is: `parent`, `NYI any child`,
    /// `primary weapon` or `secondary weapon`.
    pub attach_to: String,
    pub destination_marker: String,
    pub pole: RealPoint3d,
}

/// One of `ik chains` (Reach and later).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphIkChain {
    pub name: String,
    /// `standard`.
    pub kind: String,
    /// Nodes of [`ModelAnimationGraph::nodes`]; 0xFFFF: none.
    pub start: u16,
    pub effector: u16,
    /// When it is solved: the chains in the order of their start nodes, as the
    /// load step ranks them.
    pub rank: u16,
    /// As stored, a bit per chain.
    pub antecedents: u16,
}

/// One of a clip's `ik chain events`: a chain held to a marker while the clip
/// runs. The numbers count the entries of the clip's sections
/// `ik_chain_event_data`, `ik_chain_control_data` and
/// `ik_chain_pole_vector_data` ([`ModelAnimationGraph::section`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphIkEvent {
    pub chain: String,
    pub kind: String,
    /// Nodes of [`ModelAnimationGraph::nodes`]; 0xFFFF: none.
    pub start: u16,
    pub effector: u16,
    /// Whose marker it is: `none`, `world`, `self`, `parent`,
    /// `primary weapon`, `secondary weapon` or `assassination`.
    pub usage: String,
    pub marker: String,
    /// -1: no proxy.
    pub proxy: i32,
    /// The rotation; the translation is the next entry.
    pub transform: Option<u16>,
    pub weight: Option<u16>,
    pub pole: Option<u16>,
}

/// What an `object-space parent nodes` entry corrects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectSpaceRule {
    /// Halo 2, Halo 3 and ODST (`component flags`): the entry is the parent,
    /// its children are corrected.
    Children(OrientationComponents),
    /// Reach and later (`flags`): the entry is the animated node itself, and
    /// nothing else moves.
    Node { components: OrientationComponents, motion_root: bool },
}

// =============================================================================
// The graph
// =============================================================================

/// How a game chains the variations of a clip.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Variations {
    /// By the stored `next animation`.
    Stored,
    /// By name. The weights are shares.
    Named,
    /// By name. The weights of a chain that import has worked on are running
    /// sums already (Halo 4 `0x1404CA830`).
    NamedAndSummed,
}

impl ModelAnimationGraph {
    /// Everything about a graph but its clips' bytes, from a skimmed or a whole
    /// tag. No clip byte is read; what a skim passed over besides them is in
    /// [`Self::unread_shared_static`].
    pub fn read(root: TagStruct<'_>, game: GameId) -> Result<Self, AnimationError> {
        let variations = match game {
            GameId::HaloCe => return super::classic::read_graph(root),
            GameId::HaloCeSpeartest => return super::classic::read_speartest_graph(root),
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => Variations::Stored,
            GameId::HaloReach | GameId::CampaignEvolved => Variations::Named,
            GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 => Variations::NamedAndSummed,
        };
        Self::read_packed(root, game, variations)
    }

    /// Halo 2 and later.
    fn read_packed(root: TagStruct<'_>, game: GameId, variations: Variations) -> Result<Self, AnimationError> {
        let top = top_level(&root).ok_or(AnimationError::NotAnAnimationGraph)?;
        let definitions = root.descend(top).ok_or(AnimationError::NotAnAnimationGraph)?;
        let content = root.descend("content");
        let nodes = read_skeleton(root);

        let groups = read_groups(root, game.generation(), None)?;
        let mut sections: Arc<[String]> = Arc::from(Vec::new());
        let mut clips: Vec<GraphClip> = groups.iter().map(|group| read_clip(group, &mut sections)).collect();
        let weights: Vec<f32> = groups.iter().map(|group| group.element.read_real("weight").unwrap_or(0.0)).collect();
        match variations {
            Variations::Stored => {
                let next: Vec<Option<usize>> = groups.iter().map(|group| stored_next(&group.element)).collect();
                for (chain, _) in stored_chains(&next) {
                    link(&mut clips, &chain, &running_sums(&chain, |clip| share(&weights, clip)));
                }
            }
            Variations::Named | Variations::NamedAndSummed => {
                for chain in named_chains(&clips) {
                    let stored: Vec<f32> = chain.iter().filter_map(|&clip| weights.get(clip).copied()).collect();
                    let sums = if variations == Variations::NamedAndSummed && are_running_sums(&stored) {
                        stored
                    } else {
                        running_sums(&chain, |clip| share(&weights, clip))
                    };
                    link(&mut clips, &chain, &sums);
                }
            }
        }

        // The legacy `blend screens` of Reach and later are not used, and the
        // overlay groups count the others.
        let new_screens = definitions.field("NEW blend screens").and_then(|field| field.as_block());
        let blend_screens = match new_screens {
            Some(screens) => {
                clips.iter_mut().for_each(|clip| clip.blend_screen = None);
                elements(&screens, function_screen)
            }
            None => {
                let mut screens = block_of(&definitions, "blend screens", bounds_screen);
                for (index, clip) in clips.iter().enumerate() {
                    let screen = clip.blend_screen.and_then(|screen| screens.get_mut(usize::from(screen)));
                    if let Some(screen) = screen {
                        screen.animation.get_or_insert(AnimationId::own(index));
                    }
                }
                screens
            }
        };

        let function_overlays = block_of(&definitions, "NEW function overlays", |overlay| GraphFunctionOverlay {
            name: overlay.read_string_id("name").unwrap_or_default(),
            animation: AnimationId::of(overlay),
            strict_looping: flag_set(overlay, "flags", "strict looping"),
            frame_ratio: overlay.read_string_id("frame ratio object function").unwrap_or_default(),
            playback_speed: overlay.read_string_id("playback speed object function").unwrap_or_default(),
            blend_weight: overlay.read_string_id("blend weight object function").unwrap_or_default(),
        });
        let node_masks = block_of(&definitions, "node masks", |mask| node_mask(mask, nodes.nodes.len()));
        let overlay_groups = block_of(&definitions, "overlay groups", |group| {
            overlay_group(group, blend_screens.len(), function_overlays.len())
        });

        let block_in_content = |name: &str| {
            content.and_then(|content| content.field(name)).and_then(|field| field.as_block())
        };
        let object_overlays = match variations {
            Variations::Stored => block_in_content("object overlays")
                .map(|overlays| elements(&overlays, object_overlay))
                .unwrap_or_default(),
            // A block of that name is left over there, as `function overlays`;
            // the overlay groups took its place.
            Variations::Named | Variations::NamedAndSummed => Vec::new(),
        };

        let pca_animation = if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
            root.holder_of("pca animation")
                .and_then(|holder| holder.reference("pca animation"))
                .filter(|tag| tag.group == u32::from_be_bytes(*b"pcaa"))
                .map(|tag| Box::from(tag.name))
        } else {
            None
        };
        let bones = definitions.field("skeleton nodes").and_then(|field| field.as_block());
        let mut graph = Self {
            modes: block_in_content("modes").map(|modes| elements(&modes, GraphMode::from_struct)).unwrap_or_default(),
            clips,
            parent: read_parent(&root, top),
            pca_animation,
            inheritance: InheritanceFlags(
                definitions.field("inheritance flags").and_then(|field| field.flag_bits()).unwrap_or(0) as u32,
            ),
            blend_screens,
            suspensions: block_in_content("vehicle suspension")
                .map(|suspensions| elements(&suspensions, suspension))
                .unwrap_or_default(),
            object_overlays,
            function_overlays,
            overlay_groups,
            node_masks,
            ik_sets: block_of(&definitions, "ik sets", ik_set),
            ik_chains: ranked(block_of(&definitions, "ik chains", ik_chain)),
            ik_points: block_of(&definitions, "ik data", |point| GraphIkPoint {
                name: point.read_string_id("name").unwrap_or_default(),
                source_marker: point.read_string_id("source marker").unwrap_or_default(),
                attach_to: point.read_enum_option("attach to").unwrap_or_default(),
                destination_marker: point.read_string_id("destination marker").unwrap_or_default(),
                pole: point.read_point3d("pole marker"),
            }),
            functions: block_of(&definitions, "functions", |function| {
                TagFunction::parse(function.field_path("function/function/data")?.as_data()?).ok()
            }),
            data_driven: flag_set(&definitions, "private flags", "uses data driven animation"),
            left_arm: bones
                .map(|bones| elements(&bones, |node| flag_set(node, "model flags", "left arm member")))
                .unwrap_or_default(),
            root_height: bones
                .and_then(|bones| bones.element(0))
                .and_then(|root| root.read_real("z_pos"))
                .unwrap_or(0.0),
            rest: block_of(&root, "additional node data", |node| {
                let rest = RealOrientation {
                    rotation: node.read_quat("default rotation"),
                    translation: node.read_point3d("default translation"),
                    scale: node.read_real("default scale").unwrap_or(1.0),
                };
                (node.read_string_id("node name").unwrap_or_default(), rest)
            }),
            shared_static: SharedStatic::read(&root),
            nodes,
        };
        let bases: Vec<Option<AnimationId>> = (0..graph.clips.len()).map(|clip| graph.overlay_base(clip)).collect();
        for (clip, base) in graph.clips.iter_mut().zip(bases) {
            clip.overlay_base = base;
        }
        Ok(graph)
    }

    /// The frames of a clip. `bytes`: what `TagStore::read_data` gave for the
    /// clip's [`GraphClip::data`]; an empty slice where it has no place.
    ///
    /// The same functions decode an [`AnimationGroup`](super::AnimationGroup)
    /// and a [`CeAnimation`](super::classic::CeAnimation), so the bits are the
    /// same.
    pub fn decode(&self, clip: usize, bytes: &[u8]) -> Result<AnimationClip, AnimationError> {
        let clip = self.clips.get(clip).ok_or(AnimationError::NoCodecPayload)?;
        let bytes = clip.data.part(bytes);
        let form = match &clip.stored.0 {
            StoredForm::None => return Err(AnimationError::NoCodecPayload),
            StoredForm::Classic(classic) => return classic.decode(clip.movement, bytes),
            StoredForm::Packed(form) => form,
        };
        let sizes = form.sizes();
        let names_shared = sizes.as_ref().is_some_and(|sizes| sizes.get("compressed_static_pose") > 0);
        if names_shared && !self.shared_static.unread.is_empty() {
            return Err(AnimationError::SharedStaticNotRead);
        }
        PackedClip {
            blob: bytes,
            codec_byte: bytes.first().copied(),
            sizes: sizes.as_ref(),
            frame_count: form.frame_count,
            codec_frame_count: form.codec_frame_count,
            movement: clip.movement,
            shared_static: self.shared_static.pool.as_deref(),
        }
        .decode()
    }

    /// One section of a clip's bytes by its `data sizes` name
    /// (`blend_screen_data`, `ik_chain_event_data`), as
    /// [`AnimationGroup::data_section`](super::AnimationGroup::data_section)
    /// gives it. `bytes` as for [`Self::decode`].
    pub fn section<'b>(&self, clip: usize, bytes: &'b [u8], name: &str) -> Option<&'b [u8]> {
        let clip = self.clips.get(clip)?;
        clip.data.part(bytes).get(clip.stored.sizes()?.section(name)?)
    }

    /// The places of the shared rest values that a skim passed over. Read each
    /// and hand it to [`Self::fill_shared_static`] before a clip is decoded.
    /// Empty for a whole tag. A skim can omit the shared Halo 4/H2A pool or
    /// separate `default data` and `frame info` payloads of long Halo CE clips.
    pub fn unread_shared_static(&self) -> &[(SharedStaticPart, TagDataAt)] {
        &self.shared_static.unread
    }

    /// The bytes of one part. The shared pool is little-endian; Halo CE
    /// carries its auxiliary bytes in the form the classic decoder reads.
    pub fn fill_shared_static(&mut self, part: SharedStaticPart, bytes: &[u8]) {
        let real = |row: &[u8], at: usize, missing: f32| f32_at(row, at, Le).unwrap_or(missing);
        match part {
            SharedStaticPart::Rotations => {
                let pool = Arc::make_mut(self.shared_static.pool.get_or_insert_with(Arc::default));
                pool.rotations = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|row| quantized_rotation([0, 2, 4, 6].map(|at| i16_at(row, at, Le).unwrap_or(0))))
                    .collect();
            }
            SharedStaticPart::Translations => {
                let pool = Arc::make_mut(self.shared_static.pool.get_or_insert_with(Arc::default));
                pool.translations = bytes
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .map(|row| RealPoint3d { x: real(row, 0, 0.0), y: real(row, 4, 0.0), z: real(row, 8, 0.0) })
                    .collect();
            }
            SharedStaticPart::Scales => {
                let pool = Arc::make_mut(self.shared_static.pool.get_or_insert_with(Arc::default));
                pool.scales = bytes.as_chunks::<4>().0.iter().map(|row| real(row, 0, 1.0)).collect();
            }
            SharedStaticPart::ClassicDefaults(index) | SharedStaticPart::ClassicMovement(index) => {
                if let Some(StoredForm::Classic(clip)) = self.clips.get_mut(index).map(|clip| &mut clip.stored.0) {
                    if matches!(part, SharedStaticPart::ClassicDefaults(_)) {
                        clip.default_data = Some(bytes.into());
                    } else {
                        clip.frame_info = Some(bytes.into());
                    }
                }
            }
        }
        self.shared_static.unread.retain(|(unread, _)| *unread != part);
    }

    /// The clip whose first frame overlay or replacement `clip` was made over.
    fn overlay_base(&self, clip: usize) -> Option<AnimationId> {
        match self.clips.get(clip)?.kind {
            AnimationType::Base => None,
            AnimationType::Overlay | AnimationType::Replacement => {
                self.overlay_bases(clip).first().map(|&base| AnimationId::own(base))
            }
        }
    }

    /// The clips of this graph that `clip` may have been made over, the most
    /// likely first: those its own mode, class, type and set play for the
    /// states [`base_state_candidates`] gives for its state. None for a clip
    /// without such a name, a damage or a transition clip, and `aim_spine`,
    /// which is made over the rest pose.
    pub(super) fn overlay_bases(&self, clip: usize) -> Vec<usize> {
        let Some(overlay) = self.clips.get(clip) else { return Vec::new() };
        let name = AnimationName::parse(&overlay.name);
        if !name.valid || name.custom || name.state_type != AnimationStateType::Action || name.state == "aim_spine" {
            return Vec::new();
        }
        base_state_candidates(&name.state)
            .iter()
            .filter_map(|state| {
                self.find_action(&name.mode, &name.weapon_class, &name.weapon_type, &name.set, state)?.local()
            })
            .filter(|&base| {
                base != clip
                    && self.clips.get(base).is_some_and(|base| match base.kind {
                        AnimationType::Base => true,
                        AnimationType::Overlay | AnimationType::Replacement => false,
                    })
            })
            .collect()
    }

    /// The clip of an action of this graph alone, each level by its name or
    /// else `any`. The set may be any one that has the action. For the base of
    /// an overlay; what an object plays is looked up in the merged tree.
    fn find_action(
        &self,
        mode: &str,
        weapon_class: &str,
        weapon_type: &str,
        set: &str,
        action: &str,
    ) -> Option<AnimationId> {
        fn named<'g, T>(entries: &'g [T], label: impl Fn(&T) -> &str, name: &str) -> Option<&'g T> {
            entries.iter().find(|entry| label(entry) == name).or_else(|| entries.iter().find(|entry| label(entry) == "any"))
        }
        let mode = named(&self.modes, |mode| mode.label.as_str(), mode)?;
        let class = named(&mode.weapon_classes, |class| class.label.as_str(), weapon_class)?;
        let kind = named(&class.weapon_types, |kind| kind.label.as_str(), weapon_type)?;
        let pick = |set: &GraphSet| set.actions.iter().find(|entry| entry.label == action).map(|entry| entry.animation);
        let in_set = |name: &str| kind.sets.iter().find(|set| set.label == name).and_then(pick);
        in_set(set).or_else(|| in_set("any")).or_else(|| kind.sets.iter().find_map(pick))
    }
}

impl SharedStatic {
    fn read(root: &TagStruct<'_>) -> Self {
        let parts = [
            (SharedStaticPart::Rotations, "rotations"),
            (SharedStaticPart::Translations, "translations"),
            (SharedStaticPart::Scales, "scale"),
        ];
        let unread = parts
            .into_iter()
            .filter_map(|(part, name)| {
                let rows = root.field_path(&format!("{}/{name}", super::SHARED_STATIC))?.as_block()?;
                if rows.is_read() { None } else { Some((part, rows.data_at()?)) }
            })
            .collect();
        Self { pool: super::read_shared_static_pool(root).map(Arc::new), unread }
    }
}

// =============================================================================
// The clips
// =============================================================================

/// A clip of Halo 2 or later, without what depends on the others. `sections`:
/// the names of the last clip's sections, which is nearly always this one's.
fn read_clip(read: &ReadGroup<'_>, sections: &mut Arc<[String]>) -> GraphClip {
    let ReadGroup { group, element, metadata, data } = read;
    let flag = |field: &str, name: &str| flag_set(element, field, name) || flag_set(metadata, field, name);
    // Halo 2 to ODST call them `playback flags`, Reach and later `user flags`.
    let playback = |name: &str| flag("playback flags", name) || flag("user flags", name);
    let has = |block: &str| {
        [element, metadata]
            .into_iter()
            .any(|holder| holder.field(block).and_then(|field| field.as_block()).is_some_and(|block| !block.is_empty()))
    };
    let sizes = group.data_sizes.as_ref().map(|sizes| {
        if !sections.iter().eq(sizes.fields.iter().map(|(name, _)| name)) {
            *sections = sizes.fields.iter().map(|(name, _)| name.clone()).collect();
        }
        (Arc::clone(sections), sizes.fields.iter().map(|(_, size)| *size).collect())
    });
    GraphClip {
        name: group.name.clone().unwrap_or_default(),
        kind: group.kind(),
        movement: group.movement_kind(),
        frame_count: u16::try_from(group.frame_count).unwrap_or(0),
        loop_frame: u16::try_from(group.loop_frame_index).unwrap_or(0),
        world_relative: group.world_relative,
        node_count: group.node_count,
        node_list_checksum: group.node_list_checksum,
        inheritable: !flag("production flags", "do not inherit for player graphs"),
        overlay_base: None,
        next: None,
        weight: 1.0,
        has_events: ["frame events", "sound events", "effect events"].into_iter().any(has),
        object_space_parents: group.object_space_parents.clone(),
        data: ClipData::of(*data),
        blend_screen: optional_index(element, "blend screen"),
        weapon_ik_off: playback("disable weapon ik"),
        weapon_ik_forced: playback("force weapon ik on"),
        ik_sets_off: playback("disable ik sets"),
        ik_chains_off: playback("disable ik chains"),
        ik_events: block_of(metadata, "ik chain events", ik_event),
        stored: StoredClip(StoredForm::Packed(PackedForm {
            frame_count: group.frame_count,
            codec_frame_count: group.codec_frame_count,
            sections: sizes,
        })),
    }
}

/// `next animation` as stored. The newest layout of Halo 2's clips has it
/// without a name: the second of two unnamed block indices.
fn stored_next(element: &TagStruct<'_>) -> Option<usize> {
    let next = match element.read_int_any("next animation") {
        Some(next) => next,
        None => element
            .fields()
            .filter(|field| field.field_type() == TagFieldType::ShortBlockIndex && field.name().is_empty())
            .nth(1)?
            .value()?
            .int_any()?,
    };
    usize::try_from(next).ok()
}

/// The clips joined by `next`, each clip in one chain, and whether the links
/// of the chain came back to one of its own. A chain ends at a clip that is in
/// one already.
pub(super) fn stored_chains(next: &[Option<usize>]) -> Vec<(Vec<usize>, bool)> {
    let mut follows = vec![false; next.len()];
    for (clip, &after) in next.iter().enumerate() {
        if let Some(follows) = after.filter(|&after| after != clip).and_then(|after| follows.get_mut(after)) {
            *follows = true;
        }
    }
    // Those that no other names first: a chain is walked from its head, also
    // where the head comes later in the block.
    let (heads, rest): (Vec<usize>, Vec<usize>) =
        (0..next.len()).partition(|&clip| !follows.get(clip).copied().unwrap_or(false));
    let mut taken = vec![false; next.len()];
    let mut chains = Vec::new();
    for head in heads.into_iter().chain(rest) {
        let mut chain = Vec::new();
        let mut at = Some(head);
        while let Some(clip) = at {
            match taken.get_mut(clip) {
                Some(taken) if !*taken => *taken = true,
                _ => break,
            }
            chain.push(clip);
            at = next.get(clip).copied().flatten();
        }
        if !chain.is_empty() {
            let came_back = at.is_some_and(|at| chain.contains(&at));
            chains.push((chain, came_back));
        }
    }
    chains
}

/// `<name>` of a variation `<name>:var...`.
fn variation_of(name: &str) -> Option<&str> {
    let (stem, variation) = name.rsplit_once(':')?;
    variation.starts_with("var").then_some(stem)
}

/// Each clip `<name>` with every `<name>:var...`, in the order of the block.
/// Many have no `<name>` itself; those chains start at the first variation.
fn named_chains(clips: &[GraphClip]) -> Vec<Vec<usize>> {
    let mut chains: Vec<Vec<usize>> = Vec::new();
    let mut by_name: HashMap<&str, usize> = HashMap::new();
    for (index, clip) in clips.iter().enumerate() {
        if variation_of(&clip.name).is_none() {
            by_name.entry(&clip.name).or_insert(chains.len());
            chains.push(vec![index]);
        }
    }
    for (index, clip) in clips.iter().enumerate() {
        let Some(name) = variation_of(&clip.name) else { continue };
        let chain = *by_name.entry(name).or_insert(chains.len());
        match chains.get_mut(chain) {
            Some(chain) => chain.push(index),
            None => chains.push(vec![index]),
        }
    }
    chains
}

/// A clip's share of the rolls: its weight, but never nothing.
fn share(weights: &[f32], clip: usize) -> f32 {
    weights.get(clip).copied().filter(|weight| weight.is_finite()).unwrap_or(0.0).max(0.0001)
}

/// The running sums of a chain's shares, divided by their total; the last is 1
/// whatever the division gives (Halo 3 `0x1405D4B80`, Reach `0x140594A20`).
pub(super) fn running_sums(chain: &[usize], share: impl Fn(usize) -> f32) -> Vec<f32> {
    let mut sums: Vec<f32> = chain.iter().map(|&clip| share(clip)).collect();
    let total: f32 = sums.iter().sum();
    if total.is_finite() {
        let mut sum = 0.0;
        for weight in &mut sums {
            sum += *weight;
            *weight = sum / total;
        }
    } else {
        // The tag can store finite shares whose sum overflows a float.
        let total: f64 = sums.iter().copied().map(f64::from).sum();
        let mut sum = 0.0;
        for weight in &mut sums {
            sum += f64::from(*weight);
            *weight = (sum / total) as f32;
        }
    }
    if let Some(last) = sums.last_mut() {
        *last = 1.0;
    }
    sums
}

/// Whether stored weights are running sums already: they rise, and the last of
/// several is 1.
fn are_running_sums(weights: &[f32]) -> bool {
    weights.len() > 1
        && weights.last().is_some_and(|last| (last - 1.0).abs() < 0.0001)
        && weights.iter().zip(weights.iter().skip(1)).all(|(before, after)| before < after)
}

/// Put a chain and its weights into its clips.
pub(super) fn link(clips: &mut [GraphClip], chain: &[usize], weights: &[f32]) {
    for (place, (&clip, &weight)) in chain.iter().zip(weights).enumerate() {
        if let Some(clip) = clips.get_mut(clip) {
            clip.next = chain.get(place + 1).map(|&next| AnimationId::own(next));
            clip.weight = weight;
        }
    }
}

fn ik_event(event: &TagStruct<'_>) -> GraphIkEvent {
    // Reach stores signed bytes, -1 for none; Halo 4 unsigned ones, and its
    // sampler takes 0xFF as none (`sample_extended_block_data`, X360
    // 0x83464668).
    let entry = |name: &str| {
        event.read_int_any(name).and_then(|entry| u16::try_from(entry).ok()).filter(|&entry| entry != 0xFF)
    };
    GraphIkEvent {
        chain: event.read_string_id("chain name").unwrap_or_default(),
        kind: event.read_enum_option("chain type").unwrap_or_default(),
        start: node_index(event, "chain start node"),
        effector: node_index(event, "chain effector node"),
        usage: event.read_enum_option("chain usage").unwrap_or_default(),
        marker: event.read_string_id("proxy marker").unwrap_or_default(),
        proxy: event.read_int_any("proxy id").unwrap_or(-1) as i32,
        transform: entry("effector transform data index"),
        weight: entry("effector weight data index"),
        pole: entry("pole point data index"),
    }
}

// =============================================================================
// The slots
// =============================================================================

impl GraphMode {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            label: label(s),
            overlay_group: optional_index(s, "overlay group"),
            ik_set: optional_index(s, "ik set"),
            weapon_classes: block_of(s, "weapon class", GraphWeaponClass::from_struct),
            mode_ik: block_of(s, "mode ik", marker_ik),
        }
    }
}

impl GraphWeaponClass {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            label: label(s),
            overlay_group: optional_index(s, "overlay group"),
            ik_set: optional_index(s, "ik set"),
            weapon_types: block_of(s, "weapon type", GraphWeaponType::from_struct),
            weapon_ik: block_of(s, "weapon ik", marker_ik),
            hand_marker: String::new(),
            grip_marker: String::new(),
        }
    }
}

impl GraphWeaponType {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        let sets = match s.field("sets").and_then(|field| field.as_block()) {
            Some(sets) => elements(&sets, |set| GraphSet::from_struct(set, label(set))),
            // Up to ODST the weapon type itself holds the slots.
            None => vec![GraphSet::from_struct(s, "any".to_owned())],
        };
        Self {
            label: label(s),
            overlay_group: optional_index(s, "overlay group"),
            ik_set: optional_index(s, "ik set"),
            sets,
        }
    }
}

impl GraphSet {
    fn from_struct(s: &TagStruct<'_>, label: String) -> Self {
        // Reach and later say `overlay animations`.
        let overlays = block_of(s, "overlay animations", GraphAction::from_struct);
        Self {
            label,
            overlay_group: optional_index(s, "overlay group"),
            ik_set: optional_index(s, "ik set"),
            actions: block_of(s, "actions", GraphAction::from_struct),
            overlays: if overlays.is_empty() { block_of(s, "overlays", GraphAction::from_struct) } else { overlays },
            damage: block_of(s, "death and damage", GraphDamage::from_struct),
            transitions: block_of(s, "transitions", GraphTransition::from_struct),
        }
    }
}

impl GraphAction {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            label: label(s),
            overlay_group: optional_index(s, "overlay group"),
            ik_set: optional_index(s, "ik set"),
            animation: AnimationId::of(s),
        }
    }
}

impl GraphDamage {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            label: label(s),
            directions: block_of(s, "directions", |direction| block_of(direction, "regions", AnimationId::of)),
        }
    }
}

/// A transition element's or destination's `state name`, on the element
/// (Reach, Halo 4) or in its `state info` struct (Halo 3).
fn transition_state_name(s: &TagStruct<'_>) -> String {
    s.read_string_id("state name")
        .or_else(|| s.field("state info")?.as_struct()?.read_string_id("state name"))
        .unwrap_or_default()
}

impl GraphTransition {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            source_state: transition_state_name(s),
            destinations: block_of(s, "destinations", GraphTransitionDestination::from_struct),
        }
    }
}

impl GraphTransitionDestination {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            mode: s.read_string_id("mode name").or_else(|| s.read_string_id("mode")).unwrap_or_default(),
            state: transition_state_name(s),
            animation: AnimationId::of(s),
        }
    }
}

fn marker_ik(s: &TagStruct<'_>) -> GraphMarkerIk {
    GraphMarkerIk {
        marker: s.read_string_id("marker").unwrap_or_default(),
        attach_to: s.read_string_id("attach to marker").unwrap_or_default(),
    }
}

// =============================================================================
// What is laid over a clip
// =============================================================================

/// The eight fields every game up to ODST describes a screen with.
pub(super) fn screen_bounds(name: String, screen: &TagStruct<'_>) -> GraphBlendScreen {
    let angle = |name: &str| screen.read_real(name).unwrap_or(0.0);
    let count = |name: &str| screen.read_int_any(name).and_then(|count| u16::try_from(count).ok()).unwrap_or(0);
    GraphBlendScreen {
        name,
        yaw: [angle("right yaw per frame"), angle("left yaw per frame")],
        pitch: [angle("down pitch per frame"), angle("up pitch per frame")],
        frames: [
            count("right frame count"),
            count("left frame count"),
            count("down pitch frame count"),
            count("up pitch frame count"),
        ],
        ..GraphBlendScreen::default()
    }
}

/// An element of `blend screens`.
fn bounds_screen(s: &TagStruct<'_>) -> GraphBlendScreen {
    let bounds = s.field("aiming screen").and_then(|field| field.as_struct());
    screen_bounds(label(s), &bounds.unwrap_or(*s))
}

/// An element of `NEW blend screens`.
fn function_screen(s: &TagStruct<'_>) -> GraphBlendScreen {
    let source = |name: &str| -> (String, bool) {
        let Some(field) = s.field(name) else { return Default::default() };
        if field.enum_is("object function") {
            (s.read_string_id(&format!("{name} object function")).unwrap_or_default(), true)
        } else if field.enum_is("none") {
            Default::default()
        } else {
            (s.read_enum_option(name).unwrap_or_default(), false)
        }
    };
    let (yaw, yaw_function) = source("yaw source");
    let (pitch, pitch_function) = source("pitch source");
    let (weight, weight_function) = source("weight source");
    let animation = AnimationId::of(s);
    GraphBlendScreen {
        name: s.read_string_id("name").unwrap_or_default(),
        yaw: [0.0; 2],
        pitch: [0.0; 2],
        frames: [0; 4],
        data: BlendScreenAxes::Functions { yaw, pitch, weight, value: s.read_real("weight").unwrap_or(0.0) },
        animation: (animation.index >= 0).then_some(animation),
        piecewise: flag_set(s, "flags", "attempt piece-wise blending"),
        weapon_down_only: flag_set(s, "flags", "active only when weapon down"),
        parent_adjustment: flag_set(s, "flags", "allow parent adjustment"),
        interpolation_rate: s.read_real("interpolation rate").unwrap_or(0.0),
        weight_function: optional_index(s, "weight function"),
        by_function: [yaw_function, pitch_function, weight_function],
    }
}

fn suspension(s: &TagStruct<'_>) -> GraphSuspension {
    GraphSuspension {
        label: label(s),
        animation: AnimationId::of(s),
        function: s.read_string_id("function name").unwrap_or_default(),
        marker: s.read_string_id("marker name").unwrap_or_default(),
        contact_marker: s.read_string_id("contact marker name").unwrap_or_default(),
        mass_point_offset: s.read_real("mass point offset").unwrap_or(0.0),
        full_extension: s.read_real("full extension ground_depth").unwrap_or(0.0),
        full_compression: s.read_real("full compression ground_depth").unwrap_or(0.0),
    }
}

fn object_overlay(s: &TagStruct<'_>) -> GraphObjectOverlay {
    let function = s.read_string_id("function").unwrap_or_default();
    overlay_by(s, label(s), AnimationId::of(s), function)
}

/// An object overlay by its `function controls`.
pub(super) fn overlay_by(
    s: &TagStruct<'_>,
    label: String,
    animation: AnimationId,
    function: String,
) -> GraphObjectOverlay {
    let scales = s.field("function controls").is_some_and(|field| field.enum_is("scale"));
    GraphObjectOverlay {
        label,
        animation,
        by_frame: !scales,
        weight_function: if scales { function.clone() } else { String::new() },
        function,
    }
}

/// `nodes` flags, those that the mask lists false.
fn node_mask(mask: &TagStruct<'_>, nodes: usize) -> Arc<[bool]> {
    let mut moved = vec![true; nodes];
    for listed in block_of(mask, "nodes", |entry| optional_index(entry, "node")).into_iter().flatten() {
        if let Some(moved) = moved.get_mut(usize::from(listed)) {
            *moved = false;
        }
    }
    moved.into()
}

fn overlay_group(group: &TagStruct<'_>, screens: usize, functions: usize) -> GraphOverlayGroup {
    let item = |item: &TagStruct<'_>, name: &str, count: usize| {
        if flag_set(item, "flags", "disable") {
            return None;
        }
        optional_index(item, name).filter(|&index| usize::from(index) < count)
    };
    GraphOverlayGroup {
        name: group.read_string_id("name").unwrap_or_default(),
        screens: block_of(group, "blend screens", |entry| {
            Some((item(entry, "blend screen", screens)?, optional_index(entry, "node mask")))
        })
        .into_iter()
        .flatten()
        .collect(),
        functions: block_of(group, "function overlays", |entry| item(entry, "function overlay", functions))
            .into_iter()
            .flatten()
            .collect(),
    }
}

fn ik_set(set: &TagStruct<'_>) -> GraphIkSet {
    let points = block_of(set, "ik points", |point| {
        let flags = point.field("flags").and_then(|field| field.flag_bits()).unwrap_or(0) as u16;
        Some((optional_index(point, "ik point")?, flags))
    });
    GraphIkSet {
        name: set.read_string_id("name").unwrap_or_default(),
        points: points.into_iter().flatten().collect(),
    }
}

fn ik_chain(chain: &TagStruct<'_>) -> GraphIkChain {
    GraphIkChain {
        name: chain.read_string_id("name").unwrap_or_default(),
        kind: chain.read_enum_option("type").unwrap_or_default(),
        start: node_index(chain, "start node"),
        effector: node_index(chain, "effector node"),
        rank: 0,
        antecedents: chain.read_int_any("antecedents").unwrap_or(0) as u16,
    }
}

/// Rank the chains by their start nodes, as `post_process_ik_chains` does.
fn ranked(mut chains: Vec<GraphIkChain>) -> Vec<GraphIkChain> {
    let mut order: Vec<usize> = (0..chains.len()).collect();
    // One without a start node (-1) comes first.
    order.sort_by_key(|&chain| chains.get(chain).map(|chain| chain.start as i16));
    for (rank, chain) in order.into_iter().enumerate() {
        if let Some(chain) = chains.get_mut(chain) {
            chain.rank = rank as u16;
        }
    }
    chains
}

// =============================================================================
// Helpers
// =============================================================================

/// The bones of a graph: `skeleton nodes` of its definitions, or Halo CE's
/// `nodes`, whose names are strings. Empty where there is no such block.
pub(super) fn read_skeleton(root: TagStruct<'_>) -> Skeleton {
    let nodes = TOP_LEVEL_NAMES
        .iter()
        .find_map(|top| root.field_path(&format!("{top}/skeleton nodes"))?.as_block())
        .or_else(|| root.field("nodes")?.as_block());
    let node = |node: &TagStruct<'_>| SkeletonNode {
        name: node.read_string_id("name").or_else(|| node.read_string("name")).unwrap_or_default(),
        first_child: node.read_block_index("first child node index"),
        next_sibling: node.read_block_index("next sibling node index"),
        parent: node.read_block_index("parent node index"),
    };
    Skeleton { nodes: nodes.map(|nodes| elements(&nodes, node)).unwrap_or_default() }
}

fn label(s: &TagStruct<'_>) -> String {
    s.read_string_id("label").unwrap_or_default()
}

/// A block index, `None` for none.
pub(super) fn optional_index(s: &TagStruct<'_>, name: &str) -> Option<u16> {
    u16::try_from(s.read_block_index(name)).ok()
}

/// A node, 0xFFFF for none.
fn node_index(s: &TagStruct<'_>, name: &str) -> u16 {
    optional_index(s, name).unwrap_or(u16::MAX)
}

/// The elements of a block, each read by `read`.
fn elements<T>(block: &TagBlock<'_>, read: impl Fn(&TagStruct<'_>) -> T) -> Vec<T> {
    block.iter().map(|element| read(&element)).collect()
}

/// The elements of the block `name` of `s`; none where there is no such block.
pub(super) fn block_of<T>(s: &TagStruct<'_>, name: &str, read: impl Fn(&TagStruct<'_>) -> T) -> Vec<T> {
    s.field(name).and_then(|field| field.as_block()).map(|block| elements(&block, read)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::single_tag_file::TagFile;
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::tag_files::tag_groups::TagStructMut;
    use crate::tag_writer::{string_id, try_set, try_set_flags};

    #[test]
    fn a_missing_animation_reads_as_none_bound_not_animation_zero() {
        let none = AnimationId::default();
        assert_eq!((none.graph, none.index), (-1, -1));
        assert_eq!(none.local(), None);
        assert_eq!(GraphAction::default().animation, none);
    }

    /// Add one element to each block named in `path` under `el`, nested, and
    /// hand the innermost to `leaf`.
    fn nest(mut el: TagStructMut<'_>, path: &[&str], leaf: &dyn Fn(TagStructMut<'_>)) {
        match path.split_first() {
            None => leaf(el),
            Some((name, rest)) => {
                let mut field = el.field_path_mut(name).unwrap();
                let mut block = field.as_block_mut().unwrap();
                let i = block.add_element();
                nest(block.element_mut(i).unwrap(), rest, leaf);
            }
        }
    }

    fn empty_graph(game: GameId) -> TagFile {
        TagFile::new(crate::test_kits::definition(&format!("{}/model_animation_graph.json", game.as_str()))).unwrap()
    }

    /// A graph with one transition, `idle` to `combat` `run`, under the
    /// blocks `path` names below `content/modes`.
    fn graph_with_transition(game: GameId, path: &[&str]) -> ModelAnimationGraph {
        let mut tag = empty_graph(game);
        nest(tag.root_mut(), path, &|mut transition: TagStructMut<'_>| {
            // Halo 3 keeps the state in `state info`; Reach on the element.
            let state = |el: &mut TagStructMut<'_>, name: &str| {
                if el.field_path_mut("state info/state name").is_some() {
                    el.field_path_mut("state info/state name").unwrap().set(string_id(name)).unwrap();
                } else {
                    el.field_mut("state name").unwrap().set(string_id(name)).unwrap();
                }
            };
            state(&mut transition, "idle");
            nest(transition, &["destinations"], &|mut destination: TagStructMut<'_>| {
                let mode = if destination.field_mut("mode name").is_some() { "mode name" } else { "mode" };
                destination.field_mut(mode).unwrap().set(string_id("combat")).unwrap();
                state(&mut destination, "run");
            });
        });
        ModelAnimationGraph::read(tag.root(), game).unwrap()
    }

    /// A transition reads its source state and each destination's mode and
    /// state from where each game keeps them, not from fields the
    /// transition element does not have.
    #[test]
    fn a_transition_reads_its_source_and_destinations_in_every_layout() {
        // Halo 3's weapon type holds the transitions its one implicit set
        // reads; Reach's sit in an explicit set.
        for (game, path) in [
            (GameId::Halo3, &["content/modes", "weapon class", "weapon type", "transitions"][..]),
            (GameId::HaloReach, &["content/modes", "weapon class", "weapon type", "sets", "transitions"][..]),
        ] {
            let graph = graph_with_transition(game, path);
            let transition = &graph.modes[0].weapon_classes[0].weapon_types[0].sets[0].transitions[0];
            assert_eq!(transition.source_state, "idle", "{game}");
            assert_eq!(transition.destinations.len(), 1, "{game}");
            assert_eq!(transition.destinations[0].mode, "combat", "{game}");
            assert_eq!(transition.destinations[0].state, "run", "{game}");
        }
    }

    /// Whose nodes an object-space entry moves is the game's rule, and the
    /// flags field has another name in each.
    #[test]
    fn an_object_space_entry_has_the_rule_of_its_game() {
        let rule = |game: GameId, clip: &[&str], flags: &'static str, set: &'static [&'static str]| {
            let mut tag = empty_graph(game);
            nest(tag.root_mut(), clip, &|mut entry: TagStructMut<'_>| {
                assert!(try_set_flags(&mut entry, flags, set));
            });
            let graph = ModelAnimationGraph::read(tag.root(), game).unwrap();
            graph.clips[0].object_space_parents[0].rule
        };
        let old = ["definitions/animations", "object-space parent nodes"];
        let new = ["definitions/animations", "shared animation data", "object-space parent nodes"];
        let turned = OrientationComponents { rotation: true, translation: false, scale: false };
        assert_eq!(
            rule(GameId::Halo3, &old, "component flags", &["rotation"]),
            ObjectSpaceRule::Children(turned)
        );
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(
                rule(game, &new, "flags", &["rotation"]),
                ObjectSpaceRule::Node { components: turned, motion_root: false },
                "{game}"
            );
            assert_eq!(
                rule(game, &new, "flags", &["rotation", "motion root"]),
                ObjectSpaceRule::Node { components: turned, motion_root: true },
                "{game}"
            );
        }
    }

    /// The items of an overlay group that are off are not in the form, and one
    /// that names no overlay is not either.
    #[test]
    fn an_overlay_group_leaves_out_what_is_off() {
        let mut tag = empty_graph(GameId::Halo4);
        for _ in 0..3 {
            nest(tag.root_mut(), &["definitions/NEW function overlays"], &|_: TagStructMut<'_>| {});
        }
        nest(tag.root_mut(), &["definitions/overlay groups"], &|mut group: TagStructMut<'_>| {
            let mut field = group.field_mut("function overlays").unwrap();
            let mut items = field.as_block_mut().unwrap();
            for (overlay, off) in [(2, false), (1, true), (0, false), (7, false)] {
                let i = items.add_element();
                let mut item = items.element_mut(i).unwrap();
                assert!(try_set(&mut item, "function overlay", TagFieldData::ShortBlockIndex(overlay)));
                if off {
                    assert!(try_set_flags(&mut item, "flags", &["disable"]));
                }
            }
        });
        let graph = ModelAnimationGraph::read(tag.root(), GameId::Halo4).unwrap();
        assert_eq!(graph.overlay_groups[0].functions, [2, 0]);
    }

    fn named(names: &[&str]) -> Vec<GraphClip> {
        names.iter().map(|name| GraphClip { name: (*name).to_owned(), ..GraphClip::default() }).collect()
    }

    /// A chain by name starts at the clip without a variation, wherever it is
    /// in the block, or at the first variation where there is none.
    #[test]
    fn variations_are_chained_by_name() {
        let clips = named(&["a:idle:var1", "a:run", "a:idle", "b:idle:var2", "a:idle:var2", "b:idle:var1"]);
        let mut chains = named_chains(&clips);
        chains.sort();
        assert_eq!(chains, [vec![1], vec![2, 0, 4], vec![3, 5]]);
    }

    /// Stored links are followed from the head, also where it is not the first
    /// of its chain in the block, and links that come back end.
    #[test]
    fn stored_links_are_followed_from_the_head() {
        let chains = stored_chains(&[None, Some(0), Some(1), Some(4), Some(3), Some(99)]);
        assert_eq!(chains, [(vec![2, 1, 0], false), (vec![5], false), (vec![3, 4], true)]);
    }

    /// Weights are running sums of the shares and end at 1; no share is
    /// nothing, so that equal tiny ones are equal chances.
    #[test]
    fn weights_are_running_sums() {
        let mut clips = named(&["idle", "idle:var1", "idle:var2"]);
        let chain = [0, 1, 2];
        let stored = [0.0001, 0.0, 0.0001];
        link(&mut clips, &chain, &running_sums(&chain, |clip| share(&stored, clip)));
        let weights: Vec<f32> = clips.iter().map(|clip| clip.weight).collect();
        assert!((weights[0] - 1.0 / 3.0).abs() < 1e-6 && (weights[1] - 2.0 / 3.0).abs() < 1e-6, "{weights:?}");
        assert_eq!(weights[2], 1.0);
        assert_eq!(clips[0].next, Some(AnimationId { graph: -1, index: 1 }));
        assert_eq!(clips[2].next, None);
        assert!(are_running_sums(&[0.2, 0.4, 0.6, 0.8, 1.0]));
        assert!(!are_running_sums(&[0.3, 0.1, 0.6]) && !are_running_sums(&[1.0]) && !are_running_sums(&stored));
    }

    /// A clip decoded by its place gives what the group that holds the tag
    /// gives. Needs the kits.
    #[test]
    fn a_clip_decodes_the_same_with_and_without_its_tag() {
        for (game, path) in [
            (GameId::Halo3, "objects/vehicles/pelican/pelican.model_animation_graph"),
            (GameId::HaloReach, "objects/vehicles/covenant/tuning_fork/tuning_fork.model_animation_graph"),
            (GameId::Halo4, "objects/vehicles/remote_vehicles/rv_cruise_missile.model_animation_graph"),
        ] {
            let Some(tags) = crate::test_kits::game_kit_tags(game) else { continue };
            let tag = TagFile::read(tags.join(path)).unwrap();
            let groups = super::super::Animation::new(&tag).unwrap();
            let graph = ModelAnimationGraph::read(tag.root(), game).unwrap();
            assert_eq!(graph.clips.len(), groups.len(), "{game}");
            for group in groups.iter() {
                let with = format!("{:?}", group.decode());
                let without = format!("{:?}", graph.decode(group.index, group.blob));
                assert!(with == without, "{game}: {:?}", group.name);
            }
        }
    }
}
