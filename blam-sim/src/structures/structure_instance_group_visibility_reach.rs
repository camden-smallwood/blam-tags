//! Reach's instanced-geometry collection: which instances a visible
//! cluster's view volumes reach, and in which order, through the BSP's
//! instance-group MOPPs (Reach MCC Sapien, read with Hex-Rays and from the
//! disassembly; names as renamed there).
//!
//! # The data
//!
//! A `scenario_structure_bsp` keeps two levels of Havok MOPP code: per
//! cluster (`clusters[c].instance imposter cluster mopp index` into `cluster
//! to instance group mopps`) over the cluster's instance groups, and per
//! instance group (`instance group to instance mopps[g]`) over its members.
//! A cluster MOPP's terminals index the cluster's `cluster to instance group
//! spheres[c].instance group indices` when the cluster's flag `optimized
//! mopp` is set, else they are group indices; a group MOPP's terminals index
//! the group's `instance indices` when the group's `optimized mopp` flag
//! (bit 3) is set, else they are instance indices.
//!
//! # The walk (`s_visibility_structure_collector`, Sapien `0x140A553A0`)
//!
//! For each visible cluster in the region's order, if the BSP has `has
//! instance groups` and the cluster a MOPP: for each of the cluster's
//! volumes in order, its first [`COLLECTOR_PLANE_COUNT`] planes (outward,
//! `n·x − d`) query the
//! cluster's MOPP ([`mopp_query_planes`]). The query's lists are not cleared
//! between volumes; after each volume they are read from the start again
//! (`collect_cluster_instanced_geometry_from_projections` `0x140A55770`):
//!
//! 1. the groups wholly inside (optimized: ranges of the cluster's list)
//!    are added inline: a group already seen this frame is skipped; a group
//!    whose flags meet the mask is not drawn; one farther than
//!    `maximum imposter distance · s + minimum centrifugal distance` from
//!    the camera, in a BSP with an `instance imposters` tag, draws its
//!    imposter; otherwise each member in stored order
//!    (`sub_140A54EA0`); then the group is marked seen;
//! 2. the groups partly inside (optimized: looked up through the cluster's
//!    list) through `sub_140A56100`: skipped if seen or masked; imposter-far
//!    as above (and then marked seen); otherwise the group's own MOPP is
//!    queried with the same planes and its wholly-inside members, then its
//!    partly-inside members, are added. The group is not marked seen;
//! 3. optimized clusters only: the partial list's raw values again through
//!    `sub_140A56100`, as group indices. The optimized path falls through
//!    into the flag-clear path's loop (`0x140A55DBF`); that is the game's
//!    behaviour and is kept.
//!
//! An instance is added once a frame per BSP (`sub_140A56A40`'s marker):
//! the first add wins. The flags mask is 4 (`is decorator type`) when the
//! performance throttle sets `disable decorator type instances`, else 0
//! (`0x140A564E0`); `s` is the throttle's `structure instance lod modifier`
//! over the view's collection LOD.
//!
//! # The MOPP query (`sub_1415AFA90` / `sub_1415AF790`)
//!
//! The planes are moved to the code's offset; the root box is
//! `[0, 2^24 / scale]³`, the state (terminal offset 0, offsets 0, shift 16).
//! The virtual machines (`sub_1415B0BF0` ranges, `sub_1415AFF80` flat) are
//! ported opcode for opcode in [`Vm`]. At a split both children are tested
//! (the high child B first, then A): a child outside is dropped, a child
//! wholly inside is emitted at once to the "whole" list (B before A; the
//! flat machine lists its terminals A-side first, `sub_1415C2720`; the range
//! machine its first and last terminals, `sub_1415C2B60` and
//! `sub_1415C2F40`), and a child partly inside is walked, B before A.
//! Terminals reached by the walk go to the "partial" list.

use blam_tags::{TagFile, TagStruct};

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::{field_index, first_int, tag_ref_field};
use crate::tag_files::TagProvider;

/// One Havok MOPP code as a Reach tag stores it (`mopp_code_definition_block`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MoppCode {
    /// `v.ijk`: the code's origin.
    pub offset: [f32; 3],
    /// `v.w`: code units per world unit.
    pub scale: f32,
    pub data: Vec<u8>,
}

impl MoppCode {
    /// Read from a `mopp_code_definition_block` element.
    pub fn read(element: &TagStruct<'_>) -> Self {
        let data = element
            .field("mopp data block")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().filter_map(|e| e.raw().first().copied()).collect())
            .unwrap_or_default();
        MoppCode {
            offset: [element.read_real("v.i").unwrap_or(0.0), element.read_real("v.j").unwrap_or(0.0), element.read_real("v.k").unwrap_or(0.0)],
            scale: element.read_real("v.w").unwrap_or(0.0),
            data,
        }
    }
}

/// Which virtual machine a query runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoppVariant {
    /// `sub_1415AFF80`: wholly-inside subtrees list every terminal.
    Flat,
    /// `sub_1415B0BF0`: wholly-inside subtrees give their first and last
    /// terminal (an `optimized mopp`).
    Ranges,
}

/// What a query found, appended to (the game's lists are not cleared
/// between a cluster's volumes).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MoppHits {
    /// [`MoppVariant::Flat`]: terminals of wholly-inside subtrees.
    pub whole: Vec<u32>,
    /// [`MoppVariant::Ranges`]: first and last terminal of each
    /// wholly-inside subtree.
    pub ranges: Vec<[u32; 2]>,
    /// Terminals the walk reached in partly-inside subtrees.
    pub partial: Vec<u32>,
}

/// Why a query stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoppError {
    /// An opcode the machine does not know ("Unknown command - This mopp
    /// data has been corrupted").
    UnknownCommand { at: usize, opcode: u8 },
    /// The code ran past its end.
    Truncated { at: usize },
    /// Deeper than any real code nests.
    TooDeep,
}

/// The machine's state (`[rsi]`): terminal offset, per-axis offsets, shift.
#[derive(Debug, Clone, Copy)]
struct State {
    terminal_offset: u32,
    offsets: [i32; 3],
    shift: u32,
}

impl State {
    const ROOT: State = State { terminal_offset: 0, offsets: [0; 3], shift: 16 };
}

/// An axis-aligned box in code space relative to the offset (world units).
#[derive(Debug, Clone, Copy)]
struct Box3 {
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Outside,
    Inside,
    Partial,
}

const MAXIMUM_DEPTH: usize = 256;

struct Vm<'a> {
    data: &'a [u8],
    /// `1 / scale`.
    inverse_scale: f32,
    /// Per plane: `n`, `|n|` and `2 (n·offset − d)`.
    planes: Vec<([f32; 3], [f32; 3], f32)>,
    variant: MoppVariant,
}

impl Vm<'_> {
    fn byte(&self, at: usize) -> Result<u8, MoppError> {
        self.data.get(at).copied().ok_or(MoppError::Truncated { at })
    }

    fn be(&self, at: usize, n: usize) -> Result<u32, MoppError> {
        (0..n).try_fold(0u32, |v, k| Ok((v << 8) | u32::from(self.byte(at + k)?)))
    }

    /// `((v << shift) + offset[axis]) / scale`.
    fn quantized(&self, state: &State, axis: usize, v: u32) -> f32 {
        let raw = (v << (state.shift & 31)).wrapping_add(state.offsets[axis] as u32) as i32;
        raw as f32 * self.inverse_scale
    }

    /// The box against every plane (the SIMD test, doubled values).
    fn classify(&self, b: &Box3) -> Side {
        let sum: [f32; 3] = std::array::from_fn(|k| b.max[k] + b.min[k]);
        let size: [f32; 3] = std::array::from_fn(|k| b.max[k] - b.min[k]);
        let mut inside = true;
        // `!(x < 0)` on purpose: a NaN distance counts as outside, as the
        // game's compare does.
        #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "a NaN distance falls outside, as in the game")]
        for (n, abs, w) in &self.planes {
            let extent = abs[0] * size[0] + abs[1] * size[1] + abs[2] * size[2];
            let distance = (n[1] * sum[1] + n[0] * sum[0]) + (n[2] * sum[2] + w);
            if !(distance - extent < 0.0) {
                return Side::Outside;
            }
            if !(distance + extent < 0.0) {
                inside = false;
            }
        }
        if inside { Side::Inside } else { Side::Partial }
    }

    /// Bounds opcodes (38–43) at `at` folded into `b`; the code after them.
    fn fold_bounds(&self, state: &State, mut at: usize, b: &mut Box3) -> Result<usize, MoppError> {
        loop {
            let op = self.byte(at)?;
            match op {
                38..=40 => {
                    let axis = usize::from(op - 38);
                    b.min[axis] = self.quantized(state, axis, u32::from(self.byte(at + 1)?));
                    b.max[axis] = self.quantized(state, axis, u32::from(self.byte(at + 2)?));
                    at += 3;
                }
                41..=43 => {
                    let axis = usize::from(op - 41);
                    b.min[axis] = self.be(at + 1, 3)? as i32 as f32 * self.inverse_scale;
                    b.max[axis] = self.be(at + 4, 3)? as i32 as f32 * self.inverse_scale;
                    at += 7;
                }
                _ => return Ok(at),
            }
        }
    }

    /// A wholly-inside subtree at `at` (`sub_1415C2720`, `sub_1415C2B60`,
    /// `sub_1415C2F40`).
    fn emit_whole(&self, state: State, at: usize, hits: &mut MoppHits) -> Result<(), MoppError> {
        match self.variant {
            MoppVariant::Flat => self.all_terminals(state, at, &mut hits.whole, 0),
            MoppVariant::Ranges => {
                let first = self.edge_terminal(state, at, false)?;
                let last = self.edge_terminal(state, at, true)?;
                hits.ranges.push([first, last]);
                Ok(())
            }
        }
    }

    /// Terminal-offset opcodes 9–11 and properties 96–107: the new state
    /// and length, or `None` for another opcode.
    fn offset_opcode(&self, state: &State, at: usize, op: u8) -> Result<Option<(State, usize)>, MoppError> {
        let mut next = *state;
        let len = match op {
            9 => {
                next.terminal_offset = next.terminal_offset.wrapping_add(u32::from(self.byte(at + 1)?));
                2
            }
            10 => {
                next.terminal_offset = next.terminal_offset.wrapping_add(self.be(at + 1, 2)?);
                3
            }
            11 => {
                next.terminal_offset = self.be(at + 1, 4)?;
                5
            }
            96..=99 => 2,
            100..=103 => 3,
            104..=107 => 5,
            _ => return Ok(None),
        };
        Ok(Some((next, len)))
    }

    /// A terminal opcode's id (48–83), the state's offset added.
    fn terminal(&self, state: &State, at: usize, op: u8) -> Result<Option<u32>, MoppError> {
        let id = match op {
            48..=79 => u32::from(op - 48),
            80 => u32::from(self.byte(at + 1)?),
            81 => self.be(at + 1, 2)?,
            82 => self.be(at + 1, 3)?,
            83 => self.be(at + 1, 4)?,
            _ => return Ok(None),
        };
        Ok(Some(id.wrapping_add(state.terminal_offset)))
    }

    /// Every terminal under `at`, the A side first (`sub_1415C2720`).
    fn all_terminals(&self, mut state: State, mut at: usize, out: &mut Vec<u32>, depth: usize) -> Result<(), MoppError> {
        if depth > MAXIMUM_DEPTH {
            return Err(MoppError::TooDeep);
        }
        loop {
            let op = self.byte(at)?;
            if let Some(id) = self.terminal(&state, at, op)? {
                out.push(id);
                return Ok(());
            }
            if let Some((next, len)) = self.offset_opcode(&state, at, op)? {
                state = next;
                at += len;
                continue;
            }
            match op {
                0 => return Ok(()),
                1..=4 => at += 4,
                5 => at += 2 + usize::from(self.byte(at + 1)?),
                6 => at += 3 + self.be(at + 1, 2)? as usize,
                7 => at += 4 + self.be(at + 1, 3)? as usize,
                16..=28 => {
                    let b = usize::from(self.byte(at + 3)?);
                    self.all_terminals(state, at + 4, out, depth + 1)?;
                    at += 4 + b;
                }
                32..=34 => {
                    let b = usize::from(self.byte(at + 2)?);
                    self.all_terminals(state, at + 3, out, depth + 1)?;
                    at += 3 + b;
                }
                35..=37 => {
                    let a = self.be(at + 3, 2)? as usize;
                    let b = self.be(at + 5, 2)? as usize;
                    self.all_terminals(state, at + 7 + a, out, depth + 1)?;
                    at += 7 + b;
                }
                38..=40 => at += 3,
                41..=43 => at += 7,
                _ => return Err(MoppError::UnknownCommand { at, opcode: op }),
            }
        }
    }

    /// The first (A-most, `sub_1415C2B60`) or last (B-most,
    /// `sub_1415C2F40`) terminal under `at`.
    fn edge_terminal(&self, mut state: State, mut at: usize, last: bool) -> Result<u32, MoppError> {
        for _ in 0..self.data.len() + 1 {
            let op = self.byte(at)?;
            if let Some(id) = self.terminal(&state, at, op)? {
                return Ok(id);
            }
            if let Some((next, len)) = self.offset_opcode(&state, at, op)? {
                state = next;
                at += len;
                continue;
            }
            at = match op {
                1..=4 => at + 4,
                5 => at + 2 + usize::from(self.byte(at + 1)?),
                6 => at + 3 + self.be(at + 1, 2)? as usize,
                7 => at + 4 + self.be(at + 1, 3)? as usize,
                16..=28 if last => at + 4 + usize::from(self.byte(at + 3)?),
                16..=28 => at + 4,
                32..=34 if last => at + 3 + usize::from(self.byte(at + 2)?),
                32..=34 => at + 3,
                35..=37 if last => at + 7 + self.be(at + 5, 2)? as usize,
                35..=37 => at + 7 + self.be(at + 3, 2)? as usize,
                38..=40 => at + 3,
                41..=43 => at + 7,
                _ => return Err(MoppError::UnknownCommand { at, opcode: op }),
            };
        }
        Err(MoppError::Truncated { at })
    }

    /// The walk from `at` inside `bounds` (`sub_1415AFF80` /
    /// `sub_1415B0BF0`).
    fn walk(&self, mut state: State, mut at: usize, mut bounds: Box3, hits: &mut MoppHits, depth: usize) -> Result<(), MoppError> {
        if depth > MAXIMUM_DEPTH {
            return Err(MoppError::TooDeep);
        }
        loop {
            let op = self.byte(at)?;
            if let Some(id) = self.terminal(&state, at, op)? {
                hits.partial.push(id);
                return Ok(());
            }
            if let Some((next, len)) = self.offset_opcode(&state, at, op)? {
                state = next;
                at += len;
                continue;
            }
            match op {
                0 => return Ok(()),
                1..=4 => {
                    let mut next = state;
                    for axis in 0..3 {
                        let v = u32::from(self.byte(at + 1 + axis)?);
                        next.offsets[axis] = (v << (state.shift & 31)).wrapping_add(state.offsets[axis] as u32) as i32;
                    }
                    next.shift = state.shift.wrapping_sub(u32::from(op));
                    state = next;
                    at += 4;
                }
                5 => at += 2 + usize::from(self.byte(at + 1)?),
                6 => at += 3 + self.be(at + 1, 2)? as usize,
                7 => at += 4 + self.be(at + 1, 3)? as usize,
                19..=28 => {
                    // Both sides, untested: the first in a call of its own.
                    let b = usize::from(self.byte(at + 3)?);
                    self.walk(state, at + 4, bounds, hits, depth + 1)?;
                    at += 4 + b;
                }
                16..=18 | 32..=37 => {
                    let (axis, a_max, b_min, base, a_off, b_off) = match op {
                        16..=18 => {
                            let axis = usize::from(op - 16);
                            let a_max = self.quantized(&state, axis, u32::from(self.byte(at + 1)?));
                            let b_min = self.quantized(&state, axis, u32::from(self.byte(at + 2)?));
                            (axis, a_max, b_min, at + 4, 0, usize::from(self.byte(at + 3)?))
                        }
                        32..=34 => {
                            let axis = usize::from(op - 32);
                            let v = u32::from(self.byte(at + 1)?);
                            let b_min = self.quantized(&state, axis, v);
                            let a_max = self.quantized(&state, axis, v + 1);
                            (axis, a_max, b_min, at + 3, 0, usize::from(self.byte(at + 2)?))
                        }
                        _ => {
                            let axis = usize::from(op - 35);
                            let a_max = self.quantized(&state, axis, u32::from(self.byte(at + 1)?));
                            let b_min = self.quantized(&state, axis, u32::from(self.byte(at + 2)?));
                            (axis, a_max, b_min, at + 7, self.be(at + 3, 2)? as usize, self.be(at + 5, 2)? as usize)
                        }
                    };
                    let mut a_box = bounds;
                    a_box.max[axis] = a_max;
                    let mut b_box = bounds;
                    b_box.min[axis] = b_min;
                    let a_at = self.fold_bounds(&state, base + a_off, &mut a_box)?;
                    let b_at = self.fold_bounds(&state, base + b_off, &mut b_box)?;
                    let b_side = self.classify(&b_box);
                    if b_side == Side::Inside {
                        self.emit_whole(state, b_at, hits)?;
                    }
                    let a_side = self.classify(&a_box);
                    if a_side == Side::Inside {
                        self.emit_whole(state, a_at, hits)?;
                    }
                    match (b_side == Side::Partial, a_side == Side::Partial) {
                        (true, true) => {
                            self.walk(state, b_at, b_box, hits, depth + 1)?;
                            at = a_at;
                            bounds = a_box;
                        }
                        (true, false) => {
                            at = b_at;
                            bounds = b_box;
                        }
                        (false, true) => {
                            at = a_at;
                            bounds = a_box;
                        }
                        (false, false) => return Ok(()),
                    }
                }
                38..=43 => {
                    at = self.fold_bounds(&state, at, &mut bounds)?;
                    match self.classify(&bounds) {
                        Side::Outside => return Ok(()),
                        Side::Inside => return self.emit_whole(state, at, hits),
                        Side::Partial => {}
                    }
                }
                _ => return Err(MoppError::UnknownCommand { at, opcode: op }),
            }
        }
    }
}

/// Query `code` with `planes` (outward, `n·x − d`), appending to `hits`
/// (`sub_1415AFA90` with [`MoppVariant::Ranges`], `sub_1415AF790` with
/// [`MoppVariant::Flat`]).
pub fn mopp_query_planes(code: &MoppCode, planes: &[[f32; 4]], variant: MoppVariant, hits: &mut MoppHits) -> Result<(), MoppError> {
    if code.data.is_empty() || code.scale == 0.0 {
        return Ok(());
    }
    let o = code.offset;
    let vm = Vm {
        data: &code.data,
        inverse_scale: 1.0 / code.scale,
        planes: planes
            .iter()
            .map(|p| {
                let n = [p[0], p[1], p[2]];
                let w = ((n[1] * o[1] + n[0] * o[0]) + n[2] * o[2]) + -p[3];
                (n, n.map(f32::abs), w + w)
            })
            .collect(),
        variant,
    };
    let extent = vm.inverse_scale * 16_777_216.0;
    vm.walk(State::ROOT, 0, Box3 { min: [0.0; 3], max: [extent; 3] }, hits, 0)
}

/// One `instance group to instance spheres` element as the collector reads
/// it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GroupRecord {
    pub center: [f32; 3],
    pub radius: f32,
    /// `structure_instance_group_flags`: 1 card imposters, 2 poly
    /// imposters, 4 decorator type, 8 optimized mopp.
    pub flags: u16,
    pub maximum_imposter_distance: f32,
    pub minimum_centrifugal_distance: f32,
    pub members: Vec<u16>,
}

/// `g_min_single_pass_rendering_distance` (reach_tag_test
/// `dword_14205012C`, 12.0 in the shipped data).
pub const MINIMUM_SINGLE_PASS_DISTANCE: f32 = 12.0;

/// Whether a visible instance draws single-pass (its visible entry's bit 4)
/// from a camera `distance_squared` away from its world sphere centre, of
/// `radius`, with its tag's `single pass render distance` `tag_distance`:
/// the single-pass iterator (reach_tag_test `0x140809DC0`; X `0x826f0660`)
/// sets it when `d² ≥ (12 + r)²`, `d²` exceeds the runtime table
/// `get_single_pass_render_distance` (0: `memset` at `0x14040AFD0`, set only
/// by a debug command) and `d²` exceeds the tag distance, compared as stored
/// (not squared). The decal mark, the scenario instance bit vector and
/// `is_single_pass_rendering_only` are the caller's. The albedo and two-pass
/// iterators then skip the instance's parts but those flagged `cannot render
/// single pass render`.
pub fn instance_draws_single_pass(distance_squared: f32, radius: f32, tag_distance: f32) -> bool {
    let near = MINIMUM_SINGLE_PASS_DISTANCE + radius;
    distance_squared >= near * near && distance_squared > 0.0 && distance_squared > tag_distance
}

/// How many of a volume's planes the collector tests: the global at
/// Sapien `0x14239C3F8` (clamped to 0..=6), 4 in the shipped executable's
/// data: the sides, not the near and far planes.
pub const COLLECTOR_PLANE_COUNT: usize = 4;

/// `optimized mopp` on a group.
pub const GROUP_OPTIMIZED_MOPP: u16 = 8;
/// `is decorator type` on a group: the mask a throttle with `disable
/// decorator type instances` sets.
pub const GROUP_DECORATOR_TYPE: u16 = 4;

/// One BSP's instance-group MOPPs and records.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InstanceGroupTree {
    /// `flags` bit 0, `has instance groups`.
    pub has_instance_groups: bool,
    /// `instance imposters` names a tag.
    pub has_imposters: bool,
    /// Per cluster: its MOPP (`instance imposter cluster mopp index`).
    pub cluster_mopp: Vec<Option<u16>>,
    /// Per cluster: `optimized mopp` and its group list.
    pub cluster_groups: Vec<(bool, Vec<u16>)>,
    pub cluster_mopps: Vec<MoppCode>,
    pub groups: Vec<GroupRecord>,
    pub group_mopps: Vec<MoppCode>,
    /// Per instance, `instanced geometry instances[i].single pass render
    /// distance` (+132; [`instance_draws_single_pass`]).
    pub single_pass_distances: Vec<f32>,
}

fn index_list(e: &TagStruct<'_>, name: &str) -> Vec<u16> {
    e.field(name).and_then(|f| f.as_block()).map(|b| b.iter().filter_map(|x| first_int(&x)).map(|v| v as u16).collect()).unwrap_or_default()
}

fn mopps(root: &TagStruct<'_>, name: &str) -> Vec<MoppCode> {
    root.field_path(name).and_then(|f| f.as_block()).map(|b| b.iter().map(|e| MoppCode::read(&e)).collect()).unwrap_or_default()
}

impl InstanceGroupTree {
    /// Read from a Reach `scenario_structure_bsp`.
    pub fn read(sbsp: &TagFile) -> Self {
        let root = sbsp.root();
        let flag_bits = |e: &TagStruct<'_>| e.field("flags").and_then(|f| f.flag_bits()).unwrap_or(0);
        let cluster_mopp = root
            .field_path("clusters")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|c| field_index(&c, "instance imposter cluster mopp index")).collect())
            .unwrap_or_default();
        let cluster_groups = root
            .field_path("cluster to instance group spheres")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|c| (flag_bits(&c) & 1 != 0, index_list(&c, "instance group indices"))).collect())
            .unwrap_or_default();
        let groups = root
            .field_path("instance group to instance spheres")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|g| {
                        let c = g.read_point3d("center");
                        GroupRecord {
                            center: [c.x, c.y, c.z],
                            radius: g.read_real("radius").unwrap_or(0.0),
                            flags: flag_bits(&g) as u16,
                            maximum_imposter_distance: g.read_real("maximum imposter distance").unwrap_or(0.0),
                            minimum_centrifugal_distance: g.read_real("minimum centrifugal distance from group center").unwrap_or(0.0),
                            members: index_list(&g, "instance indices"),
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        InstanceGroupTree {
            has_instance_groups: flag_bits(&root) & 1 != 0,
            has_imposters: tag_ref_field(&root, "instance imposters").is_some(),
            cluster_mopp,
            cluster_groups,
            cluster_mopps: mopps(&root, "cluster to instance group mopps"),
            groups,
            group_mopps: mopps(&root, "instance group to instance mopps"),
            single_pass_distances: root
                .field_path("instanced geometry instances")
                .and_then(|f| f.as_block())
                .map(|b| b.iter().map(|i| i.read_real("single pass render distance").unwrap_or(0.0)).collect())
                .unwrap_or_default(),
        }
    }
}

/// What the collector reads of the view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollectorView {
    pub camera: [f32; 3],
    /// `structure instance lod modifier` over the view's collection LOD.
    pub distance_scale: f32,
    /// Group flags that are not drawn ([`GROUP_DECORATOR_TYPE`] or 0).
    pub flag_mask: u16,
}

/// One frame's collection over one BSP: the group marks and instance
/// markers live across its clusters.
#[derive(Debug, Clone)]
pub struct InstanceGroupCollector<'a> {
    tree: &'a InstanceGroupTree,
    view: CollectorView,
    group_seen: Vec<bool>,
    instance_marked: Vec<bool>,
    /// Instances in the order the frame added them.
    pub instances: Vec<u16>,
    /// Groups drawn as their imposters, in order.
    pub imposter_groups: Vec<u16>,
    /// Queries that stopped on bad code.
    pub errors: Vec<MoppError>,
}

impl<'a> InstanceGroupCollector<'a> {
    pub fn new(tree: &'a InstanceGroupTree, view: CollectorView) -> Self {
        InstanceGroupCollector {
            tree,
            view,
            group_seen: vec![false; tree.groups.len()],
            instance_marked: Vec::new(),
            instances: Vec::new(),
            imposter_groups: Vec::new(),
            errors: Vec::new(),
        }
    }

    fn add_instance(&mut self, instance: u16) {
        let i = usize::from(instance);
        if self.instance_marked.len() <= i {
            self.instance_marked.resize(i + 1, false);
        }
        if !self.instance_marked[i] {
            self.instance_marked[i] = true;
            self.instances.push(instance);
        }
    }

    /// `dist > maximum imposter distance · s + minimum centrifugal
    /// distance`, with the BSP's imposters.
    fn draws_imposter(&self, group: &GroupRecord) -> bool {
        let c = group.center;
        let p = self.view.camera;
        let d = ((p[1] - c[1]) * (p[1] - c[1]) + (p[0] - c[0]) * (p[0] - c[0]) + (p[2] - c[2]) * (p[2] - c[2])).sqrt();
        self.tree.has_imposters && d > self.view.distance_scale * group.maximum_imposter_distance + group.minimum_centrifugal_distance
    }

    /// A group wholly inside, added inline (the collector's own loop).
    fn add_group_whole(&mut self, g: u16) {
        let tree = self.tree;
        let Some(group) = tree.groups.get(usize::from(g)) else { return };
        if self.group_seen[usize::from(g)] {
            return;
        }
        if group.flags & self.view.flag_mask == 0 {
            if self.draws_imposter(group) {
                self.imposter_groups.push(g);
            } else {
                for &member in &group.members {
                    self.add_instance(member);
                }
            }
        }
        self.group_seen[usize::from(g)] = true;
    }

    /// A group partly inside, through its own MOPP (`sub_140A56100`).
    fn add_group_partial(&mut self, g: u16, planes: &[[f32; 4]]) {
        let tree = self.tree;
        let Some(group) = tree.groups.get(usize::from(g)) else { return };
        if self.group_seen[usize::from(g)] || group.flags & self.view.flag_mask != 0 {
            return;
        }
        if self.draws_imposter(group) {
            self.group_seen[usize::from(g)] = true;
            self.imposter_groups.push(g);
            return;
        }
        let Some(code) = tree.group_mopps.get(usize::from(g)) else { return };
        let optimized = group.flags & GROUP_OPTIMIZED_MOPP != 0;
        let mut hits = MoppHits::default();
        let variant = if optimized { MoppVariant::Ranges } else { MoppVariant::Flat };
        if let Err(e) = mopp_query_planes(code, planes, variant, &mut hits) {
            self.errors.push(e);
        }
        if optimized {
            for &[first, last] in &hits.ranges {
                for k in first..=last {
                    if let Some(&member) = group.members.get(k as usize) {
                        self.add_instance(member);
                    }
                }
            }
            for &k in &hits.partial {
                if let Some(&member) = group.members.get(k as usize) {
                    self.add_instance(member);
                }
            }
        } else {
            for &instance in hits.whole.iter().chain(&hits.partial) {
                self.add_instance(instance as u16);
            }
        }
    }

    /// Collect `cluster` seen through `volumes` (each a volume's outward
    /// planes, `n·x − d`, in the region's order: left, right, bottom, top,
    /// near, far; the first [`COLLECTOR_PLANE_COUNT`] are used), appending to
    /// [`Self::instances`].
    pub fn collect_cluster(&mut self, cluster: u16, volumes: &[Vec<[f32; 4]>]) {
        let tree = self.tree;
        let c = usize::from(cluster);
        if !tree.has_instance_groups {
            return;
        }
        let Some(code) = tree.cluster_mopp.get(c).copied().flatten().and_then(|m| tree.cluster_mopps.get(usize::from(m))) else { return };
        let Some((optimized, list)) = tree.cluster_groups.get(c) else { return };
        let mut hits = MoppHits::default();
        for volume in volumes {
            let planes = &volume[..volume.len().min(COLLECTOR_PLANE_COUNT)];
            if *optimized {
                if let Err(e) = mopp_query_planes(code, planes, MoppVariant::Ranges, &mut hits) {
                    self.errors.push(e);
                }
                for &[first, last] in &hits.ranges {
                    for k in first..=last {
                        if let Some(&g) = list.get(k as usize) {
                            self.add_group_whole(g);
                        }
                    }
                }
                for &k in &hits.partial {
                    if let Some(&g) = list.get(k as usize) {
                        self.add_group_partial(g, planes);
                    }
                }
            } else {
                if let Err(e) = mopp_query_planes(code, planes, MoppVariant::Flat, &mut hits) {
                    self.errors.push(e);
                }
                for &g in &hits.whole {
                    self.add_group_whole(g as u16);
                }
            }
            // Both paths: the partial list's raw values as group indices
            // (for an optimized cluster a second pass, `0x140A55DBF`).
            for &g in &hits.partial {
                self.add_group_partial(g as u16, planes);
            }
        }
    }
}

/// Every active Reach BSP's tree; empty for another game.
pub fn instance_group_trees_load(p: &mut dyn TagProvider, level: &Level) -> Vec<(BspIndex, InstanceGroupTree)> {
    if level.scenario.game != blam_tags::game::GameId::HaloReach {
        return Vec::new();
    }
    let mut out = Vec::new();
    for bsp in &level.bsps {
        let Some(sbsp_ref) = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|b| b.structure.clone()) else { continue };
        let Ok(sbsp) = p.read_tag_shared(&sbsp_ref.group, &sbsp_ref.path) else { continue };
        out.push((bsp.index, InstanceGroupTree::read(&sbsp)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scale 65536: a split byte `v` is `v` world units (`v << 16 / 65536`),
    /// the root box [0, 256]³. Root: x split at 128 (A below, B above, B a
    /// terminal 2); A: x split at 64 (terminal 0 below, 1 above).
    fn three_leaves() -> MoppCode {
        MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![16, 128, 128, 6, 16, 64, 64, 1, 48, 49, 50] }
    }

    fn query(code: &MoppCode, planes: &[[f32; 4]], variant: MoppVariant) -> MoppHits {
        let mut hits = MoppHits::default();
        mopp_query_planes(code, planes, variant, &mut hits).unwrap();
        hits
    }

    /// No planes: every child is wholly inside; at the root B goes first,
    /// then A, whose subtree lists its own A side first.
    #[test]
    fn whole_children_emit_the_high_side_first() {
        let flat = query(&three_leaves(), &[], MoppVariant::Flat);
        assert_eq!(flat.whole, vec![2, 0, 1]);
        assert!(flat.partial.is_empty());
        let ranges = query(&three_leaves(), &[], MoppVariant::Ranges);
        assert_eq!(ranges.ranges, vec![[2, 2], [0, 1]]);
    }

    /// x ≤ 100: B (x ≥ 128) is outside; under A, [0, 64] is wholly inside
    /// and [64, 128] partly, so terminal 0 is whole and 1 is walked.
    #[test]
    fn a_plane_splits_whole_from_partial() {
        let hits = query(&three_leaves(), &[[1.0, 0.0, 0.0, 100.0]], MoppVariant::Flat);
        assert_eq!(hits.whole, vec![0]);
        assert_eq!(hits.partial, vec![1]);
    }

    /// x ≥ 30: B is whole (first), under A [64, 128] is whole, [0, 64]
    /// partial: whole [2, 1], partial [0] (neither index nor distance order).
    #[test]
    fn whole_before_partial_and_high_before_low() {
        let hits = query(&three_leaves(), &[[-1.0, 0.0, 0.0, -30.0]], MoppVariant::Flat);
        assert_eq!(hits.whole, vec![2, 1]);
        assert_eq!(hits.partial, vec![0]);
    }

    /// Both children partly inside: B is walked (to its terminal) before A.
    #[test]
    fn partial_children_walk_the_high_side_first() {
        // Root x split at 128; both sides split again on y at 128 so a
        // plane y ≤ 100 leaves each partial; terminals A: 0/1, B: 2/3.
        let code = MoppCode {
            offset: [0.0; 3],
            scale: 65_536.0,
            data: vec![16, 128, 128, 6, 17, 128, 128, 1, 48, 49, 17, 128, 128, 1, 50, 51],
        };
        // x within [100, 200] and y ≤ 100: both x sides partial.
        let planes = [[1.0, 0.0, 0.0, 200.0], [-1.0, 0.0, 0.0, -100.0], [0.0, 1.0, 0.0, 100.0]];
        let hits = query(&code, &planes, MoppVariant::Flat);
        assert_eq!(hits.partial, vec![2, 0]);
        assert!(hits.whole.is_empty());
    }

    /// Rescale, jump and terminal-offset opcodes: offsets move the boxes
    /// and terminal ids.
    #[test]
    fn rescale_and_terminal_offsets() {
        // Rescale by (1, 0, 0) with shift 16 then 15: x offset 65536 (1 unit),
        // then terminal offset 10, a jump over one junk byte, terminal 3.
        let code = MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![1, 1, 0, 0, 9, 10, 5, 1, 0xFF, 51] };
        let hits = query(&code, &[[1.0, 0.0, 0.0, 1000.0]], MoppVariant::Flat);
        assert_eq!(hits.partial, vec![13]);
        let bad = MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![8] };
        assert_eq!(mopp_query_planes(&bad, &[], MoppVariant::Flat, &mut MoppHits::default()), Err(MoppError::UnknownCommand { at: 0, opcode: 8 }));
    }

    fn tree(cluster_code: MoppCode, optimized: bool, groups: Vec<GroupRecord>) -> InstanceGroupTree {
        InstanceGroupTree {
            has_instance_groups: true,
            has_imposters: true,
            cluster_mopp: vec![Some(0)],
            cluster_groups: vec![(optimized, vec![0, 1, 2])],
            cluster_mopps: vec![cluster_code],
            group_mopps: vec![MoppCode::default(); groups.len()],
            groups,
            single_pass_distances: Vec::new(),
        }
    }

    fn group(center: [f32; 3], members: &[u16]) -> GroupRecord {
        GroupRecord { center, radius: 1.0, maximum_imposter_distance: 1000.0, members: members.to_vec(), ..GroupRecord::default() }
    }

    const VIEW: CollectorView = CollectorView { camera: [0.0; 3], distance_scale: 1.0, flag_mask: 0 };

    /// The collector adds whole groups' members in stored order, groups in
    /// the walk's order, each instance once.
    #[test]
    fn collector_orders_by_the_walk_then_members() {
        let t = tree(three_leaves(), false, vec![group([10.0, 0.0, 0.0], &[5, 3]), group([70.0, 0.0, 0.0], &[4, 5]), group([200.0, 0.0, 0.0], &[1])]);
        let mut c = InstanceGroupCollector::new(&t, VIEW);
        c.collect_cluster(0, &[Vec::new()]);
        assert_eq!(c.instances, vec![1, 5, 3, 4]);
        assert!(c.errors.is_empty());
        // A second cluster listing the same groups adds nothing.
        c.collect_cluster(0, &[Vec::new()]);
        assert_eq!(c.instances, vec![1, 5, 3, 4]);
    }

    /// Past its imposter distance (with imposters) a group draws its
    /// imposter; without the BSP's imposters it draws its members. Masked
    /// groups draw nothing.
    #[test]
    fn collector_imposters_and_mask() {
        let mut far = group([200.0, 0.0, 0.0], &[1]);
        far.maximum_imposter_distance = 50.0;
        far.minimum_centrifugal_distance = 10.0;
        let mut decorator = group([10.0, 0.0, 0.0], &[5]);
        decorator.flags = GROUP_DECORATOR_TYPE;
        let mut t = tree(three_leaves(), false, vec![decorator, group([70.0, 0.0, 0.0], &[4]), far]);
        let masked = CollectorView { flag_mask: GROUP_DECORATOR_TYPE, ..VIEW };
        let mut c = InstanceGroupCollector::new(&t, masked);
        c.collect_cluster(0, &[Vec::new()]);
        assert_eq!(c.instances, vec![4]);
        assert_eq!(c.imposter_groups, vec![2]);
        t.has_imposters = false;
        let mut c = InstanceGroupCollector::new(&t, VIEW);
        c.collect_cluster(0, &[Vec::new()]);
        assert_eq!(c.instances, vec![1, 5, 4]);
    }

    /// An optimized cluster: ranges are looked up through the cluster's
    /// list; a partial group is queried through its own MOPP, and the raw
    /// partial values are passed again as group indices (the game's
    /// fall-through).
    #[test]
    fn optimized_cluster_partial_groups_and_the_raw_second_pass() {
        // Cluster list [2, 0, 1]: terminal k names group list[k].
        let mut t = tree(three_leaves(), true, vec![group([10.0, 0.0, 0.0], &[7]), group([70.0, 0.0, 0.0], &[8, 9]), group([200.0, 0.0, 0.0], &[6])]);
        t.cluster_groups = vec![(true, vec![2, 0, 1])];
        // Group 0's own MOPP (optimized: terminals index its members): its
        // one member, terminal 0, always reached.
        t.groups[0].flags = GROUP_OPTIMIZED_MOPP;
        t.group_mopps[0] = MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![48] };
        // Group 1's: flat (not optimized), terminals are instance indices.
        t.group_mopps[1] = MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![16, 128, 128, 1, 48 + 8, 48 + 9] };
        // x ≤ 100: terminal 0 (list[0] = group 2) whole, terminal 1 (list[1]
        // = group 0) partial.
        let mut c = InstanceGroupCollector::new(&t, VIEW);
        c.collect_cluster(0, &[vec![[1.0, 0.0, 0.0, 100.0]]]);
        // Group 2 whole: 6. Group 0 partial: its MOPP gives terminal 0,
        // member 7. Raw second pass: group 1 through its MOPP: x ≤ 100
        // reaches its A side (instance 8) only.
        assert_eq!(c.instances, vec![6, 7, 8]);
    }
    /// The single-pass rule at its boundary: `d² ≥ (12 + r)²` draws
    /// single-pass, just inside stays two-pass (the control: a near
    /// instance); the tag distance is compared unsquared.
    #[test]
    fn single_pass_from_twelve_plus_radius() {
        let r = 3.0;
        let edge = (12.0 + r) * (12.0f32 + r);
        assert!(instance_draws_single_pass(edge, r, 0.0), "at 12 + r");
        assert!(!instance_draws_single_pass(edge - 0.01, r, 0.0), "control: nearer stays two-pass");
        assert!(!instance_draws_single_pass(4.0, r, 0.0), "control: a near instance");
        // The tag distance against d², not d: 100 needs d² > 100 (d > 10).
        assert!(!instance_draws_single_pass(edge, r, edge));
        assert!(instance_draws_single_pass(edge, r, 100.0), "100 < 225: the tag's 100 is d², i.e. 10 wu");
    }

    /// Kit (forge_halo): every cluster's and group's MOPP decodes, and with
    /// no planes reaches each of its list's entries exactly once; cluster 4
    /// (the pines at the 443 camera) is optimized.
    #[test]
    fn kit_forge_halo_mopps_cover_their_lists() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let sbsp = TagFile::read(tags.join("levels/multi/forge_halo/forge_halo.scenario_structure_bsp")).expect("forge_halo reads");
        let t = InstanceGroupTree::read(&sbsp);
        assert!(t.has_instance_groups && t.has_imposters);
        assert_eq!(t.cluster_mopp.len(), 11);
        assert!(t.cluster_groups[4].0, "cluster 4 is optimized");
        assert_eq!(t.cluster_mopp[4], Some(2));
        // Positions (optimized) or terminal values (flat) a no-plane query
        // reaches, sorted.
        let reached = |code: &MoppCode, optimized: bool| -> Vec<u32> {
            let variant = if optimized { MoppVariant::Ranges } else { MoppVariant::Flat };
            let mut hits = MoppHits::default();
            mopp_query_planes(code, &[], variant, &mut hits).expect("decodes");
            let mut all: Vec<u32> = hits.ranges.iter().flat_map(|&[a, b]| a..=b).chain(hits.whole).chain(hits.partial).collect();
            all.sort_unstable();
            all
        };
        let mut clusters = 0;
        for (c, mopp) in t.cluster_mopp.iter().enumerate() {
            let Some(m) = mopp else { continue };
            let (optimized, list) = &t.cluster_groups[c];
            let got = reached(&t.cluster_mopps[usize::from(*m)], *optimized);
            let want: Vec<u32> = if *optimized {
                (0..list.len() as u32).collect()
            } else {
                let mut v: Vec<u32> = list.iter().map(|&g| u32::from(g)).collect();
                v.sort_unstable();
                v
            };
            assert_eq!(got, want, "cluster {c}");
            clusters += 1;
        }
        for (g, group) in t.groups.iter().enumerate() {
            let optimized = group.flags & GROUP_OPTIMIZED_MOPP != 0;
            let got = reached(&t.group_mopps[g], optimized);
            let want: Vec<u32> = if optimized {
                (0..group.members.len() as u32).collect()
            } else {
                let mut v: Vec<u32> = group.members.iter().map(|&i| u32::from(i)).collect();
                v.sort_unstable();
                v
            };
            assert_eq!(got, want, "group {g}");
        }
        println!("{clusters} cluster MOPPs and {} group MOPPs cover their lists", t.groups.len());
    }
}
