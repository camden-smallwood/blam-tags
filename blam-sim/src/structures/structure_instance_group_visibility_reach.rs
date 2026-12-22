//! Reach's instance-group MOPPs: what the structure BSP stores of them and the
//! query a view volume runs over one (Reach MCC Sapien, read with Hex-Rays and
//! from the disassembly; names as renamed there). The walk over them is
//! [`InstanceCollector`](crate::structures::instance_collector::InstanceCollector)'s.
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
//! # The MOPP query (`sub_1415AFA90` / `sub_1415AF790`)
//!
//! The planes are moved to the code's offset; the root box is
//! `[0, 2^24 / scale]³`, the state (terminal offset 0, offsets 0, shift 16).
//! The virtual machines (`sub_1415B0BF0` ranges, `sub_1415AFF80` flat) are
//! ported opcode for opcode in `Vm`. At a split both children are tested
//! (the high child B first, then A): a child outside is dropped, a child
//! wholly inside is emitted at once to the "whole" list (B before A; the
//! flat machine lists its terminals A-side first, `sub_1415C2720`; the range
//! machine its first and last terminals, `sub_1415C2B60` and
//! `sub_1415C2F40`), and a child partly inside is walked, B before A.
//! Terminals reached by the walk go to the "partial" list.

use std::sync::Arc;

use blam_tags::TagStruct;

use crate::structures::structure_instance_groups_halo4::InstanceGroup;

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
/// from a camera `distance_squared` away from its world sphere center, of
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

/// One BSP's instance-group MOPPs and records:
/// [`StructureVisibility::group_tree`](crate::visibility::structure_visibility::StructureVisibility::group_tree).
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

/// The one integer of every row of an index block, whatever its field is
/// called.
fn index_list(e: &TagStruct<'_>, name: &str) -> Vec<u16> {
    e.elements(name).iter().filter_map(|row| Some(row.int(row.fields().next()?.name()) as u16)).collect()
}

fn mopps(root: &TagStruct<'_>, name: &str) -> Vec<MoppCode> {
    root.field_path(name).and_then(|f| f.as_block()).map(|b| b.iter().map(|e| MoppCode::read(&e)).collect()).unwrap_or_default()
}

impl InstanceGroupTree {
    /// Update the collector's group spheres and cutoff distances after the
    /// imposter build. The MOPPs, memberships, and flags still come from the BSP.
    pub fn with_rebuilt_groups(self: &Arc<Self>, groups: &[InstanceGroup]) -> Arc<Self> {
        let center = |group: &InstanceGroup| [group.center.x, group.center.y, group.center.z];
        if self.groups.iter().zip(groups).all(|(record, group)| {
            record.center == center(group)
                && record.radius == group.radius
                && record.maximum_imposter_distance == group.maximum_imposter_distance
                && record.minimum_centrifugal_distance == group.minimum_centrifugal_distance
        }) {
            return Arc::clone(self);
        }

        let mut tree = Self::clone(self);
        for (record, group) in tree.groups.iter_mut().zip(groups) {
            record.center = center(group);
            record.radius = group.radius;
            record.maximum_imposter_distance = group.maximum_imposter_distance;
            record.minimum_centrifugal_distance = group.minimum_centrifugal_distance;
        }
        Arc::new(tree)
    }

    /// Read from a Reach `scenario_structure_bsp`'s root.
    pub fn read(root: &TagStruct<'_>) -> Self {
        let flag_bits = |e: &TagStruct<'_>| e.field("flags").and_then(|f| f.flag_bits()).unwrap_or(0);
        let cluster_mopp = root
            .field_path("clusters")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|c| c.index("instance imposter cluster mopp index").and_then(|m| u16::try_from(m).ok())).collect())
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
            has_instance_groups: flag_bits(root) & 1 != 0,
            has_imposters: root.reference("instance imposters").is_some(),
            cluster_mopp,
            cluster_groups,
            cluster_mopps: mopps(root, "cluster to instance group mopps"),
            groups,
            group_mopps: mopps(root, "instance group to instance mopps"),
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

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::TagFile;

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
    #[allow(clippy::disallowed_methods, reason = "inspect the original kit BSP as the test reference")]
    fn kit_forge_halo_mopps_cover_their_lists() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let sbsp = TagFile::read(tags.join("levels/multi/forge_halo/forge_halo.scenario_structure_bsp")).expect("forge_halo reads");
        let t = InstanceGroupTree::read(&sbsp.root());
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
