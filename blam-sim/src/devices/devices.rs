//! A device's values at rest (Ares `devices/devices.cpp`): where it sits and
//! whether it is powered before anything moves it.

use crate::scenario::scenario::{Placement, ScenarioModel};

/// A device's position and power at rest, and whether its position reads
/// reversed (the pose applies `1 − position`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceRest {
    pub position: f32,
    pub power: f32,
    pub reversed: bool,
}

/// H2AMP Sapien `0x1412BBAA0` initializes both handles to NONE.
/// `0x1412BBC40` → `0x1412B90C0` then creates private groups using
/// the placement flags. Only the map variant (`0x1407D1960` →
/// `0x1412BB920`, game mode 4) can rebind them, using multiplayer
/// indices. The single-player fields survive in the tag but do not
/// drive a device in the editor.
fn initial_group_value(m: &ScenarioModel, index: Option<u16>) -> Option<f32> {
    if m.game == blam_tags::game::GameId::Halo2Amp {
        return None;
    }
    m.device_groups.get(usize::from(index?)).map(|g| g.initial_value)
}

/// A device placement's position at rest: its position group's `initial
/// value`, else 1 when `initially open`, else 0 (CE MCC `0x51C6E0`, H2 M
/// `0x8A9160`, ODST M `0x140B3AC10`); none for a placement that is not a
/// device.
pub fn device_position(m: &ScenarioModel, p: &Placement) -> Option<f32> {
    if !p.kind.is_device() {
        return None;
    }
    let d = p.device.as_ref()?;
    Some(initial_group_value(m, d.position_group).unwrap_or(if d.initially_open { 1.0 } else { 0.0 }))
}

/// A device placement's rest values (H3 G `0x180394554`): `position` when
/// known (an object created from the placement carries it), else
/// [`device_position`]'s rule; power from its power group's `initial value`,
/// else 0 when `initially off`, else 1.
pub fn device_rest(m: &ScenarioModel, p: &Placement, position: Option<f32>) -> Option<DeviceRest> {
    let device = p.device.as_ref()?;
    let position = position.or_else(|| device_position(m, p))?;
    let power = initial_group_value(m, device.power_group).unwrap_or(if device.initially_off { 0.0 } else { 1.0 });
    Some(DeviceRest { position, power, reversed: device.position_reversed })
}

// ---------------------------------------------------------------------------
// A device's motion: rates, a gear's turn, the playback ratio of its pose
// (`device_update`, Ares `devices.cpp:326`; `machine_update`,
// `device_machines.cpp:386`; the postprocess MCC `0x1409E0EF0`) and its
// function values (`device_compute_function_value`, MCC `0x1409D7C50`)

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use crate::animations::animation_playback::PreviewAnimationEntry;
use crate::animations::animation_pose::{DecodedAnimationPose, PreviewNodeTransform, blend_transforms};
use crate::animations::model_animations::{
    decode_graph_animation, decode_graph_overlays_at_rest, inherited_animation_order,
    lay_graph_overlay_frame, read_graph_chain,
};
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::object_placement::LevelObjects;
use crate::tag_files::{BackendTags, normalize_tag_path};
use blam_tags::{Animation, AnimationGraph, TagFieldData, TagFile, paths::tag_ref_path};
use blam_tags_definitions::runtime::TagReference;

/// The animation a device's position plays (`device:position`).
pub const DEVICE_POSITION_ANIMATION: &str = "device:position";

/// The animation a device's power plays (`device:power`).
pub const DEVICE_POWER_ANIMATION: &str = "device:power";

/// State and parallel-impulse candidates for a Halo 4 or H2AMP device's
/// position channel, in that order. The slots carry animation IDs independently
/// of the clips' names (`any:position`, `device:position`, even `any:idle`).
///
/// `device_setup_position_animation_channel` (Halo 4 X360 `0x84BA9E58`,
/// H4 Sapien `0x1412BE330`, H2AMP Sapien `0x1412BCE00`) tries an exact name
/// first, then a state, then a parallel impulse. On H2AMP the state lookup
/// `0x1404C21D0` and overlay lookup `0x1404C3A20` walk the same search path
/// (`0x1408F2D80`), selecting different blocks of the set. At rest these
/// devices use the `any` mode, class, type and set. Call this after the exact
/// name lookup. `inherited_owners` maps runtime inheritance slots to graph
/// indices in `order`, the preview's `inherited_animation_order`.
pub fn halo4_position_slots(
    graph: &AnimationGraph,
    clips: &[PreviewAnimationEntry],
    order: &[(usize, usize)],
    inherited_owners: &[Option<usize>],
) -> [Option<usize>; 2] {
    halo4_position_candidates(graph, inherited_owners).map(|selection| {
        let selection = selection?;
        let index = order.iter().position(|&row| row == selection)?;
        clips.get(index).filter(|clip| clip.playable).map(|_| index)
    })
}

/// Resolve to (owner graph, local row) before applying preview eligibility.
fn halo4_position_candidates(
    graph: &AnimationGraph,
    inherited_owners: &[Option<usize>],
) -> [Option<(usize, usize)>; 2] {
    let set = graph.modes.iter().find(|mode| mode.label == "any")
        .and_then(|mode| mode.weapon_classes.iter().find(|class| class.label == "any"))
        .and_then(|class| class.weapon_types.iter().find(|kind| kind.label == "any"))
        .and_then(|kind| kind.sets.iter().find(|set| set.label == "any"));
    let Some(set) = set else { return [None, None] };

    [&set.actions, &set.overlays].map(|slots| {
        let id = slots.iter().find(|slot| slot.label == "position")?.animation;
        let animation = usize::try_from(id.animation_index).ok()?;
        // Only -1 is the local sentinel here; other negatives are invalid.
        let owner = match id.graph_index {
            -1 => 0,
            index => (*inherited_owners.get(usize::try_from(index).ok()?)?)?,
        };
        Some((owner, animation))
    })
}

/// Decode Halo 4 or H2A's device channels from one model graph chain. All
/// reads use the caller's tag reader; an unreadable list leaves the device
/// unposed, as with the object preview.
pub fn decode_halo4_device_animation(
    model: &TagFile,
    read: impl Fn(&str, &str, [u8; 4]) -> Result<Arc<TagFile>, String>,
    power: bool,
) -> Result<Option<DecodedAnimationPose>, String> {
    let model_root = model.root();
    let Some(graph_path) = tag_ref_path(&model_root, "animation") else { return Ok(None) };
    let Ok(chain) = read_graph_chain(&graph_path, |path| read(path, "model_animation_graph", *b"jmad")) else {
        return Ok(None);
    };
    let chain: Vec<_> = chain.iter().map(|tag| tag.as_ref()).collect();
    let Ok(animations) = chain.iter().map(|&tag| Animation::new(tag)).collect::<Result<Vec<_>, _>>() else {
        return Ok(None);
    };
    let order = inherited_animation_order(&animations);
    let playable = |(graph, row): (usize, usize)| {
        animations[graph].get(row).filter(|group| group.index == row && !group.blob.is_empty())
    };
    let find = |name: &str| {
        order.iter().copied().find(|&selection| {
            playable(selection).is_some_and(|clip| clip.name.as_deref() == Some(name))
        })
    };
    let exact = find("position");
    let (position, fallback) = if exact.is_some() {
        (exact, None)
    } else {
        // Runtime inheritance slots are independent of the preview's parent
        // walk. Preserve empty rows so the rest of the IDs do not shift.
        let root = chain[0].root();
        let root_path = normalize_tag_path(&graph_path);
        let inherited_owners = root.field_path("run time data/inheritence list").and_then(|field| field.as_block())
            .map(|list| {
                list.iter().map(|row| {
                    let TagFieldData::TagReference(reference) = row.field("inherited graph")?.value()? else { return None };
                    let (group, path) = reference.group_tag_and_name?;
                    let path = normalize_tag_path(&path);
                    if group != u32::from_be_bytes(*b"jmad") || path.is_empty() || path == root_path {
                        return None;
                    }
                    // Each loaded ancestor was named by the preceding graph.
                    animations.windows(2).position(|pair| {
                        pair[0].parent().is_some_and(|parent| normalize_tag_path(parent) == path)
                    }).map(|index| index + 1)
                }).collect::<Vec<_>>()
            }).unwrap_or_default();
        let [action, overlay] = halo4_position_candidates(&AnimationGraph::from_tag(chain[0]), &inherited_owners)
            .map(|candidate| candidate.filter(|&selection| order.contains(&selection) && playable(selection).is_some()));
        (action.or(overlay), overlay.filter(|_| action.is_some() && action != overlay))
    };
    let power_clip = if power { find(DEVICE_POWER_ANIMATION) } else { None };
    if position.is_none() && power_clip.is_none() {
        return Ok(None);
    }

    let render_tag = tag_ref_path(&model_root, "render model")
        .and_then(|path| read(&path, "render_model", *b"mode").ok());
    let decode = |selection| decode_graph_animation(&chain, &animations, selection, render_tag.as_deref(), &[]);
    let decode_slot = |selection| {
        let decoded = decode(selection)?;
        if decoded.frames.is_empty() {
            return Err("the device animation has no frames".to_owned());
        }
        Ok(decoded)
    };
    let position = if exact.is_some() {
        exact.map(&decode).transpose()?
    } else {
        match (position, fallback) {
            (Some(action), Some(overlay)) => {
                Some(decode_slot(action).or_else(|error| decode_slot(overlay).or(Err(error)))?)
            }
            (position, _) => position.map(decode_slot).transpose()?,
        }
    };
    let Some(power_clip) = power_clip else { return Ok(position) };
    let (graph, row) = power_clip;
    let group = animations[graph].get(row).ok_or("The graph no longer lists this animation.")?;
    let kind = blam_tags::extract::animation::jma_extension_for(group);
    let decoded = match position {
        Some(mut decoded) => {
            if kind == "JMO" {
                lay_graph_overlay_frame(chain[graph], &animations[graph], row, 0, &decoded.skeleton_names, &mut decoded.frames)?;
            } else if is_replacement(kind) {
                return Err(format!("`{DEVICE_POWER_ANIMATION}` is a replacement ({kind}), not laid"));
            } else {
                let base = decode(power_clip)?;
                let first = base.frames.first().ok_or_else(|| format!("`{DEVICE_POWER_ANIMATION}` has no frames"))?;
                lay_base_frame(&decoded.skeleton_names, &mut decoded.frames, &base.skeleton_names, first);
            }
            decoded
        }
        None if kind == "JMO" => {
            decode_graph_overlays_at_rest(&chain, &animations, render_tag.as_deref(), [Ok((power_clip, 0.0))])?
        }
        None => {
            let mut decoded = decode(power_clip)?;
            if is_replacement(kind) {
                return Err(format!("`{DEVICE_POWER_ANIMATION}` is a replacement ({kind}), not laid"));
            }
            decoded.frames.truncate(1);
            decoded
        }
    };
    Ok(Some(decoded))
}

/// The magnitude a gear's velocity must pass before it moves
/// (`k_real_epsilon`, 0.0001 in the MCC update).
pub const GEAR_VELOCITY_EPSILON: f32 = 0.000_1;

/// A device transition time (seconds) as the postprocess leaves it: the rate
/// `1 / max(t, 1/30)`, or 0 for a time of 0 (MCC `0x1409E0EF0`).
pub fn device_position_velocity(seconds: f32) -> f32 {
    if seconds == 0.0 { 0.0 } else { 1.0 / seconds.max(1.0 / 30.0) }
}

/// A gear's velocity at `power` (`power · powered + (1 − power) · depowered`,
/// both postprocessed rates).
pub fn gear_velocity(power: f32, powered: f32, depowered: f32) -> f32 {
    power * powered + (1.0 - power) * depowered
}

/// A gear's position `time` seconds after it stood at `start`, moving at
/// `velocity` and taking `wrap` off once it reaches it:
/// `(start + velocity · t) mod wrap`; `start` when the velocity is within the
/// update's epsilon. `wrap` is 1, or for Halo 2 Anniversary's machine flag
/// `gears remove last from of repeating animation` `1 − 1/frame count`
/// (H2A Sapien `0x1412CC4B9`, [`gear_wrap`]).
pub fn gear_position(start: f32, velocity: f32, time: f32, wrap: f32) -> f32 {
    if velocity.abs() <= GEAR_VELOCITY_EPSILON || !time.is_finite() || wrap <= 0.0 {
        return start;
    }
    let position = (start + velocity * time).rem_euclid(wrap);
    if position >= wrap { 0.0 } else { position }
}

/// The machine flag that wraps a gear one frame short (H2A).
pub const GEAR_DROPS_LAST_FRAME: &str = "gears remove last from of repeating animation";

/// Where a gear's position wraps: 1, or `1 − 1/frame count` when it drops
/// the repeating animation's last frame (H2A Sapien `0x1412CC4B9`: `test
/// byte [def+286h], 80h`, then `1.0 − 1.0/frame count` from the position
/// channel's animation).
pub fn gear_wrap(drops_last_frame: bool, frame_count: usize) -> f32 {
    if drops_last_frame && frame_count > 0 { 1.0 - 1.0 / frame_count as f32 } else { 1.0 }
}

/// The playback ratio a device at rest shows: its position, `1 − position`
/// when reversed.
pub fn device_rest_ratio(rest: &crate::devices::devices::DeviceRest) -> f32 {
    if rest.reversed { 1.0 - rest.position } else { rest.position }
}

/// The frame a playback `ratio` names in a clip of `frame_count` frames:
/// `clamp(ratio · (frame count − 1), 0, frame count − 1)`.
pub fn device_frame_position(ratio: f32, frame_count: usize) -> f32 {
    let last = frame_count.max(1) as f32 - 1.0;
    (ratio * last).max(0.0).min(last)
}

/// The last time a [`DeviceAnimation`] was asked and its rows.
type CachedRows = Option<(u32, Arc<Vec<[f32; 4]>>)>;

/// A gear machine's turning pose.
pub struct DeviceAnimation {
    /// The model's nodes (the vertices' node indices name these).
    nodes: Vec<RenderModelPreviewNode>,
    /// Per frame, per model node: its parent-local transform (`None`: the
    /// clip has no node of its name; it holds its bind pose).
    frames: Vec<Vec<Option<PreviewNodeTransform>>>,
    /// The position at 0 s.
    start: f32,
    /// Position per second.
    velocity: f32,
    /// Where the position wraps ([`gear_wrap`]).
    wrap: f32,
    /// The last time asked and its rows (all the object's draws ask at one
    /// time each frame).
    last: Mutex<CachedRows>,
}

impl std::fmt::Debug for DeviceAnimation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceAnimation")
            .field("frames", &self.frames.len())
            .field("start", &self.start)
            .field("velocity", &self.velocity)
            .finish()
    }
}

impl DeviceAnimation {
    /// `frames` (skeleton order, named by `skeleton_names`) laid onto
    /// `nodes` by name.
    pub fn new(nodes: &[RenderModelPreviewNode], skeleton_names: &[String], frames: &[Vec<PreviewNodeTransform>], start: f32, velocity: f32) -> Self {
        let by_name: HashMap<&str, usize> = skeleton_names.iter().enumerate().map(|(i, name)| (name.as_str(), i)).collect();
        let sources: Vec<Option<usize>> = nodes.iter().map(|node| by_name.get(node.name.as_str()).copied()).collect();
        let frames = frames.iter().map(|frame| sources.iter().map(|at| at.and_then(|at| frame.get(at).copied())).collect()).collect();
        Self { nodes: nodes.to_vec(), frames, start, velocity, wrap: 1.0, last: Mutex::new(None) }
    }

    /// This animation wrapping at `wrap` ([`gear_wrap`]).
    pub fn with_wrap(mut self, wrap: f32) -> Self {
        self.wrap = wrap;
        self
    }

    /// Its position per second.
    pub fn velocity(&self) -> f32 {
        self.velocity
    }

    /// The model's node count (its rows are three a node).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// The position at scene time `time` ([`gear_position`]).
    pub fn position_at(&self, time: f32) -> f32 {
        gear_position(self.start, self.velocity, time, self.wrap)
    }

    /// The model's skinning rows at scene time `time` (three a node,
    /// `world × inverse bind`, object space).
    pub fn rows_at(&self, time: f32) -> Arc<Vec<[f32; 4]>> {
        let key = time.to_bits();
        if let Some((at, rows)) = self.last.lock().unwrap_or_else(PoisonError::into_inner).as_ref()
            && *at == key
        {
            return Arc::clone(rows);
        }
        let frame = device_frame_position(self.position_at(time), self.frames.len());
        let whole = (frame.floor() as usize).min(self.frames.len().saturating_sub(1));
        let next = (whole + 1).min(self.frames.len().saturating_sub(1));
        let blend = frame - whole as f32;
        let (a, b) = (self.frames.get(whole), self.frames.get(next));
        let rows = Arc::new(crate::models::render_model_markers::skin_rows(&self.nodes, |index, node| {
            let at = |f: Option<&Vec<Option<PreviewNodeTransform>>>| f.and_then(|f| f.get(index).copied().flatten());
            blend_transforms(at(a).as_ref(), at(b).as_ref(), blend, node)
        }));
        *self.last.lock().unwrap_or_else(PoisonError::into_inner) = Some((key, Arc::clone(&rows)));
        rows
    }
}

/// What a device's function values are made from: its definition's
/// functions, its placement's rest inputs (`halo3_rest_inputs`) and its
/// power, for [`Self::values_at`] a position.
#[derive(Debug, Clone)]
pub struct DeviceFunctions {
    functions: Option<Arc<crate::objects::object_functions::ObjectFunctions>>,
    inputs: crate::objects::object_functions::FunctionValues,
    power: f32,
    object: u32,
}

impl DeviceFunctions {
    /// Device `index` of `objects`, or none for an object that is no device.
    pub fn of(objects: &LevelObjects, index: usize) -> Option<Self> {
        let device = objects.objects.get(index)?.device?;
        let functions = objects.definition_of(index).and_then(|d| d.functions.clone());
        Some(Self::new(functions, objects.rest_inputs(index), device.power, index as u32))
    }

    /// `functions` read from `inputs` (a placement's rest inputs) for a
    /// device at `power`, object `object`.
    pub fn new(functions: Option<Arc<crate::objects::object_functions::ObjectFunctions>>, inputs: crate::objects::object_functions::FunctionValues, power: f32, object: u32) -> Self {
        Self { functions, inputs, power, object }
    }

    /// The device's function values with its position at `position`
    /// ([`device_function_values`]), its functions read at `time`.
    pub fn values_at(&self, position: f32, time: f32) -> crate::objects::object_functions::FunctionValues {
        device_function_values(self.functions.as_deref(), &self.inputs, position, self.power, time, self.object)
    }

    /// `object_get_function_value` of `name` with its position at
    /// `position`, `time` seconds in: the value and whether it is on.
    pub fn value_at(&self, name: &str, position: f32, time: f32) -> (f32, bool) {
        let inputs = || device_inputs(&self.inputs, position);
        crate::objects::object_functions::rest_value(self.functions.as_deref(), name, inputs, time, self.object, None)
    }

    /// The functions its definition makes.
    pub(crate) fn functions(&self) -> Option<&crate::objects::object_functions::ObjectFunctions> {
        self.functions.as_deref()
    }
}

/// A placement's rest `inputs` with the device's position at `position`:
/// `position`, and `loop` (`position <= 0.9`).
fn device_inputs(inputs: &crate::objects::object_functions::FunctionValues, position: f32) -> crate::objects::object_functions::FunctionValues {
    let mut inputs = inputs.clone();
    inputs.insert("position".to_owned(), position.clamp(0.0, 1.0));
    inputs.insert("loop".to_owned(), f32::from(u8::from(position <= 0.9)));
    inputs
}

/// A device's function values with its position at `position` and its power
/// at `power`: what its definition's `functions` make from `inputs` with
/// `position` and `loop` (`position <= 0.9`) following the position, and the
/// device's own exports `position` and `power` as they stand
/// (`device_compute_function_value`, MCC `0x1409D7C50`: `position` the
/// device's position, `power` its power; Halo 4 `0x1412BBD00` the same).
pub fn device_function_values(
    functions: Option<&crate::objects::object_functions::ObjectFunctions>,
    inputs: &crate::objects::object_functions::FunctionValues,
    position: f32,
    power: f32,
    time: f32,
    object: u32,
) -> crate::objects::object_functions::FunctionValues {
    let inputs = device_inputs(inputs, position);
    let mut values = functions.map(|f| f.values_at_rest(&inputs, &[], time, object)).unwrap_or_default();
    values.insert("position".to_owned(), position);
    values.insert("power".to_owned(), power);
    values
}

/// A machine definition's gear rates (powered, depowered) and whether it
/// drops its repeating animation's last frame ([`GEAR_DROPS_LAST_FRAME`], by
/// option name: only H2A's flags name it), or none for a machine of another
/// type.
pub fn gear_rates(p: &BackendTags, definition: &TagReference) -> Option<(f32, f32, bool)> {
    let tag = p.read_reference(definition).ok()?;
    let root = tag.root();
    if root.read_enum_option("type").as_deref() != Some("gear") {
        return None;
    }
    let device = root.field("device")?.as_struct()?;
    let rate = |name: &str| device_position_velocity(device.read_real(name).unwrap_or(0.0));
    let drops = root.field("flags").and_then(|f| f.flag(GEAR_DROPS_LAST_FRAME)).is_some_and(|f| f.is_set());
    Some((rate("position transition time"), rate("depowered position transition time"), drops))
}

/// Whether a clip of the JMA-family `kind` is a replacement (`JMR`, `JMRX`).
pub fn is_replacement(kind: &str) -> bool {
    kind.starts_with("JMR")
}

/// A base animation's frame `base` (rows named by `base_names`) laid over
/// each of `frames` (named by `skeleton_names`): every node it names takes
/// its transform; the rest keep theirs.
pub fn lay_base_frame(skeleton_names: &[String], frames: &mut [Vec<PreviewNodeTransform>], base_names: &[String], base: &[PreviewNodeTransform]) {
    let from: Vec<Option<&PreviewNodeTransform>> =
        skeleton_names.iter().map(|name| base_names.iter().position(|other| other == name).and_then(|at| base.get(at))).collect();
    for frame in frames.iter_mut() {
        for (row, from) in frame.iter_mut().zip(&from) {
            if let Some(from) = from {
                *row = **from;
            }
        }
    }
}

#[cfg(test)]
mod device_motion_tests {
    use super::*;
    use blam_tags::animation::{AnimationGraph, GraphAction, GraphActionAnimation, GraphMode, GraphSet, GraphWeaponClass, GraphWeaponType};

    fn position_graph(action: GraphActionAnimation, overlay: GraphActionAnimation) -> AnimationGraph {
        let slot = |animation| GraphAction { label: "position".into(), animation };
        let set = GraphSet { label: "any".into(), actions: vec![slot(action)], overlays: vec![slot(overlay)], ..Default::default() };
        let kind = GraphWeaponType { label: "any".into(), sets: vec![set] };
        let class = GraphWeaponClass { label: "any".into(), weapon_types: vec![kind] };
        AnimationGraph { modes: vec![GraphMode { label: "any".into(), weapon_classes: vec![class] }] }
    }

    fn position_clip_entry(name: &str) -> PreviewAnimationEntry {
        PreviewAnimationEntry { name: name.into(), frame_count: 10, kind: "JMA", playable: true }
    }

    #[test]
    fn position_channel_uses_the_action_id_then_the_overlay_in_the_default_set() {
        let clips = ["device:position", "any:idle", "any:position"].map(position_clip_entry);
        let local = |animation_index| GraphActionAnimation { graph_index: -1, animation_index };
        let resolve = |action, overlay| halo4_position_slots(&position_graph(action, overlay), &clips, &[(0, 0), (0, 1), (0, 2)], &[]);
        assert_eq!(resolve(local(1), local(2)), [Some(1), Some(2)], "the action may bind a clip named idle");
        assert_eq!(resolve(local(-1), local(2)), [None, Some(2)]);
        assert_eq!(resolve(local(-1), local(-1)), [None, None], "a similar name is not a binding");
    }

    #[test]
    fn position_slots_resolve_inherited_ids_by_owner_and_row() {
        let clips = ["child:idle", "parent:position", "ancestor:position"].map(position_clip_entry);
        // Runtime slot 0 refers to the second ancestor in the preview chain.
        let graph = position_graph(
            GraphActionAnimation { graph_index: 0, animation_index: 0 },
            GraphActionAnimation { graph_index: 1, animation_index: 0 },
        );
        let order = [(0, 0), (1, 0), (2, 0)];
        assert_eq!(halo4_position_slots(&graph, &clips, &order, &[Some(2), Some(1)]), [Some(2), Some(1)]);
        assert_eq!(halo4_position_slots(&graph, &clips, &order, &[None, Some(1)]), [None, Some(1)]);
        assert_eq!(halo4_position_slots(&graph, &clips, &order, &[]), [None, None]);
    }

    #[test]
    fn an_ineligible_position_action_leaves_the_overlay_available() {
        let mut clips = ["shared:name", "parent:position", "ancestor:position"].map(position_clip_entry);
        clips[2].playable = false;
        // Preview inheritance hid the parent's row 0 because of the child's
        // name override; row 1 still exists, as does the ancestor's row 0.
        let order = [(0, 0), (1, 1), (2, 0)];
        for (graph_index, animation_index) in [(0, 0), (1, 0), (2, 0), (-2, 0), (-1, 1), (0, -1)] {
            let graph = position_graph(
                GraphActionAnimation { graph_index, animation_index },
                GraphActionAnimation { graph_index: 0, animation_index: 1 },
            );
            assert_eq!(halo4_position_slots(&graph, &clips, &order, &[Some(1), Some(2)]), [None, Some(1)]);
        }
    }

    /// The postprocess: a time becomes its rate, floored at a tick (1/30 s);
    /// 0 stays 0. The cyberdyne fan's 0.6 s is 5/3 a second.
    #[test]
    fn transition_times_become_rates() {
        assert!((device_position_velocity(0.6) - 1.0 / 0.6).abs() < 1e-6);
        assert_eq!(device_position_velocity(0.0), 0.0);
        assert!((device_position_velocity(0.01) - 30.0).abs() < 1e-3, "floored at a tick");
        assert!((gear_velocity(1.0, 2.0, 0.5) - 2.0).abs() < 1e-6);
        assert!((gear_velocity(0.0, 2.0, 0.5) - 0.5).abs() < 1e-6);
    }

    /// A gear's position runs from its start and wraps at 1; a velocity
    /// within the epsilon holds it. The frame is the ratio of the last frame,
    /// clamped.
    #[test]
    fn a_gear_turns_round_and_frames_follow_the_ratio() {
        let v = device_position_velocity(0.6);
        assert_eq!(gear_position(0.0, v, 0.0, 1.0), 0.0);
        assert!((gear_position(0.0, v, 0.3, 1.0) - 0.5).abs() < 1e-5);
        assert!((gear_position(0.0, v, 0.9, 1.0) - 0.5).abs() < 1e-5, "wrapped once");
        assert!((gear_position(0.25, v, 0.0, 1.0) - 0.25).abs() < 1e-6);
        assert_eq!(gear_position(0.25, 0.000_05, 100.0, 1.0), 0.25, "too slow to move");
        assert_eq!(device_frame_position(0.5, 100), 49.5);
        assert_eq!(device_frame_position(1.5, 100), 99.0);
        assert_eq!(device_frame_position(-1.0, 100), 0.0);
    }

    /// The rows turn with the clock: a two-node model whose child spins a
    /// quarter turn a frame over five frames moves its child's rows between
    /// two times, and the root's stay put. The control: at velocity 0 the
    /// rows at both times are the same.
    #[test]
    fn rows_follow_the_clock() {
        use blam_tags::math::RealQuaternion;
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let node = |name: &str, parent: i16| RenderModelPreviewNode { name: name.to_owned(), parent, bind_rotation: [0.0, 0.0, 0.0, 1.0], bind_translation: [0.0; 3], inverse_bind: identity };
        let nodes = vec![node("fan_cage", -1), node("fan", 0)];
        let names = vec!["fan_cage".to_owned(), "fan".to_owned()];
        let turn = |k: f32| {
            let half = k * std::f32::consts::FRAC_PI_4;
            let q = RealQuaternion { i: 0.0, j: 0.0, k: half.sin(), w: half.cos() };
            PreviewNodeTransform { rotation: q.to_array(), translation: [0.0; 3], scale: 1.0 }
        };
        let rest = PreviewNodeTransform { rotation: [0.0, 0.0, 0.0, 1.0], translation: [0.0; 3], scale: 1.0 };
        let frames: Vec<Vec<PreviewNodeTransform>> = (0..5).map(|f| vec![rest, turn(f as f32)]).collect();
        let moving = DeviceAnimation::new(&nodes, &names, &frames, 0.0, 1.0);
        let (early, late) = (moving.rows_at(0.0), moving.rows_at(0.25));
        assert_eq!(early[..3], late[..3], "the cage stays");
        assert!((early[3][0] - 1.0).abs() < 1e-5, "frame 0 is the bind pose: {early:?}");
        // A quarter of the way is frame 1: a quarter turn, x onto y.
        assert!(late[3][0].abs() < 1e-5 && (late[4][0] - 1.0).abs() < 1e-5, "{late:?}");
        let still = DeviceAnimation::new(&nodes, &names, &frames, 0.0, 0.0);
        assert_eq!(still.rows_at(0.0), still.rows_at(0.25), "control: no velocity, no turn");
    }

    /// H2A's flag wraps a gear one frame short: a 4-frame clip wraps at
    /// 3/4; the control, without the flag, at 1.
    #[test]
    fn a_gear_that_drops_its_last_frame_wraps_short() {
        assert_eq!(gear_wrap(true, 4), 0.75);
        assert_eq!(gear_wrap(false, 4), 1.0, "control");
        assert!((gear_position(0.0, 1.0, 0.8, 0.75) - 0.05).abs() < 1e-5);
        assert!((gear_position(0.0, 1.0, 0.8, 1.0) - 0.8).abs() < 1e-5);
    }

    /// A device's values follow the position it is given: `position`,
    /// `loop` (`position <= 0.9`) and `power` as they stand; an export of
    /// its own (a constant here) holds. The control: the same makings at
    /// another position give another `position` and `loop`.
    #[test]
    fn device_values_follow_the_position() {
        use crate::objects::object_functions::halo3::{DeviceRestValues, halo3_rest_inputs, halo3_test_functions};
        let functions = Arc::new(halo3_test_functions(*b"mach", 0, &[("position", "glow", 0.25), ("loop", "spin", 1.0)]));
        let inputs = halo3_rest_inputs(3, None, Some(DeviceRestValues { position: 0.0, power: 1.0 }));
        let device = DeviceFunctions::new(Some(functions), inputs, 1.0, 3);
        let (early, late) = (device.values_at(0.2, 0.0), device.values_at(0.95, 0.0));
        assert_eq!((early["position"], early["power"], early["glow"]), (0.2, 1.0, 0.25), "{early:?}");
        assert_eq!(late["position"], 0.95, "control: another position");
        assert_ne!(early.get("loop"), late.get("loop"), "`loop` flips past 0.9: {early:?} {late:?}");
    }

    /// A base frame laid over a pose: every node it names takes its
    /// transform in every frame; the control: a node it does not name keeps
    /// each frame's own.
    #[test]
    fn a_base_power_frame_replaces_the_nodes_it_names() {
        let at = |x: f32| PreviewNodeTransform { rotation: [0.0, 0.0, 0.0, 1.0], translation: [x, 0.0, 0.0], scale: 1.0 };
        let names = vec!["root".to_owned(), "arm".to_owned()];
        let mut frames = vec![vec![at(0.0), at(1.0)], vec![at(0.5), at(2.0)]];
        lay_base_frame(&names, &mut frames, &["arm".to_owned()], &[at(9.0)]);
        assert_eq!(frames[0][1].translation[0], 9.0);
        assert_eq!(frames[1][1].translation[0], 9.0);
        assert_eq!((frames[0][0].translation[0], frames[1][0].translation[0]), (0.0, 0.5), "control: `root` keeps its own");
    }
}
