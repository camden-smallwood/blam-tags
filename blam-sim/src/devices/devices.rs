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

/// A device placement's position at rest: its position group's `initial
/// value`, else 1 when `initially open`, else 0 (CE MCC `0x51C6E0`, H2 M
/// `0x8A9160`, ODST M `0x140B3AC10`); none for a placement that is not a
/// device.
pub fn device_position(m: &ScenarioModel, p: &Placement) -> Option<f32> {
    if !p.kind.is_device() {
        return None;
    }
    let d = p.device.as_ref()?;
    Some(match d.position_group.and_then(|g| m.device_groups.get(usize::from(g))) {
        Some(g) => g.initial_value,
        None if d.initially_open => 1.0,
        None => 0.0,
    })
}

/// A device placement's rest values (H3 G `0x180394554`): `position` when
/// known (an object created from the placement carries it), else
/// [`device_position`]'s rule; power from its power group's `initial value`,
/// else 0 when `initially off`, else 1.
pub fn device_rest(m: &ScenarioModel, p: &Placement, position: Option<f32>) -> Option<DeviceRest> {
    let device = p.device.as_ref()?;
    let group = |g: Option<u16>| g.and_then(|g| m.device_groups.get(usize::from(g))).map(|g| g.initial_value);
    let position = position.or_else(|| group(device.position_group)).unwrap_or(if device.initially_open { 1.0 } else { 0.0 });
    let power = group(device.power_group).unwrap_or(if device.initially_off { 0.0 } else { 1.0 });
    Some(DeviceRest { position, power, reversed: device.position_reversed })
}

// ---------------------------------------------------------------------------
// A device's motion: rates, a gear's turn, the playback ratio of its pose
// (`device_update`, Ares `devices.cpp:326`; `machine_update`,
// `device_machines.cpp:386`; the postprocess MCC `0x1409E0EF0`) and its
// function values (`device_compute_function_value`, MCC `0x1409D7C50`)

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use crate::animations::animation_pose::{PreviewNodeTransform, blend_transforms};
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::object_placement::LevelObjects;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// The animation a device's position plays (`device:position`).
pub const DEVICE_POSITION_ANIMATION: &str = "device:position";

/// The animation a device's power plays (`device:power`).
pub const DEVICE_POWER_ANIMATION: &str = "device:power";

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
    let mut inputs = inputs.clone();
    inputs.insert("position".to_owned(), position.clamp(0.0, 1.0));
    inputs.insert("loop".to_owned(), f32::from(u8::from(position <= 0.9)));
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
