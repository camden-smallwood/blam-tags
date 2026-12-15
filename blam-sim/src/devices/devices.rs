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
