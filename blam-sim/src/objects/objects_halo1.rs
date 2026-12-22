//! Halo CE vehicle physics used by the object's model origin.

use blam_tags::{TagLoadError, TagStruct};

use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// Center of mass in the model's space before the placement is applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehiclePhysics {
    pub center_of_mass: [f32; 3],
}

impl RuntimeTag for VehiclePhysics {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        Ok(Self::read(&tag.root()))
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl VehiclePhysics {
    fn read(physics: &TagStruct<'_>) -> Self {
        // physics_postprocess (MCC Sapien 0x5A28A0) redistributes mass by
        // the relative weights before calculating the center.
        let points = physics.elements("mass points");
        let weighted = points.into_iter().map(|point| (point.read_point3d("position").to_array(), point.real("relative mass")));
        Self { center_of_mass: weighted_center(weighted).unwrap_or_else(|| physics.read_point3d("center of mass").to_array()) }
    }
}

fn weighted_center(points: impl IntoIterator<Item = ([f32; 3], f32)>) -> Option<[f32; 3]> {
    let mut center = [0.0; 3];
    let mut mass = 0.0;
    for (position, relative_mass) in points {
        for axis in 0..3 {
            center[axis] += position[axis] * relative_mass;
        }
        mass += relative_mass;
    }
    if mass > 0.0 && mass.is_finite() {
        let center = center.map(|coordinate| coordinate / mass);
        if center.iter().all(|coordinate| coordinate.is_finite()) {
            return Some(center);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::weighted_center;

    #[test]
    fn center_of_mass_uses_relative_weights() {
        assert_eq!(weighted_center([([2.0, -4.0, 6.0], 1.0), ([6.0, 0.0, 2.0], 3.0)]), Some([5.0, -1.0, 3.0]));
        assert_eq!(weighted_center([([1.0; 3], 0.0)]), None);
    }
}
