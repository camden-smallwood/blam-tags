//! Ares `sound/sound_acoustics_definitions`: the scenario's acoustic
//! volumes (Halo 3 / ODST acoustic spaces as trigger-volume boxes, ODST
//! sector volumes and Reach / Halo 4 acoustic sectors and dumplings as
//! outlines extruded by `height`; a sector's `sink` is not applied **\[U\]**)
//! and Reach / Halo 4 acoustic transitions (the portal rectangle at `center`,
//! `half width` along `up × forward`, `half height` along `up`; the tools
//! compute these fields, and the scenario's sound scenery resource wins over
//! the inline block, as the engine merges resources).

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use blam_tags::math::real_math::{cross, dot, minus as sub, plus as add, scaled as scale};
use blam_tags::math::matrix_math::euler_basis;
use crate::scenario::scenario_lights::elements_of;
use blam_tags::math::real_math::unit_by_reciprocal_over_pico as normalize;
use crate::scenario::scenario_resources::resource_references;
use crate::scenario::scenario_subjects::{SubjectBlockId, SubjectElement, SubjectOrientation, SubjectRef, SubjectShape};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AcousticKind {
    Space,
    Sector,
    AtmosphereDumpling,
    WeatherDumpling,
}

impl AcousticKind {
    pub fn block(self) -> SubjectBlockId {
        match self {
            AcousticKind::Space => SubjectBlockId::AcousticSpace,
            AcousticKind::Sector => SubjectBlockId::AcousticSector,
            AcousticKind::AtmosphereDumpling => SubjectBlockId::AtmosphereDumpling,
            AcousticKind::WeatherDumpling => SubjectBlockId::WeatherDumpling,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            AcousticKind::Space => "Acoustic spaces",
            AcousticKind::Sector => "Acoustic sectors",
            AcousticKind::AtmosphereDumpling => "Atmosphere dumplings",
            AcousticKind::WeatherDumpling => "Weather dumplings",
        }
    }

}

/// A volume's shape in the world.
#[derive(Debug, Clone, PartialEq)]
pub enum VolumeShape {
    /// From `corner` to `extents` along the (unit) axes.
    Box { corner: [f32; 3], axes: [[f32; 3]; 3], extents: [f32; 3] },
    /// An outline extruded up by `height` (0: the outline alone).
    Prism { points: Vec<[f32; 3]>, height: f32 },
}

/// One acoustic volume or dumpling.
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticVolume {
    pub kind: AcousticKind,
    pub subject: SubjectRef,
    pub name: Option<String>,
    pub shape: VolumeShape,
}

impl AcousticVolume {
    /// A point inside it, for its label and go-to.
    pub fn centre(&self) -> [f32; 3] {
        match &self.shape {
            VolumeShape::Box { corner, axes, extents } => (0..3).fold(*corner, |p, k| add(p, scale(axes[k], extents[k] * 0.5))),
            VolumeShape::Prism { points, height } => {
                let n = points.len().max(1) as f32;
                let mean = points.iter().fold([0.0; 3], |a, &p| add(a, p));
                add(scale(mean, 1.0 / n), [0.0, 0.0, height * 0.5])
            }
        }
    }
}

/// One acoustic transition (Reach, Halo 4).
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticTransition {
    pub index: usize,
    pub center: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub half_width: f32,
    pub half_height: f32,
}

impl AcousticTransition {
    /// The rectangle's corners, in loop order.
    pub fn corners(&self) -> [[f32; 3]; 4] {
        let right = normalize(cross(self.up, self.forward));
        let up = normalize(self.up);
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| add(add(self.center, scale(right, x * self.half_width)), scale(up, y * self.half_height)))
    }
}

/// A trigger-volume box's axes: forward, left = up × forward, up (P1-E;
/// world up made perpendicular when the row reads none).
pub fn box_axes(orientation: &SubjectOrientation) -> [[f32; 3]; 3] {
    let (forward, up) = match orientation {
        SubjectOrientation::Basis { forward, up } => (forward.to_array(), up.map(|u| u.to_array())),
        SubjectOrientation::Euler(angles) => {
            let b = euler_basis(*angles);
            (b[0], Some(b[2]))
        }
        _ => ([1.0, 0.0, 0.0], None),
    };
    let forward = normalize(forward);
    let up = normalize(up.unwrap_or_else(|| {
        let world = [0.0, 0.0, 1.0];
        let along = dot(world, forward);
        sub(world, scale(forward, along))
    }));
    [forward, normalize(cross(up, forward)), up]
}

/// An acoustic element's volume.
pub fn volume_of(kind: AcousticKind, e: &SubjectElement) -> Option<AcousticVolume> {
    let points = |points: &[blam_tags::math::RealPoint3d]| points.iter().map(|p| p.to_array()).collect::<Vec<_>>();
    let shape = match &e.shape {
        SubjectShape::OrientedBox { extents } => VolumeShape::Box { corner: e.position.to_array(), axes: box_axes(&e.orientation), extents: [extents.x, extents.y, extents.z] },
        SubjectShape::Sector { points: p, .. } => VolumeShape::Prism { points: points(p), height: 0.0 },
        SubjectShape::Polygon { points: p, height } => VolumeShape::Prism { points: points(p), height: *height },
        _ => return None,
    };
    Some(AcousticVolume { kind, subject: SubjectRef::element(e.source.into(), kind.block(), e.index), name: e.name.clone(), shape })
}

/// Reach / Halo 4 `acoustic transitions`: `center`, `forward`, `up`, `half
/// width`, `half height` (tool-computed fields).
pub fn acoustic_transitions(level: &Level, game: GameId, p: &BackendTags, warnings: &mut Vec<String>) -> Vec<AcousticTransition> {
    // Reach, Halo 4 and Halo 2 Anniversary MP keep acoustic sectors and transitions.
    if !matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
        return Vec::new();
    }
    let Ok(scenario) = p.read_tag("scenario", &level.scenario.path) else { return Vec::new() };
    let read = |root: &TagStruct<'_>| -> Option<Vec<AcousticTransition>> {
        root.field("acoustic transitions")?.as_block()?;
        Some(
            elements_of(root, "acoustic transitions")
                .iter()
                .enumerate()
                .map(|(index, e)| AcousticTransition {
                    index,
                    center: e.read_point3d("center").to_array(),
                    forward: e.read_point3d("forward").to_array(),
                    up: e.read_point3d("up").to_array(),
                    half_width: e.read_real("half width").unwrap_or(0.0),
                    half_height: e.read_real("half height").unwrap_or(0.0),
                })
                .collect(),
        )
    };
    let resource = resource_references(scenario.root(), game).into_iter().find(|(r, _)| r.group == Some(u32::from_be_bytes(*b"*sce")));
    if let Some((r, _)) = resource {
        match p.read_reference(&r) {
            Ok(tag) => {
                if let Some(found) = read(&tag.root()) {
                    return found;
                }
            }
            Err(error) => warnings.push(format!("{} {}: {error}", crate::tag_files::reference_group_name(&r), r.path)),
        }
    }
    read(&scenario.root()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::real_math::length;

    /// A transition's rectangle is `2·half width` by `2·half height` about
    /// its centre, perpendicular to its forward.
    #[test]
    fn a_transition_spans_its_half_extents() {
        let t = AcousticTransition { index: 0, center: [1.0, 1.0, 1.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], half_width: 2.0, half_height: 0.5 };
        let c = t.corners();
        let len = |a: [f32; 3], b: [f32; 3]| length(sub(a, b));
        assert!((len(c[0], c[1]) - 4.0).abs() < 1e-5 && (len(c[1], c[2]) - 1.0).abs() < 1e-5);
        assert!(c.iter().all(|p| (p[0] - 1.0).abs() < 1e-5), "in the plane through the centre normal to forward");
    }
}
