//! Lightning widgets: their markers, bolts and quads.

use std::sync::Arc;

use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::{cross, nonzero_unit};
use blam_tags::TagStruct;
use crate::effects::classic_effects::{CeSprite, CeSpriteLook};
use crate::math::random_math_halo1::CeRandom;
use crate::objects::antennas::reference;
use crate::tag_files::tag_fields::function_slot_of;
use super::{SpriteAt, additive};

/// One of a `lightning`'s `markers`.
#[derive(Debug, Clone, PartialEq)]
pub struct CeLightningMarker {
    pub marker: String,
    /// `not connected to next marker`: a bolt ends here.
    pub ends: bool,
    pub octaves: u32,
    pub bounds: [f32; 3],
    pub jitter: f32,
    pub thickness: f32,
    /// Alpha, red, green, blue.
    pub tint: [f32; 4],
}

/// A `lightning` widget: bolts from marker to marker, re-seeded each tick.
#[derive(Debug, Clone, PartialEq)]
pub struct CeLightningDefinition {
    pub markers: Vec<CeLightningMarker>,
    pub count: usize,
    /// `A out`.. of the jitter, thickness and brightness scales, and the
    /// change color that tints it.
    pub jitter_source: Option<usize>,
    pub thickness_source: Option<usize>,
    pub tint_source: Option<usize>,
    pub brightness_source: Option<usize>,
    pub look: Arc<CeSpriteLook>,
    pub image: u16,
}

pub(super) fn read_lightning(root: TagStruct<'_>) -> Option<CeLightningDefinition> {
    let found = root.elements("markers")
        .iter()
        .map(|entry| {
            let marker = entry.read_string("attachment marker").unwrap_or_default();
            let bounds = match entry
                .field("random position bounds")
                .and_then(|field| field.value())
            {
                Some(blam_tags::TagFieldData::RealVector3d(vector)) => {
                    [vector.i, vector.j, vector.k]
                }
                _ => [0.0; 3],
            };
            let [red, green, blue, alpha] = entry.argb("tint");
            CeLightningMarker {
                marker,
                ends: entry.has_flag("flags", "not connected to next marker"),
                octaves: entry
                    .read_int_any("octaves to next marker")
                    .unwrap_or(0)
                    .clamp(0, 8) as u32,
                bounds,
                jitter: entry.read_real("random jitter").unwrap_or(0.0),
                thickness: entry.read_real("thickness").unwrap_or(0.0),
                tint: [alpha, red, green, blue],
            }
        })
        .collect::<Vec<_>>();
    if found.is_empty() {
        return None;
    }
    let bitmap = reference(root, "bitmap")?;
    let look = match root.elements("shader").first() {
        Some(&shader) => CeSpriteLook::read(shader, bitmap, None),
        None => additive(bitmap, false),
    };
    let source_of = |name: &str| function_slot_of(root, name);
    Some(CeLightningDefinition {
        markers: found,
        // 0x5A52B0 supplies a bolt even when the authored count is zero.
        count: root.read_int_any("count").unwrap_or(0).max(1) as usize,
        jitter_source: source_of("jitter scale source"),
        thickness_source: source_of("thickness scale source"),
        tint_source: source_of("tint modulation source"),
        brightness_source: source_of("brightness scale source"),
        look,
        image: 0,
    })
}

/// What the lightning's functions make of every bolt this frame: its
/// thickness and brightness scales and its tint.
#[derive(Clone, Copy)]
pub struct BoltLook {
    pub thickness_scale: f32,
    pub brightness_scale: f32,
    pub tint: [f32; 3],
}

/// A point of a bolt: place, thickness, and tint (alpha first).
#[derive(Debug, Clone, Copy)]
pub struct BoltPoint {
    pub place: [f32; 3],
    pub thickness: f32,
    pub tint: [f32; 4],
}

impl CeLightningDefinition {
    /// `lightning_submit`: `count` bolts through the markers, each displaced
    /// across the view at every octave, drawn wherever one ends. Added to
    /// `quads`, which the caller keeps from one lightning to the next.
    pub(super) fn quads(
        &self,
        outputs: &[f32; 4],
        change_colors: &[[f32; 3]; 4],
        frames: &[[f32; 12]],
        seed: u32,
        sprite: &SpriteAt<'_>,
        quads: &mut Vec<CeSprite>,
    ) {
        let mut random = CeRandom(seed | 1);
        let value = |source: Option<usize>| source.map_or(1.0, |slot| outputs[slot]);
        let jitter_scale = value(self.jitter_source);
        let thickness_scale = value(self.thickness_source);
        let brightness_scale = value(self.brightness_source);
        let tint = self
            .tint_source
            .map_or([1.0; 3], |slot| change_colors[slot]);
        // `lightning_offset_marker_position`, within the marker's bounds.
        let placed = |frame: &[f32; 12], marker: &CeLightningMarker, random: &mut CeRandom| {
            let offset = std::array::from_fn(|axis| (random.next() * 2.0 - 1.0) * marker.bounds[axis]);
            transform_point(frame, offset)
        };
        // Each bolt clears it before its first point.
        let mut points: Vec<BoltPoint> = Vec::new();
        for _ in 0..self.count {
            let mut fresh = true;
            for (at, marker) in self.markers.iter().enumerate() {
                if fresh {
                    points.clear();
                    points.push(BoltPoint {
                        place: placed(&frames[at], marker, &mut random),
                        thickness: marker.thickness,
                        tint: marker.tint,
                    });
                    fresh = false;
                }
                // `lightning_submit` (HCEX 0x8380A0C0) draws a chain only
                // past its third point, and starts afresh only when it drew:
                // a shorter chain carries on, its next hop from the last
                // point placed.
                if marker.ends || at + 1 == self.markers.len() {
                    if points.len() > 3 {
                        let look = BoltLook {
                            thickness_scale,
                            brightness_scale,
                            tint,
                        };
                        self.strip(&points, look, random.next(), sprite, quads);
                        fresh = true;
                    }
                    continue;
                }
                // To the next marker, `1 << octaves` steps, by halves.
                let to = &self.markers[at + 1];
                let end = BoltPoint {
                    place: placed(&frames[at + 1], to, &mut random),
                    thickness: to.thickness,
                    tint: to.tint,
                };
                let start = points.len() - 1;
                let steps = 1usize << marker.octaves;
                points.resize(start + steps + 1, end);
                let along: [f32; 3] =
                    std::array::from_fn(|axis| end.place[axis] - points[start].place[axis]);
                let across = nonzero_unit(cross(along, sprite.view.forward)).unwrap_or([0.0, 0.0, 1.0]);
                let mut amplitude = 1.0;
                for level in 1..=marker.octaves {
                    let half = 1usize << (marker.octaves - level);
                    let mut middle = half;
                    while middle < steps {
                        let (low, high) =
                            (points[start + middle - half], points[start + middle + half]);
                        let t = middle as f32 / steps as f32;
                        let reach = ((to.jitter - marker.jitter) * t + marker.jitter)
                            * amplitude
                            * jitter_scale;
                        let push = (random.next() * 2.0 - 1.0) * reach;
                        points[start + middle] = BoltPoint {
                            place: std::array::from_fn(|axis| {
                                (low.place[axis] + high.place[axis]) * 0.5 + across[axis] * push
                            }),
                            thickness: (low.thickness + high.thickness) * 0.5,
                            tint: std::array::from_fn(|channel| {
                                (low.tint[channel] + high.tint[channel]) * 0.5
                            }),
                        };
                        middle += half * 2;
                    }
                    amplitude *= 0.5;
                }
            }
        }
    }

    /// One strip of a bolt, facing the camera, `u` started at random.
    fn strip(
        &self,
        points: &[BoltPoint],
        look: BoltLook,
        start_u: f32,
        sprite: &SpriteAt<'_>,
        quads: &mut Vec<CeSprite>,
    ) {
        let view = sprite.view;
        let BoltLook {
            thickness_scale,
            brightness_scale,
            tint,
        } = look;
        let last = points.len() - 1;
        let step = 1.0 / points.len() as f32;
        let vertex = |at: usize| {
            let previous = points[at.saturating_sub(1)].place;
            let next = points[(at + 1).min(last)].place;
            let along: [f32; 3] = std::array::from_fn(|axis| next[axis] - previous[axis]);
            let across = nonzero_unit(cross(along, view.forward)).unwrap_or([0.0; 3]);
            let point = points[at];
            let width = point.thickness * thickness_scale;
            let u = at as f32 * step + start_u;
            let side = |sign: f32, v: f32| -> [f32; 5] {
                let [x, y, z] =
                    std::array::from_fn(|axis| point.place[axis] + across[axis] * width * sign);
                [x, y, z, u, v]
            };
            let [alpha, red, green, blue] = point.tint;
            (
                side(1.0, 0.0),
                side(-1.0, 1.0),
                [
                    red * tint[0],
                    green * tint[1],
                    blue * tint[2],
                    alpha * brightness_scale,
                ],
            )
        };
        let first = quads.len();
        for at in 0..last {
            let (top, bottom, near) = vertex(at);
            let (next_top, next_bottom, far) = vertex(at + 1);
            let [near, far] = [near, far].map(|color| color.map(|channel| channel.clamp(0.0, 1.0)));
            let color = std::array::from_fn(|channel| (near[channel] + far[channel]) * 0.5);
            quads.push(sprite.quad([top, next_top, bottom, next_bottom], color));
        }
        let middle = bolt_middle(points);
        for quad in &mut quads[first..] {
            quad.center = middle;
        }
    }
}

/// What a strip is sorted by: the middle of the bounds of its points, not of
/// its corners (CE Sapien's lightning draw, 0x739C91 to 0x739D7D, takes the
/// least and most of each point's place and hands their mean to the
/// transparent geometry submit at 0x739E21).
pub(super) fn bolt_middle(points: &[BoltPoint]) -> [f32; 3] {
    let (least, most) = points.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |(least, most), point| {
        (std::array::from_fn(|axis| least[axis].min(point.place[axis])), std::array::from_fn(|axis| most[axis].max(point.place[axis])))
    });
    std::array::from_fn(|axis| (least[axis] + most[axis]) * 0.5)
}

