//! Halo 2's `liquid`: a beam of sprites along a marker's forward, thrown about
//! by octaves of noise that only time moves. A preview has no projectile to
//! reach, so of the tag's types only `standard` shows, and only when an effect
//! attachment of the object is running it.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::{TagFunction, TagLoadError, TagStruct};
use blam_tags::math::real_math::{clamped_unit, cross, dot};

use crate::effects::effect_world::{CarriedNow, PartKey, RunningPart, WorldStep};
use crate::effects::light_volumes::{VolumeLocation, VolumeQuad, attachment_key, origin};
use crate::effects::light_volumes_halo2::{camera_fade, tag_image};
use crate::effects::tag_image::TagImage;
use crate::math::function_definitions::function_of;
use crate::math::random_math::{high16_times_inverse_65535, lcg_step};
use crate::objects::object_attachments::{Carried, CarriedThings};
use crate::objects::object_placement::ObjectIndex;
use crate::render::rasterizer_glow::read_glow;
use crate::render::render_quads::{facing_quad, screen_axes};
use crate::render::render_view::{View, ViewFrame, view_frame_of};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

pub const OCTAVES: usize = 9;
/// `liquid_arc_state_new`'s random starts, which never need to be the game's.
pub const STARTS: [u32; OCTAVES] = [
    40_503, 11_213, 52_711, 7_919, 31_337, 60_493, 2_741, 18_947, 44_497,
];

/// One of an arc's `cores`.
#[derive(Debug, Clone)]
pub struct LiquidCore {
    pub thickness: TagFunction,
    pub color: TagFunction,
    pub time: TagFunction,
    pub facing: TagFunction,
    pub along: TagFunction,
}

/// One of a `liquid`'s `arcs`.
#[derive(Debug, Clone)]
pub struct LiquidArc {
    /// The number its `sprite count` option names (`16 sprites` is 16).
    pub sprites: usize,
    pub relative_up: bool,
    pub length: f32,
    pub instances: usize,
    pub spread: f32,
    pub rotation_period: f32,
    pub horizontal: TagFunction,
    pub vertical: TagFunction,
    pub negative: f32,
    pub roughness: TagFunction,
    pub frequencies: [f32; OCTAVES],
    pub octaves: [bool; OCTAVES],
    pub range_scale: TagFunction,
    pub brightness_scale: TagFunction,
    pub cores: Vec<LiquidCore>,
    pub image: Option<TagImage>,
    noise_weights: Vec<[f32; OCTAVES]>,
}

#[derive(Debug)]
pub struct LiquidDefinition {
    pub falloff: [f32; 2],
    pub arcs: Vec<LiquidArc>,
}

impl RuntimeTag for LiquidDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let glow = read_glow(cx);
        let arcs = if root.read_enum_option("type").as_deref() == Some("standard") {
            root.elements("arcs").into_iter().filter_map(|arc| read_arc(arc, glow.as_ref())).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            falloff: [root.real("falloff distance from camera"), root.real("cutoff distance from camera")],
            arcs,
        })
    }

    fn heap_bytes(&self) -> usize {
        self.arcs.capacity() * (size_of::<LiquidArc>() + 5 * 96) + self.arcs.iter().map(|arc| {
            arc.noise_weights.capacity() * size_of::<[f32; OCTAVES]>() + arc.cores.capacity() * (size_of::<LiquidCore>() + 5 * 96)
        }).sum::<usize>()
    }
}

#[derive(Default)]
pub struct LiquidWorld {
    attached: Vec<Carried<LiquidDefinition>>,
    runs: BTreeMap<PartKey, (Arc<LiquidDefinition>, VolumeLocation)>,
}

impl LiquidWorld {
    pub(crate) fn new(carried: &CarriedThings) -> Self {
        Self { attached: carried.liquids.clone(), ..Self::default() }
    }

    pub(crate) fn replace_objects(&mut self, family: &[ObjectIndex], carried: &CarriedThings) {
        self.runs.retain(|_, (_, location)| location.now().object.is_none_or(|object| !family.contains(&object)));
        self.attached.retain(|item| !family.contains(&item.at.object));
        self.attached.extend(carried.liquids.iter().filter(|item| family.contains(&item.at.object)).cloned());
    }

    /// What `family` hangs on itself is now `liquids`: it draws other
    /// permutations. The runs are made anew each step.
    pub(crate) fn rehang(&mut self, family: &[ObjectIndex], liquids: Vec<Carried<LiquidDefinition>>) {
        self.attached.retain(|item| !family.contains(&item.at.object));
        self.attached.extend(liquids);
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        self.runs.clear();
        let mut slots = BTreeMap::<ObjectIndex, u32>::new();
        // Effect parts scale the widget already carried by the object (`sub_515280`).
        for item in &self.attached {
            let slot = slots.entry(item.at.object).or_default();
            let key = attachment_key(item.at.object, *slot);
            *slot += 1;
            if !item.definition.arcs.is_empty()
                && let Some(location) = VolumeLocation::attached(item, cx)
                && location.now().scales[0].or_zero() > 0.0
            {
                self.runs.insert(key, (Arc::clone(&item.definition), location));
            }
        }
    }

    pub fn moves(&self) -> bool {
        !self.runs.is_empty()
    }

    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, LiquidDefinition>> {
        self.runs.iter().map(|(&key, (definition, location))| location.part(key, definition, 0.0))
    }

    pub fn quads(&self, key: PartKey, view: &View, out: &mut Vec<VolumeQuad>) {
        let Some((definition, location)) = self.runs.get(&key) else { return };
        let view = view_frame_of(view);
        let mut scratch = LiquidScratch::default();
        definition.draw(&location.now(), &view, &mut scratch, out);
    }
}

fn read_arc(arc: TagStruct<'_>, glow: Option<&TagImage>) -> Option<LiquidArc> {
    let sprites: usize = arc
        .read_enum_option("sprite count")?
        .split(' ')
        .next()?
        .parse()
        .ok()?;
    let cores = arc.elements("cores").into_iter().filter_map(|core| {
        Some(LiquidCore {
            thickness: function_of(core, "thickness")?,
            color: function_of(core, "color")?,
            time: function_of(core, "brightness-time")?,
            facing: function_of(core, "brightness-facing")?,
            along: function_of(core, "along-axis scale")?,
        })
    });
    if !sprites.is_power_of_two() || sprites > 1 << OCTAVES {
        return None;
    }
    let roughness = function_of(arc, "roughness")?;
    let noise_weights = (0..=sprites).map(|at| {
        let along = at as f32 / sprites as f32;
        let roughness = roughness.evaluate(along, 0.0);
        std::array::from_fn(|octave| 2.0_f32.powf(-(1.0 - roughness) * octave as f32))
    }).collect();
    Some(LiquidArc {
        sprites,
        relative_up: arc.has_flag("flags", "basis marker-relative"),
        length: arc.read_real("natural length")?,
        instances: arc.read_int_any("instances")?.clamp(0, 8) as usize,
        spread: arc.read_real("instance spread angle")?,
        rotation_period: arc.read_real("instance rotation period")?,
        horizontal: function_of(arc, "horizontal range")?,
        vertical: function_of(arc, "vertical range")?,
        negative: arc.read_real("vertical negative scale")?,
        roughness,
        frequencies: std::array::from_fn(|octave| {
            arc.read_real(&format!("octave {} frequency", octave + 1))
                .unwrap_or(0.0)
        }),
        octaves: std::array::from_fn(|octave| {
            arc.has_flag("octave flags", &format!("octave {}", octave + 1))
        }),
        range_scale: function_of(arc, "range-scale")?,
        brightness_scale: function_of(arc, "brightness-scale")?,
        cores: cores.collect(),
        image: tag_image(arc, glow),
        noise_weights,
    })
}

pub fn scrambled(seed: u32) -> impl FnMut() -> f32 {
    let mut seed = seed;
    move || {
        seed = lcg_step(seed);
        high16_times_inverse_65535(seed) * 2.0 - 1.0
    }
}

impl LiquidArc {
    /// `liquid_build_arc`'s noise: where each of `sprites + 1` points is thrown,
    /// sideways and up, as `-1..1`, into `scratch.noise`. The nine octaves'
    /// seeds step on with `frequency * time` and each blends across three of them.
    fn noise(&self, instance: usize, time: f32, scratch: &mut LiquidScratch) {
        let count = self.sprites;
        let octaves = (count.trailing_zeros() as usize).min(OCTAVES);
        let LiquidScratch {
            sums,
            weights,
            layer,
            noise,
            ..
        } = scratch;
        sums.clear();
        sums.resize(count + 1, [0.0; 2]);
        weights.clear();
        weights.resize(count + 1, 0.0);
        for octave in (0..octaves).filter(|octave| self.octaves[*octave]) {
            let step = count >> octave;
            let moved = self.frequencies[octave].max(0.0) * time;
            let t = moved.fract();
            let seed = (instance as u32) << 8;
            let seed = seed
                .wrapping_add(STARTS[octave])
                .wrapping_add(moved as u32)
                .wrapping_add(octave as u32 * 3);
            let shares = [0.5 - t + t * t * 0.5, t + 0.5 - t * t, t * t * 0.5];
            layer.clear();
            layer.resize(count + 1, [0.0; 2]);
            for (at, share) in shares.into_iter().enumerate() {
                let mut random = scrambled(seed.wrapping_add(at as u32));
                for knot in (0..=count).step_by(step) {
                    layer[knot][0] += random() * share;
                    layer[knot][1] += random() * share;
                }
            }
            if step > 1 {
                let half = step / 2;
                for middle in (half..=count).step_by(step) {
                    layer[middle] = std::array::from_fn(|axis| {
                        (layer[middle - half][axis] + layer[middle + half][axis]) * 0.5
                    });
                }
            }
            // A curve from each middle to the next, with the knot as its handle.
            if step > 2 {
                let half = step / 2;
                for knot in (0..=count).step_by(step) {
                    let before = if knot >= half { knot - half } else { knot };
                    let after = (knot + half).min(count);
                    let (start, handle, end) = (layer[before], layer[knot], layer[after]);
                    for (at, point) in layer.iter_mut().enumerate().take(after).skip(before + 1) {
                        let s = (at + half - knot) as f32 / step as f32;
                        let r = 1.0 - s;
                        *point = std::array::from_fn(|axis| {
                            r * r * start[axis] + 2.0 * s * r * handle[axis] + s * s * end[axis]
                        });
                    }
                }
            }
            for at in 0..=count {
                let weight = self.noise_weights[at][octave];
                sums[at] = std::array::from_fn(|axis| sums[at][axis] + layer[at][axis] * weight);
                weights[at] += weight;
            }
        }
        noise.clear();
        noise.extend(sums.iter().zip(weights.iter()).map(|(sum, weight)| {
            if *weight > 0.0 {
                sum.map(|axis| axis / weight)
            } else {
                [0.0; 2]
            }
        }));
    }

}

impl LiquidDefinition {
    /// `rasterizer_liquid_draw`, a sprite at each point but the last, turned
    /// along the line to the next.
    fn draw(
        &self,
        now: &CarriedNow<'_>,
        view: &ViewFrame,
        scratch: &mut LiquidScratch,
        out: &mut Vec<VolumeQuad>,
    ) {
        // `sub_515280`: what an effect's part of no duration asks for is all
        // of it. `rasterizer_liquid_draw` keeps the scale as a byte and dims
        // the whole arc by it.
        let scale = now.scales[0].or_zero().clamp(0.0, 1.0);
        if scale <= 0.0 {
            return;
        }
        let time = now.time as f32;
        let origin = origin(&now.frame);
        let forward = clamped_unit([now.frame[0], now.frame[1], now.frame[2]]);
        let marker_up = clamped_unit([now.frame[6], now.frame[7], now.frame[8]]);
        let to_eye: [f32; 3] = std::array::from_fn(|axis| view.eye[axis] - origin[axis]);
        let fade = camera_fade(self.falloff, dot(to_eye, to_eye).sqrt());
        let draw = LiquidDraw { origin, forward, marker_up, scale, fade, time };
        for (image, arc) in (0..).zip(&self.arcs) {
            arc.quads(image, &draw, view, scratch, out);
        }
    }
}

struct LiquidDraw {
    origin: [f32; 3],
    forward: [f32; 3],
    marker_up: [f32; 3],
    scale: f32,
    fade: f32,
    time: f32,
}

impl LiquidArc {
    fn quads(&self, image: u16, draw: &LiquidDraw, view: &ViewFrame, scratch: &mut LiquidScratch, out: &mut Vec<VolumeQuad>) {
        let &LiquidDraw { origin, forward, marker_up, scale, fade, time } = draw;
        let arc = self;
        let up = if arc.relative_up {
            marker_up
        } else {
            [0.0, 0.0, 1.0]
        };
        let right = cross(forward, up);
        let reach = arc.range_scale.evaluate(1.0, 0.0);
        let shine = arc.brightness_scale.evaluate(1.0, 0.0) * fade;
        let camera = cross(view.right, view.up);
        let facing = dot(forward, camera).abs();
        let last = arc.sprites;
        for instance in 0..arc.instances {
            let mut end: [f32; 3] =
                std::array::from_fn(|axis| origin[axis] + forward[axis] * arc.length);
            if arc.spread != 0.0 {
                let turn = if arc.rotation_period != 0.0 {
                    time / arc.rotation_period
                } else {
                    0.0
                };
                let angle = (turn + instance as f32 / arc.instances as f32) * std::f32::consts::TAU;
                let width = arc.spread.tan() * arc.length;
                end = std::array::from_fn(|axis| {
                    end[axis] + right[axis] * angle.cos() * width - up[axis] * angle.sin() * width
                });
            }
            arc.noise(instance, time, scratch);
            let LiquidScratch {
                noise,
                points,
                ..
            } = &mut *scratch;
            points.clear();
            points.extend((0..=last).map(|at| {
                    let along = at as f32 / last as f32;
                    let [side, lift] = noise[at];
                    let lift = if arc.negative == 1.0 {
                        lift
                    } else {
                        ((arc.negative + 1.0) * 0.5 + (1.0 - arc.negative) * 0.25 * lift) * lift
                            + (1.0 - arc.negative) * 0.25
                    };
                    let side = arc.horizontal.evaluate(along, 0.0) * side * reach;
                    let lift = arc.vertical.evaluate(along, 0.0) * lift * reach;
                    std::array::from_fn(|axis| {
                        origin[axis]
                            + (end[axis] - origin[axis]) * along
                            + right[axis] * side
                            + up[axis] * lift
                    })
                }));
            for (index, core) in arc.cores.iter().enumerate() {
                let bright = shine
                    * scale
                    * core.time.evaluate(index as f32 + time, 0.0)
                    * core.facing.evaluate(facing, 0.0);
                let alpha = bright.clamp(0.0, 1.0);
                if alpha <= 0.0 {
                    continue;
                }
                for at in 0..last {
                    let along = at as f32 / last as f32;
                    let thick = core.thickness.evaluate(along, 0.0);
                    let long = core.along.evaluate(along, 0.0).max(thick);
                    if thick <= 0.0 {
                        continue;
                    }
                    // `sub_94C450`: a segment with either end behind the eye
                    // draws nothing; the sprite sits halfway along it.
                    let behind = |point: [f32; 3]| {
                        dot(
                            std::array::from_fn(|axis| point[axis] - view.eye[axis]),
                            view.forward,
                        ) <= 0.0
                    };
                    if behind(points[at]) || behind(points[at + 1]) {
                        continue;
                    }
                    let segment: [f32; 3] =
                        std::array::from_fn(|axis| points[at + 1][axis] - points[at][axis]);
                    let (across, rise) = (dot(segment, view.right), dot(segment, view.up));
                    let length = (across * across + rise * rise).sqrt();
                    let (cos, sin) = if length > 0.0 {
                        (across / length, rise / length)
                    } else {
                        (1.0, 0.0)
                    };
                    let (side, lift) = screen_axes(cos, sin, view);
                    let center: [f32; 3] =
                        std::array::from_fn(|axis| (points[at][axis] + points[at + 1][axis]) * 0.5);
                    let color = core.color.evaluate_color(along, 0.0);
                    let tint = [color.red, color.green, color.blue]
                        .map(|channel| channel.clamp(0.0, 1.0) * alpha);
                    // `widget_light_volume`'s pixel shader: colour by its alpha by the
                    // map's colour, and an alpha of 0, so under `ONE, INV_SRC_ALPHA`
                    // it only adds light and never darkens what is behind.
                    let color = [tint[0], tint[1], tint[2], 0.0];
                    out.push(VolumeQuad { image, ..facing_quad(center, side, lift, [long, thick], color) });
                }
            }
        }
    }
}

/// What a liquid's quads are built from each frame, kept between frames:
/// the noise's octave sums and weights, an octave's layer, the noise, the
/// arc's points.
#[derive(Debug, Default)]
struct LiquidScratch {
    pub sums: Vec<[f32; 2]>,
    pub weights: Vec<f32>,
    pub layer: Vec<[f32; 2]>,
    pub noise: Vec<[f32; 2]>,
    pub points: Vec<[f32; 3]>,
}

#[cfg(test)]
mod tests {
    use crate::effects::liquid_halo2::*;

    #[test]
    fn the_same_moment_throws_the_same_way_and_a_later_one_does_not() {
        let mut random = scrambled(7);
        let first = random();
        assert_eq!(first, scrambled(7)());
        assert_ne!(first, random());
        assert!((-1.0..=1.0).contains(&first));
    }
}
