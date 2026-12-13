//! Halo 2's `liquid`: a beam of sprites along a marker's forward, thrown about
//! by octaves of noise that only time moves. A preview has no projectile to
//! reach, so of the tag's types only `standard` shows, and only when an effect
//! attachment of the object is running it.

use crate::objects::attachment_markers_halo2::h2_markers;
use crate::objects::object_attachments::attachments_of;
use std::sync::Arc;

use blam_tags::{TagFile, TagFunction, TagStruct};

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::object_block;
use crate::bitmaps::bitmap_images::Image;
use crate::math::function_definitions::function_of;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::effects::effects::marker_name;
use crate::objects::object_functions::FunctionValues;
use crate::render::rasterizer_glow::read_glow;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::effects::light_volumes_halo2::read_h2_bitmap;
use crate::objects::lights_halo2::attachment_value;
use crate::objects::object_attachments::attached;
use crate::objects::object_markers::MarkerFrame;
use crate::math::real_math::cross;
use crate::math::real_math::dot;
use crate::math::random_math::high16_times_inverse_65535;
use crate::math::random_math::lcg_step;
use crate::render::render_quads::AntennaQuad;
use crate::render::render_quads::facing_quad;
use crate::render::render_quads::screen_axes;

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
    pub bitmap: Option<Arc<Image>>,
}

/// A `liquid` at a marker of the object.
#[derive(Debug, Clone)]
pub struct H2LiquidAt {
    pub object: u8,
    /// The region and permutation its marker belongs to, if only one.
    pub only_under: Option<(String, String)>,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub scale_by: String,
    pub falloff: [f32; 2],
    pub arcs: Arc<Vec<LiquidArc>>,
}

pub fn read_arc(
    reader: &dyn TagLoader,
    arc: TagStruct<'_>,
    glow: Option<&Arc<Image>>,
) -> Option<LiquidArc> {
    let sprites = arc
        .read_enum_option("sprite count")?
        .split(' ')
        .next()?
        .parse()
        .ok()?;
    let cores = elements(arc, "cores").into_iter().filter_map(|core| {
        Some(LiquidCore {
            thickness: function_of(core, "thickness")?,
            color: function_of(core, "color")?,
            time: function_of(core, "brightness-time")?,
            facing: function_of(core, "brightness-facing")?,
            along: function_of(core, "along-axis scale")?,
        })
    });
    let own = arc
        .read_tag_ref_path("bitmap")
        .filter(|path| !path.is_empty());
    let bitmap = own
        .and_then(|path| read_h2_bitmap(reader, &path))
        .or_else(|| glow.cloned());
    Some(LiquidArc {
        sprites,
        relative_up: has_flag(arc, "flags", "basis marker-relative"),
        length: arc.read_real("natural length")?,
        instances: arc.read_int_any("instances")?.clamp(0, 8) as usize,
        spread: arc.read_real("instance spread angle")?,
        rotation_period: arc.read_real("instance rotation period")?,
        horizontal: function_of(arc, "horizontal range")?,
        vertical: function_of(arc, "vertical range")?,
        negative: arc.read_real("vertical negative scale")?,
        roughness: function_of(arc, "roughness")?,
        frequencies: std::array::from_fn(|octave| {
            arc.read_real(&format!("octave {} frequency", octave + 1))
                .unwrap_or(0.0)
        }),
        octaves: std::array::from_fn(|octave| {
            has_flag(arc, "octave flags", &format!("octave {}", octave + 1))
        }),
        range_scale: function_of(arc, "range-scale")?,
        brightness_scale: function_of(arc, "brightness-scale")?,
        cores: cores.collect(),
        bitmap,
    })
}

/// The attachment whose effect has a part of this `liquid`, and so runs it:
/// `standard` ones start at nothing until `liquid_set_scale`.
pub fn driver_of(reader: &dyn TagLoader, object: &TagFile, liquid: &str) -> Option<String> {
    let group = u32::from_be_bytes(*b"effe");
    let wanted = u32::from_be_bytes(*b"tdtl");
    attachments_of(object, group)
        .find_map(|(path, attachment)| {
            let effect = reader.load(&path, "effect", *b"effe").ok()?;
            let events = elements(effect.root(), "events");
            let found = events
                .iter()
                .flat_map(|event| elements(*event, "parts"))
                .any(|part| {
                    part.read_tag_ref_with_group("type")
                        .is_some_and(|(kind, path)| {
                            kind == wanted && path.eq_ignore_ascii_case(liquid)
                        })
                });
            found.then(|| {
                attachment
                    .read_string_id("primary scale")
                    .unwrap_or_default()
            })
        })
}

/// `liquid_new` for an object's `widgets`.
pub fn read_h2_liquids(
    reader: &dyn TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<H2LiquidAt> {
    let group = u32::from_be_bytes(*b"tdtl");
    let mut found = Vec::new();
    let Some(block) = object_block(object, "widgets") else {
        return found;
    };
    let widgets = elements(block, "widgets");
    let paths: Vec<String> = widgets
        .iter()
        .filter_map(|widget| widget.read_tag_ref_with_group("type"))
        .filter_map(|(kind, path)| (kind == group && !path.is_empty()).then_some(path))
        .collect();
    if paths.is_empty() {
        return found;
    }
    let glow = read_glow(reader);
    for path in paths {
        let Ok(tag) = reader.load(&path, "liquid", *b"tdtl") else {
            continue;
        };
        let root = tag.root();
        if root.read_enum_option("type").as_deref() != Some("standard") {
            continue;
        }
        let Some(scale_by) = driver_of(reader, object, &path) else {
            continue;
        };
        let name = marker_name(root, "attachment marker name");
        // `object_get_markers_by_string_id` for one.
        let Some(marker) = h2_markers(markers, &name, 1).into_iter().next() else {
            continue;
        };
        let arcs = elements(root, "arcs")
            .into_iter()
            .filter_map(|arc| read_arc(reader, arc, glow.as_ref()))
            .collect();
        let (place, node) = frame(&marker);
        found.push(H2LiquidAt {
            object: owner,
            only_under: marker.only_under,
            node,
            position: place.position,
            forward: place.axes[0],
            up: place.axes[2],
            scale_by,
            falloff: [
                root.read_real("falloff distance from camera")
                    .unwrap_or(0.0),
                root.read_real("cutoff distance from camera").unwrap_or(0.0),
            ],
            arcs: Arc::new(arcs),
        });
    }
    found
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
    pub fn noise(&self, instance: usize, time: f32, scratch: &mut LiquidScratch) {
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
                let along = at as f32 / count as f32;
                let weight =
                    2.0_f32.powf(-(1.0 - self.roughness.evaluate(along, 0.0)) * octave as f32);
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

    pub fn bitmap(&self) -> Option<&Arc<Image>> {
        self.bitmap.as_ref()
    }
}

impl H2LiquidAt {
    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    pub fn arcs(&self) -> &[LiquidArc] {
        &self.arcs
    }

    /// `rasterizer_liquid_draw`, a sprite at each point but the last, turned
    /// along the line to the next, into `scratch.quads` (cleared first).
    pub fn quads(
        &self,
        arc: &LiquidArc,
        values: Option<&FunctionValues>,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        time: f32,
        scratch: &mut LiquidScratch,
    ) {
        scratch.quads.clear();
        // `sub_515280`: what an effect's part of no duration asks for is all
        // of it. `rasterizer_liquid_draw` keeps the scale as a byte and dims
        // the whole arc by it.
        let scale = attachment_value(&self.scale_by, values).clamp(0.0, 1.0);
        if scale <= 0.0 {
            return;
        }
        let (origin, forward) = posed_on(self.node, self.position, self.forward, bones);
        let (_, marker_up) = posed_on(self.node, self.position, self.up, bones);
        let up = if arc.relative_up {
            marker_up
        } else {
            [0.0, 0.0, 1.0]
        };
        let right = cross(forward, up);
        let to_eye: [f32; 3] = std::array::from_fn(|axis| view.eye[axis] - origin[axis]);
        let distance = dot(to_eye, to_eye).sqrt();
        let [falloff, cutoff] = self.falloff;
        let fade = if cutoff > falloff {
            ((cutoff - distance) / (cutoff - falloff)).clamp(0.0, 1.0)
        } else {
            1.0
        };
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
                quads,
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
                    quads.push(facing_quad(center, side, lift, [long, thick], color));
                }
            }
        }
    }
}

/// What a liquid's quads are built from each frame, kept between frames:
/// the noise's octave sums and weights, an octave's layer, the noise, the
/// arc's points and the quads themselves.
#[derive(Debug, Default)]
pub struct LiquidScratch {
    pub sums: Vec<[f32; 2]>,
    pub weights: Vec<f32>,
    pub layer: Vec<[f32; 2]>,
    pub noise: Vec<[f32; 2]>,
    pub points: Vec<[f32; 3]>,
    pub quads: Vec<AntennaQuad>,
}

attached!(keeps function: H2LiquidAt);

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
