//! The lens flares of the 1999 Halo CE ("Speartest"). It has no `lens_flare`
//! tag: a flare is one sprite that a `light` tag names beside its light, and an
//! object's attachment says where the light hangs, how bright it is and how it
//! flickers.
//!
//! Read from `blambeta.exe`: the attachment's magnitude (0x44AED0), what of the
//! light it gives (0x467040, 0x467310), the flare's draw (0x467620) and the
//! sprite (0x46FF70). A light has a second sprite, `volumetric`, for where the
//! first is not seen; no light of the kit gives that one a size, and it is not
//! drawn here.

use std::f32::consts::PI;

use blam_tags::bitmap::{BitmapHeader, speartest_sprite_scale};
use blam_tags::math::real_math::{dot, lerp, plus, scaled};
use blam_tags::{TagFieldData, TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::lens_flares::{
    CoronaRotation, FlareCamera, FlareCurve, FlareFlags, FlareFrame, FlareInput, FlareOcclusion, FlarePass, FlareReflection, FlareRules, FlareSprite,
    LensFlareDefinition, OcclusionOffset, OcclusionSize, ReflectionColor, ReflectionFlags,
};
use crate::math::random_math::hashed_real;
use crate::objects::object_placement::ObjectIndex;
use crate::tag_files::runtime_tag::BuildContext;

/// The game's ticks a second.
const TICKS: f64 = 30.0;
/// A flare's scale modifier up to this is none, and counts as 1 (0x467040).
const NO_SCALE: f32 = 0.001;

/// The tag in the field `name` of `holder`. A heading of the same name stands
/// before some of these fields.
pub(crate) fn reference_under_heading(holder: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    references_under_headings(holder, name).into_iter().next()
}

/// The tags in all of `holder`'s fields `name`: an attachment has two for an
/// `effect`, one that hangs on it and one that it repeats.
pub(crate) fn references_under_headings(holder: &TagStruct<'_>, name: &str) -> Vec<TagReference> {
    holder.fields().filter(|field| field.clean_name() == name).filter_map(|field| match field.value() {
        Some(TagFieldData::TagReference(reference)) => {
            let (group, path) = reference.group_tag_and_name?;
            (!path.is_empty()).then_some(TagReference { group: Some(group), path })
        }
        _ => None,
    }).collect()
}

/// How a magnitude goes to and fro.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Wobble {
    /// `jitter`: by chance, anew each tick, within the wave.
    jitter: bool,
    /// Seconds.
    period: f32,
    magnitude: f32,
}

/// When an object's attachment is on, and how strongly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rhythm {
    initially_inactive: bool,
    /// A magnitude under this turns the light off, and those above it start
    /// from 0 there.
    threshold: f32,
    /// Added to the magnitude each second: the lower, or where the upper is not
    /// 0 one between them.
    velocity: [f32; 2],
    constant: f32,
    wobble: Wobble,
}

/// What an object's attachment makes of the light it names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttachedLight {
    rhythm: Rhythm,
    /// At a magnitude of 0 and of 1.
    color: [[f32; 3]; 2],
    scale: [f32; 2],
}

impl Rhythm {
    /// For tests: on, at a magnitude of 0.
    #[cfg(test)]
    pub(crate) const ALWAYS: Self = Self {
        initially_inactive: false, threshold: 0.0, velocity: [0.0; 2], constant: 0.0,
        wobble: Wobble { jitter: false, period: 0.0, magnitude: 0.0 },
    };

    /// For tests: never on.
    #[cfg(test)]
    pub(crate) const OFF: Self = Self { initially_inactive: true, ..Self::ALWAYS };

    pub(crate) fn read(attachment: &TagStruct<'_>) -> Self {
        Self {
            initially_inactive: attachment.has_flag("flags", "initially inactive"),
            threshold: attachment.real("activation threshold"),
            velocity: ["velocity lower bound", "velocity upper bound"].map(|name| attachment.real(name)),
            constant: attachment.real("constant"),
            wobble: Wobble {
                jitter: attachment.option("wobble function") == "jitter",
                period: attachment.real("wobble period"),
                magnitude: attachment.real("wobble magnitude"),
            },
        }
    }

    /// The magnitude on `object` at `time`; `None` while the attachment is off. An
    /// object that nobody uses gives nothing to the magnitude itself.
    pub(crate) fn magnitude(&self, object: ObjectIndex, time: f64) -> Option<f32> {
        if self.initially_inactive {
            return None;
        }
        // Each object is at another place of its wave.
        let tick = (time * TICKS).floor();
        let phase = f64::from(object.0) * 57.0 + tick;
        let chance = |salt: u32| hashed_real(tick as f32, object.0.wrapping_mul(2) + salt);
        let mut value = self.constant;
        let [slowest, fastest] = self.velocity;
        if slowest != 0.0 {
            let velocity = if fastest == 0.0 { slowest } else { lerp(slowest, fastest, chance(0)) };
            value = ((f64::from(velocity) * phase / TICKS + f64::from(value)) % 1.0) as f32;
        }
        let Wobble { jitter, period, magnitude } = self.wobble;
        if magnitude != 0.0 && period != 0.0 {
            let wave = (phase * std::f64::consts::TAU / (f64::from(period) * TICKS)).cos() as f32 * magnitude;
            value += if jitter { chance(1) * wave } else { wave };
        }
        let value = value.clamp(0.0, 1.0);
        if value < self.threshold {
            return None;
        }
        Some(if self.threshold < 1.0 { (value - self.threshold) / (1.0 - self.threshold) } else { 0.0 })
    }

    /// Whether it is ever on.
    pub(crate) fn plays(&self) -> bool {
        !self.initially_inactive
    }

    /// Whether time alone changes it.
    pub(crate) fn animates(&self) -> bool {
        !self.initially_inactive && (self.velocity[0] != 0.0 || (self.wobble.magnitude != 0.0 && self.wobble.period != 0.0))
    }
}

impl AttachedLight {
    pub(crate) fn read(attachment: &TagStruct<'_>) -> Self {
        let color = |name| {
            let [red, green, blue, _] = attachment.argb(name);
            [red, green, blue]
        };
        Self {
            rhythm: Rhythm::read(attachment),
            color: ["minimum light intensity", "maximum light intensity"].map(color),
            scale: ["lens flare scale modifier lower bound", "lens flare scale modifier upper bound"].map(|name| attachment.real(name)),
        }
    }

    /// `input` with the light's color and its flare's scale at `time`; `None`
    /// while the light is off.
    pub(crate) fn lit(&self, input: FlareInput, object: ObjectIndex, time: f64) -> Option<FlareInput> {
        let magnitude = self.rhythm.magnitude(object, time)?;
        let [dark, bright] = self.color;
        let [small, large] = self.scale;
        let scale = lerp(small, large, magnitude);
        Some(FlareInput {
            color: std::array::from_fn(|channel| lerp(dark[channel], bright[channel], magnitude)),
            scale: if scale <= NO_SCALE { 1.0 } else { scale },
            ..input
        })
    }

    /// See [`Rhythm::animates`].
    pub(crate) fn animates(&self) -> bool {
        self.rhythm.animates()
    }
}

/// The flare of the `light` tag in `root`: one reflection, of the first frame
/// of its sequence, or none.
pub(crate) fn read(cx: &BuildContext<'_>, root: &TagStruct<'_>, tag: TagReference, rules: &'static FlareRules) -> Result<LensFlareDefinition, TagLoadError> {
    let bitmap = reference_under_heading(root, "lens flare");
    let size = root.real("lens flare scale");
    let frame = match &bitmap {
        Some(bitmap) if size != 0.0 => read_frame(cx, bitmap, root.int("lens flare sequence index"))?,
        _ => None,
    };
    // Seen from everywhere, unless it is a spot.
    let spot = root.option("type") == "spot";
    let cones = if spot { [root.real("falloff angle"), root.real("cutoff angle")] } else { [PI; 2] };
    let mut flare = LensFlareDefinition {
        tag,
        rules,
        // The game hides a flare behind the level alone.
        flags: FlareFlags { no_occlusion_test: true, against_view: root.has_flag("flags", "lens flare not screen facing"), ..FlareFlags::default() },
        cones,
        cones_cos: [1.0; 2],
        near_fade: [0.0; 2],
        far_fade: [0.0; 2],
        falloff: 0,
        occlusion: FlareOcclusion { size: OcclusionSize::Radius(0.0), offset: 0.0, direction: OcclusionOffset::None, inner_scale: 1.0 },
        rotation: CoronaRotation::None,
        // Radians, whatever the field's name says.
        rotation_scale: root.real("lens flare rotation"),
        corona_scale: [1.0; 2],
        reflections: frame.map(|(image, frame)| reflection(image, frame, size, root.rgb("lens flare color"))).into_iter().collect(),
        bitmap,
        brightness: [None, None],
        turn: [None, None],
        color: [None, None],
        synchronized: true,
        attached: None,
    };
    flare.postprocess();
    Ok(flare)
}

fn reflection(image: u16, frame: FlareFrame, size: f32, color: [f32; 3]) -> FlareReflection {
    FlareReflection {
        flags: ReflectionFlags { occluded_by_solid_objects: true, ..ReflectionFlags::default() },
        pass: FlarePass::Upright,
        bitmap: None,
        image: Some(image),
        frame: Some(frame),
        aspect: [1.0; 2],
        position: 0.0,
        offset_bounds: [0.0; 2],
        rotation_offset: 0.0,
        radius: FlareCurve::Bounds([size; 2]),
        scale: [FlareCurve::WHOLE, FlareCurve::WHOLE],
        brightness: FlareCurve::WHOLE,
        color: ReflectionColor::Constant(color),
        modulation: 0.0,
        tint_power: 0.0,
    }
}

/// The first frame of a sequence of `bitmap`, and the image it is on.
fn read_frame(cx: &BuildContext<'_>, bitmap: &TagReference, sequence: i64) -> Result<Option<(u16, FlareFrame)>, TagLoadError> {
    let header = match cx.runtime::<BitmapHeader>(bitmap, &()) {
        Ok(header) => header,
        Err(error @ (TagLoadError::Cancelled | TagLoadError::Changed { .. } | TagLoadError::Cyclic { .. })) => return Err(error),
        Err(error) => {
            cx.note(error.to_string());
            return Ok(None);
        }
    };
    let scale = cx.noted(cx.tag(bitmap)).and_then(|tag| speartest_sprite_scale(&tag.root())).unwrap_or(1.0);
    let found = usize::try_from(sequence).ok().and_then(|sequence| {
        let sprite = header.sequences.get(sequence)?.sprites.first()?;
        let index = u16::try_from(sprite.bitmap_index).ok()?;
        let image = header.images.get(usize::from(index))?;
        let pixels = [f32::from(image.width) * scale, f32::from(image.height) * scale];
        let [x, y] = sprite.registration_point;
        let size = [(sprite.right - sprite.left) * pixels[0], (sprite.bottom - sprite.top) * pixels[1]];
        let middle = [size[0] * 0.5 - x * pixels[0], y * pixels[1] - size[1] * 0.5];
        Some((index, FlareFrame { uv: [sprite.left, sprite.top, sprite.right, sprite.bottom], size, middle }))
    });
    Ok(found)
}

/// The share of a flare that is seen from `camera` (0x467620).
fn share(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> f32 {
    // What it is measured by falls as the eye goes to the side.
    let (seen, [falloff, cutoff]) = if flare.flags.against_view {
        (-dot(camera.frame.forward, input.forward), flare.cones_cos)
    } else {
        let to_eye = camera.to(input.position).map(|axis| -axis);
        let length = dot(to_eye, to_eye).sqrt().max(f32::MIN_POSITIVE);
        (-(dot(input.forward, to_eye) / length).clamp(-1.0, 1.0).acos(), flare.cones.map(|angle| -angle))
    };
    if seen >= falloff {
        1.0
    } else if seen <= cutoff {
        0.0
    } else {
        (seen - cutoff) / (falloff - cutoff)
    }
}

pub(crate) fn accepts(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> bool {
    input.color != [0.0; 3] && share(flare, input, camera) > 0.0
}

pub(crate) fn sprites(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera, out: &mut Vec<FlareSprite>) {
    let share = share(flare, input, camera);
    let turn = dot(camera.frame.right, input.forward) * flare.rotation_scale;
    let (sine, cosine) = turn.sin_cos();
    for (at, reflection) in (0u16..).zip(&flare.reflections) {
        let (Some(image), Some(frame), ReflectionColor::Constant(color)) = (reflection.image, &reflection.frame, &reflection.color) else { continue };
        let scale = reflection.radius.evaluate(0.0, 0.0) * input.scale;
        let [x, y] = frame.middle.map(|side| side * scale);
        let across = scaled(camera.frame.right, x * cosine - y * sine);
        let upward = scaled(camera.frame.up, y * cosine + x * sine);
        out.push(FlareSprite {
            center: plus(input.position, plus(across, upward)),
            extent: frame.size.map(|side| side * 0.5 * scale),
            // The quad's own goes clockwise.
            rotation: -turn,
            world_axes: None,
            color: std::array::from_fn(|channel| (share * color[channel] * input.color[channel]).clamp(0.0, 1.0)),
            alpha: 1.0,
            image: usize::from(image),
            highlight: None,
            tint: None,
            depth_tested: true,
            reflection: at,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{view_ahead, white_at};

    const FRAME: FlareFrame = FlareFrame { uv: [0.0, 0.0, 0.25, 0.25], size: [64.0, 32.0], middle: [0.0, 0.0] };

    fn flare(cones: [f32; 2]) -> LensFlareDefinition {
        let one = reflection(0, FRAME, 0.01, [1.0, 0.5, 0.25]);
        LensFlareDefinition { cones, cones_cos: cones.map(f32::cos), rotation_scale: 0.0, ..LensFlareDefinition::bare(&FlareRules::SPEARTEST, vec![one]) }
    }


    #[test]
    fn a_magnitude_runs_waves_and_turns_the_light_off() {
        let at = |light: Rhythm, time| light.magnitude(ObjectIndex(0), time);
        assert_eq!(at(Rhythm::ALWAYS, 5.0), Some(0.0));
        assert!(!Rhythm::ALWAYS.animates());
        assert_eq!(at(Rhythm { initially_inactive: true, constant: 1.0, ..Rhythm::ALWAYS }, 0.0), None);
        // A quarter each second, over again from 1.
        let running = Rhythm { velocity: [0.25, 0.0], ..Rhythm::ALWAYS };
        assert!((at(running, 2.0).expect("it is on") - 0.5).abs() < 1e-5);
        assert!((at(running, 5.0).expect("it is on") - 0.25).abs() < 1e-5);
        assert!(running.animates());
        let wave = Rhythm { constant: 0.5, wobble: Wobble { jitter: false, period: 2.0, magnitude: 0.25 }, ..Rhythm::ALWAYS };
        assert!((at(wave, 0.0).expect("it is on") - 0.75).abs() < 1e-5);
        assert!((at(wave, 1.0).expect("it is on") - 0.25).abs() < 1e-5);
        let high = Rhythm { threshold: 0.5, constant: 0.75, ..Rhythm::ALWAYS };
        assert_eq!(at(high, 0.0), Some(0.5));
        assert_eq!(at(Rhythm { constant: 0.4, ..high }, 0.0), None);
        let jitter = Rhythm { wobble: Wobble { jitter: true, period: 1.0, magnitude: 1.0 }, ..Rhythm::ALWAYS };
        let values: Vec<_> = (0..30).filter_map(|tick| at(jitter, f64::from(tick) / 30.0 + 0.001)).collect();
        assert!(values.iter().any(|value| *value > 0.0) && values.iter().all(|value| (0.0..=1.0).contains(value)));
    }

    #[test]
    fn a_magnitude_gives_the_color_and_a_scale_of_none_is_one() {
        let lit = |constant| AttachedLight { rhythm: Rhythm { constant, ..Rhythm::ALWAYS }, color: [[0.0; 3], [1.0, 0.5, 0.0]], scale: [0.0, 2.0] }.lit(white_at([1.0, 0.0, 0.0]), ObjectIndex(0), 0.0).expect("it is on");
        assert_eq!((lit(0.5).color, lit(0.5).scale), ([0.5, 0.25, 0.0], 1.0));
        assert_eq!((lit(0.0).color, lit(0.0).scale), ([0.0; 3], 1.0));
        assert_eq!(lit(1.0).scale, 2.0);
    }

    #[test]
    fn a_spots_flare_dims_to_the_side() {
        let view = view_ahead();
        let camera = FlareCamera::of(&view);
        let turned = |degrees: f32| {
            let (sine, cosine) = degrees.to_radians().sin_cos();
            FlareInput { forward: [-cosine, sine, 0.0], ..white_at([5.0, 0.0, 0.0]) }
        };
        let spot = flare([30f32.to_radians(), 60f32.to_radians()]);
        for (degrees, expected) in [(0.0, 1.0), (29.0, 1.0), (45.0, 0.5), (61.0, 0.0), (180.0, 0.0)] {
            assert!((share(&spot, &turned(degrees), &camera) - expected).abs() < 1e-4, "{degrees}");
        }
        assert!(!accepts(&spot, &turned(61.0), &camera) && accepts(&spot, &turned(45.0), &camera));
        // Control: a point light's is seen from behind.
        assert_eq!(share(&flare([PI; 2]), &turned(180.0), &camera), 1.0);
        let mut by_view = spot;
        by_view.flags.against_view = true;
        assert_eq!((share(&by_view, &turned(0.0), &camera), share(&by_view, &turned(90.0), &camera)), (1.0, 0.0));
    }

    #[test]
    fn a_sprite_is_as_large_as_its_pixels_and_turns_about_its_registration_point() {
        let view = view_ahead();
        let camera = FlareCamera::of(&view);
        let mut flare = flare([PI; 2]);
        let mut out = Vec::new();
        sprites(&flare, &FlareInput { scale: 2.0, ..white_at([5.0, 0.0, 0.0]) }, &camera, &mut out);
        let [sprite] = out.as_slice() else { panic!("one sprite: {out:?}") };
        assert_eq!((sprite.center, sprite.color), ([5.0, 0.0, 0.0], [1.0, 0.5, 0.25]));
        assert!((sprite.extent[0] - 0.64).abs() < 1e-5 && (sprite.extent[1] - 0.32).abs() < 1e-5);
        // Its middle lies 10 pixels to the right of the point; a quarter of a
        // turn puts it above.
        flare.reflections[0].frame = Some(FlareFrame { middle: [10.0, 0.0], ..FRAME });
        flare.rotation_scale = PI / 2.0;
        out.clear();
        sprites(&flare, &FlareInput { forward: camera.frame.right, ..white_at([5.0, 0.0, 0.0]) }, &camera, &mut out);
        let [x, y, z] = out[0].center;
        assert!((x - 5.0).abs() < 1e-5 && y.abs() < 1e-5 && (z - 0.1).abs() < 1e-5, "{:?}", out[0].center);
    }
}
