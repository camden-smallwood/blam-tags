//! Reach's active camouflage: `globals`' curves, and the constant and blend
//! `c_render_active_camo::render_object_callback` draws an object with. The
//! reader of the element is Halo 4's too, and so is the `camo` tag, the
//! camouflage an effect puts on its object.

use std::sync::LazyLock;

use blam_tags::{TagFunction, TagLoadError, TagStruct};

use crate::math::function_definitions::{NamedFunction, tag_function_at};
use crate::math::random_math::hashed_real;
use crate::objects::object_functions::{FunctionName, FunctionsAt};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `active camo[0]`'s third person curves: a form of the `globals` tag.
#[derive(Debug)]
pub struct ReachCamo {
    distortion: TagFunction,
    transparency: TagFunction,
}

/// How one object's camo draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachCamoDraw {
    /// `k_ps_active_camo_factor` and `k_vs_active_camo_factor`.
    pub factor: [f32; 4],
    /// Opaque, depth written, with no lit base under it.
    pub opaque: bool,
}

/// `globals`' `active camo[0]`, the element Reach's and Halo 4's camo both
/// draw by. `read` gets the element and the reader of its curves (`camo value
/// to ...`'s `function`); it gives nothing when a curve it needs is missing.
pub(crate) fn active_camo<T>(
    cx: &BuildContext<'_>,
    read: impl FnOnce(&TagStruct<'_>, &dyn Fn(&str) -> Option<TagFunction>) -> Option<T>,
) -> Result<T, TagLoadError> {
    let globals = cx.own()?;
    let root = globals.root();
    let made = root.elements("active camo").first().and_then(|camo| {
        let curve = |name: &str| tag_function_at(&camo.descend(name)?, "function");
        read(camo, &curve)
    });
    made.ok_or_else(|| TagLoadError::NotUsable {
        file: format!("{}.globals", cx.key().name),
        why: "it has no active camo element with all its curves".into(),
    })
}

/// Heap bytes of a curve, as the tag holds it.
pub(crate) fn curve_bytes(curve: &TagFunction) -> usize {
    curve.to_bytes().len()
}

impl RuntimeTag for ReachCamo {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        active_camo(cx, |_, curve| {
            Some(Self {
                distortion: curve("camo value to distortion")?,
                transparency: curve("camo value to transparency")?,
            })
        })
    }

    fn heap_bytes(&self) -> usize {
        curve_bytes(&self.distortion) + curve_bytes(&self.transparency)
    }
}

impl ReachCamo {
    /// The draw at camo `amount` (the unit's 0 to 1, a byte in the game):
    /// `t = pin(1.25a - 0.25)` through both curves. Distortion is scaled to
    /// the 1152 by 720 screen the shader's offsets assume, and its Y turned
    /// over for a picture that runs up.
    pub fn draw(&self, amount: f32) -> ReachCamoDraw {
        let t = curve_input(amount);
        draw_of(
            self.distortion.evaluate(t, 0.0),
            self.transparency.evaluate(t, 0.0),
        )
    }
}

/// `render_object_callback`'s curve input: the camo byte, past its first
/// fifth.
fn curve_input(amount: f32) -> f32 {
    let amount = (amount.clamp(0.0, 1.0) * 255.0).trunc() / 255.0;
    (1.25 * amount - 0.25).clamp(0.0, 1.0)
}

fn draw_of(distortion: f32, transparency: f32) -> ReachCamoDraw {
    ReachCamoDraw {
        factor: [
            transparency.clamp(0.0, 1.0),
            distortion / 64.0,
            -distortion / 36.0,
            0.0,
        ],
        opaque: transparency >= 1.0,
    }
}

/// A `camo` tag (`s_camo_effect_definition`) of Reach, Halo 4 or Halo 2
/// Anniversary: an effect's part that camouflages its object.
#[derive(Debug, Clone)]
pub struct CamoEffectDefinition {
    /// `also apply to object children`.
    pub children: bool,
    pub active: Option<NamedFunction>,
    pub shadow: Option<NamedFunction>,
}

/// What an unnamed camo function input reads (`eval_string_id`'s default,
/// `flt_854B0430`): 0. Every kit camo names `event_time`.
const UNNAMED_INPUT: f32 = 0.0;

/// The names a `camo` tag's functions read from the event: its age and the time.
static NAMES: LazyLock<[FunctionName; 2]> = LazyLock::new(|| [FunctionName::of("event_time"), FunctionName::of("render_time")]);

impl RuntimeTag for CamoEffectDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        Ok(Self {
            children: root.has_flag("Flags", "also apply to object children"),
            active: NamedFunction::read(root, "Active Camo Amount"),
            shadow: NamedFunction::read(root, "Shadow Amount"),
        })
    }

    fn heap_bytes(&self) -> usize {
        [&self.active, &self.shadow].into_iter().flatten().map(|named| curve_bytes(&named.function)).sum()
    }
}

impl CamoEffectDefinition {
    /// `s_camo_effect_definition::evaluate` at the event's `age` (and the
    /// render `time`) over the object's `functions`: the camouflage and shadow
    /// amounts, each `(int)(v * 255 + 0.5)`. `s_camo_function_state::
    /// eval_string_id` (0x833B12D8) reads its state's time and age for two
    /// names, else the object's function (`object_get_function_value_simple`),
    /// the caller's value for none; an unnamed range is a fresh random number.
    pub fn evaluate(&self, age: f32, time: f32, functions: FunctionsAt<'_>) -> (i32, i32) {
        let [event_time, render_time] = *NAMES;
        let lookup = |name: FunctionName, unnamed: f32| {
            if name.is_none() {
                unnamed
            } else if name == event_time {
                age
            } else if name == render_time {
                time
            } else {
                functions.get(name).or_zero()
            }
        };
        let scalar = |named: &Option<NamedFunction>, salt: u32| {
            named.as_ref().map_or(0.0, |named| {
                let range = lookup(named.range, hashed_real(time, salt));
                named.function.evaluate(lookup(named.input, UNNAMED_INPUT), range)
            })
        };
        let byte = |value: f32| (value * 255.0 + 0.5) as i32;
        (byte(scalar(&self.active, 0)), byte(scalar(&self.shadow, 1)))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::{BlobFunction, FunctionType};

    use super::*;

    #[test]
    fn camo_below_a_fifth_reads_the_curves_at_zero() {
        assert_eq!(curve_input(0.2), 0.0);
        assert_eq!(curve_input(1.0), 1.0);
        let half = curve_input(0.6);
        assert!(
            (half - (1.25 * (153.0 / 255.0) - 0.25)).abs() < 1e-6,
            "{half}"
        );
    }

    #[test]
    fn only_full_transparency_draws_opaque() {
        let full = draw_of(3.0, 1.0);
        assert!(full.opaque);
        assert!((full.factor[1] - 3.0 / 64.0).abs() < 1e-6);
        assert!((full.factor[2] + 3.0 / 36.0).abs() < 1e-6, "Y turned over");
        let part = draw_of(3.0, 0.5);
        assert!(!part.opaque);
        assert_eq!(part.factor[0], 0.5);
    }

    /// `event_time` is the age, `render_time` the time, any other name the
    /// object's, and an unnamed input 0.
    #[test]
    fn a_camo_effect_reads_its_age_and_the_object() {
        let mut identity = BlobFunction::new(FunctionType::Linear);
        identity.set_clamp_range(0.0, 1.0);
        let identity = Arc::new(TagFunction::from(identity));
        let named = |input: &str| {
            Some(NamedFunction { input: FunctionName::of(input), range: FunctionName::of("nobody_has_it"), function: Arc::clone(&identity) })
        };
        let camo = |active: &str, shadow: &str| CamoEffectDefinition { children: false, active: named(active), shadow: named(shadow) };
        let values = [(FunctionName::of("carried"), 0.5)];
        let functions = FunctionsAt::fixed(&values);
        assert_eq!(camo("event_time", "render_time").evaluate(1.0, 0.0, functions), (255, 0));
        assert_eq!(camo("carried", "").evaluate(1.0, 1.0, functions), (128, 0));
        assert_eq!(CamoEffectDefinition { children: true, active: None, shadow: None }.evaluate(1.0, 1.0, functions), (0, 0));
    }

    /// With the Reach kit: `globals`' active camo curves read, and full camo
    /// distorts; below a fifth both curves read at 0, as no camo does.
    #[test]
    fn the_kits_camo_curves_read() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::HaloReach) else { return };
        let camo = kit.tags().runtime::<ReachCamo>((b"matg", r"globals\globals"), &()).expect("globals' active camo");
        let full = camo.draw(1.0);
        assert!(full.factor[1] > 0.0, "it distorts: {full:?}");
        assert!((full.factor[2] * 36.0 + full.factor[1] * 64.0).abs() < 1e-4, "Y turned over: {full:?}");
        assert_eq!(camo.draw(0.2), camo.draw(0.0), "below a fifth the curves read at 0");
    }
}
