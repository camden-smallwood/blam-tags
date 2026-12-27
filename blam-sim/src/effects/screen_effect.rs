//! Area screen effects: what an effect does to the whole picture while the
//! camera is near it. `screen_effect_sample` folds all that live, and the
//! scenario's global one, into one set of settings, the full-screen shaders to
//! draw and, from Halo 4 on, a color grading lookup.
//!
//! What Halo 4 and Halo 2 Anniversary do of their own is in
//! [`screen_effect_halo4`].

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{Rows, rows_product, rows4_scaling};
use blam_tags::math::real_math::{dot, length, minus};
use blam_tags::{TagFunction, TagLoadError, TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_rules::ScreenStarts;
use crate::effects::effect_world::{PartKey, WorldStep};
use crate::effects::effects::definition::{EffectDefinition, EffectPartKind};
use crate::effects::effects::placement::PlaceAt;
use crate::effects::effects::started::{RunId, StartedEffect, StartedEffects};
use crate::effects::effects::times::ONE_TICK;
use crate::effects::screen_effect_halo4;
use crate::game::game_rules::GameRules;
use crate::math::function_definitions::{NamedFunction, tag_function_at};
use crate::objects::object_attachments::Carried;
use crate::objects::object_functions::names::{FunctionName, FunctionsAt};
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_view::{View, view_frame_of};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `build_saturation_matrix`'s weights.
const LUMINANCE: [f32; 3] = [0.212_656, 0.715_158, 0.072_185_6];
/// `set_hue_saturaton_and_color_filters`' `scale`.
const CONTRAST_SCALE: f32 = 10.0;

/// `render_postprocess_blur`'s factor, and the steps its blend constant has.
const BLUR_BLEND: f32 = 300.0;
const BLUR_STEPS: f32 = 255.0;
/// `shader_count`'s limit in `s_screen_effect_shader_sample_result`.
const MOST_SCREEN_SHADERS: usize = 8;

/// What `evaluate_falloff` gives a function for its range.
const FALLOFF_RANGE: f32 = 0.5;
/// `k_real_epsilon` (halo3.dll's `0.000099999997` in `screen_effect_sample`).
const REAL_EPSILON: f32 = 1.0e-4;

type Matrix = Rows<4>;

/// `s_screen_effect_settings`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gen3ScreenSettings {
    pub exposure_boost: f32,
    /// Reach's `exposure deboost`, stops taken off as `boost` adds them.
    pub exposure_deboost: f32,
    pub hue_left: f32,
    pub hue_right: f32,
    pub saturate: f32,
    pub desaturate: f32,
    pub contrast_enhance: f32,
    pub gamma_enhance: f32,
    pub gamma_reduce: f32,
    /// Reach's `bright noise` and `dark noise`, for the final composite.
    pub bright_noise: f32,
    pub dark_noise: f32,
    pub color_filter: [f32; 3],
    pub color_floor: [f32; 3],
    /// Halo 4/H2AMP's replacement color and strength.
    pub color_replace: [f32; 3],
    pub color_replace_strength: f32,
    /// ODST's `horizontal blur` and `vertical blur`.
    pub blur: [f32; 2],
    /// ODST's `fov in` and `fov out`, in stops of the view's tangent.
    pub fov: [f32; 2],
    /// ODST's `vision mode`.
    pub vision: f32,
    /// Full-screen edge treatment and CHUD fade, where authored.
    pub tron: f32,
    pub hud_fade: f32,
    /// ODST's `motion suck`: on a definition its amount, and on what is sampled
    /// the way the view seems to have moved.
    pub suck: f32,
    pub suck_toward: [f32; 3],
}

impl Default for Gen3ScreenSettings {
    /// `set_defaults`.
    fn default() -> Self {
        Self {
            exposure_boost: 0.0,
            exposure_deboost: 0.0,
            hue_left: 0.0,
            hue_right: 0.0,
            saturate: 0.0,
            desaturate: 0.0,
            contrast_enhance: 0.0,
            gamma_enhance: 0.0,
            gamma_reduce: 0.0,
            bright_noise: 0.0,
            dark_noise: 0.0,
            color_filter: [1.0; 3],
            color_floor: [0.0; 3],
            color_replace: [0.0; 3],
            color_replace_strength: 0.0,
            blur: [0.0; 2],
            fov: [0.0; 2],
            vision: 0.0,
            tron: 0.0,
            hud_fade: 0.0,
            suck: 0.0,
            suck_toward: [0.0; 3],
        }
    }
}

impl Gen3ScreenSettings {
    /// `accumulate_settings`: the strongest of each, not their sum.
    pub fn accumulate(&mut self, other: &Self, falloff: f32, toward: [f32; 3]) {
        let falloff = falloff.clamp(0.0, 1.0);
        let most = |mine: &mut f32, theirs: f32| *mine = mine.max(falloff * theirs);
        most(&mut self.exposure_boost, other.exposure_boost);
        most(&mut self.exposure_deboost, other.exposure_deboost);
        most(&mut self.hue_left, other.hue_left);
        most(&mut self.hue_right, other.hue_right);
        most(&mut self.saturate, other.saturate);
        most(&mut self.desaturate, other.desaturate);
        most(&mut self.contrast_enhance, other.contrast_enhance);
        most(&mut self.gamma_enhance, other.gamma_enhance);
        most(&mut self.gamma_reduce, other.gamma_reduce);
        most(&mut self.bright_noise, other.bright_noise);
        most(&mut self.dark_noise, other.dark_noise);
        for channel in 0..3 {
            let toward = falloff * other.color_filter[channel] + (1.0 - falloff);
            self.color_filter[channel] = self.color_filter[channel].min(toward);
            most(&mut self.color_floor[channel], other.color_floor[channel]);
        }
        // Halo 4 tag test 0x1403BCC70: keep the weighted mean using the
        // unclamped sum, then clamp the strength carried to the next effect.
        let old_weight = self.color_replace_strength;
        let added_weight = falloff * other.color_replace_strength;
        if old_weight != 0.0 || added_weight != 0.0 {
            let total = old_weight + added_weight;
            let divisor = total.max(REAL_EPSILON);
            for channel in 0..3 {
                self.color_replace[channel] =
                    (added_weight * other.color_replace[channel] + old_weight * self.color_replace[channel]) / divisor;
            }
            self.color_replace_strength = total.clamp(0.0, 1.0);
        }
        for axis in 0..2 {
            most(&mut self.blur[axis], other.blur[axis]);
            most(&mut self.fov[axis], other.fov[axis]);
        }
        most(&mut self.vision, other.vision);
        most(&mut self.tron, other.tron);
        most(&mut self.hud_fade, other.hud_fade);
        // Unlike all the rest, this one adds up.
        let length = toward.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
        let unit = if length >= 0.0001 {
            toward.map(|axis| axis / length)
        } else {
            toward
        };
        for axis in 0..3 {
            self.suck_toward[axis] += unit[axis] * other.suck * falloff;
        }
    }

    /// `other`, sampled apart (another placement's effects), folded in as
    /// `screen_effect_sample` folds each effect: the strongest of each, the
    /// filter's lowest, and the motion suck's sum. Replacement weights can
    /// saturate, so apply Halo 4 definitions in sample order.
    pub fn merge(&mut self, other: &Self) {
        // A sampled settings' own `suck` is 0, so this adds no suck.
        self.accumulate(other, 1.0, [0.0; 3]);
        for axis in 0..3 {
            self.suck_toward[axis] += other.suck_toward[axis];
        }
    }

    /// ODST's vision mode, which draws VISR above 0.
    pub fn vision(&self) -> f32 {
        self.vision
    }

    /// `distortion_apply`'s motion, if any.
    pub fn suck(&self) -> Option<[f32; 3]> {
        (self.suck_toward != [0.0; 3]).then_some(self.suck_toward)
    }

    /// `c_player_view::render_postprocess_blur`: how much of the blurred copy
    /// covers the picture, `min(300 · blur, 255)` in whole steps of 1/255. None
    /// with neither blur on. ODST's kernel is fixed: it works out a spread from
    /// both blurs and then never reads it (0x1408CBD40). The later games' is
    /// [`Self::blur_widths`].
    pub fn blur(&self) -> Option<f32> {
        let [horizontal, vertical] = self.blur;
        let steps = (horizontal.max(vertical) * BLUR_BLEND).min(BLUR_STEPS).floor();
        (steps > 0.0).then_some(steps / BLUR_STEPS)
    }

    /// The deviations of Reach's and Halo 4's blur across and down, in texels of
    /// its quarter-size copy: at least 0.35, which is nearly none (Reach
    /// `0x140B74190`, Halo 4 `0x140C71710`).
    pub fn blur_widths(&self) -> [f32; 2] {
        self.blur.map(|blur| (blur - 0.5).max(0.35))
    }

    /// How much wider the view is than the preview's lens, by
    /// `screen_effect_apply_field_of_view_scale`.
    pub fn view_scale(&self, half_lens: f32) -> f32 {
        let [fov_in, fov_out] = self.fov;
        if (fov_out - fov_in).abs() <= 0.0001 {
            return 1.0;
        }
        let half = (2f32.powf(fov_out - fov_in) * half_lens.tan()).atan();
        let whole = (half * 2.0).clamp(1f32.to_radians(), 150f32.to_radians());
        (whole * 0.5).tan() / half_lens.tan()
    }

    /// `set_hue_saturaton_and_color_filters`, for a color on the left of it.
    pub fn color_matrix(&self) -> Rows<4> {
        if (Self { color_replace: [0.0; 3], ..*self }) == Self::default() {
            return identity();
        }
        let hue = (self.hue_right - self.hue_left).rem_euclid(360.0);
        let saturation = (self.saturate - self.desaturate + 1.0).clamp(-10.0, 10.0);
        let contrast = self.contrast_enhance * self.contrast_enhance;
        let [red, green, blue] = self.color_filter;
        let replacement = if self.color_replace_strength == 0.0 {
            [0.0; 3]
        } else {
            self.color_replace.map(|channel| self.color_replace_strength * channel)
        };
        let gain = (1.0 + CONTRAST_SCALE * contrast) * (1.0 - self.color_replace_strength);
        let mut filters = rows4_scaling([red * gain, green * gain, blue * gain]);
        filters[3] = [
            replacement[0] - self.color_floor[0] - contrast,
            replacement[1] - self.color_floor[1] - contrast,
            replacement[2] - self.color_floor[2] - contrast,
            1.0,
        ];
        rows_product(
            rows_product(saturation_matrix(saturation), filters),
            hue_matrix(hue),
        )
    }

    /// `postprocess_player_view`'s contrast.
    pub fn gamma(&self) -> f32 {
        (1.0 + self.gamma_enhance - self.gamma_reduce).clamp(0.01, 10.0)
    }

    /// How much the picture brightens, by stops of exposure.
    pub fn exposure(&self) -> f32 {
        2f32.powf(self.exposure_boost)
    }

    /// Reach's `c_player_view::render`: the stops it hands
    /// `setup_camera_fx_parameters`, boost less deboost.
    pub fn stops(&self) -> f32 {
        self.exposure_boost - self.exposure_deboost
    }

    /// Reach's bright and dark noise, for `apply_noise`.
    pub fn noise(&self) -> [f32; 2] {
        [self.bright_noise, self.dark_noise]
    }
}

fn identity() -> Matrix {
    rows4_scaling([1.0; 3])
}

/// `build_saturation_matrix`.
fn saturation_matrix(saturation: f32) -> Matrix {
    let rest = 1.0 - saturation;
    let [red, green, blue] = LUMINANCE.map(|weight| rest * weight);
    [
        [red + saturation, red, red, 0.0],
        [green, green + saturation, green, 0.0],
        [blue, blue, blue + saturation, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn x_rotation(sin: f32, cos: f32) -> Matrix {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cos, sin, 0.0],
        [0.0, -sin, cos, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn y_rotation(sin: f32, cos: f32) -> Matrix {
    [
        [cos, 0.0, -sin, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [sin, 0.0, cos, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn z_rotation(sin: f32, cos: f32) -> Matrix {
    [
        [cos, sin, 0.0, 0.0],
        [-sin, cos, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn z_shear(x: f32, y: f32) -> Matrix {
    [
        [1.0, 0.0, x, 0.0],
        [0.0, 1.0, y, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// `build_hue_matrix`: a turn about the grey axis that keeps luminance.
fn hue_matrix(hue: f32) -> Matrix {
    let root = 2f32.sqrt().recip();
    let (y_sin, y_cos) = (-(3f32.sqrt().recip()), 2f32.sqrt() / 3f32.sqrt());
    let tilted = rows_product(x_rotation(root, root), y_rotation(y_sin, y_cos));
    let [x, y, z]: [f32; 3] =
        std::array::from_fn(|axis| (0..3).map(|at| LUMINANCE[at] * tilted[at][axis]).sum());
    let (shear_x, shear_y) = (x / z, y / z);
    let (sin, cos) = hue.to_radians().sin_cos();
    let mut result = rows_product(tilted, z_shear(shear_x, shear_y));
    result = rows_product(result, z_rotation(sin, cos));
    result = rows_product(result, z_shear(-shear_x, -shear_y));
    result = rows_product(result, y_rotation(-y_sin, y_cos));
    rows_product(result, x_rotation(-root, root))
}

/// `render layer`: where `render_screen_shaders` draws a `shader_screen`.
/// Pre-UI and post-UI draw last, either side of the UI; Reach's
/// pre-transparents draws in `c_player_view::render`, after the static
/// lighting and before the lights, the transparents and the postprocess (the
/// 360's 0x8302A358 called with layer 2). Its accumulate sorts by `sort order`
/// alone; each draw takes its own layer's, so sorting by layer first keeps
/// each layer's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScreenLayer {
    PreUi,
    PostUi,
    PreTransparents,
}

impl ScreenLayer {
    fn read(root: TagStruct<'_>) -> Self {
        match &*root.option("render layer") {
            "post-UI" => Self::PostUi,
            "pre-transparents" => Self::PreTransparents,
            _ => Self::PreUi,
        }
    }
}

/// An element's `shader effect`: a `shader_screen` with its `render layer` and
/// `sort order`. Halo 4's is a `material`, which has neither.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenShaderRef {
    pub shader: TagReference,
    pub layer: ScreenLayer,
    pub order: i32,
}

/// A full-screen shader to draw this frame, at this much of its effect.
#[derive(Debug, Clone, PartialEq)]
pub struct Gen3ScreenShader {
    pub shader: TagReference,
    pub alpha: f32,
    pub layer: ScreenLayer,
    pub order: i32,
}

/// `s_screen_effect_shader_sample_result::accumulate_settings`: ahead of the
/// first that sorts at or past it, and no more than the game keeps. One that
/// two effects ask for is there twice.
fn insert_shader(shaders: &mut Vec<Gen3ScreenShader>, shader: &ScreenShaderRef, alpha: f32) {
    if shaders.len() >= MOST_SCREEN_SHADERS {
        return;
    }
    let before = shaders.iter().position(|known| (known.layer, known.order) >= (shader.layer, shader.order));
    let ScreenShaderRef { shader, layer, order } = shader.clone();
    shaders.insert(before.unwrap_or(shaders.len()), Gen3ScreenShader { shader, alpha, layer, order });
}

/// `flags`' options by their labels, the later name first. An older game may
/// lack one, or call it by the older name.
const DEBUG_DISABLE: &[&str] = &["debug disable"];
const OUTSIDE_RADIUS: &[&str] = &["allow effect outside radius"];
const UNATTACHED: &[&str] = &["unattached"];
const FIRST_PERSON: &[&str] = &["first person", "first person only"];
const THIRD_PERSON: &[&str] = &["third person", "third person only"];
const NO_CAMERA_FALLOFFS: &[&str] = &["disable camera falloffs", "cinematic"];
const ONLY_ATTACHED_OBJECT: &[&str] = &["only affects attached object"];
const PRECISELY_ONE: &str = "draw precisely one";
const INSTANT: &[&str] = &["instant duration"];
/// `global flags`' options.
const IN_TURN: &[&str] = &["play sequentially - ignore delay settings"];
const ONE_PER_OBJECT: &[&str] = &["force max one per object"];

/// Whether `field` has an option of one of these names, and set.
fn flagged(holder: TagStruct<'_>, field: &str, labels: &[&str]) -> bool {
    let Some(field) = holder.field(field) else { return false };
    labels.iter().any(|label| field.flag(label).is_some_and(|flag| flag.is_set()))
}

pub(super) fn owned(at: TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(at.group), path: at.name.to_owned() }
}

/// An `area_screen_effect` as `postprocess` leaves it.
#[derive(Debug, Clone)]
pub struct ScreenEffectDefinition {
    pub tag: TagReference,
    /// All its elements, but in Halo 4 and Halo 2 Anniversary only those that
    /// do something to the picture.
    pub effects: Vec<ScreenEffectElement>,
    /// `force max one per object`.
    pub(crate) one_per_object: bool,
}

/// `s_single_screen_effect_definition`.
#[derive(Debug, Clone)]
pub struct ScreenEffectElement {
    pub settings: Gen3ScreenSettings,
    /// `color grading look-up-texture`, Halo 4 and Halo 2 Anniversary.
    pub grading: Option<TagReference>,
    /// `maximum distance`.
    pub radius: f32,
    /// Its own, or the end of the element before where they play in turn.
    pub delay: f32,
    /// From Reach on `is_visible` waits past even a delay of 0.
    pub strict_delay: bool,
    /// 0: as long as what made it runs.
    pub lifetime: f32,
    /// `instant duration`: its lifetime is one tick.
    pub instant: bool,
    pub debug_disable: bool,
    pub outside_radius: bool,
    /// `disable camera falloffs`: neither distance nor angle counts.
    pub no_camera_falloffs: bool,
    pub unattached: bool,
    pub first_person: bool,
    pub third_person: bool,
    pub only_attached_object: bool,
    /// One like it shows once in a picture, however many live.
    pub precisely_one: bool,
    pub distance_falloff: Option<TagFunction>,
    pub time_falloff: Option<TagFunction>,
    pub angle_falloff: Option<TagFunction>,
    /// Without an object this factor is not evaluated.
    pub object_falloff: Option<NamedFunction>,
    /// The tag was last saved before `object falloff` existed.
    pub predates_object_falloff: bool,
    pub shader: Option<ScreenShaderRef>,
}

impl RuntimeTag for ScreenEffectDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    /// `s_area_screen_effect_definition::postprocess`: played in turn, each
    /// starts as the last ends, whatever its own `delay` says.
    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let in_turn = flagged(root, "global flags", IN_TURN);
        let halo4 = screen_effect_halo4::is_its(cx.game());
        let mut start = 0.0;
        let mut effects = Vec::new();
        for element in root.elements("screen effects") {
            let delay = if in_turn { start } else { element.real("delay") };
            start += if halo4 { element.real("lifetime").max(0.0) } else { element.real("lifetime") };
            if !halo4 || screen_effect_halo4::renders(element) {
                effects.push(ScreenEffectElement::read(cx, element, delay, halo4));
            }
        }
        Ok(Self {
            tag: TagReference { group: Some(cx.key().group), path: cx.key().name.to_string() },
            effects,
            one_per_object: flagged(root, "global flags", ONE_PER_OBJECT),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.effects.capacity() * size_of::<ScreenEffectElement>()
    }
}

impl ScreenEffectDefinition {
    /// How long after it is made one shows anything at most, in seconds;
    /// infinite where an element has no lifetime.
    fn longest(&self) -> f64 {
        let ends = self.effects.iter().map(|element| if element.life() > 0.0 { element.delay + element.life() } else { f32::INFINITY });
        f64::from(ends.fold(0.0, f32::max))
    }
}

impl ScreenEffectElement {
    fn read(cx: &BuildContext<'_>, element: TagStruct<'_>, delay: f32, halo4: bool) -> Self {
        let set = |labels: &[&str]| flagged(element, "flags", labels);
        let falloff = |name: &str| tag_function_at(&element.descend(name)?, "Mapping");
        let least = |value: f32, least: f32| if halo4 { value.max(least) } else { value };
        Self {
            settings: read_settings(element, halo4),
            grading: if halo4 { screen_effect_halo4::read_grading(cx, element) } else { None },
            // Halo 4's element postprocess has floors (0x1403BC540).
            radius: least(element.real("maximum distance"), REAL_EPSILON),
            delay: least(delay, 0.0),
            strict_delay: halo4 || cx.rules().effects.screen_terms,
            lifetime: least(element.real("lifetime"), 0.0),
            instant: set(INSTANT),
            debug_disable: set(DEBUG_DISABLE),
            outside_radius: set(OUTSIDE_RADIUS),
            no_camera_falloffs: set(NO_CAMERA_FALLOFFS),
            unattached: set(UNATTACHED),
            first_person: set(FIRST_PERSON),
            third_person: set(THIRD_PERSON),
            only_attached_object: set(ONLY_ATTACHED_OBJECT),
            precisely_one: element.field("flags").is_some_and(|flags| {
                // The layout appends editorial text to this option in some games.
                flags.flag_names().any(|(_, name)| name.starts_with(PRECISELY_ONE))
            }),
            distance_falloff: falloff("distance falloff"),
            time_falloff: falloff("time falloff"),
            angle_falloff: falloff("angle falloff"),
            object_falloff: NamedFunction::read(element, "object falloff"),
            predates_object_falloff: element.descend("object falloff").is_none(),
            shader: read_shader(cx, element),
        }
    }

    /// The lifetime its tests take: a tick for `instant duration`.
    fn life(&self) -> f32 {
        if self.instant { ONE_TICK } else { self.lifetime }
    }

    /// `screen_effect_is_active` at `age`. From Reach on (`is_visible`, the
    /// 360's 0x83033AB0, Halo 4 0x1403BD4B0) it is strict on the delay, with no
    /// exception for none.
    fn active(&self, age: f32) -> bool {
        let life = self.life();
        let begun = (self.delay == 0.0 && !self.strict_delay) || age > self.delay;
        life <= 0.0 || (begun && age <= self.delay + life)
    }

    /// The camera's share of `evaluate_falloff` (Halo 4 0x1403BD2D0), for one
    /// `distance` off that looks `angle` past it.
    fn camera_falloff(&self, distance: f32, angle: f32) -> f32 {
        if self.no_camera_falloffs {
            return 1.0;
        }
        if !self.outside_radius && distance > self.radius {
            return 0.0;
        }
        let at = |function: &Option<TagFunction>, input: f32| {
            function.as_ref().map_or(1.0, |function| function.evaluate(input.clamp(0.0, 1.0), FALLOFF_RANGE))
        };
        at(&self.distance_falloff, distance / self.radius.max(f32::EPSILON)) * at(&self.angle_falloff, angle / std::f32::consts::PI)
    }

    /// The rest of `evaluate_falloff`, at `age`. `object`: the functions of the
    /// object it is on; on none there is no object factor.
    fn falloff(&self, age: f32, object: Option<FunctionsAt<'_>>) -> f32 {
        // Inlined in halo3.dll's `screen_effect_sample`, 0x1801C64E8 (Ares
        // `screen_effect.cpp:329-335`): with a lifetime over `k_real_epsilon`
        // the time input is its share of it, clamped; without one it is the raw
        // age in seconds, which the time falloff reads unclamped (a periodic
        // one, 040's lightning, keeps cycling).
        let life = self.life();
        let time = if life > REAL_EPSILON { ((age - self.delay) / life).clamp(0.0, 1.0) } else { age };
        let falloff = self.time_falloff.as_ref().map_or(1.0, |function| function.evaluate(time, FALLOFF_RANGE));
        let (Some(mapping), Some(object)) = (&self.object_falloff, object) else { return falloff };
        let named = |name: FunctionName| (!name.is_none()).then(|| object.get(name).or_zero());
        let input = named(mapping.input).unwrap_or(time).clamp(0.0, 1.0);
        falloff * mapping.function.evaluate(input, named(mapping.range).unwrap_or(FALLOFF_RANGE))
    }

    /// Whether it still looks different after `age` as time passes and nothing
    /// else does.
    fn changes(&self, age: f32) -> bool {
        let life = self.life();
        if life > 0.0 {
            return age <= self.delay + life;
        }
        self.time_falloff.as_ref().is_some_and(|function| !function.is_constant()) || self.object_falloff.as_ref().is_some_and(|mapping| !mapping.function.is_constant())
    }
}

/// What it does at full strength. `fov in` and `fov out` are the update
/// thread's in Halo 4 (0x1403BE440), which the camera of a preview does not
/// follow; its `motion suck` is the sum of two (0x1403BCC70).
fn read_settings(element: TagStruct<'_>, halo4: bool) -> Gen3ScreenSettings {
    let real = |name: &str| element.real(name);
    Gen3ScreenSettings {
        exposure_boost: real("exposure boost"),
        exposure_deboost: real("exposure deboost"),
        hue_left: real("hue left"),
        hue_right: real("hue right"),
        saturate: real("saturation"),
        desaturate: real("desaturation"),
        contrast_enhance: real("contrast enhance"),
        gamma_enhance: real("gamma enhance"),
        gamma_reduce: real("gamma reduce"),
        bright_noise: real("bright noise"),
        dark_noise: real("dark noise"),
        color_filter: element.rgb("color filter"),
        color_floor: element.rgb("color floor"),
        color_replace: element.rgb("color replace"),
        color_replace_strength: real("color replace strength"),
        blur: [real("horizontal blur"), real("vertical blur")],
        fov: if halo4 { [0.0; 2] } else { [real("fov in"), real("fov out")] },
        vision: real("vision mode"),
        tron: real("tron"),
        hud_fade: real("hud fade"),
        suck: real("motion suck") + real("bloom buffer motion suck"),
        suck_toward: [0.0; 3],
    }
}

fn read_shader(cx: &BuildContext<'_>, element: TagStruct<'_>) -> Option<ScreenShaderRef> {
    let at = element.reference("shader effect")?;
    if at.group != u32::from_be_bytes(*b"rmss") {
        return cx.exists(at).then(|| ScreenShaderRef { shader: owned(at), layer: ScreenLayer::PreUi, order: 0 });
    }
    let tag = cx.noted(cx.tag(at))?;
    let root = tag.root();
    let order = i32::try_from(root.int("sort order")).unwrap_or(0);
    Some(ScreenShaderRef { shader: owned(at), layer: ScreenLayer::read(root), order })
}

/// Who the game's `is_visible` takes the viewer for. The camera of a preview is
/// nobody's unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Viewer {
    /// Halo 3 and ODST: a third person looking at what the effect is on. On
    /// nothing, an effect naming a person does not show (Halo 3 Sapien
    /// 0x1405C6760), and in ODST one naming `unattached` does (0x14064D880).
    ThirdPerson,
    /// Reach (the 360's 0x83033AB0): `render_object_is_third_person`
    /// (0x82752FC0) and its first person twin hold only for the viewer's own
    /// unit, so an effect naming a person shows only if it also names
    /// `unattached`.
    Nobody,
    /// Halo 4 and Halo 2 Anniversary: by whether the effect is on an object
    /// ([`screen_effect_halo4::sees`]).
    ByObject,
}

impl Viewer {
    fn of(game: GameId) -> Self {
        match game {
            GameId::HaloReach => Self::Nobody,
            GameId::Halo4 | GameId::Halo2Amp => Self::ByObject,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::ThirdPerson,
        }
    }

    /// Whether the element's flags let it show. Any of the three narrows it to
    /// those it names.
    fn sees(self, element: &ScreenEffectElement, on_object: bool) -> bool {
        if element.debug_disable {
            return false;
        }
        if !(element.unattached || element.first_person || element.third_person) {
            return true;
        }
        match self {
            Self::ThirdPerson => if on_object { element.third_person } else { element.unattached },
            Self::Nobody => element.unattached,
            Self::ByObject => screen_effect_halo4::sees(element, on_object),
        }
    }
}

/// `screen_effect_sample`'s result: what everything that lives comes to from
/// one camera.
#[derive(Debug, Clone, Default)]
pub struct ScreenSample {
    pub settings: Gen3ScreenSettings,
    /// The full-screen shaders to draw, by layer and then by `sort order`.
    pub shaders: Vec<Gen3ScreenShader>,
    /// The color grading lookup that won, and its strength.
    pub grading: Option<(TagReference, f32)>,
}

impl ScreenSample {
    /// `accumulate_settings`. In Halo 4 (0x1403BCC70) a lookup wins only at a
    /// strictly greater strength, so that ties keep the earlier one.
    fn add(&mut self, element: &ScreenEffectElement, strength: f32, toward: [f32; 3]) {
        self.settings.accumulate(&element.settings, strength, toward);
        if let Some(shader) = &element.shader {
            insert_shader(&mut self.shaders, shader, strength);
        }
        let strength = strength.clamp(0.0, 1.0);
        if let Some(lookup) = &element.grading
            && strength > self.grading.as_ref().map_or(0.0, |(_, best)| *best)
        {
            self.grading = Some((lookup.clone(), strength));
        }
    }
}

/// When two begins are of one pass, though worked out at other moments.
const SAME_PASS: f64 = 1e-4;
/// This long before a pass begins, the one before it is the last.
const BEFORE_PASS: f64 = 1e-3;
/// How many `draw precisely one` elements a sample keeps apart (Halo 4
/// 0x1403BDC50).
const MOST_PRECISELY_ONE: usize = 8;

/// What differs between the games in who starts and who shows.
#[derive(Debug, Clone, Copy)]
struct ScreenRules {
    viewer: Viewer,
    starts: ScreenStarts,
    /// ODST's `screen_effect_evaluate_falloff`: on a live object it multiplies
    /// by a function that nothing fills in for a tag older than the field, and
    /// one with no data is 0. What is on no object never reads it.
    needs_object_falloff: bool,
}

impl ScreenRules {
    fn of(game: GameId) -> Self {
        let effects = GameRules::of(Some(game)).effects;
        Self { viewer: Viewer::of(game), starts: effects.screen_starts, needs_object_falloff: effects.screen_object_falloff }
    }
}

/// `s_screen_effect_datum`: one that an event of a running effect made. It
/// lives its own lifetime, not its event's.
#[derive(Debug)]
struct ScreenDatum {
    key: PartKey,
    definition: Arc<ScreenEffectDefinition>,
    /// When the event began that made it, on the world's clock.
    born: f64,
    /// What it moves with; none for one that stays where it was made.
    place: Option<PlaceAt>,
    position: [f32; 3],
    object: Option<ObjectIndex>,
}

impl ScreenDatum {
    /// Whether it is still there: until its lifetime is over, and for one
    /// without as long as its effect runs. An effect that is stopped takes it
    /// along, one that is through its events does not.
    fn lives(&self, started: &StartedEffects, time: f64) -> bool {
        let (age, longest) = (time - self.born, self.definition.longest());
        let run = started.get(RunId(self.key.run));
        let ended = run.and_then(|run| run.ended).filter(|&ended| ended <= time);
        age >= -SAME_PASS
            && age <= longest
            && !(ended.is_some() && run.is_some_and(stopped))
            && (longest.is_finite() || (run.is_some() && ended.is_none()))
    }

    fn follow(&mut self, cx: &WorldStep<'_>) {
        let Some(place) = &self.place else { return };
        let frame = match place {
            PlaceAt::Object(at) => cx.states.marker(at),
            // Where it was last once its effect is forgotten.
            PlaceAt::Host { .. } => match cx.started.get(RunId(self.key.run)) {
                Some(run) => cx.started.frame(run, place, cx.states),
                None => return,
            },
        };
        self.position = origin(&frame);
    }
}

fn origin(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

/// Whether `run` ended before it was through: by hand, or its function went
/// off.
fn stopped(run: &StartedEffect) -> bool {
    run.ended.is_some_and(|ended| !run.times.is_over(ended - run.began + SAME_PASS))
}

/// Whether only the first pass of `event` makes a screen effect.
/// `event_generate_parts` makes one only while the event is not
/// `_event_running_already` (Ares `effects.cpp:6453`), a bit
/// `effect_start_event` sets after the first pass unless the effect has `do not
/// re-use parts when looping` (`effects.cpp:5542`) and `effect_set_event`
/// clears only when the event moves to another block index.
fn made_once(effect: &EffectDefinition, event: usize) -> bool {
    let start = usize::from(effect.loop_start.unwrap_or(0));
    let loops_to_itself = effect.flags.parallel_events || effect.events.len().saturating_sub(start) <= 1 || event < start;
    effect.flags.reuse_parts && loops_to_itself
}

/// When the passes of an event began that came after the one at `before` and
/// whose screen effect, which shows for `longest` seconds, can still live at
/// `time`; in order. `since_begun`: seconds since the event last began.
fn passes_since(since_begun: impl Fn(f64) -> Option<f64>, oldest: f64, before: Option<f64>, time: f64) -> Vec<f64> {
    let mut begins = Vec::new();
    let mut at = time;
    while let Some(since) = since_begun(at) {
        let begun = at - since;
        let known = before.is_some_and(|before| begun < before + SAME_PASS);
        if known || begun < oldest - SAME_PASS {
            break;
        }
        let previous = begun - BEFORE_PASS;
        if previous >= at {
            break;
        }
        begins.push(begun);
        at = previous;
    }
    begins.reverse();
    begins
}

/// One that lives, at one moment.
struct LiveScreen<'a> {
    definition: &'a Arc<ScreenEffectDefinition>,
    age: f32,
    position: [f32; 3],
    /// The functions of the object it is on.
    object: Option<FunctionsAt<'a>>,
    /// It let go of that object when it was made.
    detached: bool,
    /// The object it goes with, which a view may hide.
    carrier: Option<ObjectIndex>,
}

/// An element that shows to any camera near enough.
#[derive(Debug)]
struct ShownElement {
    definition: Arc<ScreenEffectDefinition>,
    element: usize,
    position: [f32; 3],
    /// All of its strength that no camera changes.
    strength: f32,
    carrier: Option<ObjectIndex>,
}

impl LiveScreen<'_> {
    /// Puts its elements that show now after what `shown` holds.
    fn show(&self, rules: ScreenRules, shown: &mut Vec<ShownElement>) {
        let on_object = self.object.is_some();
        for (index, element) in self.definition.effects.iter().enumerate() {
            let nothing_fed = rules.needs_object_falloff && element.predates_object_falloff && on_object && !self.detached;
            if nothing_fed || !element.active(self.age) || !rules.viewer.sees(element, on_object) {
                continue;
            }
            let strength = element.falloff(self.age, self.object);
            if strength != 0.0 {
                shown.push(ShownElement { definition: Arc::clone(self.definition), element: index, position: self.position, strength, carrier: self.carrier });
            }
        }
    }
}

/// The area screen effects of a world, and the scenario's global one.
pub struct ScreenEffectWorld {
    rules: ScreenRules,
    global: Option<Arc<ScreenEffectDefinition>>,
    /// Those that objects hang on themselves.
    carried: Vec<Carried<ScreenEffectDefinition>>,
    /// When the pass of each part's event began that made one last.
    made: BTreeMap<PartKey, f64>,
    /// In the order they were made.
    data: Vec<ScreenDatum>,
    /// What shows since the last step.
    showing: Vec<ShownElement>,
    moves: bool,
    last: Option<f64>,
}

impl Default for ScreenEffectWorld {
    fn default() -> Self {
        Self::new(Vec::new(), GameId::Halo3)
    }
}

impl ScreenEffectWorld {
    pub(crate) fn new(carried: Vec<Carried<ScreenEffectDefinition>>, game: GameId) -> Self {
        Self {
            rules: ScreenRules::of(game),
            global: None,
            carried,
            made: BTreeMap::new(),
            data: Vec::new(),
            showing: Vec::new(),
            moves: false,
            last: None,
        }
    }

    /// The scenario's `global screen effect`, which every picture starts from.
    pub fn set_global(&mut self, effect: Option<Arc<ScreenEffectDefinition>>) {
        self.global = effect;
    }

    /// The screen effects of `family` go, and those it hangs on itself now
    /// come.
    pub(crate) fn replace(&mut self, family: &[ObjectIndex], carried: Vec<Carried<ScreenEffectDefinition>>) {
        self.carried.retain(|screen| !family.contains(&screen.at.object));
        self.carried.extend(carried);
        self.carried.sort_by_key(|screen| screen.at.object);
        self.data.retain(|datum| datum.object.is_none_or(|object| !family.contains(&object)));
        self.showing.clear();
    }

    /// What `family` hangs on itself is now `carried`: it draws other
    /// permutations. What its effects started stays.
    pub(crate) fn rehang(&mut self, family: &[ObjectIndex], carried: Vec<Carried<ScreenEffectDefinition>>) {
        self.carried.retain(|screen| !family.contains(&screen.at.object));
        self.carried.extend(carried);
        self.carried.sort_by_key(|screen| screen.at.object);
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let (states, started, time) = (cx.states, cx.started, cx.moment.time);
        if self.last.is_some_and(|last| last > time) {
            self.data.clear();
            self.made.clear();
            self.last = None;
        }
        self.made.retain(|key, begun| *begun <= time && started.get(RunId(key.run)).is_some());
        self.make(cx);
        self.data.retain(|datum| datum.lives(started, time));
        self.last = Some(time);
        self.data.iter_mut().for_each(|datum| datum.follow(cx));

        let Self { rules, carried, data, showing, moves, .. } = self;
        showing.clear();
        *moves = false;
        let mut show = |live: LiveScreen<'_>| {
            *moves |= live.definition.effects.iter().any(|element| {
                rules.viewer.sees(element, live.object.is_some()) && element.changes(live.age)
            });
            live.show(*rules, showing);
        };
        for screen in carried.iter().filter(|screen| states.row(screen.at.object).shown) {
            let now = states.now(screen);
            if now.scales[0].or_zero() > 0.0 {
                show(LiveScreen {
                    definition: &screen.definition,
                    age: now.age,
                    position: origin(&now.frame),
                    object: Some(now.functions),
                    detached: false,
                    carrier: Some(screen.at.object),
                });
            }
        }
        // One of a hidden object ages on unseen.
        for datum in data.iter().filter(|datum| datum.object.is_none_or(|object| states.row(object).shown)) {
            show(LiveScreen {
                definition: &datum.definition,
                age: (time - datum.born) as f32,
                position: datum.position,
                object: datum.object.map(|object| states.functions(object)),
                detached: datum.place.is_none(),
                carrier: datum.object,
            });
        }
    }

    /// `screen_effect_new` for every event that began since the last step. At
    /// the first one also for the passes before it that can still show.
    fn make(&mut self, cx: &WorldStep<'_>) {
        let (states, started, time) = (cx.states, cx.started, cx.moment.time);
        let Self { rules, carried, made, data, last, .. } = self;
        let mut pending = Vec::new();
        for part in started.parts() {
            let EffectPartKind::ScreenEffect(definition) = &part.part.kind else { continue };
            let before = made.get(&part.key).copied();
            let longest = definition.longest();
            let through = part.run.ended.map_or(time, |ended| time.min(ended));
            let begins: Vec<f64> = if !part.part.every_pass && made_once(&part.run.definition, part.event) {
                let first = part.run.times.begins_at(part.event).map(|at| part.run.began + f64::from(at));
                first.filter(|&born| before.is_none() && born <= through).into_iter().collect()
            } else {
                let oldest = if rules.starts == ScreenStarts::OnePerObject && definition.one_per_object {
                    // Even an expired start may have blocked one that would
                    // otherwise still be in the pool on the first frame.
                    part.run.began
                } else {
                    let oldest = through - longest;
                    last.map_or(oldest, |last| oldest.min(last)).max(part.run.began)
                };
                passes_since(|at| part.since_begun(at), oldest, before, through)
            };
            let Some(last) = begins.last() else { continue };
            made.insert(part.key, *last);
            let object = part.place.marker().map(|at| at.object);
            let position = origin(&part.left.unwrap_or_else(|| started.frame(part.run, &part.place, states)));
            for born in begins {
                let place = part.left.is_none().then_some(part.place);
                pending.push(ScreenDatum { key: part.key, definition: Arc::clone(definition), born, place, position, object });
            }
        }
        // Effects can begin between rendered frames. In particular, a start
        // blocked at its own timestamp stays blocked after the old one expires.
        pending.sort_by(|a, b| a.born.total_cmp(&b.born).then_with(|| a.key.cmp(&b.key)));
        for datum in pending {
            let alone = rules.starts == ScreenStarts::OnePerObject && datum.definition.one_per_object && datum.object.is_some();
            let hangs = |screen: &Carried<ScreenEffectDefinition>| {
                Some(screen.at.object) == datum.object
                    && screen.definition.tag == datum.definition.tag
                    && states.now(screen).scales[0].or_zero() > 0.0
            };
            if alone && (has_live_start(data, &datum, started) || carried.iter().any(hangs)) {
                continue;
            }
            data.push(datum);
        }
    }

    /// Whether nothing shows, wherever a camera is: a sample is then the
    /// default one.
    pub fn is_empty(&self) -> bool {
        self.global.as_ref().is_none_or(|global| global.effects.is_empty()) && self.showing.is_empty()
    }

    /// Whether a view that stands still changes by them. The noise of one is
    /// not counted: it is the picture's own.
    pub fn moves(&self) -> bool {
        self.moves
    }

    /// `screen_effect_sample`: everything that shows at this camera, the
    /// scenario's global effect first.
    pub fn sample(&self, view: &View) -> ScreenSample {
        self.sample_shown(view, &|_| true)
    }

    /// [`Self::sample`] without what goes with an object that `shows` leaves
    /// out: a view's hidden types take their screen effects along.
    pub fn sample_shown(&self, view: &View, shows: &dyn Fn(ObjectIndex) -> bool) -> ScreenSample {
        let mut sample = ScreenSample::default();
        if let Some(global) = &self.global {
            // At full strength wherever the camera is: no falloff, no lifetime
            // and no flag counts. Up to Reach it is the first element alone
            // (halo3.dll 0x1801C64E8, Ares `screen_effect.cpp:351-361`), from
            // Halo 4 on each that renders (0x1403BD6B0).
            let most = match self.rules.viewer {
                Viewer::ThirdPerson | Viewer::Nobody => 1,
                Viewer::ByObject => usize::MAX,
            };
            for element in global.effects.iter().take(most) {
                sample.add(element, 1.0, [0.0; 3]);
            }
        }
        let frame = view_frame_of(view);
        let mut taken = Vec::new();
        for shown in self.showing.iter().filter(|shown| shown.carrier.is_none_or(shows)) {
            let Some(element) = shown.definition.effects.get(shown.element) else { continue };
            let key = (&shown.definition.tag, shown.element);
            if element.precisely_one && taken.contains(&key) {
                continue;
            }
            let toward = minus(shown.position, frame.eye);
            let distance = length(toward);
            let angle = (dot(toward, frame.forward) / distance.max(f32::EPSILON)).clamp(-1.0, 1.0).acos();
            let strength = element.camera_falloff(distance, angle) * shown.strength;
            if strength > 0.0 {
                sample.add(element, strength, toward);
                if element.precisely_one && taken.len() < MOST_PRECISELY_ONE {
                    taken.push(key);
                }
            }
        }
        sample
    }
}

/// `force max one per object` compares the tag index in the existing pool
/// (Halo 4 Sapien 0x1406E3EC0), irrespective of which parent effect started it.
fn has_live_start(data: &[ScreenDatum], next: &ScreenDatum, started: &StartedEffects) -> bool {
    data.iter().any(|old| old.object == next.object
        && old.definition.tag == next.definition.tag
        && old.lives(started, next.born))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::tag_function::{BlobFunction, FunctionFlags, FunctionType};

    fn element() -> ScreenEffectElement {
        ScreenEffectElement {
            settings: Gen3ScreenSettings::default(),
            grading: None,
            radius: 3.0,
            delay: 0.0,
            strict_delay: true,
            lifetime: 0.0,
            instant: false,
            debug_disable: false,
            outside_radius: false,
            no_camera_falloffs: false,
            unattached: false,
            first_person: false,
            third_person: false,
            only_attached_object: false,
            precisely_one: false,
            distance_falloff: None,
            time_falloff: None,
            angle_falloff: None,
            object_falloff: None,
            predates_object_falloff: false,
            shader: None,
        }
    }

    fn tag(group: [u8; 4], path: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(group)), path: path.to_owned() }
    }

    fn boosts(exposure_boost: f32) -> ScreenEffectElement {
        ScreenEffectElement { settings: Gen3ScreenSettings { exposure_boost, ..Default::default() }, ..element() }
    }

    fn graded(path: &str, strength: f32) -> ScreenEffectElement {
        let time_falloff = Some(TagFunction::Blob(BlobFunction::new_constant(strength)));
        ScreenEffectElement { grading: Some(tag(*b"bitm", path)), time_falloff, ..element() }
    }

    fn definition(effects: Vec<ScreenEffectElement>) -> Arc<ScreenEffectDefinition> {
        Arc::new(ScreenEffectDefinition { tag: tag(*b"sefc", r"levels\test\screen"), effects, one_per_object: false })
    }

    /// `definition` 1 unit off the default view.
    fn alive(definition: &Arc<ScreenEffectDefinition>, age: f32) -> LiveScreen<'_> {
        LiveScreen { definition, age, position: [1.0, 0.0, 0.0], object: None, detached: false, carrier: None }
    }

    /// What the default view gets in `game` of `live`.
    fn sampled(game: GameId, live: &[LiveScreen<'_>]) -> ScreenSample {
        let mut world = ScreenEffectWorld::new(Vec::new(), game);
        live.iter().for_each(|live| live.show(world.rules, &mut world.showing));
        world.sample(&View::default())
    }

    fn lookup(sample: &ScreenSample) -> Option<(&str, f32)> {
        sample.grading.as_ref().map(|(tag, strength)| (tag.path.as_str(), *strength))
    }

    /// A view that hides the object a screen effect goes with leaves it out;
    /// a view that hides another keeps it.
    #[test]
    fn a_hidden_carrier_takes_its_screen_effect_along() {
        let placed = definition(vec![graded("carried", 0.75)]);
        let mut world = ScreenEffectWorld::new(Vec::new(), GameId::Halo4);
        LiveScreen { carrier: Some(ObjectIndex(3)), ..alive(&placed, 1.0) }.show(world.rules, &mut world.showing);
        let view = View::default();
        assert_eq!(lookup(&world.sample(&view)), Some(("carried", 0.75)));
        assert_eq!(lookup(&world.sample_shown(&view, &|object| object != ObjectIndex(3))), None);
        assert_eq!(lookup(&world.sample_shown(&view, &|object| object != ObjectIndex(4))), Some(("carried", 0.75)));
    }

    /// The strongest lookup wins, the first of two alike, and one at nothing
    /// never; the global effect's comes before all.
    #[test]
    fn a_lookup_wins_only_at_a_strictly_greater_strength() {
        let placed = definition(vec![graded("weak", 0.25), graded("first", 0.75), graded("tied", 0.75), graded("inactive", 0.0)]);
        assert_eq!(lookup(&sampled(GameId::Halo4, &[alive(&placed, 1.0)])), Some(("first", 0.75)));

        let full = definition(vec![graded("placed_full", 1.0)]);
        let mut world = ScreenEffectWorld::new(Vec::new(), GameId::Halo4);
        assert!(world.is_empty());
        alive(&full, 1.0).show(world.rules, &mut world.showing);
        assert_eq!(lookup(&world.sample(&View::default())), Some(("placed_full", 1.0)));
        // At full strength whatever its falloff says.
        world.set_global(Some(definition(vec![element(), graded("global_first", 0.0), graded("global_later", 1.0)])));
        assert!(!world.is_empty());
        assert_eq!(lookup(&world.sample(&View::default())), Some(("global_first", 1.0)));
    }

    /// Up to Reach the global effect is its first element alone, wherever the
    /// camera is and whatever its flags say; from Halo 4 on every one.
    #[test]
    fn the_global_effect_is_the_first_element_up_to_reach() {
        let global = definition(vec![ScreenEffectElement { debug_disable: true, radius: 0.0, ..boosts(1.0) }, boosts(2.0)]);
        for (game, boost) in [(GameId::Halo3, 1.0), (GameId::Halo3Odst, 1.0), (GameId::HaloReach, 1.0), (GameId::Halo4, 2.0), (GameId::Halo2Amp, 2.0)] {
            let mut world = ScreenEffectWorld::new(Vec::new(), game);
            world.set_global(Some(Arc::clone(&global)));
            assert_eq!(world.sample(&View::default()).settings.exposure_boost, boost, "{game:?}");
        }
    }

    #[test]
    fn an_element_shows_in_its_window_alone() {
        let timed = ScreenEffectElement { delay: 1.0, lifetime: 0.5, ..graded("timed", 0.75) };
        let timed = definition(vec![ScreenEffectElement { settings: boosts(2.0).settings, ..timed }]);
        let sample = |age| {
            let sample = sampled(GameId::Halo4, &[alive(&timed, age)]);
            (sample.settings.stops(), sample.grading.map(|(_, strength)| strength))
        };
        assert_eq!(sample(1.0), (0.0, None), "delay is exclusive");
        assert_eq!(sample(1.25), (1.5, Some(0.75)));
        assert_eq!(sample(1.5), (1.5, Some(0.75)), "end is inclusive");
        assert_eq!(sample(1.51), (0.0, None));
        assert_eq!(timed.longest(), 1.5);
        let instant = ScreenEffectElement { instant: true, ..element() };
        assert!(instant.active(ONE_TICK) && !instant.active(1.0), "instant duration lasts a tick");
        // Before Reach one without a delay shows from its first moment.
        let brief = ScreenEffectElement { lifetime: 0.5, ..element() };
        assert!(!brief.active(0.0) && ScreenEffectElement { strict_delay: false, ..brief }.active(0.0));
    }

    /// Every pass that can still show makes one, including lifetime-zero
    /// elements that live as long as their parent effect.
    #[test]
    fn each_pass_of_an_event_makes_one() {
        let every_half = |at: f64| (at >= 0.0).then_some(at % 0.5);
        let passes = |longest: f64, before: Option<f64>| -> Vec<i64> {
            passes_since(every_half, 3.1 - longest, before, 3.1).into_iter().map(|begun| (begun * 10.0).round() as i64).collect()
        };
        assert_eq!(passes(1.2, None), [20, 25, 30]);
        assert_eq!(passes(1.2, Some(2.5)), [30]);
        assert!(passes(1.2, Some(3.0)).is_empty());
        assert_eq!(passes(f64::INFINITY, Some(1.5)), [20, 25, 30]);
        assert_eq!(passes_since(every_half, 0.0, None, 1.2).len(), 3);
        assert_eq!(passes_since(every_half, 0.0, None, 40.1).len(), 81);
    }

    #[test]
    fn one_per_object_checks_the_old_start_at_the_time_of_the_next() {
        let started = StartedEffects::default();
        let effect = || definition(vec![ScreenEffectElement { lifetime: 0.5, ..element() }]);
        let datum = |run, born, object| ScreenDatum {
            key: PartKey { run, slot: 0 },
            definition: effect(),
            born,
            place: None,
            position: [0.0; 3],
            object: Some(ObjectIndex(object)),
        };
        let earlier = [datum(0, 1.0, 2)];
        assert!(has_live_start(&earlier, &datum(1, 1.25, 2), &started));
        assert!(!has_live_start(&earlier, &datum(1, 1.75, 2), &started));
        assert!(!has_live_start(&earlier, &datum(1, 1.25, 3), &started));
    }

    /// `is_visible`'s person rule for a camera that is nobody's: Halo 3 and
    /// ODST take it for a third person, Reach for none.
    #[test]
    fn who_sees_an_element_that_names_a_person() {
        let plain = element();
        let third = ScreenEffectElement { third_person: true, ..element() };
        let first = ScreenEffectElement { first_person: true, ..element() };
        let unattached = ScreenEffectElement { unattached: true, first_person: true, ..element() };
        for on_object in [false, true] {
            let sees = |game, element| Viewer::of(game).sees(element, on_object);
            for game in [GameId::Halo3, GameId::Halo3Odst] {
                assert_eq!([&plain, &third, &first, &unattached].map(|element| sees(game, element)), [true, on_object, false, !on_object]);
            }
            assert_eq!([&plain, &third, &first, &unattached].map(|element| sees(GameId::HaloReach, element)), [true, false, false, true]);
            assert!(!sees(GameId::Halo4, &ScreenEffectElement { debug_disable: true, ..element() }));
        }
    }

    /// ODST: a tag older than `object falloff` shows nothing on a live object,
    /// unless it let go of it.
    #[test]
    fn odst_hides_a_tag_older_than_the_object_falloff() {
        let old = definition(vec![ScreenEffectElement { predates_object_falloff: true, ..boosts(1.0) }]);
        let boost = |game, object, detached| sampled(game, &[LiveScreen { object, detached, ..alive(&old, 1.0) }]).settings.exposure_boost;
        assert_eq!(boost(GameId::Halo3Odst, Some(FunctionsAt::EMPTY), false), 0.0);
        assert_eq!(boost(GameId::Halo3Odst, Some(FunctionsAt::EMPTY), true), 1.0);
        assert_eq!(boost(GameId::Halo3Odst, None, false), 1.0);
        assert_eq!(boost(GameId::Halo3, Some(FunctionsAt::EMPTY), false), 1.0);
    }

    /// Nothing past the radius unless allowed.
    #[test]
    fn strength_stops_at_the_radius() {
        let plain = element();
        assert_eq!(plain.camera_falloff(2.0, 0.0), 1.0);
        assert_eq!(plain.camera_falloff(3.5, 0.0), 0.0, "past the radius");
        assert_eq!(ScreenEffectElement { outside_radius: true, ..element() }.camera_falloff(3.5, 0.0), 1.0);
        assert_eq!(ScreenEffectElement { no_camera_falloffs: true, ..element() }.camera_falloff(3.5, 0.0), 1.0);
    }

    /// The range is 0.5 unless the object falloff names one; an input it does
    /// not name is the age. On no object there is no object falloff.
    #[test]
    fn falloffs_use_half_range_except_for_a_named_one() {
        let mut ranged = BlobFunction::new(FunctionType::Constant);
        ranged.set_flag(FunctionFlags::RANGE, true);
        ranged.set_clamp_range(0.0, 1.0);
        let ranged = TagFunction::Blob(ranged);
        let mut identity = BlobFunction::new(FunctionType::Identity);
        identity.set_clamp_range(0.0, 1.0);
        let identity = Arc::new(TagFunction::Blob(identity));
        let [input, range] = ["screen effect input", "screen effect range"].map(FunctionName::of);
        let falling = |object_falloff| ScreenEffectElement {
            distance_falloff: Some(ranged.clone()),
            time_falloff: Some(ranged.clone()),
            angle_falloff: Some(ranged.clone()),
            object_falloff,
            ..element()
        };
        let by_range = falling(Some(NamedFunction { input: FunctionName::NONE, range, function: Arc::new(ranged.clone()) }));
        assert_eq!(by_range.camera_falloff(1.0, 0.0), 0.25);
        assert_eq!(by_range.falloff(0.25, None), 0.5);
        assert_eq!(by_range.falloff(0.25, Some(FunctionsAt::fixed(&[(range, 0.75)]))), 0.375);
        assert_eq!(by_range.falloff(0.25, Some(FunctionsAt::EMPTY)), 0.0, "a function that is off is 0");
        let by_age = falling(Some(NamedFunction { input: FunctionName::NONE, range: FunctionName::NONE, function: Arc::clone(&identity) }));
        assert_eq!(by_age.falloff(0.25, Some(FunctionsAt::EMPTY)), 0.125);
        let by_input = falling(Some(NamedFunction { input, range: FunctionName::NONE, function: identity }));
        assert_eq!(by_input.falloff(0.25, Some(FunctionsAt::fixed(&[(input, 0.75)]))), 0.375);
    }

    /// `draw precisely one` shows once however many live; the shaders of two
    /// alike are both there, by layer and then by order, and no more than
    /// eight.
    #[test]
    fn shaders_are_sorted_and_counted() {
        let drawn = |path: &str, layer, order| ScreenEffectElement { shader: Some(ScreenShaderRef { shader: tag(*b"rmss", path), layer, order }), ..element() };
        let several = definition(vec![drawn("late", ScreenLayer::PostUi, 0), drawn("second", ScreenLayer::PreUi, 2), drawn("first", ScreenLayer::PreUi, 1)]);
        let paths = |live: &[LiveScreen<'_>]| sampled(GameId::HaloReach, live).shaders.iter().map(|shader| shader.shader.path.clone()).collect::<Vec<_>>();
        assert_eq!(paths(&[alive(&several, 1.0)]), ["first", "second", "late"]);
        assert_eq!(paths(&[alive(&several, 1.0), alive(&several, 2.0)]), ["first", "first", "second", "second", "late", "late"]);
        let many: Vec<_> = (0..5).map(|_| alive(&several, 1.0)).collect();
        assert_eq!(paths(&many).len(), MOST_SCREEN_SHADERS);
        let once = definition(vec![ScreenEffectElement { precisely_one: true, ..drawn("once", ScreenLayer::PreUi, 0) }]);
        assert_eq!(paths(&[alive(&once, 1.0), alive(&once, 2.0)]), ["once"]);
        let disabled = definition(vec![ScreenEffectElement {
            debug_disable: true,
            ..drawn("disabled", ScreenLayer::PreTransparents, 0)
        }]);
        assert!(paths(&[alive(&disabled, 1.0)]).is_empty());
    }

    /// The blend constant goes in whole steps of 1/255, and none is no blur.
    #[test]
    fn the_blur_covers_in_whole_steps() {
        let blur = |blur: [f32; 2]| Gen3ScreenSettings { blur, ..Default::default() }.blur();
        assert_eq!(blur([0.0; 2]), None);
        assert_eq!(blur([0.5, 0.25]), Some(150.0 / 255.0));
        assert_eq!(blur([0.0, 1.0]), Some(1.0));
    }

    #[test]
    fn color_replacement_uses_unclamped_mean_and_carries_clamped_weight() {
        let mut sample = Gen3ScreenSettings::default();
        let replace = |color_replace| Gen3ScreenSettings { color_replace, color_replace_strength: 1.0, ..Gen3ScreenSettings::default() };
        sample.accumulate(&replace([1.0, 0.0, 0.0]), 0.5, [0.0; 3]);
        assert_eq!(sample.color_replace, [1.0, 0.0, 0.0]);
        let matrix = sample.color_matrix();
        assert!((matrix[0][0] - 0.5).abs() < 1e-6);
        assert!((matrix[3][0] - 0.5).abs() < 1e-6);

        sample.accumulate(&replace([0.0, 1.0, 0.0]), 1.0, [0.0; 3]);
        assert_eq!(sample.color_replace_strength, 1.0);
        assert_eq!(sample.color_replace, [1.0 / 3.0, 2.0 / 3.0, 0.0]);
        sample.accumulate(&replace([0.0, 0.0, 1.0]), 1.0, [0.0; 3]);
        assert_eq!(sample.color_replace, [1.0 / 6.0, 1.0 / 3.0, 0.5]);
    }

    /// `color` as a row on the left of `matrix`.
    fn apply(matrix: &Matrix, color: [f32; 3]) -> [f32; 3] {
        let color = [color[0], color[1], color[2], 1.0];
        std::array::from_fn(|column| (0..4).map(|row| color[row] * matrix[row][column]).sum())
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|axis| (a[axis] - b[axis]).abs() < 1e-3)
    }

    /// Motion suck is the one setting that adds up: each effect's amount along
    /// the unit direction to it, by its falloff.
    #[test]
    fn motion_suck_adds_up_along_the_way_to_each_effect() {
        let mut settings = Gen3ScreenSettings::default();
        assert_eq!(settings.suck(), None, "nothing moved");
        let sucks = Gen3ScreenSettings { suck: 0.5, ..Default::default() };
        settings.accumulate(&sucks, 0.5, [0.0, 0.0, 4.0]);
        settings.accumulate(&sucks, 1.0, [3.0, 0.0, 0.0]);
        assert_eq!(settings.suck(), Some([0.5, 0.0, 0.25]));
        settings.accumulate(&Gen3ScreenSettings::default(), 1.0, [3.0, 0.0, 0.0]);
        assert_eq!(settings.suck(), Some([0.5, 0.0, 0.25]), "no suck adds none");
    }

    /// `screen_effect_apply_field_of_view_scale`: each stop doubles the
    /// tangent, and the whole view is held to 150 degrees.
    #[test]
    fn the_view_widens_by_stops_up_to_its_limit() {
        let half = 30f32.to_radians();
        assert_eq!(Gen3ScreenSettings::default().view_scale(half), 1.0);
        let one_stop = Gen3ScreenSettings { fov: [0.0, 1.0], ..Default::default() }.view_scale(half);
        assert!((one_stop - 2.0).abs() < 1e-4, "{one_stop}");
        let narrower = Gen3ScreenSettings { fov: [1.0, 0.0], ..Default::default() }.view_scale(half);
        assert!((narrower - 0.5).abs() < 1e-4, "{narrower}");
        let most = Gen3ScreenSettings { fov: [0.0, 9.0], ..Default::default() }.view_scale(half);
        assert!((most - 75f32.to_radians().tan() / half.tan()).abs() < 1e-3, "{most}");
    }

    /// Reach's `c_player_view::render`: its stops are the strongest boost less
    /// the strongest deboost; each noise is the strongest too.
    #[test]
    fn reachs_stops_are_boost_less_deboost_and_noise_takes_the_strongest() {
        let mut settings = Gen3ScreenSettings::default();
        assert_eq!(settings.stops(), 0.0);
        let boost = Gen3ScreenSettings { exposure_boost: 2.0, bright_noise: 0.4, ..Default::default() };
        let deboost = Gen3ScreenSettings { exposure_deboost: 3.0, dark_noise: 0.8, bright_noise: 0.1, ..Default::default() };
        settings.accumulate(&boost, 1.0, [0.0; 3]);
        settings.accumulate(&deboost, 0.5, [0.0; 3]);
        assert_eq!(settings.stops(), 2.0 - 1.5);
        assert_eq!(settings.noise(), [0.4, 0.4]);
        assert_eq!(settings.exposure(), 4.0, "Halo 3's composite reads the boost alone");
    }

    /// With `BLAM_TEST_H3EK`: 040's lightning (`voi_lightning`) has no
    /// lifetime, so its time falloff reads the raw age (halo3.dll 0x1801C64E8,
    /// Ares `screen_effect.cpp:329`). Its periodic flashes and goes dark over a
    /// minute; an input clamped to 1 would hold one value at every age.
    #[test]
    fn kit_halo3_lightning_without_a_lifetime_reads_its_raw_age() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo3) else { return };
        let path = r"levels\solo\040_voi\voi_lightning";
        let definition = kit.tags().runtime::<ScreenEffectDefinition>((b"sefc", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let element = definition.effects.first().expect("one element");
        assert!(element.lifetime <= REAL_EPSILON, "no lifetime");
        let time = element.time_falloff.as_ref().expect("a time falloff");
        // The camera's share at the effect's center, looking at it.
        let base = element.camera_falloff(0.0, 0.0);
        assert!(base > 0.0, "the center sees it: {base}");
        let falloffs: Vec<f32> = (0..6000)
            .map(|k| {
                let age = 0.01 * k as f32;
                let falloff = element.falloff(age, None);
                let raw = time.evaluate(age, FALLOFF_RANGE);
                assert!((falloff - raw).abs() < 1e-5, "the raw age at {age}: {falloff} vs {raw}");
                falloff * base
            })
            .collect();
        let lit = falloffs.iter().filter(|&&falloff| falloff > 1e-3).count();
        assert!(lit > 0, "the lightning flashes within a minute");
        assert!(lit < falloffs.len(), "and goes dark between flashes");
        let clamped = time.evaluate(1.0, FALLOFF_RANGE) * base;
        assert!(falloffs.iter().any(|&falloff| (falloff - clamped).abs() > 1e-3), "a clamped input would hold {clamped} at every age");
    }

    #[test]
    fn nothing_on_leaves_the_picture_alone() {
        let settings = Gen3ScreenSettings::default();
        assert_eq!(settings.color_matrix(), identity());
        assert_eq!(settings.gamma(), 1.0);
        assert_eq!(settings.exposure(), 1.0);
    }

    /// `build_saturation_matrix` at 0 leaves each channel its luminance share.
    #[test]
    fn full_desaturation_leaves_only_luminance() {
        let settings = Gen3ScreenSettings { desaturate: 1.0, ..Default::default() };
        let grey = apply(&settings.color_matrix(), [1.0, 0.0, 0.0]);
        assert!(close(grey, [LUMINANCE[0]; 3]), "{grey:?}");
    }

    /// `build_hue_matrix` turns about the grey axis.
    #[test]
    fn a_turn_of_hue_keeps_grey_and_moves_red() {
        let matrix = Gen3ScreenSettings { hue_right: 120.0, ..Default::default() }.color_matrix();
        assert!(close(apply(&matrix, [0.5; 3]), [0.5; 3]));
        assert!(!close(apply(&matrix, [1.0, 0.0, 0.0]), [1.0, 0.0, 0.0]));
    }

    #[test]
    fn a_full_turn_of_hue_comes_back() {
        assert!(close(apply(&hue_matrix(0.0), [0.2, 0.5, 0.9]), [0.2, 0.5, 0.9]));
        assert!(close(apply(&hue_matrix(360.0), [0.2, 0.5, 0.9]), [0.2, 0.5, 0.9]));
        let turned = Gen3ScreenSettings { hue_left: 30.0, hue_right: 390.0, ..Default::default() };
        assert!(close(apply(&turned.color_matrix(), [0.2, 0.5, 0.9]), [0.2, 0.5, 0.9]));
    }

    /// `accumulate_settings`: the strongest of each by its falloff, and a
    /// filter that fades toward white as its falloff goes.
    #[test]
    fn the_strongest_wins_and_a_filter_fades_out_with_its_falloff() {
        let mut settings = Gen3ScreenSettings::default();
        let strong = Gen3ScreenSettings { desaturate: 0.8, color_filter: [0.0, 1.0, 1.0], ..Default::default() };
        settings.accumulate(&strong, 0.5, [0.0; 3]);
        settings.accumulate(&Gen3ScreenSettings { desaturate: 0.2, ..Default::default() }, 1.0, [0.0; 3]);
        assert_eq!(settings.desaturate, 0.4);
        assert_eq!(settings.color_filter[0], 0.5);
        assert_eq!(settings.color_filter[1], 1.0);
    }

    /// `postprocess_player_view` holds gamma to 0.01 and 10.
    #[test]
    fn gamma_stays_within_its_limits() {
        assert_eq!(Gen3ScreenSettings { gamma_reduce: 5.0, ..Default::default() }.gamma(), 0.01);
        assert_eq!(Gen3ScreenSettings { gamma_enhance: 20.0, ..Default::default() }.gamma(), 10.0);
    }
}
