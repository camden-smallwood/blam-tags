//! Halo 3's area screen effects: what an effect does to the whole picture while
//! the camera is near it. `screen_effect_sample` folds all of them into one set
//! of settings, which the final composite applies before the tone curve.

use std::sync::Arc;

use blam_tags::math::matrix_math::Rows;
use blam_tags::math::matrix_math::rows4_scaling;
use blam_tags::math::matrix_math::rows_product;

use blam_tags::{TagFile, TagFunction, TagStruct};

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::has_flag_labelled;
use crate::math::function_definitions::tag_function_at;
use crate::render::render_view::{PartFollow, PlacementTurn};
use crate::render::render_view::ViewFrame;
use crate::effects::effects::EffectOnsets;
use crate::effects::effects::EffectTimes;
use crate::effects::effects::for_each_attached_part;
use crate::effects::effects::part_frame;
use crate::effects::effects::read_part_placement;
use crate::objects::object_functions::FunctionValues;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_markers::MarkerFrame;

/// `build_saturation_matrix`'s weights.
pub const LUMINANCE: [f32; 3] = [0.212_656, 0.715_158, 0.072_185_6];
/// `set_hue_saturaton_and_color_filters`' `scale`.
pub const CONTRAST_SCALE: f32 = 10.0;

/// `render_postprocess_blur`'s `flt`s, as ODST has them.
pub const BLUR_OFFSET: f32 = -0.5;
pub const BLUR_FLOOR: f32 = 0.35;
pub const BLUR_BLEND: f32 = 300.0;
/// `shader_count`'s limit in `s_screen_effect_shader_sample_result`.
pub const MOST_SCREEN_SHADERS: usize = 8;

/// What `evaluate_falloff` gives a function for its range.
pub const FALLOFF_RANGE: f32 = 0.5;
/// `k_real_epsilon` (halo3.dll's `0.000099999997` in `screen_effect_sample`).
pub const REAL_EPSILON: f32 = 1.0e-4;

pub type Matrix = Rows<4>;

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

    /// `c_player_view::render_postprocess_blur`: the blurred copy's spread by
    /// axis, and how much of it covers the picture. None with neither blur on.
    pub fn blur(&self) -> Option<([f32; 2], f32)> {
        let [horizontal, vertical] = self.blur;
        if horizontal <= 0.0 && vertical <= 0.0 {
            return None;
        }
        let spread = self.blur.map(|blur| (blur + BLUR_OFFSET).max(BLUR_FLOOR));
        Some((
            spread,
            (horizontal.max(vertical) * BLUR_BLEND / 255.0).clamp(0.0, 1.0),
        ))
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
    pub fn color_matrix(&self) -> Matrix {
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

/// Halo 4's `s_single_screen_effect_definition` camera settings (its +108,
/// what `screen_effect_sample` hands `accumulate_settings`, MCC
/// halo4_tag_test 0x1403BCC70): Reach's terms, its `motion suck` the sum of
/// `motion suck` and `bloom buffer motion suck` (0x1403BCC70 adds both
/// along the way to the effect). Its `fov in` / `fov out` are the update
/// thread's (0x1403BE440), not this sample's, so they stay 0. The grading
/// lookup is sampled separately; `tron` has no field here.
pub fn read_h4_screen_settings(element: TagStruct<'_>) -> Gen3ScreenSettings {
    let real = |name: &str| element.read_real(name).unwrap_or(0.0);
    let color = |name: &str| {
        let color = element.read_rgb(name);
        [color.red, color.green, color.blue]
    };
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
        color_filter: color("color filter"),
        color_floor: color("color floor"),
        color_replace: color("color replace"),
        color_replace_strength: real("color replace strength"),
        blur: [real("horizontal blur"), real("vertical blur")],
        fov: [0.0; 2],
        vision: real("vision mode"),
        suck: real("motion suck") + real("bloom buffer motion suck"),
        suck_toward: [0.0; 3],
    }
}

pub fn identity() -> Matrix {
    rows4_scaling([1.0; 3])
}

/// `build_saturation_matrix`.
pub fn saturation_matrix(saturation: f32) -> Matrix {
    let rest = 1.0 - saturation;
    let [red, green, blue] = LUMINANCE.map(|weight| rest * weight);
    [
        [red + saturation, red, red, 0.0],
        [green, green + saturation, green, 0.0],
        [blue, blue, blue + saturation, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn x_rotation(sin: f32, cos: f32) -> Matrix {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cos, sin, 0.0],
        [0.0, -sin, cos, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn y_rotation(sin: f32, cos: f32) -> Matrix {
    [
        [cos, 0.0, -sin, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [sin, 0.0, cos, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn z_rotation(sin: f32, cos: f32) -> Matrix {
    [
        [cos, sin, 0.0, 0.0],
        [-sin, cos, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn z_shear(x: f32, y: f32) -> Matrix {
    [
        [1.0, 0.0, x, 0.0],
        [0.0, 1.0, y, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// `build_hue_matrix`: a turn about the grey axis that keeps luminance.
pub fn hue_matrix(hue: f32) -> Matrix {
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

/// `s_single_screen_effect_definition`.
#[derive(Debug, Clone)]
pub struct Gen3ScreenDefinition {
    pub settings: Gen3ScreenSettings,
    pub radius: f32,
    /// ODST's. `postprocess` has it follow the last when they play in turn.
    pub delay: f32,
    /// Reach's `screen_effect_is_visible` waits past even a delay of 0.
    pub strict_delay: bool,
    pub lifetime: f32,
    pub outside_radius: bool,
    /// ODST's `disable camera falloffs`: neither distance nor angle counts.
    pub no_camera_falloffs: bool,
    pub distance_falloff: Option<TagFunction>,
    pub time_falloff: Option<TagFunction>,
    pub angle_falloff: Option<TagFunction>,
    pub object_falloff: Option<Gen3ObjectFalloff>,
    /// Its tag was last saved before `object falloff` existed.
    pub predates_object_falloff: bool,
    /// ODST's `shader effect`, with its `render layer` and `sort order`.
    pub shader: Option<Gen3ScreenShaderRef>,
}

/// A definition's `shader effect`, as each frame's [`Gen3ScreenShader`] takes
/// it: the path, shared with it, its `render layer` and `sort order`, and the
/// preview material it draws with, which [`add_screen_shader_materials`]
/// records, so a frame never looks the material up by path.
#[derive(Debug, Clone)]
pub struct Gen3ScreenShaderRef {
    pub path: Arc<str>,
    pub layer: ScreenLayer,
    pub order: i32,
    pub material: Option<usize>,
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
    pub fn read(root: TagStruct<'_>) -> Self {
        match root.read_enum_option("render layer").as_deref() {
            Some("post-UI") => Self::PostUi,
            Some("pre-transparents") => Self::PreTransparents,
            _ => Self::PreUi,
        }
    }
}

/// A `shader_screen` to draw this frame, at this much of its effect.
#[derive(Debug, Clone, PartialEq)]
pub struct Gen3ScreenShader {
    pub path: Arc<str>,
    /// The preview material it draws with ([`add_screen_shader_materials`]).
    pub material: Option<usize>,
    pub alpha: f32,
    pub layer: ScreenLayer,
    pub order: i32,
}

impl Gen3ScreenShader {
    /// Drawn at the end of the frame. Nothing the preview loads uses Reach's
    /// pre-transparents layer (only night vision and the sniper's zoom, from
    /// a unit's or weapon's `screen effects`), so it has no pass of its own
    /// and is left out rather than drawn over everything.
    pub fn at_frame_end(&self) -> bool {
        self.layer != ScreenLayer::PreTransparents
    }
}

/// `s_screen_effect_shader_sample_result::accumulate_settings`: ahead of the
/// first that sorts at or past it, and no more than the game keeps.
pub fn insert_shader(shaders: &mut Vec<Gen3ScreenShader>, shader: Gen3ScreenShader) {
    if shaders.len() >= MOST_SCREEN_SHADERS {
        return;
    }
    let before = shaders
        .iter()
        .position(|known| (known.layer, known.order) >= (shader.layer, shader.order));
    shaders.insert(before.unwrap_or(shaders.len()), shader);
}

/// ODST's `screen_effect_scalar_object_function_struct`.
#[derive(Debug, Clone)]
pub struct Gen3ObjectFalloff {
    pub input: String,
    pub range: String,
    pub mapping: TagFunction,
}

impl Gen3ScreenDefinition {
    /// `screen_effect_is_active`, for a viewer of what it hangs on.
    /// Reach's (`is_visible`, the 360's 0x83033AB0) is strict on the delay
    /// with no exception for none.
    pub fn active(&self, age: f32) -> bool {
        let begun = (self.delay == 0.0 && !self.strict_delay) || age > self.delay;
        self.lifetime <= 0.0 || (begun && age <= self.delay + self.lifetime)
    }

    /// `evaluate_falloff`.
    pub fn falloff(
        &self,
        distance: f32,
        angle: f32,
        time: f32,
        values: Option<&FunctionValues>,
    ) -> f32 {
        if !self.outside_radius && !self.no_camera_falloffs && distance > self.radius {
            return 0.0;
        }
        let at = |function: &Option<TagFunction>, input: f32| {
            function.as_ref().map_or(1.0, |function| {
                function.evaluate(input.clamp(0.0, 1.0), FALLOFF_RANGE)
            })
        };
        // `evaluate_falloff` (inlined in halo3.dll's `screen_effect_sample`,
        // 0x1801C64E8; Ares `screen_effect.cpp:329-335`): with a lifetime
        // over `k_real_epsilon` the time input is its share of it, clamped;
        // without one it is the raw age in seconds, which the time falloff
        // reads unclamped (a periodic one, 040's lightning, keeps cycling).
        let timed = self.lifetime > REAL_EPSILON;
        let time_input = if timed {
            (time - self.delay) / self.lifetime
        } else {
            time
        };
        let time_falloff = if timed {
            at(&self.time_falloff, time_input)
        } else {
            self.time_falloff.as_ref().map_or(1.0, |function| function.evaluate(time_input, FALLOFF_RANGE))
        };
        let camera = if self.no_camera_falloffs {
            1.0
        } else {
            at(
                &self.distance_falloff,
                distance / self.radius.max(f32::EPSILON),
            ) * at(&self.angle_falloff, angle / std::f32::consts::PI)
        };
        let object = self.object_falloff.as_ref().map_or(1.0, |falloff| {
            let read = |name: &str| {
                values
                    .and_then(|values| values.get(name))
                    .copied()
                    .unwrap_or(0.0)
            };
            // With no input named, it reads how far through its life it is.
            let input = if falloff.input.is_empty() {
                time_input
            } else {
                read(&falloff.input)
            };
            let range = if falloff.range.is_empty() {
                FALLOFF_RANGE
            } else {
                read(&falloff.range)
            };
            falloff.mapping.evaluate(input.clamp(0.0, 1.0), range)
        });
        camera * time_falloff * object
    }
}

/// `flags`' `unattached`, which Halo 3 lacks.
pub const UNATTACHED: [&str; 1] = ["unattached"];
/// `flags`' `first person`, Halo 3's `first person only`.
pub const FIRST_PERSON: [&str; 2] = ["first person", "first person only"];
/// `flags`' `third person`, Halo 3's `third person only`.
pub const THIRD_PERSON: [&str; 2] = ["third person", "third person only"];
/// `flags`' `disable camera falloffs`, which older layouts call `cinematic`.
pub const NO_CAMERA_FALLOFFS: [&str; 2] = ["disable camera falloffs", "cinematic"];

/// Whether an effect shows to a third person viewing what it hangs on: any
/// of the three narrows it to those it names. `flagged` answers for an
/// option under any of its labels.
pub fn shows_in_third_person(flagged: impl Fn(&[&str]) -> bool) -> bool {
    !(flagged(&UNATTACHED) || flagged(&FIRST_PERSON) || flagged(&THIRD_PERSON))
        || flagged(&THIRD_PERSON)
}

/// Reach's `is_visible` (the 360's 0x83033AB0) for a viewer who is nobody's
/// unit: `render_object_is_third_person` (0x82752FC0) and its first person
/// twin hold only for the viewer's own unit, so an effect naming a person
/// shows only if it also names `unattached`.
pub fn shows_to_no_unit(flagged: impl Fn(&[&str]) -> bool) -> bool {
    !(flagged(&UNATTACHED) || flagged(&FIRST_PERSON) || flagged(&THIRD_PERSON))
        || flagged(&UNATTACHED)
}

pub fn read_screen_shader(
    reader: &TagLoader,
    element: TagStruct<'_>,
) -> Option<Gen3ScreenShaderRef> {
    let path = element
        .read_tag_ref_path("shader effect")
        .filter(|path| !path.is_empty())?;
    let tag = reader.load(&path, "shader_screen", *b"rmss").ok()?;
    let root = tag.root();
    let layer = ScreenLayer::read(root);
    let order = i32::try_from(root.read_int_any("sort order").unwrap_or(0)).unwrap_or(0);
    Some(Gen3ScreenShaderRef {
        path: path.into(),
        layer,
        order,
        material: None,
    })
}

pub fn read_definition(
    reader: &TagLoader,
    element: TagStruct<'_>,
    delay: f32,
    global: bool,
) -> Option<Gen3ScreenDefinition> {
    let flagged = |labels: &[&str]| has_flag_labelled(element, "flags", labels);
    let reach = reader.rules().screen_effect_terms;
    // The preview's camera is a third person's, on nothing.
    let shows = if reach {
        shows_to_no_unit(flagged)
    } else {
        shows_in_third_person(flagged)
    };
    // The scenario's global screen effect takes its first definition whatever
    // its flags say ([`read_global_screen_effect`]).
    if !global && (has_flag(element, "flags", "debug disable") || !shows) {
        return None;
    }
    let real = |name: &str| element.read_real(name).unwrap_or(0.0);
    let reach_real = |name: &str| if reach { real(name) } else { 0.0 };
    let color = |name: &str| {
        let color = element.read_rgb(name);
        [color.red, color.green, color.blue]
    };
    let falloff = |name: &str| {
        element
            .descend(name)
            .and_then(|holder| tag_function_at(&holder, "Mapping"))
    };
    let object_falloff = element.descend("object falloff").and_then(|holder| {
        Some(Gen3ObjectFalloff {
            input: holder.read_string_id("Input Variable").unwrap_or_default(),
            range: holder.read_string_id("Range Variable").unwrap_or_default(),
            mapping: tag_function_at(&holder, "Mapping")?,
        })
    });
    Some(Gen3ScreenDefinition {
        settings: Gen3ScreenSettings {
            exposure_boost: real("exposure boost"),
            exposure_deboost: reach_real("exposure deboost"),
            hue_left: real("hue left"),
            hue_right: real("hue right"),
            saturate: real("saturation"),
            desaturate: real("desaturation"),
            contrast_enhance: real("contrast enhance"),
            gamma_enhance: real("gamma enhance"),
            gamma_reduce: real("gamma reduce"),
            bright_noise: reach_real("bright noise"),
            dark_noise: reach_real("dark noise"),
            color_filter: color("color filter"),
            color_floor: color("color floor"),
            color_replace: [0.0; 3],
            color_replace_strength: 0.0,
            blur: [real("horizontal blur"), real("vertical blur")],
            fov: [real("fov in"), real("fov out")],
            vision: real("vision mode"),
            suck: real("motion suck"),
            suck_toward: [0.0; 3],
        },
        radius: real("maximum distance"),
        delay,
        strict_delay: reach,
        lifetime: real("lifetime"),
        outside_radius: has_flag(element, "flags", "allow effect outside radius"),
        no_camera_falloffs: flagged(&NO_CAMERA_FALLOFFS),
        distance_falloff: falloff("distance falloff"),
        time_falloff: falloff("time falloff"),
        angle_falloff: falloff("angle falloff"),
        object_falloff,
        predates_object_falloff: element.descend("object falloff").is_none(),
        shader: read_screen_shader(reader, element),
    })
}

/// `s_area_screen_effect_definition::postprocess`: played in turn, each starts
/// as the last ends, whatever its own `delay` says.
/// The scenario's `global screen effect` as `screen_effect_sample` starts
/// from it (halo3.dll 0x1801C64E8, Ares `screen_effect.cpp:351-361`): the
/// referenced tag's first definition accumulated at full strength, before
/// any placed effect, every view, wherever the camera is (no falloff, no
/// lifetime, no flag test). None when the scenario names none.
pub fn read_global_screen_effect(reader: &TagLoader, scenario: TagStruct<'_>) -> Option<Gen3ScreenSettings> {
    let path = scenario.read_tag_ref_path("global screen effect").filter(|path| !path.is_empty())?;
    let tag = reader.load(&path, "area_screen_effect", *b"sefc").ok()?;
    let first = elements(tag.root(), "screen effects").into_iter().next()?;
    let definition = read_definition(reader, first, 0.0, true)?;
    let mut settings = Gen3ScreenSettings::default();
    settings.accumulate(&definition.settings, 1.0, [0.0; 3]);
    Some(settings)
}

pub fn read_definitions(reader: &TagLoader, root: TagStruct<'_>) -> Vec<Gen3ScreenDefinition> {
    let in_turn = has_flag(
        root,
        "global flags",
        "play sequentially - ignore delay settings",
    );
    let mut start = 0.0;
    let mut definitions = Vec::new();
    for element in elements(root, "screen effects") {
        let lifetime = element.read_real("lifetime").unwrap_or(0.0);
        let delay = if in_turn {
            start
        } else {
            element.read_real("delay").unwrap_or(0.0)
        };
        start += lifetime;
        definitions.extend(read_definition(reader, element, delay, false));
    }
    definitions
}

/// `screen_effect_evaluate_falloff`: on a live object ODST multiplies by a
/// function that nothing fills in for a tag older than the field, and one with
/// no data is 0. `on_new` only helps elements made since. Halo 3 has no such
/// function, and what is on no object never reads it.
pub fn shows_on_object(odst: bool, predates_object_falloff: bool, unattached: bool) -> bool {
    !odst || !predates_object_falloff || unattached
}

/// An `area_screen_effect` on an effect of an object.
#[derive(Debug, Clone)]
pub struct Gen3ScreenEffectAt {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    /// How its place follows the node ([`PartFollow`]).
    pub follow: PartFollow,
    pub scale_by: String,
    pub times: Arc<EffectTimes>,
    pub event: usize,
    /// Its effect's `do not re-use parts when looping`: every pass of its
    /// event makes another screen effect, which lives out its own lifetime
    /// beside the next ([`Self::instance_ages`]).
    pub remade: bool,
    pub definitions: Arc<Vec<Gen3ScreenDefinition>>,
}

impl Gen3ScreenEffectAt {
    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Whether any of it turns on ODST's VISR.
    pub fn turns_on_vision(&self) -> bool {
        self.definitions
            .iter()
            .any(|definition| definition.settings.vision > 0.0)
    }

    /// Whether any of it pulls the view with the motion suck.
    pub fn sucks(&self) -> bool {
        self.definitions
            .iter()
            .any(|definition| definition.settings.suck != 0.0)
    }

    /// Whether any of it adds Reach's bright or dark noise.
    pub fn adds_noise(&self) -> bool {
        self.definitions.iter().any(|definition| {
            definition
                .settings
                .noise()
                .iter()
                .any(|amount| *amount > 0.0)
        })
    }

    /// The definitions of the `area_screen_effect` at `path` that blur, on
    /// no node at `position` in object 0's space, its one event begun at 0
    /// and running on: the harness's blur scene (`frame_cost_blur_space`),
    /// which no object of the kits plays at rest.
    #[cfg(all(any(test, feature = "test-support"), target_os = "macos"))]
    pub fn blurring_at(reader: &TagLoader, path: &str, position: [f32; 3]) -> Option<Self> {
        let tag = reader.load(path, "area_screen_effect", *b"sefc").ok()?;
        let mut definitions = read_definitions(reader, tag.root());
        definitions.retain(|definition| definition.settings.blur.iter().any(|blur| *blur > 0.0));
        (!definitions.is_empty()).then(|| Self {
            object: 0,
            node: 0,
            position,
            follow: PartFollow::Turned,
            scale_by: String::new(),
            times: Arc::new(EffectTimes::of_events(&[([0.0; 2], [1000.0; 2])], reader.rules().screen_effect_terms)),
            event: 0,
            remade: false,
            definitions: Arc::new(definitions),
        })
    }

    /// The definitions of the `area_screen_effect` at `path` that pull the
    /// view with the motion suck, placed as [`Self::blurring_at`] places
    /// its blurring ones.
    #[cfg(all(any(test, feature = "test-support"), target_os = "macos"))]
    pub fn sucking_at(reader: &TagLoader, path: &str, position: [f32; 3]) -> Option<Self> {
        let tag = reader.load(path, "area_screen_effect", *b"sefc").ok()?;
        let mut definitions = read_definitions(reader, tag.root());
        definitions.retain(|definition| definition.settings.suck != 0.0);
        (!definitions.is_empty()).then(|| Self {
            object: 0,
            node: 0,
            position,
            follow: PartFollow::Turned,
            scale_by: String::new(),
            times: Arc::new(EffectTimes::of_events(&[([0.0; 2], [1000.0; 2])], reader.rules().screen_effect_terms)),
            event: 0,
            remade: false,
            definitions: Arc::new(definitions),
        })
    }

    /// The same effect in the world of a still object `to_world` places
    /// (a level's placement, unposed): its place carried to the world, so
    /// a world view's distances are the game's (`screen_effect_sample`
    /// measures from the effect's world place, whatever the object's scale).
    /// A part that kept the world's axes when its effect was made is first
    /// taken back through the placement's turn ([`PartFollow::placed_by`]).
    pub fn placed_in_world(&self, to_world: &[f32; 12]) -> Self {
        let placed = self.follow.placed_by(&PlacementTurn::of(to_world));
        let position = placed.map_or(self.position, |placed| placed.point(self.position));
        let place = self.follow.place(self.node, position, None);
        Self {
            node: 0,
            position: blam_tags::math::matrix_math::transform_point(to_world, place),
            follow: PartFollow::Turned,
            ..self.clone()
        }
    }

    /// Its place unposed, in the space it is placed in.
    #[cfg(any(test, feature = "test-support"))]
    pub fn place(&self) -> [f32; 3] {
        self.follow.place(self.node, self.position, None)
    }

    /// The most any of its definitions reaches (`maximum distance`).
    #[cfg(any(test, feature = "test-support"))]
    pub fn reach(&self) -> f32 {
        self.definitions.iter().map(|definition| definition.radius).fold(0.0, f32::max)
    }

    /// Its event's age at `time` from an onset of 0 (`since_begun`), each
    /// definition's delay and lifetime, and whether each is active then:
    /// for a test to say why a screen effect shows nothing.
    #[cfg(any(test, feature = "test-support"))]
    pub fn timing_at(&self, time: f32) -> (Vec<f32>, Vec<(f32, f32, bool)>) {
        let ages = self.instance_ages(time);
        let definitions = self.definitions.iter().map(|definition| (definition.delay, definition.lifetime, ages.iter().any(|&age| definition.active(age)))).collect();
        (ages, definitions)
    }

    /// The ages at `time` of the screen effects its event has made that may
    /// still be alive, newest first. `event_generate_parts` makes the screen
    /// effect only while the event is not `_event_running_already` (Ares
    /// `effects.cpp:6453`), a bit `effect_start_event` sets after the first
    /// pass unless the effect has `do not re-use parts when looping`
    /// (`effects.cpp:5542`) and `effect_set_event` clears only when the event
    /// moves to another block index ([`EffectTimes::loops_back_to_itself`]).
    /// Each made one then lives its own `lifetime` (`screen_effect_new`), so
    /// a remade one overlaps the next pass's while its lifetime is the longer.
    pub fn instance_ages(&self, time: f32) -> Vec<f32> {
        let Some(newest) = self.times.since_begun(self.event, time) else {
            return Vec::new();
        };
        if !self.remade && self.times.loops_back_to_itself(self.event) {
            // Made once, on the first pass: its age since then.
            let first = self
                .times
                .first_begins(self.event)
                .and_then(|at| self.times.since_begun(self.event, at).map(|into| at - into));
            return vec![first.map_or(newest, |begun| time - begun)];
        }
        // Remade every pass: the newest, then each earlier pass's while one
        // of its definitions could still be alive (a lifetime of 0 lasts as
        // long as its event, the newest alone).
        let longest = self.definitions.iter().map(|definition| definition.delay + definition.lifetime).fold(0.0, f32::max);
        let lasting = self.definitions.iter().any(|definition| definition.lifetime <= 0.0);
        let mut ages = vec![newest];
        if lasting {
            return ages;
        }
        let mut begun = time - newest;
        for _ in 0..64 {
            // Just before that pass began, the one before it was under way.
            let before = begun - 1.0e-3;
            let Some(into) = self.times.since_begun(self.event, before) else { break };
            let earlier = before - into;
            if earlier >= begun || time - earlier > longest {
                break;
            }
            ages.push(time - earlier);
            begun = earlier;
        }
        ages
    }

    /// The object functions its object falloffs read.
    pub fn object_inputs(&self) -> impl Iterator<Item = &str> {
        let falloffs = self
            .definitions
            .iter()
            .filter_map(|definition| definition.object_falloff.as_ref());
        falloffs
            .flat_map(|falloff| [falloff.input.as_str(), falloff.range.as_str()])
            .filter(|name| !name.is_empty())
    }
}

pub fn read_h3_screen_effects(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<Gen3ScreenEffectAt> {
    let mut effects = Vec::new();
    let group = u32::from_be_bytes(*b"sefc");
    for_each_attached_part(reader, object, |part| {
        if part.group != group {
            return;
        }
        let Ok(tag) = reader.load(&part.path, "area_screen_effect", *b"sefc") else {
            return;
        };
        let odst = reader.rules().screen_object_falloff;
        let mut definitions = read_definitions(reader, tag.root());
        definitions.retain(|definition| {
            shows_on_object(odst, definition.predates_object_falloff, part.unattached)
        });
        let definitions = Arc::new(definitions);
        if definitions.is_empty() {
            return;
        }
        let remade = reader
            .load(&part.effect.path, "effect", *b"effe")
            .is_ok_and(|effect| has_flag_labelled(effect.root(), "flags", &["do not re-use parts when looping"]));
        // Placed as every other part is: `never attached to object` lets go
        // of the node, and the part's own offset moves it.
        let (offset, yaw, pitch) = read_part_placement(part.part);
        for marker in &part.effect.locations(markers, &part.marker, &frame) {
            let (place, node) = frame(marker);
            let (place, node, follow) = part.placed(place, node);
            let place = part_frame(&place, offset, yaw, pitch);
            effects.push(Gen3ScreenEffectAt {
                object: owner,
                node,
                position: place.position,
                follow,
                scale_by: part.effect.scale_by.clone(),
                times: Arc::clone(&part.times),
                event: part.event,
                remade,
                definitions: Arc::clone(&definitions),
            });
        }
    });
    effects
}


/// `screen_effect_sample`: what every running effect comes to from this camera.
pub fn gen3_screen_settings<'a>(
    effects: &[Gen3ScreenEffectAt],
    values: impl Fn(u8) -> Option<&'a FunctionValues>,
    onsets: &mut EffectOnsets,
    bones: Option<&[[f32; 4]]>,
    view: &ViewFrame,
    time: f32,
) -> (Gen3ScreenSettings, Vec<Gen3ScreenShader>) {
    let mut settings = Gen3ScreenSettings::default();
    let mut shaders = Vec::new();
    for effect in effects {
        let scope = values(effect.object);
        let on = effect.scale_by.is_empty()
            || scope
                .and_then(|values| values.get(&effect.scale_by))
                .is_some_and(|value| *value > 0.0);
        let onset = onsets.of(effect.object, &effect.scale_by, scope, time);
        if !on {
            continue;
        }
        // It outlives its event: nothing ends it but its own lifetime, and
        // each screen effect the event made counts ([`Gen3ScreenEffectAt::instance_ages`]).
        let ages = effect.instance_ages(time - onset);
        if ages.is_empty() {
            continue;
        }
        let place = effect.follow.place(effect.node, effect.position, bones);
        let to_effect: [f32; 3] = std::array::from_fn(|axis| place[axis] - view.eye[axis]);
        let distance = (0..3)
            .map(|axis| to_effect[axis] * to_effect[axis])
            .sum::<f32>()
            .sqrt();
        let along = (0..3)
            .map(|axis| to_effect[axis] * view.forward[axis])
            .sum::<f32>();
        let angle = (along / distance.max(f32::EPSILON)).clamp(-1.0, 1.0).acos();
        for (definition, &age) in effect.definitions.iter().flat_map(|definition| ages.iter().map(move |age| (definition, age))) {
            if definition.active(age) {
                let falloff = definition.falloff(distance, angle, age, scope);
                if falloff > 0.0 {
                    settings.accumulate(&definition.settings, falloff, to_effect);
                    if let Some(shader) = &definition.shader {
                        let shader = Gen3ScreenShader {
                            path: Arc::clone(&shader.path),
                            material: shader.material,
                            alpha: falloff,
                            layer: shader.layer,
                            order: shader.order,
                        };
                        insert_shader(&mut shaders, shader);
                    }
                }
            }
        }
    }
    (settings, shaders)
}


/// Every `shader_screen` these can draw, as materials of no batch, which gives
/// them the textures and passes of any other; each definition keeps the index
/// of the one it draws with. The preview's materials only ever grow, so the
/// index stays the one a frame would find by path (WP16a-36).
pub fn add_screen_shader_materials(preview: &mut crate::models::models::LoadedRenderModel) {
    let group = u32::from_be_bytes(*b"rmss");
    let materials = &mut preview.materials;
    // Effects at several markers share their definitions; each shared list is
    // rebuilt once and shared again.
    let mut rebuilt: Vec<(*const Vec<Gen3ScreenDefinition>, Arc<Vec<Gen3ScreenDefinition>>)> =
        Vec::new();
    for effect in &mut preview.gen3.screen_effects {
        let unrecorded = |definition: &Gen3ScreenDefinition| {
            definition
                .shader
                .as_ref()
                .is_some_and(|shader| shader.material.is_none())
        };
        if !effect.definitions.iter().any(unrecorded) {
            continue;
        }
        let key = Arc::as_ptr(&effect.definitions);
        if let Some((_, done)) = rebuilt.iter().find(|(known, _)| *known == key) {
            effect.definitions = Arc::clone(done);
            continue;
        }
        let mut definitions = (*effect.definitions).clone();
        for shader in definitions.iter_mut().filter_map(|definition| definition.shader.as_mut()) {
            let present = |material: &crate::models::models::RenderModelMaterial| {
                material.shader_group == group && *material.shader_path == *shader.path
            };
            let at = materials.iter().position(present).unwrap_or_else(|| {
                materials.push(crate::models::models::RenderModelMaterial {
                    shader_path: shader.path.to_string(),
                    shader_group: group,
                    ..Default::default()
                });
                materials.len() - 1
            });
            shader.material = Some(at);
        }
        effect.definitions = Arc::new(definitions);
        rebuilt.push((key, Arc::clone(&effect.definitions)));
    }
}

// ---------------------------------------------------------------------------
// A level's screen effects (Halo 3's, which Reach's and Halo 4's level
// screens build on): every placed object's, sampled from the view each frame
// over the scenario's global one (`screen_effect_sample`).

use std::sync::{Mutex, PoisonError};

use crate::objects::object_functions::live::EffectValues;
use crate::render::camera_fx_settings::{CameraFxValues, ScreenFx};
use crate::render::render_view::View;
use crate::render::render_view::view_frame_of;
use crate::visibility::hidden_objects::HiddenObjects;

/// One placed object's screen effects, in the world.
pub struct LevelScreenPlacement {
    pub effects: Vec<Gen3ScreenEffectAt>,
    /// The object's function values (its own, owner 0).
    pub values: Option<EffectValues>,
    /// The object, by `Level::objects` index.
    pub object: Option<u32>,
}

impl LevelScreenPlacement {
    /// `effects` of an object `to_world` places, read in its space.
    pub fn new(effects: &[Gen3ScreenEffectAt], to_world: &[f32; 12], values: Option<EffectValues>) -> Self {
        Self { effects: effects.iter().map(|effect| effect.placed_in_world(to_world)).collect(), values, object: None }
    }
}

/// A level's screen effects (module doc).
pub struct Halo3LevelScreen {
    /// The scenario's global screen effect, which every view starts from.
    pub global: Option<Gen3ScreenSettings>,
    pub placements: Vec<LevelScreenPlacement>,
    /// Each placement's onsets, kept across views.
    onsets: Mutex<Vec<EffectOnsets>>,
    hidden: HiddenObjects,
}

impl Halo3LevelScreen {
    /// None when no placement has any and the scenario names no global one.
    pub fn new(placements: Vec<LevelScreenPlacement>, global: Option<Gen3ScreenSettings>) -> Option<Self> {
        let placements: Vec<_> = placements.into_iter().filter(|placement| !placement.effects.is_empty()).collect();
        if placements.is_empty() && global.is_none() {
            return None;
        }
        let onsets = Mutex::new(vec![EffectOnsets::default(); placements.len()]);
        Some(Self { global, placements, onsets, hidden: HiddenObjects::default() })
    }

    /// Leave out the effects of the objects `hidden` holds, as it stands at
    /// each sample.
    pub fn follow(&mut self, hidden: &HiddenObjects) {
        self.hidden = hidden.clone();
    }

    /// `placements` with the global screen effect of the scenario at
    /// `scenario` (its path) read through `reader`.
    pub fn read(placements: Vec<LevelScreenPlacement>, reader: &TagLoader, scenario: &str) -> Option<Self> {
        let global = reader
            .load(scenario, "scenario", *b"scnr")
            .ok()
            .and_then(|tag| read_global_screen_effect(reader, tag.root()));
        Self::new(placements, global)
    }

    /// How many effects it holds.
    pub fn len(&self) -> usize {
        self.placements.iter().map(|placement| placement.effects.len()).sum()
    }

    /// Whether it holds no placed effect (the global one alone).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `screen_effect_sample` from `view` at the level's clock `time`.
    pub fn sample(&self, view: &View, time: f32) -> Gen3ScreenSettings {
        let world = view_frame_of(view);
        let mut onsets = self.onsets.lock().unwrap_or_else(PoisonError::into_inner);
        let mut settings = self.global.unwrap_or_default();
        let hidden = self.hidden.current_created();
        for (placement, onsets) in self.placements.iter().zip(onsets.iter_mut()) {
            let current = placement.values.as_ref().map(|values| values.follow(onsets, time));
            let values = |object: u8| current.as_deref().filter(|_| object == 0);
            // A hidden object's onsets still run, so its effects are of the
            // right age when it shows again.
            let (sampled, _) = gen3_screen_settings(&placement.effects, values, onsets, None, &world, time);
            if placement.object.is_none_or(|object| !hidden.contains(&object)) {
                settings.merge(&sampled);
            }
        }
        settings
    }

    /// `values` with what `view` sees of them at `time` ([`ScreenFx`]).
    pub fn apply(&self, values: CameraFxValues, view: &View, time: f32) -> CameraFxValues {
        CameraFxValues { screen: ScreenFx::from_settings(&self.sample(view, time)), ..values }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::live::blinking_test_level;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    /// A placed object's screen effect is made each time the scale that
    /// starts it comes on, and ages from there: one that lives a fifth of a
    /// second shows for as long after each start, in any order asked.
    #[test]
    fn a_level_screen_effect_follows_its_scale() {
        let definition = Gen3ScreenDefinition {
            settings: Gen3ScreenSettings { exposure_boost: 1.0, ..Default::default() },
            radius: 1.0,
            delay: 0.0,
            strict_delay: false,
            lifetime: 0.2,
            outside_radius: false,
            no_camera_falloffs: false,
            distance_falloff: None,
            time_falloff: None,
            angle_falloff: None,
            object_falloff: None,
            predates_object_falloff: false,
            shader: None,
        };
        let effect = Gen3ScreenEffectAt {
            object: 0,
            node: 0,
            position: [0.0; 3],
            follow: PartFollow::Turned,
            scale_by: "blink".to_owned(),
            times: Arc::new(EffectTimes::lasting()),
            event: 0,
            remade: false,
            definitions: Arc::new(vec![definition]),
        };
        let objects = blinking_test_level();
        let object = Arc::clone(objects.live.get(0).expect("its functions move"));
        let values = EffectValues::following(object, &["blink".to_owned()]).expect("it comes on");
        let placed = LevelScreenPlacement::new(&[effect], &IDENTITY_TRANSFORM, Some(values));
        let screen = Halo3LevelScreen::new(vec![placed], None).expect("one is placed");
        // The scale is on for the later half of every second.
        for (time, boost) in [(2.25, 0.0), (2.6, 1.0), (2.9, 0.0), (3.25, 0.0), (3.6, 1.0), (2.6, 1.0)] {
            assert_eq!(screen.sample(&View::default(), time).exposure_boost, boost, "at {time}");
        }
    }
}
