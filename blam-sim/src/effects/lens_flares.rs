//! What a flare hands the sprite pass: where it tests its
//! occlusion from, and the quad it draws; and the gen3 games' corona turn.

use crate::bitmaps::bitmap_images::Image;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use crate::render::render_view::ViewFrame;
use crate::tag_files::tag_fields::elements;
use crate::math::function_definitions::tag_function_at;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_functions::object_value;
use blam_tags::{TagFunction, TagStruct};
use std::sync::Arc;

/// A flare's `time color` or `age color` (`s_editing_function`): a colour
/// curve run by the clock or the flare's age, or by the object function it
/// names. Halo 3, ODST, Reach and Halo 4 evaluate it alike
/// (`lens_flare_evaluate_parameters`: Ares `render_lens_flares.cpp`
/// 776-810, Reach 0x826a9978, Halo 4 0x83ae9730).
#[derive(Debug, Clone)]
pub struct FlareColorCurve {
    pub function: Arc<TagFunction>,
    pub input: String,
}

impl FlareColorCurve {
    /// The first element of `root`'s block `block`, none where it is empty.
    pub fn read(root: TagStruct<'_>, block: &str) -> Option<Self> {
        let first = elements(root, block).into_iter().next()?;
        Some(Self {
            function: Arc::new(tag_function_at(&first, "function")?),
            input: first
                .read_string_id("input name")
                .or_else(|| first.read_string_id("Input Variable"))
                .unwrap_or_default(),
        })
    }

    /// The curve's input: the function at `clock` (game time or age), but
    /// for a flare attached to an object (`attachment_type == 2`) whose
    /// curve names an input, that object function's value instead, 0 when
    /// the object lacks it or it is off (`object_get_function_value_simple`).
    /// A light's or an effect's flare never reads the object.
    pub fn input(
        &self,
        clock: f32,
        object_attached: bool,
        values: Option<&FunctionValues>,
    ) -> f32 {
        if object_attached && !self.input.is_empty() {
            object_value(values, &self.input)
        } else {
            self.function.evaluate(clock, 0.0)
        }
    }

    /// The colour at [`Self::input`], as `evaluate_color(input, 1)`.
    pub fn at(
        &self,
        clock: f32,
        object_attached: bool,
        values: Option<&FunctionValues>,
    ) -> [f32; 3] {
        let color = self
            .function
            .evaluate_color(self.input(clock, object_attached, values), 1.0);
        [color.red, color.green, color.blue]
    }

    /// Whether the clock alone changes it: a varying curve not run by an
    /// object function.
    pub fn runs_on_the_clock(&self, object_attached: bool) -> bool {
        (self.input.is_empty() || !object_attached) && self.function.as_constant().is_none()
    }
}

/// The `function` of the first element of a flare's curve block `block`
/// (`time brightness`, `age rotation` …), none where the block is empty.
pub fn block_function(
    root: TagStruct<'_>,
    block: &str,
) -> Option<Arc<TagFunction>> {
    let first = elements(root, block).into_iter().next()?;
    tag_function_at(&first, "function").map(Arc::new)
}

/// A flare's `occlusion offset direction`: where it tests from, beside its
/// marker (gen3's `lens_flare_render_internal` moves its occlusion quad
/// `occlusion offset distance` that way).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcclusionOffset {
    /// Along the flare-to-eye line.
    TowardViewer,
    MarkerForward,
    None,
}

/// Halo 2 and Halo 3's `occlusion inner radius scale`, an enum (`none`,
/// `1/2` … `1/64`), by option name: the share of the flare's radius its
/// occlusion patch covers, none for `none`, an unnamed value or no field.
pub fn occlusion_inner_scale(root: TagStruct<'_>) -> Option<f32> {
    let scale = match root.read_enum_option("occlusion inner radius scale")?.as_str() {
        "1/2" => 0.5,
        "1/4" => 0.25,
        "1/8" => 0.125,
        "1/16" => 0.0625,
        "1/32" => 0.031_25,
        "1/64" => 0.015_625,
        _ => return None,
    };
    Some(scale)
}

impl OcclusionOffset {
    /// The option by name; one with no name, or none, is `unnamed`: Halo CE
    /// and Halo 2 test from the marker ([`Self::None`]), the gen3 games
    /// toward the viewer.
    pub fn read(root: TagStruct<'_>, unnamed: Self) -> Self {
        match root
            .read_enum_option("occlusion offset direction")
            .as_deref()
        {
            Some("toward viewer") => Self::TowardViewer,
            Some("marker forward") => Self::MarkerForward,
            Some("none") => Self::None,
            _ => unnamed,
        }
    }
}

/// A gen3 `lens_flare`'s fades by distance and its cone, read by field name
/// (all 0, which fades nothing, where a field is missing):
/// `lens_flare_evaluate_parameters` (Ares `render_lens_flares.cpp` 831-866;
/// halo3.dll 0x1806B09F0; Reach reach_tag_test 0x14085B000, the 360's
/// 0x826A9978) dims a flare's brightness by them before its curves.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlareFade {
    /// `falloff angle` and `cutoff angle` (radians) off the flare's forward.
    pub cones: [f32; 2],
    /// `near fade begin distance` and `near fade end distance`.
    pub near_fade: [f32; 2],
    /// `near fade distance` (brightest) and `far fade distance` (gone).
    pub far_fade: [f32; 2],
}

impl FlareFade {
    pub fn read(root: TagStruct<'_>) -> Self {
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        Self {
            cones: [real("falloff angle"), real("cutoff angle")],
            near_fade: [real("near fade begin distance"), real("near fade end distance")],
            far_fade: [real("near fade distance"), real("far fade distance")],
        }
    }

    /// The share of its brightness a flare keeps at `distance` along the
    /// view's forward, `angle` (radians) between its forward and the line to
    /// the eye. The game's order and tests (reach_tag_test 0x14085B27A-
    /// 0x14085B39A): the far fade where its two distances differ, as
    /// `saturate((d − far) / (near − far))`; the near fade where its two
    /// differ and `d` is under its end, as `saturate((d − begin) / (end −
    /// begin))`; the cone where its angles differ and `angle` is past the
    /// falloff, as `1 − saturate((angle − falloff) / (cutoff − falloff))`.
    pub fn at(&self, distance: f32, angle: f32) -> f32 {
        let mut share = 1.0;
        let [near, far] = self.far_fade;
        if near != far {
            share = ((distance - far) / (near - far)).clamp(0.0, 1.0);
        }
        let [begin, end] = self.near_fade;
        if begin != end && distance < end {
            share *= ((distance - begin) / (end - begin)).clamp(0.0, 1.0);
        }
        let [falloff, cutoff] = self.cones;
        if falloff != cutoff && angle > falloff {
            share *= 1.0 - ((angle - falloff) / (cutoff - falloff)).clamp(0.0, 1.0);
        }
        share
    }

    /// The same as WGSL, `fade_at(fade, cones, distance, angle)`, `fade`
    /// holding (near fade begin, near fade end, near fade distance, far fade
    /// distance) and `cones` (falloff, cutoff): [`Self::at`] for the GPU.
    pub const WGSL: &'static str = r"
fn fade_at(fade: vec4<f32>, cones: vec2<f32>, distance: f32, angle: f32) -> f32 {
    var share = 1.0;
    if (fade.z != fade.w) {
        share = clamp((distance - fade.w) / (fade.z - fade.w), 0.0, 1.0);
    }
    if (fade.x != fade.y && distance < fade.y) {
        share = share * clamp((distance - fade.x) / (fade.y - fade.x), 0.0, 1.0);
    }
    if (cones.x != cones.y && angle > cones.x) {
        share = share * (1.0 - clamp((angle - cones.x) / (cones.y - cones.x), 0.0, 1.0));
    }
    return share;
}
";
}

/// One quad, ready to place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareSprite {
    pub center: [f32; 3],
    /// Half its width and height, in world units.
    pub extent: [f32; 2],
    /// Radians, about the view axis.
    pub rotation: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    pub image: usize,
    /// Halo 2: how strongly the map's brightest parts run to white.
    pub highlight: Option<f32>,
    /// Halo 3: how the map's own color adds, and the power that takes it to.
    /// Halo CE: the tint factor and 6 (`fx/widget_sprite.psh` `main_T0_P0`,
    /// `rgb = t⁶ · factor + c · t`).
    pub tint: Option<[f32; 2]>,
    /// Halo 2: whether the world's depth hides it.
    pub depth_tested: bool,
}

/// A gen3 flare's `rotation function`: how its corona turns against the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoronaRotation {
    None,
    RotationA,
    RotationB,
    RotationTranslation,
    Translation,
}

impl CoronaRotation {
    /// `root`'s `rotation function`, by option name; [`Self::None`] for
    /// `none`, an unnamed value or no field.
    pub fn read(root: TagStruct<'_>) -> Self {
        match root.read_enum_option("rotation function").as_deref() {
            Some("rotation A") => Self::RotationA,
            Some("rotation B") => Self::RotationB,
            Some("rotation-translation") => Self::RotationTranslation,
            Some("translation") => Self::Translation,
            _ => Self::None,
        }
    }
}

/// `lens_flares_evaluate_corona_rotation_function` (Halo 3's, and Halo 4's
/// X360 0x83AEA388, which agree): a corona's turn for how the flare at
/// `position`, facing `forward`, sits against the view, in units of
/// `atan2 * scale / pi`; none for `none`. Halo 2's and Halo CE's are their own.
pub fn corona_rotation(
    function: CoronaRotation,
    scale: f32,
    position: [f32; 3],
    forward: [f32; 3],
    view: &ViewFrame,
) -> f32 {
    let across = cross(cross(forward, view.forward), forward);
    let to_flare: [f32; 3] = std::array::from_fn(|axis| position[axis] - view.eye[axis]);
    let back = forward.map(|axis| -axis);
    let (x, y) = match function {
        CoronaRotation::RotationA => (dot(view.forward, across), -dot(view.forward, forward)),
        CoronaRotation::RotationB => (dot(back, view.forward), -dot(back, view.up)),
        CoronaRotation::RotationTranslation => (dot(to_flare, across), -dot(to_flare, forward)),
        CoronaRotation::Translation => (dot(to_flare, view.forward), -dot(to_flare, view.up)),
        CoronaRotation::None => return 0.0,
    };
    if x == 0.0 {
        0.0
    } else {
        x.atan2(y) * scale / std::f32::consts::PI
    }
}

/// `lens_flare_get_bitmap_aspect_ratio`: a gen3 flare's quad stretched along
/// its bitmap's longer side by the whole times it outruns the shorter; square
/// for anything but a flat image.
pub fn bitmap_aspect(image: &Image) -> [f32; 2] {
    let (width, height) = match image {
        Image::Flat(image) => (image.width as f32, image.height as f32),
        _ => (1.0, 1.0),
    };
    if width > height {
        [1.0, (width / height).floor()]
    } else if height > width {
        [(height / width).floor(), 1.0]
    } else {
        [1.0, 1.0]
    }
}


/// A lens flare's images, each distinct `bitmap index` of its reflections
/// decoded once.
#[derive(Default)]
pub struct FlareImages {
    pub images: Vec<std::sync::Arc<Image>>,
    /// The bitmap index each of `images` was decoded from.
    indices: Vec<usize>,
}

impl FlareImages {
    /// The slot in `images` of `bitmap`'s image `index`, decoded on first
    /// asking; none when it won't decode (asked again next time).
    pub fn slot(
        &mut self,
        reader: &crate::tag_files::tag_loader::TagLoader,
        bitmap: &str,
        index: usize,
    ) -> Option<usize> {
        self.indices.iter().position(|known| *known == index).or_else(|| {
            let image = reader.decode_image(bitmap,
                blam_tags::bitmap::SamplerKind::Texture2D,
                index,
            )?;
            self.images.push(std::sync::Arc::new(image));
            self.indices.push(index);
            Some(self.images.len() - 1)
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::effects::lens_flares::*;

    #[test]
    fn a_coronas_rotation_follows_the_eye_only_when_it_has_a_function() {
        let view = ViewFrame {
            eye: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            right: [0.0, -1.0, 0.0],
            up: [0.0, 0.0, 1.0],
        };
        assert_eq!(
            corona_rotation(CoronaRotation::None, 1.0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], &view),
            0.0
        );
        let turned = corona_rotation(
            CoronaRotation::Translation,
            std::f32::consts::PI,
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            &view,
        );
        assert!((turned - (1.0f32).atan2(-1.0)).abs() < 1e-5, "{turned}");
    }

    /// WP17a-S2-06: an object attachment's curve that names an input reads
    /// the object's function, 0 when the object lacks it (not the clock); a
    /// light's or effect's flare runs on the clock whatever it names.
    #[test]
    fn a_flare_color_curve_reads_its_objects_function_only_as_an_attachment() {
        use blam_tags::TagFunction;
        use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
        let mut identity = H2Function::new(FunctionType::Identity);
        identity.set_clamp_range(0.0, 1.0).unwrap();
        let function =
            TagFunction::parse_encoded(FunctionEncoding::H2, &identity.to_bytes()).unwrap();
        let curve = FlareColorCurve {
            function: Arc::new(function),
            input: "throttle".to_owned(),
        };
        let clock = 0.25;
        let clocked = curve.function.evaluate(clock, 0.0);
        let none = FunctionValues::default();
        let some = FunctionValues::from([("throttle".to_owned(), 0.75)]);
        assert_eq!(curve.input(clock, true, Some(&none)), 0.0, "missing reads 0");
        assert_eq!(curve.input(clock, true, None), 0.0);
        assert_eq!(curve.input(clock, true, Some(&some)), 0.75);
        assert_eq!(curve.input(clock, false, Some(&some)), clocked, "a light's flare");
        let unnamed = FlareColorCurve {
            input: String::new(),
            ..curve.clone()
        };
        assert_eq!(unnamed.input(clock, true, Some(&some)), clocked);
        assert!(!curve.runs_on_the_clock(true) || curve.function.as_constant().is_some());
        assert_eq!(
            curve.runs_on_the_clock(false),
            curve.function.as_constant().is_none()
        );
    }
}
