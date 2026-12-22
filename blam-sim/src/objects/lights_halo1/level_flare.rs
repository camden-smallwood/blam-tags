//! Halo CE's lens flares in a level (`rasterizer_lens_flares_draw` MCC
//! `0x839E40`): the sources (the visible sky's lights queued by `render_sky`
//! MCC `0x831FC0`, the structure's baked markers through
//! `rasterizer_lens_flare_submit_for_cluster` MCC `0x839B60`, and object
//! lights by `lights_preprocess_scene`), the `lens_flare` tag as the draw
//! reads it, each source's reflections as camera-facing sprites along the
//! line through the flare and the screen's centre, and the occlusion square
//! (`rasterizer_lens_flares_submit_occlusion_tests` MCC `0x83A9A0`). The
//! host draws them.

use std::sync::Arc;

use crate::bitmaps::bitmap_images::{Image, decode_image};
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use crate::math::periodic_functions_halo1::periodic_evaluate;
use blam_tags::math::real_math::{cross, dot, lerp, minus as sub};
use crate::objects::lights_halo1::dynamic_light::CeDynamicLight;
use crate::objects::object_edits::ObjectEdit;
use crate::render::render_sky_halo1::CeSkyAnimation;
use crate::render::render_view::View;
use crate::scenario::scenario_level_assembly_halo1::{Halo1Sky, SKY_LIGHT_FLARE_DISTANCE};
use crate::tag_files::tag_fields::{argb, elements, has_flag, has_flag_in_any};
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::tag_options_halo1::{CeOption as _, PeriodicFunction};
use blam_tags::bitmap::SamplerKind;
use blam_tags::math::matrix_math::rows_transform_point;
use blam_tags::math::real_math::unit_unless_tiny;
use blam_tags_definitions::runtime::TagReference;

/// The view's right, up and back axes (the frustum's view-to-world axes,
/// back the negated forward).
pub fn view_axes(view: &View) -> [[f32; 3]; 3] {
    let m = view.view;
    let right = blam_tags::math::real_math::unit_or_unchanged([m[0][0], m[1][0], m[2][0]]);
    let forward = blam_tags::math::real_math::unit_or_unchanged(view.forward);
    let up = blam_tags::math::real_math::cross(right, forward);
    [right, up, forward.map(|x| -x)]
}

/// `rotation function` (`sub_839370`'s switch, 0–4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CeCoronaRotation {
    #[default]
    None,
    RotationA,
    RotationB,
    RotationTranslation,
    Translation,
}

/// `occlusion offset direction` (`sub_83A9A0`'s switch, 0–2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CeOcclusionOffset {
    #[default]
    TowardViewer,
    MarkerForward,
    None,
}

/// One `reflections` element (128 bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct CeFlareReflection {
    /// Flags bit 0.
    pub align_with_screen_center: bool,
    /// Bit 1: radius times the view depth.
    pub radius_by_depth: bool,
    /// Bit 2.
    pub radius_by_occlusion: bool,
    /// Which of [`CeFlareTag::images`].
    pub image: Option<usize>,
    /// +28.
    pub position: f32,
    /// +32, degrees.
    pub rotation_offset: f32,
    pub radius: [f32; 2],
    pub brightness: [f32; 2],
    /// +60: which of the four scales.
    pub brightness_scaled_by: usize,
    /// +64, `(r, g, b, a)`.
    pub tint: [f32; 4],
    pub lower: [f32; 4],
    pub upper: [f32; 4],
    pub interpolation: RgbInterpolation,
    pub animation_function: PeriodicFunction,
    pub animation_period: f32,
    pub animation_phase: f32,
}

/// A `lens_flare` tag as the draw reads it: the one reader, for a level's
/// flares and an object's lights' alike.
#[derive(Debug, Clone)]
pub struct CeFlareTag {
    pub path: String,
    /// +8, +12: the runtime cosines.
    pub cos_falloff: f32,
    pub cos_cutoff: f32,
    /// +16.
    pub occlusion_radius: f32,
    pub occlusion_offset: CeOcclusionOffset,
    /// +24, +28.
    pub near_fade: f32,
    pub far_fade: f32,
    /// Flags bit 1.
    pub no_occlusion_test: bool,
    /// Bit 2.
    pub first_person_only: bool,
    /// Bit 0: draws the sun glow (`sun_glow`), as `occlusion radius` 50
    /// does.
    pub sun: bool,
    /// Bit 6 (`+48 & 0x40`): a light's flare takes its marker's scale
    /// (`lights_preprocess_scene`).
    pub scale_by_marker: bool,
    pub rotation_function: CeCoronaRotation,
    /// +132: radians a whole turn (0 and 360 read as 2π, as the GL preview's
    /// reader takes the tool's postprocess; the draw multiplies the stored
    /// value, and whether tool rewrites 0 and 360 is not checked,
    /// `ida_q_halo1.md` §2 (c)).
    pub rotation_scale: f32,
    /// +160, +164: reflection 0's stretch (0 read as 1, unchecked as the
    /// rotation scale is).
    pub corona_scale: [f32; 2],
    pub reflections: Vec<CeFlareReflection>,
    pub images: Vec<Arc<Image>>,
}

/// `path`'s flare tag, its reflections' images decoded.
pub fn read_ce_flare(reader: &TagLoader, path: &str) -> Result<CeFlareTag, String> {
    let tag = reader.load(path, "lens_flare", *b"lens").map_err(|error| error.to_string())?;
    let root = tag.root();
    let bitmap = root.read_tag_ref_path("bitmap").filter(|bitmap| !bitmap.is_empty());
    let mut images: Vec<Arc<Image>> = Vec::new();
    let mut decoded: Vec<usize> = Vec::new();
    let mut reflections = Vec::new();
    for reflection in elements(root, "reflections") {
        let index = reflection.read_int_any("bitmap index").unwrap_or(0).max(0) as usize;
        let image = bitmap.as_ref().and_then(|bitmap| {
            decoded.iter().position(|&known| known == index).or_else(|| {
                let image = decode_image(reader, bitmap, SamplerKind::Texture2D, index)?;
                images.push(Arc::new(image));
                decoded.push(index);
                Some(images.len() - 1)
            })
        });
        let radius = reflection.read_real_bounds("radius");
        let brightness = reflection.read_fraction_bounds("brightness");
        let scaled_by = match reflection.read_enum_option("brightness scaled by").as_deref() {
            Some("rotation") => 1,
            Some("rotation and strafing") => 2,
            Some("distance from center") => 3,
            _ => 0,
        };
        reflections.push(CeFlareReflection {
            align_with_screen_center: has_flag(reflection, "flags", "align rotation with screen center"),
            radius_by_depth: has_flag(reflection, "flags", "radius NOT scaled by distance"),
            radius_by_occlusion: has_flag(reflection, "flags", "radius scaled by occlusion factor"),
            image,
            position: reflection.read_real("position").unwrap_or(0.0),
            rotation_offset: reflection.read_real("rotation offset").unwrap_or(0.0),
            radius: [radius.lower, radius.upper],
            brightness: [brightness.lower, brightness.upper],
            brightness_scaled_by: scaled_by,
            tint: argb(reflection, "tint color"),
            lower: argb(reflection, "color lower bound"),
            upper: argb(reflection, "color upper bound"),
            interpolation: RgbInterpolation { hsv: has_flag_in_any(reflection, "flags", "interpolate color in hsv"), long_way: has_flag_in_any(reflection, "flags", "...more colors") },
            animation_function: PeriodicFunction::read(reflection, "animation function").unwrap_or_default(),
            animation_period: reflection.read_real("animation period").unwrap_or(0.0),
            animation_phase: reflection.read_real("animation phase").unwrap_or(0.0),
        });
    }
    let angle = |name: &str| root.read_real(name).unwrap_or(0.0).cos();
    let rotation_function = match root.read_enum_option("rotation function").as_deref() {
        Some("rotation A") => CeCoronaRotation::RotationA,
        Some("rotation B") => CeCoronaRotation::RotationB,
        Some("rotation-translation") => CeCoronaRotation::RotationTranslation,
        Some("translation") => CeCoronaRotation::Translation,
        _ => CeCoronaRotation::None,
    };
    let occlusion_offset = match root.read_enum_option("occlusion offset direction").as_deref() {
        Some("marker forward") => CeOcclusionOffset::MarkerForward,
        Some("none") => CeOcclusionOffset::None,
        _ => CeOcclusionOffset::TowardViewer,
    };
    let positive_or_one = |name: &str| root.read_real(name).filter(|scale| *scale != 0.0).unwrap_or(1.0);
    Ok(CeFlareTag {
        path: path.to_owned(),
        cos_falloff: angle("falloff angle"),
        cos_cutoff: angle("cutoff angle"),
        occlusion_radius: root.read_real("occlusion radius").unwrap_or(0.0),
        occlusion_offset,
        near_fade: root.read_real("near fade distance").unwrap_or(0.0),
        far_fade: root.read_real("far fade distance").unwrap_or(0.0),
        no_occlusion_test: has_flag(root, "flags", "no occlusion test"),
        first_person_only: has_flag(root, "flags", "only render in first person"),
        sun: has_flag(root, "flags", "sun"),
        scale_by_marker: has_flag(root, "flags", "scale by marker"),
        rotation_function,
        rotation_scale: match root.read_real("rotation function scale").unwrap_or(0.0) {
            scale if scale == 0.0 || scale == 360.0 => std::f32::consts::TAU,
            scale => scale,
        },
        corona_scale: [positive_or_one("horizontal scale"), positive_or_one("vertical scale")],
        reflections,
        images,
    })
}

/// Where a flare sits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlarePlace {
    /// At `eye + direction × 1023.875`, facing the eye.
    Sky { direction: [f32; 3] },
    /// A sky light that names a marker of the sky's model, `position` in the
    /// model's space: `FlareTable::sky_markers` index `marker` gives it at
    /// the draw's time. The sky is drawn 1/1024 of its size about the eye,
    /// so the marker is seen from where the eye really is, and the flare
    /// sits as far off as [`Self::Sky`]'s along the way to it.
    SkyMarker { position: [f32; 3], marker: u32 },
    /// A structure marker.
    Marker { position: [f32; 3], forward: [f32; 3] },
    /// An object's light at one instance of its marker: `FlareTable::lights`
    /// index `light` gives its colour, value and scale at the draw's time.
    Light { position: [f32; 3], forward: [f32; 3], light: u32 },
}

/// One submitted flare (the 48-byte parameters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareSource {
    pub place: FlarePlace,
    /// A the host's flare tags' index.
    pub tag: usize,
    /// `(r, g, b, a)` (+24).
    pub color: [f32; 4],
    /// The function value (+35 ÷ 255).
    pub value: f32,
    /// +40.
    pub scale: f32,
    /// For a sky light: which scenario sky.
    pub sky: Option<u16>,
}

impl FlareSource {
    /// Position and forward from `eye`.
    pub fn at(&self, eye: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let toward = |direction: [f32; 3]| -> ([f32; 3], [f32; 3]) {
            ([0, 1, 2].map(|k| eye[k] + direction[k] * SKY_LIGHT_FLARE_DISTANCE), direction.map(|c| -c))
        };
        match self.place {
            FlarePlace::Sky { direction } => toward(direction),
            FlarePlace::SkyMarker { position, .. } => toward(unit_unless_tiny(sub(position, eye))),
            FlarePlace::Marker { position, forward } | FlarePlace::Light { position, forward, .. } => (position, forward),
        }
    }
}

/// The camera as the draw reads it (`global_window_parameters.render_camera`
/// and the frustum's view-to-world axes): eye, forward, right, up, back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareCamera {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub back: [f32; 3],
}

impl FlareCamera {
    pub fn of(view: &View) -> Self {
        let [right, up, back] = view_axes(view);
        Self { eye: view.position, forward: unit_unless_tiny(view.forward), right, up, back }
    }

    /// An object frame's view axes as given (back the negated forward), for
    /// [`crate::objects::lights_halo1::CeLight::sprites`].
    pub fn of_frame(view: &crate::render::render_view::ViewFrame) -> Self {
        Self { eye: view.eye, forward: view.forward, right: view.right, up: view.up, back: view.forward.map(|x| -x) }
    }
}

/// `sub_839370` (MCC tag_test, asserts `rasterizer_lights.c` line 118,
/// `ida_q_halo1.md` §2): the corona's turn, in turns. `g = cross(f, A)`;
/// `none` 0, otherwise `atan2(sine, cos) / 2π` (0 when the sine is 0) with
/// rotation A `(dot(cross(g,f), cam.fwd), −dot(f, cam.fwd))`, B `(−dot(f, A),
/// dot(f, C))`, rotation-translation `(dot(cross(g,f), to), −dot(to, f))`,
/// translation `(dot(to, A), −dot(to, C))`; A the camera's right and C its
/// back (inferred from the formula, not traced to `_rasterizer_window_begin`).
/// The one copy: the object lights' flares turn by it too.
pub fn corona_turn(function: CeCoronaRotation, forward: [f32; 3], to_flare: [f32; 3], camera: &FlareCamera) -> f32 {
    let along = cross(cross(forward, camera.right), forward);
    let (sine, cosine) = match function {
        CeCoronaRotation::None => return 0.0,
        CeCoronaRotation::RotationA => (dot(along, camera.forward), -dot(forward, camera.forward)),
        CeCoronaRotation::RotationB => (-dot(camera.right, forward), dot(camera.back, forward)),
        CeCoronaRotation::RotationTranslation => (dot(along, to_flare), -dot(forward, to_flare)),
        CeCoronaRotation::Translation => (dot(to_flare, camera.right), -dot(to_flare, camera.back)),
    };
    if sine == 0.0 { 0.0 } else { sine.atan2(cosine) / std::f32::consts::TAU }
}

/// A reflection's colour as `rasterizer_lens_flares_draw` (MCC tag_test
/// `0x839E40`, `ida_q_halo1.md` §2) works it: `(rgb, tint factor, alpha
/// scale)`. Only when the **tint** (`+64..+76`) is all zero does it take the
/// source's colour, tint factor 1 (its bounds are not tested). Otherwise
/// the colour is the tint's, its factor the tint's alpha; an animated
/// reflection (an `animation function` other than `one`/`zero`) multiplies
/// the tint by `rgb_colors_interpolate(lower, upper, u)` and its alpha by
/// `lerp(lower.a, upper.a, u)`, `u` the function at `(phase + time) /
/// period`, into `animated`, the draw's stack colour (`var_74`), which a hue
/// of exactly 1 leaves holding the previous animated reflection's colour
/// (`ida_q2_ce_hsv.md`, tag_test `0x83A4E0`). The game asserts the period is not 0; a period of 0 here
/// leaves the reflection unanimated (unverified what tool's postprocess
/// does with one). The colour and factor are clamped to `[0, 1]`, as the
/// draw packs them.
pub fn reflection_color(reflection: &CeFlareReflection, source: [f32; 3], time: f32, animated: &mut [f32; 3]) -> ([f32; 3], f32, f32) {
    if reflection.tint == [0.0; 4] {
        return (source.map(|c| c.clamp(0.0, 1.0)), 1.0, 1.0);
    }
    let [r, g, b, a] = reflection.tint;
    let mut color = [r, g, b];
    let mut dimmed = 1.0;
    if !reflection.animation_function.is_constant() && reflection.animation_period != 0.0 {
        let u = periodic_evaluate(reflection.animation_function, (reflection.animation_phase + time) / reflection.animation_period);
        let lower = [reflection.lower[0], reflection.lower[1], reflection.lower[2]];
        rgb_colors_interpolate_halo1(reflection.interpolation, lower, [reflection.upper[0], reflection.upper[1], reflection.upper[2]], u, animated);
        let rgb = *animated;
        dimmed = lerp(reflection.lower[3], reflection.upper[3], u);
        color = std::array::from_fn(|c| color[c] * rgb[c]);
    }
    (color.map(|c| c.clamp(0.0, 1.0)), a.clamp(0.0, 1.0), dimmed)
}

/// One reflection's sprite before occlusion.
#[derive(Debug, Clone, PartialEq)]
pub struct CeFlareSprite {
    pub reflection: usize,
    /// Its centre in the game's pixels (y down) and its clip `w`.
    pub center: [f32; 2],
    /// The four corners' offsets in pixels, by texcoord `(0,0) (1,0) (0,1)
    /// (1,1)`.
    pub corners: [[f32; 2]; 4],
    /// Its alpha with the occlusion share taken as 1 (the share multiplies
    /// it, linearly through the first reflection's dimming).
    pub alpha: f32,
    pub color: [f32; 3],
    /// D1: the tint factor.
    pub tint: f32,
    /// The radius takes the occlusion's `(o + 1)/2`.
    pub by_occlusion: bool,
    pub image: Option<usize>,
}

/// `p` in the game's pixels (y down) and its clip `w`; `None` behind the
/// eye (`sub_863450` refuses a point at or behind the eye plane).
pub fn to_pixels(view: &View, p: [f32; 3]) -> Option<([f32; 2], f32)> {
    let c = view.clip(p);
    if c[3] <= 0.0 {
        return None;
    }
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    Some(([(c[0] / c[3] + 1.0) * 0.5 * w, (1.0 - c[1] / c[3]) * 0.5 * h], c[3]))
}

/// `rasterizer_lens_flares_draw` for one source: its reflections' sprites
/// (the occlusion share applied on the GPU), empty when the flare is
/// dropped.
pub fn ce_flare_sprites(tag: &CeFlareTag, source: &FlareSource, view: &View, time: f32) -> Vec<CeFlareSprite> {
    if tag.first_person_only {
        return Vec::new();
    }
    let camera = FlareCamera::of(view);
    let (position, forward) = source.at(camera.eye);
    let to_flare = sub(position, camera.eye);
    let depth = dot(to_flare, camera.forward);
    // The submit's far fade drop.
    if tag.far_fade != 0.0 && tag.far_fade <= depth {
        return Vec::new();
    }
    if source.color[3] <= 0.0 {
        return Vec::new();
    }
    let mirror: [f32; 3] = std::array::from_fn(|k| 2.0 * (camera.forward[k] * depth - to_flare[k]));
    let fade = if tag.far_fade <= 0.0 { 1.0 } else { ((depth - tag.far_fade) / (tag.near_fade - tag.far_fade)).clamp(0.0, 1.0) };
    let base = source.color[3] * fade;
    let corona = corona_turn(tag.rotation_function, forward, to_flare, &camera) * tag.rotation_scale;
    let screen_angle = dot(to_flare, camera.right).atan2(dot(to_flare, camera.up));
    let toward = unit_unless_tiny(to_flare);
    let span = tag.cos_falloff - tag.cos_cutoff;
    let slope = if span != 0.0 { 1.0 / span } else { 0.0 };
    let offset = -(tag.cos_cutoff * slope);
    let scales = [
        1.0,
        (offset - dot(camera.forward, forward) * slope).clamp(0.0, 1.0),
        (offset - dot(forward, toward) * slope).clamp(0.0, 1.0),
        (dot(camera.forward, toward) * slope + offset).clamp(0.0, 1.0),
    ];
    if base <= 0.0 {
        return Vec::new();
    }
    let p00 = view.projection[0][0].abs();
    let p11 = view.projection[1][1].abs();
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    let mut running = base;
    let mut sprites = Vec::new();
    // The draw's stack colour the animated reflections interpolate into
    // ([`reflection_color`]): undefined before the first, black here.
    let mut animated = [0.0; 3];
    for (k, reflection) in tag.reflections.iter().enumerate() {
        let scale = scales[reflection.brightness_scaled_by.min(3)];
        let mut alpha = lerp(reflection.brightness[0], reflection.brightness[1], source.value) * scale * running;
        if k == 0 {
            running = alpha;
        }
        if alpha <= 0.0 {
            continue;
        }
        let mut radius = lerp(reflection.radius[0], reflection.radius[1], source.value) * source.scale;
        let mut rotation = reflection.rotation_offset.to_radians();
        let mut stretch = [1.0f32, 1.0];
        if k == 0 {
            stretch = tag.corona_scale;
            rotation += corona;
        }
        if reflection.align_with_screen_center {
            rotation += screen_angle;
        }
        if reflection.radius_by_depth {
            radius *= depth;
        }
        let (color, tint, dimmed) = reflection_color(reflection, [source.color[0], source.color[1], source.color[2]], time, &mut animated);
        alpha *= dimmed;
        let at: [f32; 3] = std::array::from_fn(|c| position[c] + mirror[c] * reflection.position);
        let Some((center, clip_w)) = to_pixels(view, at) else { continue };
        if radius <= 0.0 {
            continue;
        }
        let ex = radius * p00 * 0.5 * w / clip_w;
        let ey = radius * p11 * 0.5 * h / clip_w;
        let (sin, cos) = if rotation == 0.0 { (0.0, 1.0) } else { rotation.sin_cos() };
        let (a36, a35) = if rotation == 0.0 { (ex, ey) } else { (ex * cos - ey * sin, ex * sin + ey * cos) };
        let [sx, sy] = stretch;
        sprites.push(CeFlareSprite {
            reflection: k,
            center,
            corners: [[-sx * a36, -sy * a35], [sx * a35, -sy * a36], [-sx * a35, sy * a36], [sx * a36, sy * a35]],
            alpha,
            color,
            tint,
            by_occlusion: reflection.radius_by_occlusion,
            image: reflection.image,
        });
    }
    sprites
}

/// The occlusion square of a source (`sub_83A9A0`): its centre and radius.
pub fn occlusion_square(tag: &CeFlareTag, source: &FlareSource, camera: &FlareCamera) -> ([f32; 3], f32) {
    let (position, forward) = source.at(camera.eye);
    let r = tag.occlusion_radius;
    let centre = match tag.occlusion_offset {
        CeOcclusionOffset::TowardViewer => std::array::from_fn(|k| position[k] - camera.forward[k] * r),
        CeOcclusionOffset::MarkerForward => std::array::from_fn(|k| position[k] + forward[k] * r * std::f32::consts::SQRT_2),
        CeOcclusionOffset::None => position,
    };
    (centre, r)
}

/// What every flare material shares: the tags and the submitted sources,
/// by instance.
pub struct FlareTable {
    pub tags: Vec<CeFlareTag>,
    pub sources: Vec<FlareSource>,
    /// The scene instance of `sources[0]`.
    pub first_instance: u32,
    /// The object lights `FlarePlace::Light` sources read.
    pub lights: Vec<CeLightFlare>,
    /// The markers `FlarePlace::SkyMarker` sources stand at.
    pub sky_markers: Vec<CeSkyMarker>,
}

impl FlareTable {
    /// `sources[index]` as submitted at scene time `time`: a light's colour,
    /// value, scale and place read now (`CeLightFlare::submit`; its marker
    /// goes with its object, and a gone object's is black), a sky's marker
    /// where its model's pose has it; the others as placed.
    pub fn source_at(&self, index: usize, time: f32) -> Option<FlareSource> {
        let source = *self.sources.get(index)?;
        match source.place {
            FlarePlace::Light { position, forward, light: index } => {
                let light = self.lights.get(index as usize)?;
                let (color, value, scale) = light.submit(self.tags.get(source.tag)?, time);
                let place = match light.light.edit.get() {
                    Some(ObjectEdit::Moved(by)) => FlarePlace::Light { position: by.point(position), forward: by.direction(forward), light: index },
                    Some(ObjectEdit::Gone) | None => source.place,
                };
                Some(FlareSource { place, color, value, scale, ..source })
            }
            FlarePlace::SkyMarker { marker, .. } => {
                let position = self.sky_markers.get(marker as usize)?.position_at(time);
                Some(FlareSource { place: FlarePlace::SkyMarker { position, marker }, ..source })
            }
            FlarePlace::Sky { .. } | FlarePlace::Marker { .. } => Some(source),
        }
    }
}

/// A marker of a sky's model that a light's flare is seen at.
#[derive(Debug, Clone)]
pub struct CeSkyMarker {
    /// At the model's rest pose, in its own space.
    pub position: [f32; 3],
    pub node: usize,
    /// The sky's `animations`, which move its nodes.
    pub animation: Option<Arc<CeSkyAnimation>>,
}

impl CeSkyMarker {
    pub fn position_at(&self, time: f32) -> [f32; 3] {
        let Some(animation) = &self.animation else { return self.position };
        let first = self.node * 3;
        animation.bones_at(time).get(first..first + 3).map_or(self.position, |rows| rows_transform_point(rows, self.position))
    }
}

/// The most flares the visible sky's lights queue
/// (`lights_queue_lens_flare`).
const MAX_QUEUED_SKY_FLARES: usize = 8;

/// The flares `render_sky` queues for `sky`'s `lights` (tag_test 0x831FC0),
/// each with its `lens_flare`. A light that names a marker is seen at that
/// marker of the sky's model (`find_marker`), and queues nothing when the
/// model has none of the name; its own direction places only a light that
/// names no marker. The markers found are added to `markers`.
pub fn sky_light_flares<'a>(
    sky: &'a Halo1Sky,
    mut find_marker: impl FnMut(&str) -> Option<CeSkyMarker>,
    markers: &mut Vec<CeSkyMarker>,
) -> Vec<(&'a TagReference, FlarePlace)> {
    sky.lights
        .iter()
        .filter_map(|light| {
            let flare = light.lens_flare.as_ref()?;
            if light.lens_flare_marker_name.is_empty() {
                return Some((flare, FlarePlace::Sky { direction: light.direction }));
            }
            let found = find_marker(&light.lens_flare_marker_name)?;
            let place = FlarePlace::SkyMarker { position: found.position, marker: markers.len() as u32 };
            markers.push(found);
            Some((flare, place))
        })
        .take(MAX_QUEUED_SKY_FLARES)
        .collect()
}

/// One flare position and direction submitted by a light datum
/// (`lights_preprocess_scene`), with the marker's scale (1 for a free light).
#[derive(Debug, Clone)]
pub struct CeLightFlare {
    pub light: Arc<CeDynamicLight>,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub marker_scale: f32,
}

/// `(int)(c × 255)` as the submit packs a byte, read back over 255.
fn byte(c: f32) -> f32 {
    (c.clamp(0.0, 1.0) * 255.0).trunc() / 255.0
}

impl CeLightFlare {
    /// What `lights_preprocess_scene` submits at `time` for flare `tag`:
    /// colour `(r, g, b, a)` (alpha 0, nothing drawn, when the light is
    /// black: the game skips it), value and scale.
    pub fn submit(&self, tag: &CeFlareTag, time: f32) -> ([f32; 4], f32, f32) {
        let rgb = self.light.color(time);
        let alpha = if rgb == [0.0; 3] { 0.0 } else { 1.0 };
        let scale = if tag.scale_by_marker { self.marker_scale } else { 1.0 };
        ([byte(rgb[0]), byte(rgb[1]), byte(rgb[2]), alpha], byte(self.light.value(time)), scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};
    use crate::objects::lights_halo1::dynamic_light::CeLightLook;
    use crate::render::render_fog_halo1::AtmosphericFog;
    use crate::scenario::scenario_level_assembly_halo1::{Halo1LightDefinition, Halo1SkyLight};

    fn view(forward: [f32; 3]) -> View {
        View {
            position: [0.0; 3],
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(1.2, 640.0 / 480.0, 0.05),
            size: [640, 480],
            forward,
            depth: DepthConvention::Direct,
        }
    }

    fn reflection(position: f32, brightness: [f32; 2], scaled_by: usize) -> CeFlareReflection {
        CeFlareReflection {
            align_with_screen_center: false,
            radius_by_depth: false,
            radius_by_occlusion: false,
            image: None,
            position,
            rotation_offset: 0.0,
            radius: [1.0, 2.0],
            brightness,
            brightness_scaled_by: scaled_by,
            tint: [0.0; 4],
            lower: [0.0; 4],
            upper: [0.0; 4],
            interpolation: RgbInterpolation { hsv: false, long_way: false },
            animation_function: PeriodicFunction::One,
            animation_period: 0.0,
            animation_phase: 0.0,
        }
    }

    fn tag(reflections: Vec<CeFlareReflection>) -> CeFlareTag {
        CeFlareTag {
            path: "test".to_owned(),
            cos_falloff: 1.0,
            cos_cutoff: 0.0,
            occlusion_radius: 0.5,
            occlusion_offset: CeOcclusionOffset::TowardViewer,
            near_fade: 0.0,
            far_fade: 0.0,
            no_occlusion_test: false,
            first_person_only: false,
            sun: false,
            scale_by_marker: false,
            rotation_function: CeCoronaRotation::None,
            rotation_scale: std::f32::consts::TAU,
            corona_scale: [1.0, 1.0],
            reflections,
            images: Vec::new(),
        }
    }

    /// An object light at `[10, 0, 0]` facing the eye: black lower bound,
    /// upper `(1, 0.5, 0.25)`; `primary` its `primary scale` slot (with no
    /// functions an output reads 0).
    fn light_flare(primary: Option<u8>, marker_scale: f32) -> CeLightFlare {
        CeLightFlare {
            light: Arc::new(CeDynamicLight {
                object: 0,
                definition: Halo1LightDefinition { color_lower: [0.0; 4], color_upper: [0.0, 1.0, 0.5, 0.25], ..Halo1LightDefinition::default() },
                look: Arc::new(CeLightLook::default()),
                position: [10.0, 0.0, 0.0],
                forward: [-1.0, 0.0, 0.0],
                up: [0.0, 0.0, 1.0],
                primary,
                change_color: None,
                change_colors: [[1.0; 3]; 4],
                functions: None,
                fixed: None,
                live: None,
                held: crate::objects::lights_halo1::HeldLightColor::default(),
                edit: Default::default(),
            }),
            position: [10.0, 0.0, 0.0],
            forward: [-1.0, 0.0, 0.0],
            marker_scale,
        }
    }

    fn light_table(light: CeLightFlare, t: CeFlareTag) -> FlareTable {
        let source = FlareSource { place: FlarePlace::Light { position: light.position, forward: light.forward, light: 0 }, tag: 0, color: [1.0; 4], value: 0.0, scale: 1.0, sky: None };
        FlareTable { tags: vec![t], sources: vec![source], first_instance: 0, lights: vec![light], sky_markers: Vec::new() }
    }

    /// A light's flare goes with its object's edit at its own marker, and a
    /// gone object's light submits nothing.
    #[test]
    fn a_lights_flare_follows_its_object() {
        use crate::objects::object_edits::ObjectMove;
        let mut flare = light_flare(None, 1.0);
        flare.position = [11.0, 0.0, 0.0];
        let light = Arc::clone(&flare.light);
        let table = light_table(flare, tag(vec![reflection(0.0, [1.0, 1.0], 0)]));
        let placed = table.source_at(0, 0.0).unwrap();
        assert_eq!((placed.at([0.0; 3]).0, placed.color[3]), ([11.0, 0.0, 0.0], 1.0));
        // A quarter turn about +z round the origin.
        light.edit.set(Some(ObjectEdit::Moved(ObjectMove([0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))));
        assert_eq!(table.source_at(0, 0.0).unwrap().at([0.0; 3]), ([0.0, 11.0, 0.0], [0.0, -1.0, 0.0]));
        light.edit.set(Some(ObjectEdit::Gone));
        assert_eq!(table.source_at(0, 0.0).unwrap().color[3], 0.0);
        light.edit.set(None);
        assert_eq!(table.source_at(0, 0.0), Some(placed));
    }

    /// `render_sky` (tag_test 0x831FC0): a light naming a marker is seen at
    /// the marker from where the eye is, not along its own direction; one
    /// whose marker the model lacks queues nothing and takes no place of the
    /// eight; one naming none keeps its direction.
    #[test]
    fn a_sky_light_naming_a_marker_is_seen_at_the_marker_or_not_at_all() {
        let light = |marker: &str, flare: &str| Halo1SkyLight {
            lens_flare: (!flare.is_empty()).then(|| TagReference { group: None, path: flare.to_owned() }),
            lens_flare_marker_name: marker.to_owned(),
            direction: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            power: 1.0,
        };
        let sky = |lights: Vec<Halo1SkyLight>| Halo1Sky {
            tag: TagReference::default(),
            model: None,
            animation_graph: None,
            outdoor_fog: AtmosphericFog::default(),
            indoor_fog: AtmosphericFog::default(),
            indoor_fog_screen: None,
            animations: Vec::new(),
            lights,
        };
        let find = |name: &str| (name == "sun").then(|| CeSkyMarker { position: [30.0, 40.0, 0.0], node: 0, animation: None });

        let lights = sky(vec![light("sun", "a"), light("gone", "b"), light("", "c"), light("sun", "")]);
        let mut markers = Vec::new();
        let placed = sky_light_flares(&lights, find, &mut markers);
        let at_marker = FlarePlace::SkyMarker { position: [30.0, 40.0, 0.0], marker: 0 };
        let placed: Vec<_> = placed.into_iter().map(|(flare, place)| (flare.path.as_str(), place)).collect();
        assert_eq!(placed, [("a", at_marker), ("c", FlarePlace::Sky { direction: [0.0, 0.0, 1.0] })]);
        assert_eq!(markers.len(), 1);

        // From the model's origin, then from beside the marker.
        let source = FlareSource { place: at_marker, tag: 0, color: [1.0; 4], value: 1.0, scale: 1.0, sky: Some(0) };
        let table = FlareTable { tags: vec![tag(Vec::new())], sources: vec![source], first_instance: 0, lights: Vec::new(), sky_markers: markers };
        let source = table.source_at(0, 0.0).expect("a source");
        for (eye, toward) in [([0.0; 3], [0.6, 0.8, 0.0]), ([30.0, 0.0, 0.0], [0.0, 1.0, 0.0])] {
            let (position, forward) = source.at(eye);
            for k in 0..3 {
                assert!((position[k] - (eye[k] + toward[k] * SKY_LIGHT_FLARE_DISTANCE)).abs() < 1e-3, "{position:?} from {eye:?}");
                assert!((forward[k] + toward[k]).abs() < 1e-6, "{forward:?} from {eye:?}");
            }
        }

        // Nine whose marker is missing leave the eight places free.
        let mut many = vec![light("gone", "b"); 9];
        many.extend(vec![light("", "c"); 9]);
        assert_eq!(sky_light_flares(&sky(many), find, &mut Vec::new()).len(), 8);
    }

    /// `lights_preprocess_scene`: a light with no `primary scale` submits
    /// its upper colour as bytes, value 1 (255), alpha 1, scale 1 (or the
    /// marker's under `scale by marker`) and draws; the control, the same
    /// light reading an output at 0 (black lower bound), is black, submits
    /// alpha 0 and draws nothing: a light off at rest stays off.
    #[test]
    fn an_object_light_submits_its_colour_and_a_black_one_nothing() {
        let v = view([1.0, 0.0, 0.0]);
        let mut t = tag(vec![reflection(0.0, [1.0, 1.0], 0)]);
        let on = light_table(light_flare(None, 2.0), t.clone());
        let source = on.source_at(0, 0.0).expect("a source");
        assert_eq!(source.color, [1.0, 127.0 / 255.0, 63.0 / 255.0, 1.0], "(int)(c × 255) bytes");
        assert_eq!((source.value, source.scale), (1.0, 1.0));
        assert_eq!(ce_flare_sprites(&on.tags[0], &source, &v, 0.0).len(), 1, "a lit light's flare draws");
        assert_eq!(on.source_at(0, 0.0).map(|s| s.place), Some(on.sources[0].place), "placed where the marker is");
        t.scale_by_marker = true;
        let scaled = light_table(light_flare(None, 2.0), t.clone());
        let source2 = scaled.source_at(0, 0.0).expect("a source");
        assert_eq!(source2.scale, 2.0, "scale by marker takes the marker's");
        let one = ce_flare_sprites(&on.tags[0], &source, &v, 0.0);
        let two = ce_flare_sprites(&scaled.tags[0], &source2, &v, 0.0);
        assert!((two[0].corners[3][1] - 2.0 * one[0].corners[3][1]).abs() < 1e-3, "twice the radius");
        // The control: the output it reads is 0, its colour black.
        let off = light_table(light_flare(Some(0), 1.0), t);
        let dark = off.source_at(0, 0.0).expect("a source");
        assert_eq!((dark.color[3], dark.value), (0.0, 0.0));
        assert!(ce_flare_sprites(&off.tags[0], &dark, &v, 0.0).is_empty(), "a black light submits nothing");
    }

    /// A sky flare straight ahead sits at the screen's centre, its
    /// reflections all there too (the axis through the centre has no
    /// length); the value 1 takes the bounds' upper ends; the first
    /// reflection's brightness dims the second.
    #[test]
    fn a_sky_flare_ahead_draws_at_the_centre_with_upper_bounds() {
        let v = view([1.0, 0.0, 0.0]);
        let t = tag(vec![reflection(0.0, [0.2, 0.5], 0), reflection(1.0, [0.4, 0.8], 0)]);
        let source = FlareSource { place: FlarePlace::Sky { direction: [1.0, 0.0, 0.0] }, tag: 0, color: [1.0; 4], value: 1.0, scale: 1.0, sky: Some(0) };
        let sprites = ce_flare_sprites(&t, &source, &v, 0.0);
        assert_eq!(sprites.len(), 2);
        for sprite in &sprites {
            assert!((sprite.center[0] - 320.0).abs() < 1e-2 && (sprite.center[1] - 240.0).abs() < 1e-2, "{:?}", sprite.center);
        }
        assert!((sprites[0].alpha - 0.5).abs() < 1e-6, "{}", sprites[0].alpha);
        assert!((sprites[1].alpha - 0.4).abs() < 1e-6, "0.8 × the first's 0.5: {}", sprites[1].alpha);
        // Radius 2 at 1023.875: 2 × f/2 × 480 / 1023.875 pixels tall.
        let f = 1.0 / 0.6f32.tan();
        let ey = 2.0 * f * 0.5 * 480.0 / 1023.875;
        assert!((sprites[0].corners[3][1] - ey).abs() < 1e-3, "{:?} vs {ey}", sprites[0].corners);
        // The control: value 0 takes the lower ends.
        let lower = ce_flare_sprites(&t, &FlareSource { value: 0.0, ..source }, &v, 0.0);
        assert!((lower[0].alpha - 0.2).abs() < 1e-6);
    }

    /// A flare off to the side: the second reflection mirrors through the
    /// centre; the angle scale 3 (`distance from center`) dims it away from
    /// the view axis; a flare behind the eye, or past its far fade, draws
    /// nothing.
    #[test]
    fn reflections_mirror_through_the_centre_and_scales_fade() {
        let v = view([1.0, 0.0, 0.0]);
        let mut t = tag(vec![reflection(0.0, [1.0, 1.0], 0), reflection(1.0, [1.0, 1.0], 0), reflection(0.0, [1.0, 1.0], 3)]);
        t.cos_falloff = 1.0;
        t.cos_cutoff = 0.9;
        let source = FlareSource { place: FlarePlace::Marker { position: [10.0, 2.0, 1.0], forward: [-1.0, 0.0, 0.0] }, tag: 0, color: [1.0; 4], value: 0.0, scale: 1.0, sky: None };
        let sprites = ce_flare_sprites(&t, &source, &v, 0.0);
        assert_eq!(sprites.len(), 3);
        let [a, b] = [sprites[0].center, sprites[1].center];
        assert!(((a[0] + b[0]) * 0.5 - 320.0).abs() < 1e-2 && ((a[1] + b[1]) * 0.5 - 240.0).abs() < 1e-2, "{a:?} {b:?}");
        let cosine = 10.0 / (10.0f32 * 10.0 + 4.0 + 1.0).sqrt();
        let expect = ((cosine - 0.9) / 0.1).clamp(0.0, 1.0);
        assert!((sprites[2].alpha - expect).abs() < 1e-4, "{} vs {expect}", sprites[2].alpha);
        let behind = FlareSource { place: FlarePlace::Marker { position: [-10.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0] }, ..source };
        assert!(ce_flare_sprites(&t, &behind, &v, 0.0).is_empty());
        let mut far = t;
        far.far_fade = 5.0;
        assert!(ce_flare_sprites(&far, &source, &v, 0.0).is_empty(), "past the far fade");
        far.far_fade = 20.0;
        far.near_fade = 0.0;
        let faded = ce_flare_sprites(&far, &source, &v, 0.0);
        assert!((faded[0].alpha - 0.5).abs() < 1e-4, "half way from far (20) to near (0): {}", faded[0].alpha);
    }

    /// The colour: the source's with tint factor 1 when the reflection has
    /// no tint; its tint and the tint's alpha as the factor otherwise.
    #[test]
    fn a_tinted_reflection_takes_its_own_colour() {
        let v = view([1.0, 0.0, 0.0]);
        let mut tinted = reflection(0.0, [1.0, 1.0], 0);
        tinted.tint = [0.2, 0.4, 0.6, 0.3];
        let t = tag(vec![reflection(0.0, [1.0, 1.0], 0), tinted]);
        let source = FlareSource { place: FlarePlace::Sky { direction: [1.0, 0.0, 0.0] }, tag: 0, color: [1.0, 0.5, 0.25, 1.0], value: 1.0, scale: 1.0, sky: Some(0) };
        let sprites = ce_flare_sprites(&t, &source, &v, 0.0);
        assert_eq!((sprites[0].color, sprites[0].tint), ([1.0, 0.5, 0.25], 1.0));
        assert_eq!((sprites[1].color, sprites[1].tint), ([0.2, 0.4, 0.6], 0.3));
    }

    /// The occlusion square moves toward the viewer by its radius, or along
    /// the marker's forward by √2 × it.
    #[test]
    fn the_occlusion_square_moves_by_its_offset() {
        let camera = FlareCamera::of(&view([1.0, 0.0, 0.0]));
        let source = FlareSource { place: FlarePlace::Marker { position: [10.0, 0.0, 0.0], forward: [0.0, 0.0, 1.0] }, tag: 0, color: [1.0; 4], value: 0.0, scale: 1.0, sky: None };
        let mut t = tag(Vec::new());
        assert_eq!(occlusion_square(&t, &source, &camera).0, [9.5, 0.0, 0.0]);
        t.occlusion_offset = CeOcclusionOffset::MarkerForward;
        let (centre, _) = occlusion_square(&t, &source, &camera);
        assert!((centre[2] - 0.5 * std::f32::consts::SQRT_2).abs() < 1e-6);
    }
}
