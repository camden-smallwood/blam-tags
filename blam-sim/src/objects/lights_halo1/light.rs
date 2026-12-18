//! A Halo CE object's lights: their reflections, coronas and colours, read off the object and what it holds.

use crate::objects::object_attachments::attachments_of;
use blam_tags::TagFile;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_markers_halo1::CeFound;
use crate::objects::object_markers_halo1::CeMarker;
use crate::objects::object_markers_halo1::CeObjectMarkers;
use crate::objects::lights_halo1::level_flare::CeFlareTag;
use crate::objects::lights_halo1::level_flare::CeOcclusionOffset;
use crate::objects::lights_halo1::level_flare::FlareCamera;
use crate::objects::lights_halo1::level_flare::corona_turn;
use crate::objects::lights_halo1::level_flare::reflection_color;
use crate::objects::lights_halo1::point::read_light_tag;
use crate::objects::lights_halo1::FlareSprite;
use crate::objects::lights_halo1::RgbInterpolation;
use crate::objects::lights_halo1::ViewFrame;
use crate::objects::lights_halo1::dot;
use crate::objects::lights_halo1::function_slot_of;
use crate::objects::lights_halo1::lerp;
use crate::objects::lights_halo1::posed_on;
use crate::objects::lights_halo1::rgb_colors_interpolate_halo1;
use crate::objects::lights_halo1::HeldLightColor;
use std::sync::Arc;

/// A light on an object, at one of the markers of its name.
#[derive(Debug, Clone)]
pub struct CeLight {
    /// Which object's functions and change colors drive it; 0 is the opened.
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// `A out` to `D out`, or none, which reads 1.
    pub primary: Option<usize>,
    pub change_color: Option<usize>,
    pub lower: [f32; 4],
    pub upper: [f32; 4],
    /// `interpolation flags`, for [`rgb_colors_interpolate_halo1`].
    pub interpolation: RgbInterpolation,
    /// `lights_preprocess_scene` submits it to light models.
    pub dynamic: bool,
    /// `find_point_lights_for_object_in_cluster` leaves its own object out.
    pub spares_owner: bool,
    pub radius: f32,
    pub radius_bounds: [f32; 2],
    /// Cosines of its `falloff angle` and `cutoff angle`, or none in all ways.
    pub cone: Option<[f32; 2]>,
    pub flare: Option<Arc<CeFlareTag>>,
    /// The scale of the marker it sits at, for a flare that is scaled by it.
    pub marker_scale: f32,
    /// A light an effect made: the value its age gives it, in place of a
    /// function's, and a color of the bounds alone.
    pub fixed: Option<f32>,
    /// Its colour from frame to frame, as its datum keeps it.
    pub held: HeldLightColor,
}

/// The power `fx/widget_sprite.psh` `main_T0_P0` takes a flare's map to
/// before adding it times the tint factor (`rgb = t⁶ · tint + D0 · t`):
/// a CE flare sprite's [`FlareSprite::tint`] is `[tint factor, this]`.
pub const CE_FLARE_TINT_POWER: f32 = 6.0;

pub fn rgb_of(color: [f32; 4]) -> [f32; 3] {
    [color[0], color[1], color[2]]
}

/// `rgb_colors_interpolate_and_scale` (tag_test `sub_4E7030`): the bounds'
/// alphas say how much of the color the change color tints. It works in the
/// light's own colour, `held` its colour of the frame before
/// ([`HeldLightColor`]), which a hue of exactly 1 leaves to be blended again.
pub fn light_color(
    flags: RgbInterpolation,
    lower: [f32; 4],
    upper: [f32; 4],
    change: [f32; 3],
    value: f32,
    held: [f32; 3],
) -> [f32; 3] {
    let mut color = held;
    rgb_colors_interpolate_halo1(flags, rgb_of(lower), rgb_of(upper), value, &mut color);
    if lower[3] <= 0.0001 && upper[3] <= 0.0001 {
        return std::array::from_fn(|channel| color[channel] * change[channel]);
    }
    let own = lerp(lower[3], upper[3], value);
    std::array::from_fn(|channel| color[channel] * own + change[channel] * (1.0 - own))
}

impl CeLight {
    /// Where it hangs (node, position and forward in the node's space) and
    /// the value an effect's light has (none for an attached one).
    pub fn placed(&self) -> (usize, [f32; 3], [f32; 3], Option<f32>) {
        (self.node, self.position, self.forward, self.fixed)
    }

    /// What `object_get_function_value` gives it.
    pub fn value(&self, outputs: &[f32; 4]) -> f32 {
        self.fixed
            .unwrap_or_else(|| self.primary.map_or(1.0, |index| outputs[index]))
    }

    /// How much of its flare is seen: wholly for a flare marked `no
    /// occlusion test` (MCC tag_test `sub_839E40`), otherwise what `test`
    /// measures. `None` when the test could not run.
    #[cfg(any(test, feature = "test-support"))]
    pub fn flare_seen(&self, test: impl FnOnce() -> Option<f32>) -> Option<f32> {
        if self.flare.as_deref().is_some_and(|flare| flare.no_occlusion_test) {
            Some(1.0)
        } else {
            test()
        }
    }

    /// The patch tested for how much of the flare the model hides, if it
    /// shows at all: `rasterizer_lens_flares_submit_occlusion_tests`.
    pub fn occlusion_patch(
        &self,
        outputs: &[f32; 4],
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
    ) -> Option<FlareSprite> {
        let flare = self.flare.as_deref()?;
        if flare.first_person_only || self.color(self.value(outputs), change_colors) == [0.0; 3] {
            return None;
        }
        let (position, forward) = self.posed(bones);
        let radius = flare.occlusion_radius;
        let offset = match flare.occlusion_offset {
            CeOcclusionOffset::TowardViewer => view.forward.map(|axis| -axis * radius),
            CeOcclusionOffset::MarkerForward => {
                forward.map(|axis| axis * radius * std::f32::consts::SQRT_2)
            }
            CeOcclusionOffset::None => [0.0; 3],
        };
        Some(FlareSprite {
            center: std::array::from_fn(|axis| position[axis] + offset[axis]),
            extent: [radius; 2],
            rotation: 0.0,
            color: [0.0; 3],
            alpha: 0.0,
            image: 0,
            highlight: None,
            tint: None,
            depth_tested: false,
        })
    }

    pub fn color(&self, value: f32, change_colors: &[[f32; 3]; 4]) -> [f32; 3] {
        let change = self
            .change_color
            .map_or([1.0; 3], |index| change_colors[index]);
        self.held.frame([value, change[0], change[1], change[2]], |mut held| {
            // `rgb_colors_interpolate`, for a light `light_new_unattached`
            // made: into the light's colour, kept at a hue of exactly 1.
            if self.fixed.is_some() {
                rgb_colors_interpolate_halo1(self.interpolation, rgb_of(self.lower), rgb_of(self.upper), value, &mut held);
                return held;
            }
            light_color(self.interpolation, self.lower, self.upper, change, value, held)
        })
    }

    /// `rasterizer_set_model_lighting_point_light`, in the form
    /// [`crate::render::render_globals_dx9::CE_POINT_LIGHT_ROWS`] takes.
    pub fn point_rows(
        &self,
        outputs: &[f32; 4],
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
    ) -> Option<([[f32; 4]; 3], f32)> {
        if !self.dynamic {
            return None;
        }
        let value = self.value(outputs);
        let color = self.color(value, change_colors);
        let radius = self.radius * lerp(self.radius_bounds[0], self.radius_bounds[1], value);
        if color == [0.0; 3] || radius <= 0.0 {
            return None;
        }
        let (position, forward) = self.posed(bones);
        let (a, b) = match self.cone {
            Some([falloff, cutoff]) if falloff != cutoff => {
                let a = 1.0 / (falloff - cutoff);
                (a, -cutoff * a)
            }
            _ => (0.0, 1.0),
        };
        let [x, y, z] = position;
        let [i, j, k] = forward;
        let [red, green, blue] = color;
        Some((
            [
                [x, y, z, 1.0 / (radius * radius)],
                [i, j, k, a],
                [red, green, blue, b],
            ],
            radius,
        ))
    }

    /// `rasterizer_lens_flares_draw` (MCC tag_test `0x839E40`), for one light
    /// of `lights_preprocess_scene`, from the one flare reader
    /// ([`CeFlareTag`]): each reflection's colour by [`reflection_color`]
    /// (the game's tint test and animated bounds, `ida_q_halo1.md` §2), its
    /// tint factor handed on in [`FlareSprite::tint`] for the sprite's
    /// `rgb = t⁶ · tint + c · t`.
    pub fn sprites(
        &self,
        outputs: &[f32; 4],
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        time: f32,
        occlusion: f32,
    ) -> Vec<FlareSprite> {
        let Some(flare) = self.flare.as_deref().filter(|flare| !flare.first_person_only) else {
            return Vec::new();
        };
        let marker_scale = if flare.scale_by_marker {
            self.marker_scale
        } else {
            1.0
        };
        let value = self.value(outputs);
        let color = self.color(value, change_colors);
        if color == [0.0; 3] {
            return Vec::new();
        }
        let (position, forward) = self.posed(bones);
        let to_light: [f32; 3] = std::array::from_fn(|axis| position[axis] - view.eye[axis]);
        let distance = dot(to_light, view.forward);
        let length = dot(to_light, to_light).sqrt().max(0.0001);
        let toward = to_light.map(|value| value / length);
        // The axis runs through the light and the screen's center.
        let mirror: [f32; 3] =
            std::array::from_fn(|axis| (view.forward[axis] * distance - to_light[axis]) * 2.0);
        let fade = if flare.far_fade > 0.0 {
            ((distance - flare.far_fade) / (flare.near_fade - flare.far_fade)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let (falloff, cutoff) = (flare.cos_falloff, flare.cos_cutoff);
        let slope = if falloff == cutoff {
            0.0
        } else {
            1.0 / (falloff - cutoff)
        };
        let offset = -cutoff * slope;
        let scales = [
            1.0,
            (offset - dot(forward, view.forward) * slope).clamp(0.0, 1.0),
            (offset - dot(forward, toward) * slope).clamp(0.0, 1.0),
            (dot(toward, view.forward) * slope + offset).clamp(0.0, 1.0),
        ];
        let screen_angle = dot(to_light, view.right).atan2(dot(to_light, view.up));
        let corona = corona_turn(flare.rotation_function, forward, to_light, &FlareCamera::of_frame(view));
        let mut brightness = fade * occlusion;
        let mut sprites = Vec::new();
        // The draw's stack colour the animated reflections interpolate into
        // ([`reflection_color`]): undefined before the first, black here.
        let mut animated = [0.0; 3];
        for (index, reflection) in flare.reflections.iter().enumerate() {
            let scale = scales[reflection.brightness_scaled_by.min(3)];
            let mut alpha = lerp(reflection.brightness[0], reflection.brightness[1], value)
                * scale
                * brightness;
            // The first reflection dims the rest.
            if index == 0 {
                brightness = alpha;
            }
            if alpha <= 0.0 {
                continue;
            }
            let mut radius = lerp(reflection.radius[0], reflection.radius[1], value) * marker_scale;
            if reflection.radius_by_occlusion {
                radius *= (occlusion + 1.0) * 0.5;
            }
            if reflection.radius_by_depth {
                radius *= distance;
            }
            let mut rotation = reflection.rotation_offset.to_radians();
            if index == 0 {
                rotation += corona * flare.rotation_scale;
            }
            if reflection.align_with_screen_center {
                rotation += screen_angle;
            }
            let stretch = if index == 0 {
                flare.corona_scale
            } else {
                [1.0; 2]
            };
            let (color, tint, dimmed) = reflection_color(reflection, color, time, &mut animated);
            alpha *= dimmed;
            // A reflection whose image did not decode draws nothing, but
            // has dimmed the rest as the game's does.
            let Some(image) = reflection.image else { continue };
            sprites.push(FlareSprite {
                center: std::array::from_fn(|axis| {
                    position[axis] + mirror[axis] * reflection.position
                }),
                extent: [radius * stretch[0], radius * stretch[1]],
                rotation,
                color,
                alpha,
                image,
                highlight: None,
                tint: Some([tint, CE_FLARE_TINT_POWER]),
                depth_tested: false,
            });
        }
        sprites
    }

    pub fn posed(&self, bones: Option<&[[f32; 4]]>) -> ([f32; 3], [f32; 3]) {
        posed_on(self.node, self.position, self.forward, bones)
    }
}

/// The output a light takes its value from.
impl crate::objects::object_functions::object_functions_halo1::ReadsOutputs for CeLight {
    fn object(&self) -> u8 {
        self.object
    }
    fn outputs_read(&self) -> Vec<usize> {
        self.primary.into_iter().collect()
    }
}

/// The lights among `object`'s attachments, at its `markers`. `light_new`
/// makes one per attachment: `light_reconnect_to_map` puts its light at the
/// first slot of `object_get_marker_by_name`, read whatever the count (the
/// origin when no marker is found), and `lights_preprocess_scene` draws its
/// lens flare at every marker found, up to 8, none when none is.
pub fn read_ce_lights(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &CeObjectMarkers,
) -> Vec<CeLight> {
    const MOST_FLARES: usize = 8;
    let mut lights = Vec::new();
    let light_group = u32::from_be_bytes(*b"ligh");
    for (path, attachment) in attachments_of(object, light_group) {
        let Some(template) = read_light_tag(reader, &path) else {
            continue;
        };
        // `light_new`: it needs one or the other to exist.
        if template.flare.is_none() && !template.dynamic {
            continue;
        }
        let name = attachment.read_string("marker").unwrap_or_default();
        let found = markers.get(&name, MOST_FLARES);
        let placed = light_placements(&found, template.dynamic, template.flare.is_some());
        lights.extend(placed.into_iter().map(|(at, dynamic, flare)| CeLight {
            object: owner,
            node: at.node,
            position: at.position,
            forward: at.forward(),
            marker_scale: at.scale,
            primary: function_slot_of(attachment, "primary scale"),
            change_color: function_slot_of(attachment, "change color"),
            dynamic,
            flare: template.flare.clone().filter(|_| flare),
            held: HeldLightColor::default(),
            ..template.clone()
        }));
    }
    lights
}

/// Where one light attachment draws, and what at each: its dynamic light at
/// the first slot (`light_reconnect_to_map`), its lens flare at each marker
/// found (`lights_preprocess_scene`). Each is a place, whether its light is
/// there, and whether a flare is; a place with neither is left out.
pub fn light_placements(found: &CeFound, dynamic: bool, flare: bool) -> Vec<(CeMarker, bool, bool)> {
    let flared = found.found();
    let first = (found.first(), dynamic, flare && !flared.is_empty());
    std::iter::once(first)
        .chain(flared.iter().skip(1).map(|at| (*at, false, flare)))
        .filter(|(_, dynamic, flare)| *dynamic || *flare)
        .collect()
}
