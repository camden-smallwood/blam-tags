//! Halo 2's lens flares: their reflections, how they are read, and the sprites and occlusion they draw.

use crate::tag_files::tag_loader::TagLoader;
use crate::objects::lights_halo2::light::H2Light;
use crate::objects::lights_halo2::place::attachment_value;
use crate::objects::lights_halo2::place::scale_function;
use crate::effects::lens_flares::CoronaRotation;
use crate::effects::lens_flares::occlusion_inner_scale;
use crate::objects::lights_halo2::FlareSprite;
use crate::objects::lights_halo2::FunctionValues;
use crate::objects::lights_halo2::H2EffectLight;
use crate::objects::lights_halo2::H2EffectPart;
use crate::objects::lights_halo2::Image;
use crate::objects::lights_halo2::OcclusionOffset;
use crate::objects::lights_halo2::ViewFrame;
use crate::objects::lights_halo2::cross;
use crate::objects::lights_halo2::dot;
use crate::objects::lights_halo2::elements;
use crate::objects::lights_halo2::has_flag;
use crate::objects::lights_halo2::has_flag_in_any;
use crate::objects::lights_halo2::lcg_step;
use crate::objects::lights_halo2::lerp;
use crate::objects::lights_halo2::posed_on;
use blam_tags::TagFunction;
use blam_tags::math::periodic_functions_halo2::transition_function_evaluate;
use std::sync::Arc;

/// A `lens_flare`'s `flags`, by name.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlareFlags {
    pub no_occlusion_test: bool,
    pub only_first_person: bool,
    pub scale_by_marker: bool,
}

/// A reflection's `flags`, by name.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReflectionFlags {
    pub align_with_screen_center: bool,
    pub radius_not_scaled_by_distance: bool,
    pub radius_scaled_by_occlusion: bool,
    pub occluded_by_solid_objects: bool,
    pub ignore_light_color: bool,
    pub not_affected_by_inner_occlusion: bool,
}

/// One sprite of a flare, set along the axis through the screen's center.
#[derive(Debug, Clone)]
pub struct H2Reflection {
    pub flags: ReflectionFlags,
    /// Which of [`H2Flare::images`] it draws.
    pub image: usize,
    pub position: f32,
    pub rotation: f32,
    pub radius: [f32; 2],
    pub brightness: [f32; 2],
    pub modulation: f32,
    pub color: [f32; 3],
}

/// A `lens_flare` tag.
#[derive(Debug, Clone)]
pub struct H2Flare {
    pub flags: FlareFlags,
    /// Cosines of its `falloff angle` and `cutoff angle`.
    pub cones: [f32; 2],
    pub fade: [f32; 2],
    pub occlusion_radius: f32,
    pub occlusion_offset: OcclusionOffset,
    /// The share of the outer patch a second test takes, if there is one.
    pub inner_scale: Option<f32>,
    pub corona_scale: [f32; 2],
    pub rotation_function: CoronaRotation,
    pub rotation_scale: f32,
    pub reflections: Vec<H2Reflection>,
    pub brightness: Option<Arc<TagFunction>>,
    pub color: Option<Arc<TagFunction>>,
    pub rotation: Option<Arc<TagFunction>>,
    /// The animation's `synchronized`: every instance runs on the same clock.
    /// Without it, `lens_flare_draw_callback` shifts each one's.
    pub synchronized: bool,
    /// `falloff function`: how an effect's flare dims over its event.
    pub falloff: u8,
    pub images: Vec<Arc<Image>>,
    /// Its tag path (G-H2d: the level view loads the engine's definition by it).
    pub path: String,
}

/// What makes a flare that is no attachment of its own: a light an effect
/// makes, or an effect's `lens_flare` part.
#[derive(Debug, Clone)]
pub enum H2FlareEffect {
    Light(H2EffectLight),
    Part(H2EffectPart),
}

impl H2FlareEffect {
    pub fn moves(&self) -> bool {
        match self {
            Self::Light(light) => light.moves(),
            Self::Part(part) => part.moves(),
        }
    }
}

/// A flare at one of the markers an object attaches it to.
#[derive(Debug, Clone)]
pub struct H2FlareAt {
    /// Which object's functions drive it; 0 is the opened.
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub marker_scale: f32,
    /// The region and permutation its marker belongs to, if only one.
    pub only_under: Option<(String, String)>,
    /// `primary scale`, a name the object's functions answer to.
    pub scale_by: String,
    /// `change color`: which of the four, if any.
    pub change_color: Option<usize>,
    /// The light it belongs to, if it is no attachment of its own.
    pub light: Option<H2Light>,
    pub effect: Option<H2FlareEffect>,
    pub flare: Arc<H2Flare>,
}

impl H2FlareAt {
    /// `lens_flare_draw_callback` for an unsynchronized flare: seconds ahead,
    /// the first byte of a hash over 256 and the second whole. The game hashes
    /// the address of the flare's draw record; the preview hashes where the
    /// flare sits, which is as fixed for it and differs between flares.
    pub fn unsynchronized_offset(&self) -> f32 {
        let seed = self.position.iter().fold(self.node as u32, |seed, axis| {
            seed.rotate_left(5) ^ axis.to_bits()
        });
        let hashed = lcg_step(seed).to_le_bytes();
        f32::from(hashed[0]) / 256.0 + f32::from(hashed[1])
    }
}

pub fn read_h2_flare(reader: &TagLoader, path: &str) -> Option<H2Flare> {
    let tag = reader.load(path, "lens_flare", *b"lens").ok()?;
    let root = tag.root();
    let bitmap = root
        .read_tag_ref_path("bitmap")
        .filter(|bitmap| !bitmap.is_empty())?;
    let mut images = crate::effects::lens_flares::FlareImages::default();
    let mut reflections = Vec::new();
    for reflection in elements(root, "reflections") {
        let index = reflection.read_int_any("bitmap index").unwrap_or(0).max(0) as usize;
        // A reflection whose image won't decode is left out, not the whole
        // flare with it: the others still draw.
        let Some(image) = images.slot(reader, &bitmap, index) else {
            continue;
        };
        let radius = reflection.read_real_bounds("radius");
        let brightness = reflection.read_fraction_bounds("brightness");
        let color = reflection.read_rgb("color");
        reflections.push(H2Reflection {
            flags: {
                let set = |option: &str| has_flag(reflection, "flags", option);
                ReflectionFlags {
                    align_with_screen_center: set("align rotation with screen center"),
                    radius_not_scaled_by_distance: set("radius NOT scaled by distance"),
                    radius_scaled_by_occlusion: set("radius scaled by occlusion factor"),
                    occluded_by_solid_objects: set("occluded by solid objects"),
                    ignore_light_color: set("ignore light color"),
                    not_affected_by_inner_occlusion: set("not affected by inner occlusion"),
                }
            },
            image,
            position: reflection.read_real("position").unwrap_or(0.0),
            rotation: reflection
                .read_real("rotation offset")
                .unwrap_or(0.0)
                .to_radians(),
            radius: [radius.lower, radius.upper],
            brightness: [brightness.lower, brightness.upper],
            modulation: reflection.read_real("modulation factor").unwrap_or(0.0),
            color: [color.red, color.green, color.blue],
        });
    }
    let angle = |name: &str| root.read_real(name).unwrap_or(0.0).cos();
    let corona = root.read_vec2("corona scale");
    let unset_as_one = |scale: f32| if scale == 0.0 { 1.0 } else { scale };
    Some(H2Flare {
        flags: FlareFlags {
            no_occlusion_test: has_flag(root, "flags", "no occlusion test"),
            only_first_person: has_flag(root, "flags", "only render in first person"),
            scale_by_marker: has_flag(root, "flags", "scale by marker"),
        },
        cones: [angle("falloff angle"), angle("cutoff angle")],
        fade: [
            root.read_real("near fade distance").unwrap_or(0.0),
            root.read_real("far fade distance").unwrap_or(0.0),
        ],
        occlusion_radius: root.read_real("occlusion radius").unwrap_or(0.0),
        occlusion_offset: OcclusionOffset::read(root, OcclusionOffset::None),
        inner_scale: occlusion_inner_scale(root),
        corona_scale: [unset_as_one(corona.i), unset_as_one(corona.j)],
        rotation_function: CoronaRotation::read(root),
        rotation_scale: root.read_real("rotation function scale").unwrap_or(0.0),
        reflections,
        brightness: scale_function(root, "brightness"),
        color: scale_function(root, "color"),
        rotation: scale_function(root, "rotation"),
        // Its second `flags` field holds it.
        synchronized: has_flag_in_any(root, "flags", "synchronized"),
        falloff: root
            .read_int_any("falloff function")
            .and_then(|index| u8::try_from(index).ok())
            .unwrap_or(0),
        images: images.images,
        path: path.to_owned(),
    })
}

pub fn from_view(view: &ViewFrame, point: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| point[axis] - view.eye[axis])
}

/// `sub_92D350`: a corona's turn for how the marker sits against the view, in
/// units of `atan2 * scale / pi`. The game's third view axis points back at the
/// viewer's side as `-forward`, as Halo CE's does.
pub fn corona_rotation(
    function: CoronaRotation,
    scale: f32,
    to_light: [f32; 3],
    forward: [f32; 3],
    view: &ViewFrame,
) -> f32 {
    let turned = cross(cross(forward, view.right), forward);
    let back = view.forward.map(|axis| -axis);
    let (across, along) = match function {
        CoronaRotation::RotationA => (dot(turned, view.forward), dot(forward, view.forward)),
        CoronaRotation::RotationB => {
            let behind = forward.map(|axis| -axis);
            (dot(behind, view.right), dot(behind, back))
        }
        CoronaRotation::RotationTranslation => (dot(to_light, turned), dot(to_light, forward)),
        CoronaRotation::Translation => (dot(to_light, view.right), dot(to_light, back)),
        CoronaRotation::None => return 0.0,
    };
    if across == 0.0 {
        return 0.0;
    }
    across.atan2(-along) * scale / std::f32::consts::PI
}

impl H2Flare {
    /// Whether it changes with nothing but time.
    pub fn animates(&self) -> bool {
        self.brightness.is_some() || self.color.is_some() || self.rotation.is_some()
    }

    pub fn tests_occlusion(&self) -> bool {
        !self.flags.no_occlusion_test
    }
}

impl H2FlareAt {
    #[cfg(any(test, feature = "test-support"))]
    pub fn effect_part(&self) -> Option<&H2EffectPart> {
        match &self.effect {
            Some(H2FlareEffect::Part(part)) => Some(part),
            _ => None,
        }
    }

    /// The function that scales it, which sliders and frames must answer for.
    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Every name its brightness reads: its scale, and the B scale of the
    /// effect part that makes it, if one does.
    pub fn input_names(&self) -> [&str; 2] {
        let secondary = match &self.effect {
            Some(H2FlareEffect::Part(part)) => part.secondary_name(),
            _ => "",
        };
        [&self.scale_by, secondary]
    }

    /// Whether it changes with nothing but time.
    pub fn animates(&self) -> bool {
        let light = self
            .light
            .as_ref()
            .is_some_and(|light| light.color_animation.is_some());
        light
            || self.flare.animates()
            || self.effect.as_ref().is_some_and(H2FlareEffect::moves)
    }

    /// Where it is and which way it faces, posed. The skinning rows carry the
    /// node's scale, so the direction is made a unit again, as Halo 4's is:
    /// the cone, the occlusion offset and the corona's turn read it as one.
    pub fn posed(&self, bones: Option<&[[f32; 4]]>) -> ([f32; 3], [f32; 3]) {
        let (position, forward) = posed_on(self.node, self.position, self.forward, bones);
        (
            position,
            blam_tags::math::real_math::unit_unless_under_micro(forward),
        )
    }

    /// A light passes `lens_flare_submit` a scale of 1, whatever its marker's.
    pub fn marker_scaled(&self) -> f32 {
        let by_marker = self.flare.flags.scale_by_marker && self.light.is_none();
        if by_marker { self.marker_scale } else { 1.0 }
    }

    pub fn value(
        &self,
        values: Option<&FunctionValues>,
        time: f32,
        onset: f32,
    ) -> Option<f32> {
        match (&self.effect, &self.light) {
            (Some(H2FlareEffect::Light(effect)), Some(light)) => {
                effect.value(light, attachment_value(&self.scale_by, values), time, onset)
            }
            // `sub_515280`: dimmed by the flare's falloff over its event.
            (Some(H2FlareEffect::Part(part)), _) => {
                let lit = part.light(&self.scale_by, values, time, onset)?;
                let dimmed = || 1.0 - transition_function_evaluate(self.flare.falloff, 1.0 - lit.fade);
                let falloff = if lit.lasts { dimmed() } else { 1.0 };
                Some(lit.brightness * falloff)
            }
            _ => Some(attachment_value(&self.scale_by, values)),
        }
    }

    /// The patches `lens_flare_occlusion_callback` tests: the outer, and an
    /// inner one chained under it. None for a flare that takes no test.
    pub fn occlusion_patches(
        &self,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
    ) -> Option<(FlareSprite, Option<FlareSprite>)> {
        let flare = &*self.flare;
        if !flare.tests_occlusion() {
            return None;
        }
        let (position, forward) = self.posed(bones);
        let outer = flare.occlusion_radius * self.marker_scaled();
        let patch = |radius: f32| {
            let offset = match flare.occlusion_offset {
                OcclusionOffset::TowardViewer => view.forward.map(|axis| -axis * radius),
                OcclusionOffset::MarkerForward => {
                    forward.map(|axis| axis * radius * std::f32::consts::SQRT_2)
                }
                OcclusionOffset::None => [0.0; 3],
            };
            FlareSprite {
                center: std::array::from_fn(|axis| position[axis] + offset[axis]),
                extent: [radius; 2],
                rotation: 0.0,
                color: [0.0; 3],
                alpha: 0.0,
                image: 0,
                highlight: None,
                tint: None,
                depth_tested: false,
            }
        };
        Some((
            patch(outer),
            flare.inner_scale.map(|scale| patch(outer * scale)),
        ))
    }

    /// `lens_flare_draw_callback`. `occlusion` is `rasterizer_occlusion_get_result`
    /// with the chained test, and of the outer test alone. Into `sprites`,
    /// cleared first.
    pub fn sprites(
        &self,
        draw: AttachmentDraw<'_>,
        occlusion: [f32; 2],
        sprites: &mut Vec<FlareSprite>,
    ) {
        sprites.clear();
        let AttachmentDraw {
            values,
            change_colors,
            bones,
            view,
            time,
            onset,
        } = draw;
        let flare = &*self.flare;
        let (position, forward) = self.posed(bones);
        let to_light = from_view(view, position);
        let depth = dot(to_light, view.forward);
        // `sub_92DA00` drops it past its far fade.
        if flare.fade[0] != flare.fade[1] && flare.fade[1] <= depth {
            return;
        }
        let scaled_by_marker = flare.flags.scale_by_marker;
        let Some(value) = self.value(values, time, onset) else {
            return;
        };
        // A marker's scale takes the place of the attachment's, and of its color.
        let interpolation = if scaled_by_marker { 1.0 } else { value };
        let radius_scale = self.marker_scaled();
        let attached = match (scaled_by_marker, self.change_color) {
            (false, Some(index)) => change_colors.get(index).copied().unwrap_or([1.0; 3]),
            _ => [1.0; 3],
        };
        let external = match &self.light {
            Some(light) => {
                let Some(diffuse) = light.flare_color(value, time) else {
                    return;
                };
                if scaled_by_marker { [1.0; 3] } else { diffuse }
            }
            None => attached,
        };
        let mut fade = 1.0;
        if flare.fade[0] != flare.fade[1] {
            fade = ((depth - flare.fade[1]) / (flare.fade[0] - flare.fade[1])).clamp(0.0, 1.0);
        }
        let [falloff, cutoff] = flare.cones;
        if falloff != cutoff {
            let slope = 1.0 / (falloff - cutoff);
            // The cone ends are cosines, so the angle is measured against the
            // unit direction to the light; `to_light` keeps its length for
            // the depth uses above and below.
            let length = dot(to_light, to_light).sqrt().max(1e-4);
            let toward: [f32; 3] = std::array::from_fn(|axis| to_light[axis] / length);
            fade *= (-cutoff * slope - dot(forward, toward) * slope).clamp(0.0, 1.0);
        }
        let [chained, outer] = occlusion;
        let time = if flare.synchronized {
            time
        } else {
            time + self.unsynchronized_offset()
        };
        let mut brightness = fade * chained;
        let not_inner = fade * outer;
        if let Some(function) = &flare.brightness {
            brightness *= function.evaluate(time, 0.0);
        }
        if brightness <= 0.0 {
            return;
        }
        let color = flare.color.as_ref().map_or([1.0; 3], |function| {
            let color = function.evaluate_color(time, 0.0);
            [color.red, color.green, color.blue]
        });
        let mut corona = corona_rotation(
            flare.rotation_function,
            flare.rotation_scale,
            to_light,
            forward,
            view,
        );
        if let Some(function) = &flare.rotation {
            corona += function.evaluate(time, 0.0) * std::f32::consts::PI;
        }
        let screen_angle = dot(to_light, view.right).atan2(dot(to_light, view.up));
        let mirror: [f32; 3] =
            std::array::from_fn(|axis| (view.forward[axis] * depth - to_light[axis]) * 2.0);
        for (index, reflection) in flare.reflections.iter().enumerate() {
            let [low, high] = reflection.brightness;
            let scale = lerp(low, high, interpolation).clamp(0.0, 1.0);
            let [small, large] = reflection.radius;
            let mut radius = lerp(small, large, interpolation) * radius_scale;
            let kept = reflection.flags.not_affected_by_inner_occlusion;
            let alpha = if kept { not_inner } else { brightness } * scale;
            if alpha <= 0.0 || radius <= 0.0 {
                continue;
            }
            let mut rotation = reflection.rotation;
            let mut stretch = [1.0; 2];
            if index == 0 {
                rotation += corona;
                stretch = flare.corona_scale;
            }
            if reflection.flags.align_with_screen_center {
                rotation += screen_angle;
            }
            if reflection.flags.radius_scaled_by_occlusion {
                radius *= (chained * 0.5 + 0.5).clamp(0.0, 1.0);
            }
            if reflection.flags.radius_not_scaled_by_distance {
                radius *= depth;
            }
            let tint: [f32; 3] = std::array::from_fn(|channel| {
                let own = color[channel] * reflection.color[channel];
                if !reflection.flags.ignore_light_color {
                    own * external[channel]
                } else {
                    own
                }
            });
            sprites.push(FlareSprite {
                center: std::array::from_fn(|axis| {
                    position[axis] + mirror[axis] * reflection.position
                }),
                extent: [radius * stretch[0], radius * stretch[1]],
                rotation,
                color: tint,
                alpha,
                image: reflection.image,
                highlight: Some((1.0 - reflection.modulation).clamp(0.0, 1.0)),
                tint: None,
                depth_tested: reflection.flags.occluded_by_solid_objects,
            });
        }
    }
}

/// What an object's attachment (a lens flare's sprites, a light volume's
/// quads) is drawn from this frame: its object's function values, change
/// colors and bones, the view, the time and the effect's onset.
#[derive(Clone, Copy)]
pub struct AttachmentDraw<'a> {
    pub values: Option<&'a FunctionValues>,
    pub change_colors: &'a [[f32; 3]; 4],
    pub bones: Option<&'a [[f32; 4]]>,
    pub view: &'a ViewFrame,
    pub time: f32,
    pub onset: f32,
}

/// What `lens_flare_submit` is handed for one object flare, in the object's
/// model space (G-H2d, `next::games::halo2::objects`).
#[derive(Debug, Clone, PartialEq)]
pub struct H2FlareSubmitParts {
    pub path: String,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub brightness: f32,
    pub value: f32,
    pub color: [f32; 3],
    pub radius_scale: f32,
    pub submitter: H2FlareSubmitter,
}

/// What the game submits an object's flare with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum H2FlareSubmitter {
    /// The object, for its `lens_flare` attachment (MCC Sapien `0x8208A0`).
    Object,
    /// The light of this tag path, its own or one an effect makes
    /// (`0x9F7E00`).
    Light(String),
    /// An effect, for its `lens_flare` part (`0x6FCDD0`).
    Effect,
}

impl H2FlareAt {
    pub fn submitter(&self) -> H2FlareSubmitter {
        match (&self.light, &self.effect) {
            (Some(light), _) => H2FlareSubmitter::Light(light.path.clone()),
            (None, Some(_)) => H2FlareSubmitter::Effect,
            (None, None) => H2FlareSubmitter::Object,
        }
    }

    /// Whether it rides a node of its object ([`H2PointLight::attached`](crate::objects::lights_halo2::light::H2PointLight::attached)).
    pub fn attached(&self) -> bool {
        self.node != crate::effects::effects::NO_NODE
    }

    /// The submit [`Self::sprites`] works from: posed, its value, its colour
    /// (a light's diffuse, else its change colour; white under `scale by
    /// marker`), its radius scale; brightness 1 (`render_submit.cpp` S
    /// 0x8208A0; a light's `1 − fade`, 0 at rest). None while it is out.
    pub fn submit_parts(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        time: f32,
        onset: f32,
    ) -> Option<H2FlareSubmitParts> {
        let (position, forward) = self.posed(bones);
        let value = self.value(values, time, onset)?;
        let scaled_by_marker = self.flare.flags.scale_by_marker;
        let attached = match (scaled_by_marker, self.change_color) {
            (false, Some(index)) => change_colors.get(index).copied().unwrap_or([1.0; 3]),
            _ => [1.0; 3],
        };
        let color = match &self.light {
            Some(light) => {
                let diffuse = light.flare_color(value, time)?;
                if scaled_by_marker { [1.0; 3] } else { diffuse }
            }
            None => attached,
        };
        Some(H2FlareSubmitParts {
            path: self.flare.path.clone(),
            position,
            forward,
            brightness: 1.0,
            value,
            color,
            radius_scale: self.marker_scaled(),
            submitter: self.submitter(),
        })
    }
}
