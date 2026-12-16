//! Halo 3's, ODST's and Reach's lens flares: a `lens_flare` tag's first
//! reflection, read onto a marker, a light or an effect, and how
//! `lens_flare_render_internal` occludes and colors it. Halo 4 shares the
//! occlusion offset and rotation function readers.

use crate::objects::object_attachments::ObjectAttachment;
use crate::objects::object_attachments::object_attachments;
use std::sync::Arc;

use blam_tags::{TagFile, TagFunction, TagStruct};

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::render::render_view::PartFollow;
use crate::render::render_view::ViewFrame;
use crate::effects::effects::EffectTimes;
use crate::effects::effects::for_each_attached_part;
use crate::effects::effects::part_frame;
use crate::effects::effects::part_markers;
use crate::effects::effects::read_part_placement;
use crate::objects::object_functions::FunctionValues;
use crate::effects::lens_flares::CoronaRotation;
use crate::effects::lens_flares::FlareColorCurve;
use crate::effects::lens_flares::FlareSprite;
use crate::effects::lens_flares::OcclusionOffset;
use crate::effects::lens_flares::bitmap_aspect;
use crate::effects::lens_flares::block_function;
use crate::effects::lens_flares::corona_rotation;
use crate::effects::lens_flares::occlusion_inner_scale;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::periodic_functions::transition_function_evaluate;

use crate::math::function_definitions::tag_function_at;
use crate::bitmaps::bitmap_images::Gen3Bitmap;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::render::render_exposure::H3_RENDER_EXPOSURE;
use crate::objects::object_attachments::attached;
use blam_tags::math::real_math::SMALLEST;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::unit_by_reciprocal;
use blam_tags::bitmap::SamplerKind;

/// A `lens_flare`'s first reflection, the only one H3 draws.
#[derive(Debug, Clone)]
pub struct Gen3Flare {
    pub cones: [f32; 2],
    pub near_fade: [f32; 2],
    pub far_fade: [f32; 2],
    pub tests_occlusion: bool,
    /// `falloff function`, a transition's table index as it stands: the tag
    /// labels its enum in reverse, so 4 reads "very early" and is very late.
    pub falloff: u8,
    pub occlusion_offset: f32,
    pub occlusion_offset_direction: OcclusionOffset,
    pub inner: FlareInner,
    /// Reach's reflection curves; none for Halo 3's bounds.
    pub curves: Option<ScaleFlareCurves>,
    pub rotation_offset: f32,
    pub radius: [f32; 2],
    pub brightness: [f32; 2],
    pub color: [f32; 3],
    pub modulation: f32,
    pub tint_power: f32,
    pub aspect: [f32; 2],
    pub time_brightness: Option<Arc<TagFunction>>,
    pub age_brightness: Option<Arc<TagFunction>>,
    pub time_rotation: Option<Arc<TagFunction>>,
    pub age_rotation: Option<Arc<TagFunction>>,
    pub time_color: Option<FlareColorCurve>,
    pub age_color: Option<FlareColorCurve>,
    /// `lens_flares_evaluate_corona_rotation_function`'s, and its scale in radians.
    pub rotation_function: CoronaRotation,
    pub rotation_scale: f32,
    pub rotates_from_center: bool,
    pub radius_by_distance: bool,
    pub radius_by_occlusion: bool,
    /// `ignore external color`: a light's color does not tint it.
    pub ignores_external_color: bool,
    pub bitmap: Gen3Bitmap,
}

/// How much of a flare its occlusion patch covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlareInner {
    /// Halo 3's `occlusion inner radius scale`: an enum, the radius halved
    /// up to six times, held as the share it leaves.
    Halved(f32),
    /// Reach's: the fraction of the corona to occlude against, which
    /// `lens_flare_render_internal` (the 360's 0x826a8ce0) eases back toward
    /// the whole corona as it shrinks on screen.
    Fraction(f32),
}

impl FlareInner {
    /// The patch's share of `radius`, for a flare `pixels` wide plus high.
    pub fn share(self, pixels: f32) -> f32 {
        match self {
            Self::Halved(share) => share,
            Self::Fraction(inner) => {
                let size = (pixels / INNER_OCCLUSION_PIXELS).clamp(0.0, 1.0);
                inner + (1.0 - inner) * (1.0 - size)
            }
        }
    }
}

/// What `lens_flare_evaluate_parameters` works out for a pass.
pub struct FlareParameters {
    pub to_flare: [f32; 3],
    pub brightness: f32,
    /// Before the occlusion factor, which each pass takes its own way.
    pub radius: f32,
    pub age: f32,
}

/// The width plus height, in pixels, at which a Reach flare occludes against
/// its inner fraction alone.
pub const INNER_OCCLUSION_PIXELS: f32 = 600.0;

/// Reach's reflection `radius curve` and `brightness curve`: each a function
/// of the flare's scale, where Halo 3 took the scale across bounds
/// (`lens_flare_evaluate_parameters`, the 360's 0x826a9978).
#[derive(Debug, Clone)]
pub struct ScaleFlareCurves {
    pub radius: Arc<TagFunction>,
    pub brightness: Arc<TagFunction>,
}

/// A flare at a marker of the object it is attached to.
#[derive(Debug, Clone)]
pub struct Gen3FlareAt {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    /// The attachment's `secondary scale`, which multiplies the primary
    /// (Halo 3's every flare, the others' Reach-style flares).
    pub secondary_by: String,
    /// Set for a flare an attached effect draws.
    pub by_effect: Option<Gen3EffectScale>,
    /// When its effect's event runs, for a flare an attached effect draws.
    pub event: Option<(Arc<EffectTimes>, usize)>,
    pub flare: Arc<Gen3Flare>,
    /// A light's own flare: the light, whose state colors and scales it.
    pub light: Option<Arc<dyn FlareLight>>,
    /// How it follows its node: `use parent position but world orientation`
    /// keeps its forward still, as its light's is ([`PartFollow`]).
    pub follow: PartFollow,
}

/// What an attached effect's part gives a flare it draws.
pub struct FlarePart {
    pub scale: Gen3EffectScale,
    pub times: Arc<EffectTimes>,
    pub event: usize,
}

/// A light with a flare of its own (`light_submit_lens_flares`), which its
/// state colors and scales and puts out with it.
pub trait FlareLight: std::fmt::Debug + Send + Sync {
    /// `light_update`'s `state.color` and `state.current_scale` this frame,
    /// or none while the light is out.
    fn state(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        time: f32,
        onset: f32,
    ) -> Option<([f32; 3], f32)>;

    /// Whether the light changes with time alone (comes on, goes out or
    /// pulses), so its flare keeps the preview drawing as it does.
    fn moves(&self) -> bool {
        false
    }
}

/// Where a light with a flare hangs: its object, node and place on it, the
/// region and permutation it shows under, and its function.
pub struct FlareLightAt {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    /// The light's `use parent position but world orientation`.
    pub world_oriented: bool,
}

/// `effect_generate_lens_flares`' use of the attachment's scale.
#[derive(Debug, Clone, Copy)]
pub struct Gen3EffectScale {
    /// The part's `A scales values` takes in its type's scale, as otherwise the
    /// flare burns at full while the effect runs.
    pub scaled: bool,
}

/// `rotation function`, which `lens_flares_evaluate_corona_rotation_function`
/// switches on.
pub fn rotation_function(root: TagStruct<'_>) -> CoronaRotation {
    CoronaRotation::read(root)
}

pub fn read_h3_flare(
    reader: &TagLoader,
    path: &str,
) -> Option<Gen3Flare> {
    let tag = reader.load(path, "lens_flare", *b"lens").ok()?;
    let root = tag.root();
    if has_flag(root, "flags", "only render in first person") {
        return None;
    }
    let reflection = *elements(root, "reflections").first()?;
    let reflected = |wanted: &str| has_flag(reflection, "flags", wanted);
    let bitmap = root
        .read_tag_ref_path("bitmap")
        .filter(|bitmap| !bitmap.is_empty());
    let override_map = reflection
        .read_tag_ref_path("bitmapOverride")
        .filter(|bitmap| !bitmap.is_empty());
    let bitmap = override_map.or(bitmap)?;
    let index = reflection.read_int_any("bitmap index").unwrap_or(0).max(0) as usize;
    let bitmap = reader.read_gen3_bitmap(&bitmap, index as i16, SamplerKind::Texture2D)?;
    let aspect = bitmap_aspect(&bitmap.0);
    let radius = reflection.read_real_bounds("radius");
    let brightness = reflection.read_fraction_bounds("brightness");
    let curve = |name: &str| {
        reflection
            .descend(name)
            .and_then(|curve| tag_function_at(&curve, "function"))
            .map(Arc::new)
    };
    let curves = curve("radius curve")
        .zip(curve("brightness curve"))
        .map(|(radius, brightness)| ScaleFlareCurves { radius, brightness });
    // Reach's inner scale is a real fraction; Halo 3's an enum, which Ares
    // `render_lens_flares.cpp` divides the radius by 2^n with. Halo 3 MCC
    // flares carry Reach-style curves too, so the field's own type decides,
    // not the curves.
    let inner = match root.read_enum_option("occlusion inner radius scale") {
        Some(_) => FlareInner::Halved(occlusion_inner_scale(root).unwrap_or(1.0)),
        None => FlareInner::Fraction(
            root.read_real("occlusion inner radius scale")
                .unwrap_or(1.0),
        ),
    };
    let color = reflection.read_rgb("color");
    let fade = |name: &str| root.read_real(name).unwrap_or(0.0);
    Some(Gen3Flare {
        cones: [fade("falloff angle"), fade("cutoff angle")],
        near_fade: [
            fade("near fade begin distance"),
            fade("near fade end distance"),
        ],
        far_fade: [fade("near fade distance"), fade("far fade distance")],
        tests_occlusion: !has_flag(root, "flags", "no occlusion test"),
        falloff: root
            .read_int_any("falloff function")
            .and_then(|index| u8::try_from(index).ok())
            .unwrap_or(0),
        occlusion_offset: fade("occlusion offset distance"),
        occlusion_offset_direction: OcclusionOffset::read(root, OcclusionOffset::TowardViewer),
        inner,
        curves,
        rotation_offset: reflection
            .read_real("rotation offset")
            .unwrap_or(0.0)
            .to_radians(),
        radius: [radius.lower, radius.upper],
        brightness: [brightness.lower, brightness.upper],
        color: [color.red, color.green, color.blue],
        modulation: reflection.read_real("modulation factor").unwrap_or(0.0),
        tint_power: reflection
            .read_real("tint power")
            .filter(|power| *power > SMALLEST)
            .unwrap_or(4.0),
        aspect,
        time_brightness: block_function(root, "time brightness"),
        age_brightness: block_function(root, "age brightness"),
        time_rotation: block_function(root, "time rotation"),
        age_rotation: block_function(root, "age rotation"),
        time_color: FlareColorCurve::read(root, "time color"),
        age_color: FlareColorCurve::read(root, "age color"),
        rotation_function: rotation_function(root),
        rotation_scale: root.read_real("rotation function scale").unwrap_or(0.0),
        rotates_from_center: reflected("rotate from center of screen"),
        radius_by_distance: reflected("radius scaled by distance"),
        radius_by_occlusion: reflected("radius scaled by occlusion factor"),
        ignores_external_color: reflected("ignore external color"),
        bitmap,
    })
}

/// An object's attached `lens_flare`s, at every marker of each name.
pub fn read_h3_flares(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<Gen3FlareAt> {
    let mut flares = Vec::new();
    // An object with no attachments block reads no attached effects either.
    if crate::tag_files::tag_fields::object_block(object, "attachments").is_none() {
        return flares;
    }
    let flare_group = u32::from_be_bytes(*b"lens");
    // Halo 3's `render_object` (Ares `render_objects.cpp:1819-1823`)
    // multiplies every flare by its secondary scale; the others keep it for
    // Reach-style flares alone.
    let halo3_secondary = matches!(
        reader.game(),
        Some(blam_tags::game::GameId::Halo3 | blam_tags::game::GameId::Halo3Odst)
    );
    let mut place_flare =
        |path: &str,
         found: Vec<RenderModelPreviewMarker>,
         scale_by: String,
         secondary_by: String,
         part: Option<FlarePart>,
         placed: &dyn Fn(MarkerFrame, usize) -> (MarkerFrame, usize, PartFollow)| {
            let Some(flare) = read_h3_flare(reader, path).map(Arc::new) else {
                return;
            };
            for marker in &found {
                let (place, node) = frame(marker);
                let (place, node, follow) = placed(place, node);
                flares.push(Gen3FlareAt {
                    object: owner,
                    node,
                    position: place.position,
                    forward: place.axes[0],
                    only_under: marker.only_under.clone(),
                    scale_by: scale_by.clone(),
                    secondary_by: if halo3_secondary || flare.curves.is_some() {
                        secondary_by.clone()
                    } else {
                        String::new()
                    },
                    by_effect: part.as_ref().map(|part| part.scale),
                    event: part.as_ref().map(|part| (Arc::clone(&part.times), part.event)),
                    follow,
                    flare: Arc::clone(&flare),
                    light: None,
                });
            }
        };
    let root_on_node_zero = reader.rules().root_flare_on_node_zero;
    // `object_attachments` names an empty marker `root`.
    for ObjectAttachment {
        path,
        marker: name,
        scale_by,
        secondary_by,
        ..
    } in object_attachments(object, &[flare_group])
    {
        // Reach's `render_object_attachments` (0x8274f128) scales by both.
        place_flare(
            &path,
            flare_attachment_markers(markers, &name, root_on_node_zero),
            scale_by,
            secondary_by,
            None,
            &|place, node| (place, node, PartFollow::Turned),
        );
    }
    for_each_attached_part(reader, object, |part| {
        if part.group == flare_group {
            let effect_part = Some(FlarePart {
                scale: Gen3EffectScale {
                    scaled: part.scaled,
                },
                times: Arc::clone(&part.times),
                event: part.event,
            });
            // The part's own offset and turn, as every other part reader
            // places it (`effect_get_part_to_node`).
            let (offset, yaw, pitch) = read_part_placement(part.part);
            let placed = |place, node| {
                let (place, node, follow) = part.placed(place, node);
                (part_frame(&place, offset, yaw, pitch), node, follow)
            };
            let scale_by = part.effect.scale_by.clone();
            let found = part.effect.locations(markers, &part.marker, &frame);
            place_flare(
                &part.path,
                found,
                scale_by,
                String::new(),
                effect_part,
                &placed,
            );
        }
    });
    flares
}

/// Where a lens flare attachment on `name` hangs. With `root_on_node_zero`
/// (Halo 3's and ODST's `submit_object_attachments`, Ares
/// `render_objects.cpp` 1793-1801), `root` (an empty name, as
/// `object_attachments` reads it) is one placement at node 0's origin and
/// axes, never a marker named `root`; any other name is each of its markers,
/// at most 16, as `object_get_markers_by_string_id` finds them.
pub fn flare_attachment_markers(
    markers: &[RenderModelPreviewMarker],
    name: &str,
    root_on_node_zero: bool,
) -> Vec<RenderModelPreviewMarker> {
    if root_on_node_zero && name.eq_ignore_ascii_case("root") {
        return vec![RenderModelPreviewMarker {
            name: name.to_owned(),
            node_index: 0,
            position: [0.0; 3],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            scale: 1.0,
            only_under: None,
        }];
    }
    part_markers(markers, name, false)
}

/// `light_submit_lens_flares`: a light's `Lens Flare`, drawn where the
/// light is, by the light's color and scale.
pub fn light_flare(
    at: FlareLightAt,
    flare: Arc<Gen3Flare>,
    light: Arc<dyn FlareLight>,
) -> Gen3FlareAt {
    Gen3FlareAt {
        object: at.object,
        node: at.node,
        position: at.position,
        forward: at.forward,
        only_under: at.only_under,
        scale_by: at.scale_by,
        secondary_by: String::new(),
        by_effect: None,
        event: None,
        flare,
        light: Some(light),
        follow: PartFollow::of(at.world_oriented),
    }
}

/// `k_minimum_visible_lens_flare`.
pub const MINIMUM_VISIBLE: f32 = 0.05;

/// What `lens_flares_render` and `sub_180296A74` make of the share of a flare's
/// patch that passed: too little draws nothing, the rest takes the falloff.
pub fn occlusion_fraction(falloff: u8, tested: bool, visible: f32) -> f32 {
    if tested && visible <= MINIMUM_VISIBLE {
        return 0.0;
    }
    transition_function_evaluate(falloff, visible)
}

impl Gen3EffectScale {
    /// `attachments_update` runs the effect only while the function is on.
    pub fn of(self, value: f32) -> f32 {
        match (value > 0.0, self.scaled) {
            (false, _) => 0.0,
            (true, true) => value,
            (true, false) => 1.0,
        }
    }
}

/// What a flare is drawn and tested from this frame: its light's `state`
/// for a light's own flare, its object's function values and bones, the
/// view, and the flare's event time.
#[derive(Clone, Copy)]
pub struct Gen3FlareFrame<'a> {
    pub light: Option<([f32; 3], f32)>,
    pub values: Option<&'a FunctionValues>,
    pub bones: Option<&'a [[f32; 4]]>,
    pub view: &'a ViewFrame,
    pub time: f32,
}

impl Gen3FlareAt {
    /// Where it is and which way it faces, posed: a world-oriented flare
    /// keeps its forward as its light does.
    pub fn posed(&self, bones: Option<&[[f32; 4]]>) -> ([f32; 3], [f32; 3]) {
        self.follow.pose(self.node, self.position, self.forward, bones)
    }

    /// Whether it hangs on its object as an attachment of its own
    /// (`attachment_type == 2`), not as a light's or an effect's flare: only
    /// such a flare's colour curves read the object's functions.
    pub fn object_attached(&self) -> bool {
        self.light.is_none() && self.event.is_none()
    }

    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Every attachment value its scale reads: the primary, and Reach's
    /// secondary, which multiplies it and reads 0 when the frame lacks it.
    pub fn scale_names(&self) -> [&str; 2] {
        [&self.scale_by, &self.secondary_by]
    }

    /// For a light's own flare, the light.
    pub fn light(&self) -> Option<&dyn FlareLight> {
        self.light.as_deref()
    }

    /// What it burns by, and the color tinting it: for a light's own flare,
    /// the light's `state` (its scale, and its color brought down to at most 1
    /// with the excess taken into the scale, as `lens_flares_create_internal`
    /// does); for any other, its scale and white.
    pub fn scale_and_tint(
        &self,
        light: Option<([f32; 3], f32)>,
        values: Option<&FunctionValues>,
        time: f32,
    ) -> (f32, [f32; 3]) {
        let Some((color, scale)) = light else {
            return (self.scale(values, time), [1.0; 3]);
        };
        let most = color.into_iter().fold(0.0, f32::max);
        if most > 1.0 {
            (scale * most, color.map(|channel| channel / most))
        } else {
            (scale, color)
        }
    }

    /// Whether its event's clock runs from when `scale_name` came on.
    pub fn event_time(&self, time: f32, onset: f32) -> f32 {
        if self.event.is_some() {
            time - onset
        } else {
            time
        }
    }

    pub fn bitmap(&self) -> &Gen3Bitmap {
        &self.flare.bitmap
    }

    pub fn animates(&self) -> bool {
        let moving = |function: &Option<Arc<TagFunction>>| {
            function
                .as_ref()
                .is_some_and(|function| function.as_constant().is_none())
        };
        // A time color runs on the clock too, unless an object function
        // drives it.
        let object_attached = self.object_attached();
        let tinting = self
            .flare
            .time_color
            .as_ref()
            .is_some_and(|color| color.runs_on_the_clock(object_attached));
        moving(&self.flare.time_brightness)
            || moving(&self.flare.time_rotation)
            || tinting
            || self.event.as_ref().is_some_and(|(times, _)| times.moves())
            || self.light.as_ref().is_some_and(|light| light.moves())
    }

    /// The object's `primary scale`, which also runs the flare's bounds.
    pub fn scale(&self, values: Option<&FunctionValues>, time: f32) -> f32 {
        // `effect_generate_lens_flares`: out with its event, fading as it ages.
        let aged = match &self.event {
            Some((times, event)) => match times.age(*event, time) {
                Some(age) => 1.0 - transition_function_evaluate(self.flare.falloff, age),
                None => return 0.0,
            },
            None => 1.0,
        };
        let named = |name: &str| {
            values
                .and_then(|values| values.get(name))
                .copied()
                .unwrap_or(0.0)
        };
        let secondary = if self.secondary_by.is_empty() {
            1.0
        } else {
            named(&self.secondary_by)
        };
        if self.scale_by.is_empty() {
            return aged * secondary;
        }
        let value = named(&self.scale_by);
        aged * self.by_effect.map_or(value, |scale| scale.of(value)) * secondary
    }

    pub fn radius(&self, scale: f32) -> f32 {
        // Reach: the marker's matrix scale (the object's, 1) times the curve.
        if let Some(curves) = &self.flare.curves {
            return curves.radius.evaluate(scale, 0.0);
        }
        let [lower, upper] = self.flare.radius;
        // `lens_flares_create` takes the marker matrix's scale, which is the
        // object's. The marker's own `scale` is its `radius`, and many are 0.
        (upper - lower) * scale + lower
    }

    /// `lens_flare_evaluate_parameters` (halo3.dll 0x1806B09F0; Ares
    /// `render/render_lens_flares.cpp` 831-866), which both of
    /// `lens_flare_render_internal`'s passes run: the brightness, from
    /// `corona` (the occlusion fraction) through the fades, cone and
    /// curves, and the radius before the occlusion factor, scaled by the
    /// distance where the flare asks. None behind the eye.
    pub fn parameters(
        &self,
        scale: f32,
        position: [f32; 3],
        forward: [f32; 3],
        view: &ViewFrame,
        time: f32,
        mut corona: f32,
    ) -> Option<FlareParameters> {
        let flare = &*self.flare;
        let to_flare: [f32; 3] = std::array::from_fn(|axis| position[axis] - view.eye[axis]);
        let distance = dot(view.forward, to_flare);
        if distance <= 0.0 {
            return None;
        }
        let [far_begin, far_end] = flare.far_fade;
        if far_begin != far_end {
            corona *= ((distance - far_end) / (far_begin - far_end)).clamp(0.0, 1.0);
        }
        let [near_begin, near_end] = flare.near_fade;
        if near_begin != near_end && distance < near_end {
            corona *= ((distance - near_begin) / (near_end - near_begin)).clamp(0.0, 1.0);
        }
        let [falloff, cutoff] = flare.cones;
        if falloff != cutoff {
            let length = dot(to_flare, to_flare).sqrt().max(SMALLEST);
            let to_eye = to_flare.map(|axis| -axis / length);
            let angle = dot(forward, to_eye).clamp(-1.0, 1.0).acos();
            if angle > falloff {
                corona *= 1.0 - ((angle - falloff) / (cutoff - falloff)).clamp(0.0, 1.0);
            }
        }
        let age = self
            .event
            .as_ref()
            .and_then(|(times, event)| times.age(*event, time))
            .unwrap_or(0.0);
        if let Some(function) = &flare.time_brightness {
            corona *= function.evaluate(time, 0.0);
        }
        if let Some(function) = &flare.age_brightness {
            corona *= function.evaluate(age, 0.0);
        }
        let brightness = match &flare.curves {
            Some(curves) => curves.brightness.evaluate(scale, 0.0) * corona,
            None => {
                let [lower, upper] = flare.brightness;
                ((upper - lower) * scale + lower).clamp(0.0, 1.0) * corona
            }
        };
        let mut radius = self.radius(scale);
        if flare.radius_by_distance {
            radius *= distance;
        }
        Some(FlareParameters {
            to_flare,
            brightness,
            radius,
            age,
        })
    }

    /// `lens_flare_render_occlusion`'s patch, or none for a flare without one.
    /// `light` is its light's `state`, for a light's own flare. `pixels` is
    /// how many pixels wide plus high a flare of a radius is at a point.
    pub fn occlusion_patch(
        &self,
        at: Gen3FlareFrame<'_>,
        pixels: &dyn Fn([f32; 3], [f32; 2]) -> f32,
    ) -> Option<FlareSprite> {
        let Gen3FlareFrame {
            light,
            values,
            bones,
            view,
            time,
        } = at;
        let flare = &*self.flare;
        let (scale, _) = self.scale_and_tint(light, values, time);
        if !flare.tests_occlusion || scale <= 0.0 {
            return None;
        }
        let (position, forward) = self.posed(bones);
        let offset = match flare.occlusion_offset_direction {
            OcclusionOffset::TowardViewer => {
                unit_by_reciprocal(std::array::from_fn(|axis| view.eye[axis] - position[axis]))
            }
            OcclusionOffset::MarkerForward => forward,
            OcclusionOffset::None => [0.0; 3],
        };
        let radius = if flare.curves.is_none() {
            // Halo 3's `lens_flare_render_occlusion` (halo3.dll
            // 0x1806AFC60) runs the drawn flare's parameters at an opacity
            // of 1, so the patch is the drawn radius (distance included),
            // and a flare faded, cut off or behind the eye tests none.
            let fraction = transition_function_evaluate(flare.falloff, 1.0);
            let drawn = self.parameters(scale, position, forward, view, time, fraction)?;
            let mut radius = drawn.radius;
            if flare.radius_by_occlusion {
                radius *= ((1.0 + fraction) * 0.5).clamp(0.0, 1.0);
            }
            if drawn.brightness <= 0.0 || radius <= 0.0 {
                return None;
            }
            radius
        } else {
            self.radius(scale)
        };
        let across = pixels(
            position,
            [radius * flare.aspect[0], radius * flare.aspect[1]],
        );
        let radius = radius * flare.inner.share(across);
        Some(FlareSprite {
            center: std::array::from_fn(|axis| {
                position[axis] + offset[axis] * flare.occlusion_offset
            }),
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

    /// `lens_flare_evaluate_parameters` and the screen-facing half of
    /// `lens_flare_render_internal`. Only reflection 0 ever draws. `light` is
    /// its light's `state`, for a light's own flare.
    pub fn sprite(
        &self,
        at: Gen3FlareFrame<'_>,
        occlusion: f32,
        image: usize,
    ) -> Option<FlareSprite> {
        let Gen3FlareFrame {
            light,
            values,
            bones,
            view,
            time,
        } = at;
        let flare = &*self.flare;
        let (scale, tint) = self.scale_and_tint(light, values, time);
        if scale <= 0.0 || occlusion <= 0.0 {
            return None;
        }
        let (position, forward) = self.posed(bones);
        let fraction = occlusion_fraction(flare.falloff, flare.tests_occlusion, occlusion);
        let FlareParameters {
            to_flare,
            brightness,
            mut radius,
            age,
        } = self.parameters(scale, position, forward, view, time, fraction)?;
        if flare.radius_by_occlusion {
            radius *= if flare.curves.is_none() {
                // Halo 3 scales by the transitioned fraction in
                // `lens_flare_evaluate_parameters`, then the screen-facing
                // pass by the fraction once more (Ares
                // `render_lens_flares.cpp` 441-446).
                ((1.0 + fraction) * 0.5).clamp(0.0, 1.0) * fraction
            } else {
                ((1.0 + occlusion) * 0.5).clamp(0.0, 1.0)
            };
        }
        if brightness <= 0.0 || radius <= 0.0 {
            return None;
        }
        let spin = |function: &Option<Arc<TagFunction>>, input: f32| {
            function.as_ref().map_or(0.0, |function| {
                std::f32::consts::PI * function.evaluate(input, 0.0)
            })
        };
        let mut rotation = flare.rotation_offset
            + corona_rotation(
                flare.rotation_function,
                flare.rotation_scale,
                position,
                forward,
                view,
            )
            + spin(&flare.time_rotation, time)
            + spin(&flare.age_rotation, age);
        if flare.rotates_from_center {
            let left = view.right.map(|axis| -axis);
            rotation += dot(to_flare, view.forward).atan2(dot(to_flare, left));
        }
        let mut color = flare.color;
        if !flare.ignores_external_color {
            (0..3).for_each(|channel| color[channel] *= tint[channel]);
        }
        let curves = [(&flare.time_color, time), (&flare.age_color, age)];
        let object_attached = self.object_attached();
        for (curve, input) in curves {
            if let Some(curve) = curve {
                let tint = curve.at(input, object_attached, values);
                (0..3).for_each(|channel| color[channel] *= tint[channel]);
            }
        }
        Some(FlareSprite {
            center: position,
            extent: [radius * flare.aspect[0], radius * flare.aspect[1]],
            rotation,
            color,
            // `lens_flare.hlsl` lights itself by `ILLUM_EXPOSURE`.
            alpha: brightness * H3_RENDER_EXPOSURE,
            image,
            highlight: None,
            tint: Some([flare.modulation, flare.tint_power]),
            depth_tested: false,
        })
    }
}

attached!(Gen3FlareAt);

