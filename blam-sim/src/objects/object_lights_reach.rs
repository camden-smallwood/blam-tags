//! Reach's lights on objects: the `light`s and `cheap_light`s an object
//! attaches. A light's `light method` decides how it draws: screen space, a
//! pass of its own over the lit frame (`c_lights_view::render`), or inline, the
//! `simple_lights` the static pass reads. Cheap lights draw in screen space.

use std::sync::Arc;

use blam_tags::{TagFile, TagFunction};

use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::has_flag_labelled;
use crate::math::function_definitions::NamedFunction;
use crate::math::function_definitions::tag_function_at;
use crate::render::render_view::posed_on;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_functions::live::{EffectRuns, NamedFunctions, Shown};
use crate::objects::object_functions::object_value;
use crate::render::render_lens_flares::{FLARE_OFF, LiveFlare};
use crate::objects::light_definitions::SHADOWS_AND_GELS;
use crate::objects::light_locations::LightSearch;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_attachments::attached;
use crate::objects::object_attachments::AttachedLightReaders;
use crate::objects::object_attachments::ObjectAttachment;
use crate::objects::object_attachments::Placement;
use crate::objects::object_attachments::read_attached_lights;
use crate::objects::object_definitions::Halo3ObjectModel;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::unit_unless_under_micro;
use blam_tags::math::matrix_math::compose;
use blam_tags::math::real_math::unit_or_unchanged as normalize;
use crate::objects::object_types::object_type_from_group_tag;
use crate::objects::lights::OBJECT_FUNCTION_TIME;
use crate::objects::object_placement::{LevelObjects, ObjectType};
use crate::scenario::scenario_zone_state::Level;
use blam_tags::math::real_math::distance_squared;

/// `light_update_state`'s range when no function names one.
pub const DEFAULT_RANGE: f32 = 0.5;
pub const SMALLEST: f32 = 1e-4;

/// `default.performance_throttles`' `max gpu dynamic lights`, the inline
/// lights `build_simple_light_draw_list` takes; `simple_lights` holds 8.
pub const MOST_INLINE_LIGHTS: usize = 6;
pub const SIMPLE_LIGHT_ROWS: usize = 8;

/// How a `light` draws: its `light method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachLightMethod {
    Screenspace,
    Inline,
    /// Shadow-mapped, re-rendering what it lights. No attached object light
    /// in the kit uses it, and it is not drawn.
    Rerender,
}

/// A `light` as the game has it after `light_definition_version_update` and
/// `light_postprocess` (tool 0x141787D10): the kit's tags are not
/// postprocessed, and still hold degrees.
#[derive(Debug, Clone)]
pub struct ReachLightTag {
    pub method: ReachLightMethod,
    pub first_person_only: bool,
    pub specular: bool,
    pub frustum: bool,
    pub end: f32,
    pub start: f32,
    pub near_width: f32,
    pub height_scale: f32,
    /// Radians.
    pub field_of_view: f32,
    pub hotspot: f32,
    pub falloff_speed: f32,
    pub near_fading: f32,
    pub color: NamedFunction,
    pub intensity: NamedFunction,
    /// Version 2 and before: the intensity rescaled by `1 / distance diffusion`.
    pub intensity_scale: f32,
    /// `destroy light after` (offset 148): an effect's light lives this long,
    /// its functions reading its age over it (`light_new_unattached` sets
    /// datum flag 0x10 for it above 0); 0 lives on, reading seconds.
    pub destroy_after: f32,
    /// `Lens Flare` (offset 156; the game tests its datum at 168), the
    /// flare `light_submit_lens_flares` hangs on the light.
    pub lens_flare: Option<String>,
    /// `near priority` and `far priority` option indices (offsets 152 and
    /// 153, `light_prepare_for_window`'s tables).
    pub priority: (usize, usize),
    pub never_priority_cull: bool,
}

pub fn read_light_tag(reader: &TagLoader, path: &str) -> Option<ReachLightTag> {
    let tag = reader.load(path, "light", *b"ligh").ok()?;
    let root = tag.root();
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let version = root.read_int_any("version").unwrap_or(4);
    let flagged = |wanted: &str| has_flag(root, "flags", wanted);
    let option = |name: &str| root.field(name).and_then(|f| f.enum_index()).map_or(0, |i| i.max(0) as usize);
    let mut method = match root.read_enum_option("light method").as_deref() {
        Some("Inline") => ReachLightMethod::Inline,
        Some("Re-render") => ReachLightMethod::Rerender,
        _ => ReachLightMethod::Screenspace,
    };
    let end = real("attenuation end distance");
    let mut start = real("attenuation start distance");
    let mut field_of_view = real("frustum field of view");
    let mut hotspot = real("angular hotspot");
    let mut falloff_speed = real("angular falloff speed");
    // `light_definition_version_update`: version 0's first flag picks the
    // method, which it then clears; nothing below reads that flag.
    if version == 0 {
        method = if has_flag_labelled(root, "flags", &SHADOWS_AND_GELS) {
            ReachLightMethod::Rerender
        } else {
            ReachLightMethod::Inline
        };
    }
    if version <= 2 {
        start = end / 3.0;
        hotspot = field_of_view.min(30.0);
    }
    if version <= 3 && falloff_speed <= 0.0 {
        falloff_speed = 5.0;
    }
    // `light_postprocess`: degrees to radians, the cone clamped.
    field_of_view = field_of_view.clamp(0.0, 160.0).to_radians();
    hotspot = hotspot.to_radians();
    let height_scale = match real("frustum height scale") {
        0.0 => 1.0,
        scale => scale,
    };
    let color = NamedFunction::read(root, "color")?;
    let intensity = NamedFunction::read(root, "intensity")?;
    // The old intensity scaled by `distance diffusion`, 10 when unset.
    let diffusion = real("distance diffusion");
    let intensity_scale = match (version <= 2, diffusion <= SMALLEST) {
        (false, _) => 1.0,
        (true, true) => 0.1,
        (true, false) => 1.0 / diffusion,
    };
    Some(ReachLightTag {
        method,
        first_person_only: flagged("render first person only"),
        specular: flagged("screenspace specular lighting"),
        frustum: root
            .field("type")
            .is_some_and(|kind| kind.enum_is("frustum")),
        end,
        start,
        near_width: real("frustum near width"),
        height_scale,
        field_of_view,
        hotspot,
        falloff_speed,
        near_fading: real("near fading distance"),
        color,
        intensity,
        intensity_scale,
        destroy_after: real("destroy light after"),
        lens_flare: root.read_tag_ref_path("Lens Flare").filter(|path| !path.is_empty()),
        priority: (option("near priority"), option("far priority")),
        never_priority_cull: flagged("never priority cull"),
    })
}

/// A `light` at a marker of the object it is attached to.
#[derive(Debug, Clone)]
pub struct ReachLight {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub only_under: Option<(String, String)>,
    /// The attachment's marker name (none for an effect's light), whose
    /// first marker its flare sits at ([`reach_object_light_flares`]).
    pub marker: String,
    /// The attachment's `primary scale`, which scales the intensity and,
    /// while off, leaves the light dark. `force always on` only keeps the
    /// datum alive meanwhile (see `lit`), so it is not kept.
    pub scale_by: String,
    pub change_color: Option<usize>,
    pub tag: Arc<ReachLightTag>,
}

/// A `cheap_light` at a marker.
#[derive(Debug, Clone)]
pub struct CheapLight {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    pub secondary_by: String,
    pub change_color: Option<usize>,
    pub color: Arc<TagFunction>,
    pub intensity: Arc<TagFunction>,
    pub radius: Arc<TagFunction>,
    pub falloff: f32,
    /// `closeup fading distance`, which an effect's cheap light fades by
    /// (RH-FX; reach_tag_test 0x140372B60, offset 112).
    pub near_fading: f32,
}

/// A light as one frame draws it, in screen space or inline.
#[derive(Debug, Clone, PartialEq)]
pub struct ReachLitLight {
    pub method: ReachLightMethod,
    pub specular: bool,
    pub frustum: bool,
    /// The volume's origin: the light, or a frustum's apex behind it.
    pub origin: [f32; 3],
    /// The light itself, which inline lights take.
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// The datum's colour, intensity in.
    pub color: [f32; 3],
    /// `light_colour_falloff_power.w`: the cone's falloff power.
    pub falloff_power: f32,
    /// `light_attenuation`: where it ends, from its origin; `1 / (end -
    /// start)`; the cone's cosine cutoff; and the cone's falloff ratio.
    pub attenuation: [f32; 4],
    /// `light_rotation`'s three rows.
    pub rotation: [[f32; 3]; 3],
    /// For an inline light: `end`, `start`.
    pub range: [f32; 2],
    /// Exposure the screen-space pass folds into the colour, at the frame's
    /// stops: tag lights take `g_exposure.r`, cheap lights the exposure whole.
    pub cheap: bool,
    /// `near fading distance`.
    pub near_fading: f32,
    /// [`ReachLight::listed_priority`]; none for a cheap light, which has no
    /// priority.
    pub priority: Option<(f32, f32)>,
}

/// `light_attenuation`'s cone terms: the cosine cutoff, and the falloff ratio.
/// A sphere's cutoff of -2 leaves every direction full.
pub fn cone(frustum: bool, field_of_view: f32, hotspot: f32) -> [f32; 2] {
    if !frustum {
        return [-2.0, 1.0];
    }
    let cutoff = (field_of_view * 0.5).cos();
    let spread = (hotspot * 0.5).cos() - cutoff;
    [
        cutoff,
        if spread >= SMALLEST {
            1.0 / spread
        } else {
            1.0
        },
    ]
}

impl ReachLight {
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        let tag = &self.tag;
        [
            &tag.color.input,
            &tag.color.range,
            &tag.intensity.input,
            &tag.intensity.range,
            &self.scale_by,
        ]
        .into_iter()
        .map(String::as_str)
    }

    /// What turns it on, whose onset its age counts from.
    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Whether it changes with no one touching the object: an intensity that
    /// runs on the light's age. An unnamed colour input on an attached light
    /// reads 1.0 (`object_get_function_value`'s fallback), so it never does.
    pub fn animates(&self) -> bool {
        self.tag.intensity.input.is_empty() && self.tag.intensity.function.as_constant().is_none()
    }

    /// `light_update_state` for an attached light this frame, or none while
    /// it does not exist or gives no light. `age` is seconds since it came on.
    pub fn lit(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        age: f32,
    ) -> Option<ReachLitLight> {
        if self.tag.method == ReachLightMethod::Rerender {
            return None;
        }
        let color = self.datum_color(values, change_colors, age)?;
        self.shine(color, bones)
    }

    /// The colour `light_update_state` leaves in the datum (offset 180,
    /// intensity, change colour and attachment scale in) at `age`, whatever
    /// its method; none while its scale is off.
    pub fn datum_color(&self, values: Option<&FunctionValues>, change_colors: &[[f32; 3]; 4], age: f32) -> Option<[f32; 3]> {
        let tag = &*self.tag;
        // While its scale is off a light gives none, `force always on` or
        // not. `attachments_update` (X360 0x82B64898) creates the light while
        // the flag is set or the scale answers, and deletes an unforced one
        // when the scale stops answering. A forced one lives on, but
        // `light_update_state` (0x82B75170) multiplies its intensity by the
        // scale (datum dword 21, `light_new_attached` 0x82B73078) every
        // update, and `light_update_active_status` (0x82B756B0) leaves an
        // attached light (datum flag 0) whose colour is 0 inactive.
        let scale = object_value(values, &self.scale_by);
        if !self.scale_by.is_empty() && scale <= 0.0 {
            return None;
        }
        let range = |name: &str| {
            if name.is_empty() {
                DEFAULT_RANGE
            } else {
                object_value(values, name)
            }
        };
        // `light_update_state` (X360 0x82B75170) reads an attached light's
        // colour input through `object_get_function_value`, which gives 1.0
        // for an unnamed one; only the intensity runs on the light's age.
        let color = tag
            .color
            .function
            .evaluate_color(object_value(values, &tag.color.input), range(&tag.color.range));
        let input = |name: &str| {
            if name.is_empty() {
                age
            } else {
                object_value(values, name)
            }
        };
        let mut intensity = tag
            .intensity
            .function
            .evaluate(input(&tag.intensity.input), range(&tag.intensity.range))
            * tag.intensity_scale;
        let mut tint = [1.0; 3];
        if let Some(channel) = self.change_color {
            tint = change_colors.get(channel).copied().unwrap_or([1.0; 3]);
        }
        // `light_update_state` scales the intensity of every light on a live
        // object by its attachment's scale, whether or not it takes a change
        // colour; the tint is a separate step before it.
        if !self.scale_by.is_empty() {
            intensity *= scale;
        }
        Some(
            [
                color.red * tint[0],
                color.green * tint[1],
                color.blue * tint[2],
            ]
            .map(|channel| channel * intensity),
        )
    }

    /// An effect part's light (REACH-FX-AUDIT): `event_generate_part`'s
    /// `ligh` case (the 360's 0x82EB4FB8) makes it with
    /// `light_new_unattached` (0x82B73578) at the part's place, its forward
    /// and up the part's.
    pub fn effect_light(reader: &TagLoader, path: &str, place: &MarkerFrame) -> Option<Self> {
        let tag = read_light_tag(reader, path)?;
        Some(Self {
            object: 0,
            node: 0,
            position: place.position,
            forward: place.axes[0],
            up: place.axes[2],
            only_under: None,
            marker: String::new(),
            scale_by: String::new(),
            change_color: None,
            tag: Arc::new(tag),
        })
    }

    /// `destroy light after`, 0 for none.
    pub fn destroy_after(&self) -> f32 {
        self.tag.destroy_after
    }

    /// Whether only a first-person view draws it.
    pub fn first_person_only(&self) -> bool {
        self.tag.first_person_only
    }

    /// `light_update_state` (the 360's 0x82B75170) for an effect's light
    /// `age` seconds after it was made: an input it does not name reads its
    /// age over `destroy light after` where that is above 0 (datum flag
    /// 0x10), else its age in seconds, colour and intensity alike; one it
    /// names reads its object's function (`values`); a range it does not
    /// name reads 0.5. No change colour: no scale multiplies it (that step
    /// is the change colour's). `light_expired` (0x82B75AB0): none once its
    /// age passes `destroy light after`.
    pub fn lit_effect(&self, values: Option<&FunctionValues>, age: f32) -> Option<ReachLitLight> {
        let tag = &*self.tag;
        if tag.method == ReachLightMethod::Rerender {
            return None;
        }
        if tag.destroy_after > 0.0 && age > tag.destroy_after {
            return None;
        }
        let clock = if tag.destroy_after > 0.0 { age / tag.destroy_after.max(SMALLEST) } else { age };
        let read = |name: &str, unnamed: f32| if name.is_empty() { unnamed } else { object_value(values, name) };
        let color = tag.color.function.evaluate_color(read(&tag.color.input, clock), read(&tag.color.range, DEFAULT_RANGE));
        let intensity = tag.intensity.function.evaluate(read(&tag.intensity.input, clock), read(&tag.intensity.range, DEFAULT_RANGE)) * tag.intensity_scale;
        self.shine([color.red, color.green, color.blue].map(|channel| channel * intensity), None)
    }

    /// The light of `color` (intensity in) at its place, as a frame draws
    /// it; none where `light_theoretically_produces_light` says it gives none.
    pub fn shine(&self, color: [f32; 3], bones: Option<&[[f32; 4]]>) -> Option<ReachLitLight> {
        let tag = &*self.tag;
        // `light_theoretically_produces_light`.
        if color.iter().all(|channel| *channel <= 0.01) || tag.end <= SMALLEST {
            return None;
        }
        // The node's rows carry its scale; the light's packed forward and up
        // are unit vectors the game renormalises on decode.
        let (position, forward) = posed_on(self.node, self.position, self.forward, bones);
        let forward = unit_unless_under_micro(forward);
        let (_, up) = posed_on(self.node, self.position, self.up, bones);
        let (left, up) = light_axes(forward, unit_unless_under_micro(up));
        let [cutoff, ratio] = cone(tag.frustum, tag.field_of_view, tag.hotspot);
        // A frustum's apex sits behind it, and its rotation rows divide by
        // the angle's tangent. The game takes the tangent of the raw angle
        // (MCC 0x14082DE80); holding the angle off 0 and a half turn here is
        // a guard of ours, which differs only where the game's would run to
        // infinity.
        let wide = tag
            .field_of_view
            .clamp(0.005_555_6, std::f32::consts::PI - 0.005_555_6);
        let behind = if tag.frustum {
            (tag.near_width.max(SMALLEST) / (wide * 0.5).tan()) * 0.5
        } else {
            0.0
        };
        let origin = std::array::from_fn(|axis| position[axis] - forward[axis] * behind);
        let rotation = if tag.frustum {
            let cot = 1.0 / (wide * 0.5).tan();
            let row = |side: [f32; 3], by: f32| {
                std::array::from_fn(|axis| 0.5 * (forward[axis] - side[axis] * by))
            };
            [row(up, cot / tag.height_scale), row(left, cot), forward]
        } else {
            [up, left, forward]
        };
        Some(ReachLitLight {
            method: tag.method,
            specular: tag.specular,
            frustum: tag.frustum,
            origin,
            position,
            forward,
            color,
            falloff_power: tag.falloff_speed,
            attenuation: [
                tag.end + behind,
                1.0 / (tag.end - tag.start).max(SMALLEST),
                cutoff,
                ratio,
            ],
            rotation,
            range: [tag.end, tag.start],
            cheap: false,
            near_fading: tag.near_fading,
            priority: self.listed_priority(),
        })
    }
}

impl CheapLight {
    /// The light at `position` in the world, on no node (an effect part's,
    /// at its location's marker).
    pub fn placed_at(&self, position: [f32; 3]) -> Self {
        Self { node: 0, position, ..self.clone() }
    }

    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        [&self.scale_by, &self.secondary_by]
            .into_iter()
            .map(String::as_str)
    }

    pub fn animates(&self) -> bool {
        [&self.color, &self.intensity, &self.radius]
            .iter()
            .any(|function| function.as_constant().is_none())
    }

    /// `render_object_attachments`' cheap light this frame. Its functions run
    /// on render time, not the object's; the attachment's scale only decides
    /// whether it draws.
    pub fn lit(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        time: f32,
    ) -> Option<ReachLitLight> {
        let scale = object_value(values, &self.scale_by) * object_value(values, &self.secondary_by);
        if scale <= 0.0 {
            return None;
        }
        let color = self.color.evaluate_color(time, 1.0);
        let intensity = self.intensity.evaluate(time, 1.0);
        let radius = self.radius.evaluate(time, 1.0);
        let tint = self
            .change_color
            .and_then(|channel| change_colors.get(channel))
            .copied()
            .unwrap_or([1.0; 3]);
        let color = [
            color.red * tint[0],
            color.green * tint[1],
            color.blue * tint[2],
        ]
        .map(|channel| channel * intensity);
        // `add_cheap_screenspace_light_to_draw_list`.
        if color.iter().all(|channel| *channel <= 0.0) || radius <= SMALLEST {
            return None;
        }
        let (position, _) = posed_on(self.node, self.position, [1.0, 0.0, 0.0], bones);
        let wide = radius * self.falloff;
        let ratio = if wide >= SMALLEST { 1.0 / wide } else { 0.0 };
        Some(ReachLitLight {
            method: ReachLightMethod::Screenspace,
            specular: false,
            frustum: false,
            origin: position,
            position,
            forward: [1.0, 0.0, 0.0],
            color,
            falloff_power: 5.0,
            attenuation: [radius, ratio, -2.0, 1.0],
            rotation: [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            range: [radius, 0.0],
            cheap: true,
            near_fading: 0.0,
            priority: None,
        })
    }
}

impl ReachLitLight {
    /// `add_simple_light_callback`'s five rows of `simple_lights`: no apex
    /// offset, and the colour unexposed, as the static pass exposes itself.
    pub fn simple_light_rows(&self) -> [[f32; 4]; 5] {
        let [end, start] = self.range;
        let end = if end <= 0.0 { 5.0 } else { end };
        let [_, _, cutoff, ratio] = self.attenuation;
        let [x, y, z] = self.position;
        let [i, j, k] = self.forward;
        let [r, g, b] = self.color;
        [
            [x, y, z, 0.0],
            [-i, -j, -k, 0.0],
            [r, g, b, 0.0],
            [cutoff, ratio, self.falloff_power, 0.0],
            [end * end, end, 1.0 / (end - start).max(SMALLEST), 0.0],
        ]
    }
}

/// An object's attached `light`s and `cheap_light`s, at every marker of each
/// name (`light_new_attached`), first-person-only lights left out of a third
/// person view.
pub fn read_reach_lights(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> (Vec<ReachLight>, Vec<CheapLight>) {
    read_attached_lights(
        object,
        markers,
        &frame,
        AttachedLightReaders {
            read_light: |path: &str| read_light_tag(reader, path),
            first_person_only: |tag: &ReachLightTag| tag.first_person_only,
            read_cheap: |path: &str| read_cheap_light(reader, path),
            place_light: |attachment: &ObjectAttachment, placement: Placement, tag: &Arc<ReachLightTag>| {
                let Placement { place, node, only_under } = placement;
                ReachLight {
                    object: owner,
                    node,
                    position: place.position,
                    forward: place.axes[0],
                    up: place.axes[2],
                    only_under,
                    marker: attachment.marker.clone(),
                    scale_by: attachment.scale_by.clone(),
                    change_color: attachment.change_color,
                    tag: Arc::clone(tag),
                }
            },
            place_cheap: |attachment: &ObjectAttachment, placement: Placement, read: &CheapLight| {
                let Placement { place, node, only_under } = placement;
                CheapLight {
                    object: owner,
                    node,
                    position: place.position,
                    only_under,
                    scale_by: attachment.scale_by.clone(),
                    secondary_by: attachment.secondary_by.clone(),
                    change_color: attachment.change_color,
                    ..read.clone()
                }
            },
        },
    )
}

pub fn read_cheap_light(reader: &TagLoader, path: &str) -> Option<CheapLight> {
    let tag = reader.load(path, "cheap_light", *b"gldf").ok()?;
    let root = tag.root();
    let function = |name: &str| {
        root.descend(name)
            .and_then(|holder| tag_function_at(&holder, "Mapping"))
            .map(Arc::new)
    };
    Some(CheapLight {
        object: 0,
        node: 0,
        position: [0.0; 3],
        only_under: None,
        scale_by: String::new(),
        secondary_by: String::new(),
        change_color: None,
        color: function("color")?,
        intensity: function("intensity")?,
        radius: function("radius")?,
        // `cheap_light_postprocess` clamps it.
        falloff: root.read_real("falloff").unwrap_or(0.0).clamp(0.0, 1.0),
        near_fading: root.read_real("closeup fading distance").unwrap_or(0.0).max(0.0),
    })
}

/// `build_simple_light_draw_list`: the inline lights the static pass reads,
/// as many as the throttles allow.
pub fn inline_rows(lit: &[ReachLitLight]) -> Vec<[[f32; 4]; 5]> {
    lit.iter()
        .filter(|light| light.method == ReachLightMethod::Inline)
        .take(MOST_INLINE_LIGHTS.min(SIMPLE_LIGHT_ROWS))
        .map(ReachLitLight::simple_light_rows)
        .collect()
}

attached!(ReachLight, CheapLight);

/// The light's left and up square to its forward, as
/// `render_screenspace_light` (Reach X360 0x826A1270) builds its matrix
/// through `real_vector3d_build_axes_from_vectors` (0x82D57860): left is
/// `up × forward`, and up is made square again as `forward × left`.
/// `render_screenspace_light_internal` (0x826A06E8) fills `light_rotation`
/// from them. An up along the forward falls back on world up, or on world
/// forward for a light facing straight up or down.
pub fn light_axes(forward: [f32; 3], up: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let tiny = |a: [f32; 3]| a.iter().map(|axis| axis * axis).sum::<f32>() < 1e-12;
    let mut left = cross(up, forward);
    if tiny(left) {
        let world = if forward[0] == 0.0 && forward[1] == 0.0 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        left = cross(world, forward);
    }
    let left = unit_unless_under_micro(left);
    let up = unit_unless_under_micro(cross(forward, left));
    (left, up)
}

// ---------------------------------------------------- a level's attached lights
//
// The `light`s a Reach level's objects attach, which the level draws as
// screen-space lights beside the `stli` ones.
//
// `attachments_new` (the 360's 0x82B64148) gives every created object its
// attached lights, one per marker of the attachment's name
// (`light_new_attached`), and `attachments_update` (0x82B64898, run at
// once) keeps a light while its attachment is `force always on`, its
// `primary scale` is unset, or `object_get_function_value` answers for the
// scale, deleting the rest. `light_update_state` (0x82B75170) then scales
// the intensity by the scale's value, and `light_update_active_status`
// (0x82B756B0) leaves a light of colour 0 inactive, and one on a weapon
// with no parent inactive unless its tag is `always on for weapon`. So a
// light shines exactly while its scale is on: the warthog's headlights and
// dashboard (`driver_seat_power`, unpowered with nobody in the seat) stay
// dark. It is read again every update (Reach Sapien 0x1410A3770), so a
// light whose functions move changes with them (`Shown`).
//
// Each light is `ReachLight::lit` at its marker in the world: the
// renderer makes it a screen-space light (the volume's origin, the light's
// axes, its colour, intensity and scale in, attenuation and cone, a
// frustum's half-angle tangent and height scale read back from its
// rotation rows).
//
// Cheap lights (RH-FX): those an object attaches, shining while their
// scale is on, and those its started effects' `gldf` parts place
// (`effect_cheap_lights`, reach_tag_test 0x140372B60), each a sphere
// whose colour is exposed whole (`cheap_exposure_ratio`), an effect's
// fading out near the eye by its `closeup fading distance`. Their functions
// and events run on from the still's moment.
//
// Markers (`internal_object_get_markers_by_string_id`, 0x82B45B00): every
// marker of the name the object's regions draw (at most
// `MOST_MARKERS`); none of the name gives the root node only for an
// empty name or `root`, and nothing for any other name (Halo 3's falls
// back to the root node for any name; Reach's returns no marker). Halo 4's
// rule is the same.
//
// Not drawn: `Inline` lights (the static pass's `simple_lights`, which
// the level fills from `stli` alone), `Re-render` lights (no kit object at
// rest has one), and lights on a model variant's child whose definition
// attaches none of its own.

/// One light an object's attachments or started effects shine with
/// ([`reach_attached_lights`]).
#[derive(Debug, Clone, PartialEq)]
pub enum AttachedLit {
    /// A cheap light the object attaches, or one its started effects' `gldf`
    /// parts place, fading out within `near_fading` of the eye (an effect's
    /// `closeup fading distance`; 0 for an attached one).
    Cheap { lit: Shown<ReachLitLight>, near_fading: f32 },
    /// A light a started effect's `ligh` part makes, with its marker's up;
    /// `Inline` ones join the level's inline list.
    EffectPart { lit: Shown<ReachLitLight>, up: [f32; 3] },
    /// A light the object attaches that shines in screen space
    /// ([`draws_in_screen_space`]), with the up of the marker it hangs on.
    Attached { lit: Shown<ReachLitLight>, up: [f32; 3] },
}

/// Whether a lit light draws as a screen-space light: a tag light whose
/// method is `Screenspace` (a cheap light draws as its own sphere).
pub fn draws_in_screen_space(lit: &ReachLitLight) -> bool {
    lit.method == ReachLightMethod::Screenspace && !lit.cheap
}

/// `light_new_attached`'s marker buffer: at most 8 markers of a name.
pub const MOST_MARKERS: usize = 8;

/// What [`reach_attached_lights`] made, and what it left out.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AttachedLightCounts {
    /// Objects read (with a definition).
    pub objects: usize,
    /// Lights placed (one per marker).
    pub placed: usize,
    /// Lights left dark: a scale off, no colour, a loose weapon's.
    pub dark: usize,
    /// Lights that draw otherwise (inline, re-render).
    pub other_methods: usize,
    /// The `primary scale` of each light that shines, and of each left
    /// dark, in order (what the tests read).
    pub lit_scales: Vec<String>,
    pub dark_scales: Vec<String>,
    /// Cheap lights the objects attach that shine at rest, and those their
    /// started effects' `gldf` parts place (RH-FX).
    pub cheap: usize,
    pub effect_cheap: usize,
    /// Lights its started effects' `ligh` parts make that shine at rest
    /// (REACH-FX-AUDIT).
    pub effect_lights: usize,
}

impl AttachedLightCounts {
    /// One line for the compose's notes.
    pub fn summary(&self) -> String {
        format!(
            "{} objects, {} placed, {} shine, {} dark, {} drawn otherwise; cheap lights: {} attached, {} of effects",
            self.objects,
            self.placed,
            self.lit_scales.len(),
            self.dark,
            self.other_methods,
            self.cheap,
            self.effect_cheap
        )
    }

    pub fn shine(&mut self, scale: &str) {
        self.lit_scales.push(scale.to_owned());
    }

    pub fn darken(&mut self, scale: &str) {
        self.dark += 1;
        self.dark_scales.push(scale.to_owned());
    }
}

/// The world frames of `name`'s markers on object `index` (module doc):
/// each marker of the group whose region draws its permutation, at most
/// [`MOST_MARKERS`]; with none, the root node for an empty name or `root`,
/// else nothing. An object with no model has only its root.
pub fn world_markers(objects: &LevelObjects, index: usize, name: &str) -> Vec<RenderModelPreviewMarker> {
    world_markers_up_to(objects, index, name, MOST_MARKERS)
}

/// [`world_markers`] with room for `most` markers: each caller of the
/// engine's lookup brings its own buffer.
pub fn world_markers_up_to(objects: &LevelObjects, index: usize, name: &str, most: usize) -> Vec<RenderModelPreviewMarker> {
    let Some(object) = objects.objects.get(index) else { return Vec::new() };
    let model = object.model.and_then(|m| objects.models.get(m as usize));
    placed_markers(model, &object.permutations, &object.transform, name, most)
}

/// [`world_markers_up_to`] for a model placed by `transform` that is not one
/// of the level's objects (a sky's).
pub fn placed_markers(model: Option<&Halo3ObjectModel>, permutations: &[Option<u16>], transform: &[f32; 12], name: &str, most: usize) -> Vec<RenderModelPreviewMarker> {
    let mut frames: Vec<[f32; 12]> = model
        .map(|model| model.drawn_markers(name, permutations).take(most).map(|m| compose(transform, &m.frame)).collect())
        .unwrap_or_default();
    if frames.is_empty() && (name.is_empty() || name.eq_ignore_ascii_case("root")) {
        frames.push(*transform);
    }
    frames.into_iter().map(|frame| world_marker(name, &frame)).collect()
}

/// A world frame as a preview marker named `name` (axes unit length).
fn world_marker(name: &str, frame: &[f32; 12]) -> RenderModelPreviewMarker {
    let axis = |c: usize| normalize([frame[c * 3], frame[c * 3 + 1], frame[c * 3 + 2]]);
    RenderModelPreviewMarker {
        name: name.to_owned(),
        node_index: 0,
        position: [frame[9], frame[10], frame[11]],
        axes: [axis(0), axis(1), axis(2)],
        scale: 1.0,
        only_under: None,
    }
}

/// A world marker as the attach readers' frame: already in the world.
pub fn world_frame(marker: &RenderModelPreviewMarker) -> (MarkerFrame, usize) {
    (MarkerFrame { axes: marker.axes, position: marker.position, node: 0, bind: None }, 0)
}

/// Every marker object `index`'s attachments name, in the world: the
/// attachment readers' marker list.
pub fn attachment_markers(objects: &LevelObjects, index: usize, tag: &blam_tags::TagFile) -> Vec<RenderModelPreviewMarker> {
    let mut names: Vec<String> = Vec::new();
    for (_, _, attachment) in crate::objects::object_attachments::attachment_refs(tag) {
        let marker = crate::effects::effects::marker_name(attachment, "marker");
        let marker = if marker.is_empty() { "root".to_owned() } else { marker };
        if !names.iter().any(|known| known.eq_ignore_ascii_case(&marker)) {
            names.push(marker);
        }
    }
    names.iter().flat_map(|name| world_markers(objects, index, name)).collect()
}

/// [`attachment_markers`] and every marker the locations of the effects
/// object `index` attaches name, in the world: what its effects' parts
/// resolve their locations among (`effect_build_locations`). An effect
/// scenery's fire names its location `marker`, which no attachment does.
pub fn effect_markers(objects: &LevelObjects, index: usize, tag: &blam_tags::TagFile, reader: &TagLoader) -> Vec<RenderModelPreviewMarker> {
    let mut markers = attachment_markers(objects, index, tag);
    let mut names: Vec<String> = Vec::new();
    crate::effects::effects::for_each_attached_effect(reader, tag, |open| {
        for location in &open.locations {
            let name = crate::effects::effects::marker_name(*location, "marker name");
            if !name.is_empty() && !names.iter().any(|known| known.eq_ignore_ascii_case(&name)) {
                names.push(name);
            }
        }
    });
    for name in names {
        if !markers.iter().any(|known| known.name.eq_ignore_ascii_case(&name)) {
            markers.extend(world_markers(objects, index, &name));
        }
    }
    markers
}

/// Every attached light of `objects` that shines as the level plays (the
/// section's doc), in the order the level lists them, with what was placed
/// and what a still leaves dark. An effect part's light may be `Inline`
/// (REACH-FX-AUDIT), for the
/// level's inline (`simple_lights`) list. `level` (its collision and active
/// BSPs) moves a light part marked `offset origin away from geometry` off
/// the geometry ([`level_unobstructed_point`](crate::physics::collisions::level_unobstructed_point));
/// none leaves it where it is. Each light comes with the object it goes
/// with (its index in [`LevelObjects::objects`]).
pub fn reach_attached_lights(objects: &LevelObjects, reader: &TagLoader, level: Option<&Level>) -> (Vec<(u32, AttachedLit)>, AttachedLightCounts) {
    let mut counts = AttachedLightCounts::default();
    let mut out = Vec::new();
    for (index, object) in objects.objects.iter().enumerate() {
        let owner = index as u32;
        let Some(ObjectLights { tag, markers, lights, cheap }) = object_lights(objects, reader, index) else { continue };
        counts.objects += 1;
        // RH-FX: the cheap lights it attaches (`render_object_attachments`'
        // `gldf`, shining while their scale is on), and those its started
        // effects' `gldf` parts place.
        for light in &cheap {
            if let Some(lit) = cheap_light_shown(light, object.change_colors, NamedFunctions::of(objects, index, light.inputs())) {
                counts.cheap += usize::from(lit.in_a_still());
                out.push((owner, AttachedLit::Cheap { lit, near_fading: 0.0 }));
            }
        }
        for (lit, near_fading) in effect_cheap_lights(objects, index, &tag, reader) {
            counts.effect_cheap += usize::from(lit.in_a_still());
            out.push((owner, AttachedLit::Cheap { lit, near_fading }));
        }
        // REACH-FX-AUDIT: the lights its started effects' `ligh` parts make.
        for (lit, up) in effect_part_lights(objects, index, &tag, reader, level) {
            counts.effect_lights += usize::from(lit.in_a_still());
            out.push((owner, AttachedLit::EffectPart { lit, up }));
        }
        for light in lights {
            counts.placed += 1;
            if dark_as_loose_weapon(object, reader, &tag, &light) {
                counts.darken(light.scale_name());
                continue;
            }
            let Some(lit) = light_shown(&light, object.change_colors, NamedFunctions::of(objects, index, light.inputs())) else {
                counts.darken(light.scale_name());
                continue;
            };
            // The marker's up the reader placed the light by: the nearest
            // world marker to the light's own position.
            let place = lit.first.position;
            let up = markers
                .iter()
                .min_by(|a, b| distance_squared(a.position, place).total_cmp(&distance_squared(b.position, place)))
                .map_or([0.0, 0.0, 1.0], |m| m.axes[2]);
            if !draws_in_screen_space(&lit.first) {
                counts.other_methods += 1;
                continue;
            }
            if lit.in_a_still() {
                counts.shine(light.scale_name());
            } else {
                counts.darken(light.scale_name());
            }
            out.push((owner, AttachedLit::Attached { lit, up }));
        }
    }
    (out, counts)
}

/// `light` as it shines by its object's `functions`.
pub fn light_shown(light: &ReachLight, change_colors: [[f32; 3]; 4], functions: NamedFunctions) -> Option<Shown<ReachLitLight>> {
    let light = light.clone();
    Shown::of(functions, light.animates(), move |values, time| light.lit(Some(values), &change_colors, None, OBJECT_FUNCTION_TIME + time))
}

/// [`light_shown`] for a cheap light.
pub fn cheap_light_shown(light: &CheapLight, change_colors: [[f32; 3]; 4], functions: NamedFunctions) -> Option<Shown<ReachLitLight>> {
    let light = light.clone();
    Shown::of(functions, light.animates(), move |values, time| light.lit(Some(values), &change_colors, None, OBJECT_FUNCTION_TIME + time))
}

/// Object `index`'s definition tag, its attachments' markers in the world,
/// and the `light`s and `cheap_light`s it attaches, one at each marker of
/// the attachment's name (`light_new_attached`); none for an object that is
/// not one of Reach's object types or whose tag does not load.
struct ObjectLights {
    tag: Arc<TagFile>,
    markers: Vec<RenderModelPreviewMarker>,
    lights: Vec<ReachLight>,
    cheap: Vec<CheapLight>,
}

fn object_lights(objects: &LevelObjects, reader: &TagLoader, index: usize) -> Option<ObjectLights> {
    let definition = objects.definition_of(index)?;
    let group = definition.tag.group.map(u32::to_be_bytes).filter(|&tag| object_type_from_group_tag(blam_tags::game::GameId::HaloReach, tag).is_some())?;
    let tag = reader.load(&definition.tag.path, crate::tag_files::reference_group_name(&definition.tag), group).ok()?;
    let markers = attachment_markers(objects, index, &tag);
    let (lights, cheap) = read_reach_lights(reader, &tag, 0, &markers, world_frame);
    Some(ObjectLights { tag, markers, lights, cheap })
}

/// `light_update_active_status` (reach_tag_test 0x140D63420): a weapon lying
/// loose (no parent) leaves its light inactive unless the light is `always
/// on for weapon`.
fn dark_as_loose_weapon(object: &crate::objects::object_placement::LevelObject, reader: &TagLoader, tag: &TagFile, light: &ReachLight) -> bool {
    object.kind == ObjectType::Weapon && object.parent.is_none() && !always_on_for_weapon(reader, tag, light.scale_name())
}

/// An object's attached `light`'s flare as `light_submit_lens_flares`
/// (reach_tag_test 0x140D61250; Halo 4's, halo4_tag_test 0x140E607A0)
/// submits it.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectLightFlare {
    pub object: u32,
    /// The light's place among the object's attached `light`s.
    pub light: u32,
    /// The light tag's `Lens Flare`.
    pub lens_flare: String,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// The datum's colour ([`ReachLight::datum_color`]), which tints the
    /// flare and, past 1, scales it (`lens_flares_create_internal`).
    pub color: [f32; 3],
    /// The datum's scale (Reach `+176`, Halo 4 `+216`): the attachment's
    /// primary scale, 1 without one.
    pub scale: f32,
    /// [`Self::color`] and [`Self::scale`] as the level plays, where they
    /// change.
    pub live: Option<LiveFlare>,
    /// What keeps the light in a view's visible-light list.
    pub listed: crate::render::render_lens_flares_reach::ListedLight,
    /// Where a Halo 4 light is looked for in the map; none for Reach's.
    pub search: Option<LightSearch>,
}

/// The primary scale's value as the datum keeps it (`light_update_state`,
/// reach_tag_test 0x140D61E60: 1, or the scale function's value when the
/// attachment names one).
pub fn attachment_scale(values: Option<&FunctionValues>, scale_by: &str) -> f32 {
    if scale_by.is_empty() { 1.0 } else { object_value(values, scale_by) }
}

impl ReachLight {
    /// The light's bounds at its marker (reach_tag_test 0x140D619A0 with
    /// 0x140D5F910 and 0x140D5D320): a sphere light's position and its
    /// `attenuation end distance`; a frustum's cone of the `frustum field of
    /// view`, its apex `0.5 · near width / tan(fov / 2)` behind the light
    /// (the width at least 1e-4, the angle clamped to 0.0056–3.136 there),
    /// as long as the end distance past it ([`cone_bounds`]).
    ///
    /// [`cone_bounds`]: crate::render::render_lens_flares_reach::cone_bounds
    pub fn bounds(&self, position: [f32; 3], forward: [f32; 3]) -> blam_tags::math::real_math::BoundingSphere {
        let tag = &*self.tag;
        if !tag.frustum {
            return blam_tags::math::real_math::BoundingSphere { center: position, radius: tag.end };
        }
        let width = if tag.near_width >= SMALLEST { tag.near_width } else { SMALLEST };
        let half = (tag.field_of_view.clamp(0.005_555_556, 3.136_037) * 0.5).tan();
        let behind = if half > SMALLEST { 0.5 * width / half } else { 0.0 };
        crate::render::render_lens_flares_reach::cone_bounds(position, forward, tag.field_of_view, tag.end + behind, behind)
    }

    /// The light's place in the visible-light list's priority
    /// (`light_prepare_for_window`, reach_tag_test 0x140D5EBF0).
    pub fn listed_priority(&self) -> Option<(f32, f32)> {
        use crate::render::render_lens_flares_reach::{REACH_PRIORITY_FAR, REACH_PRIORITY_NEAR};
        let tag = &*self.tag;
        (!tag.never_priority_cull).then(|| {
            let (near, far) = tag.priority;
            (REACH_PRIORITY_NEAR.get(near).copied().unwrap_or(REACH_PRIORITY_NEAR[0]), REACH_PRIORITY_FAR.get(far).copied().unwrap_or(REACH_PRIORITY_FAR[0]))
        })
    }
}

/// The flares of the `light`s `objects` attach, as the level plays.
/// `light_submit_lens_flares` (reach_tag_test 0x140D61250, called per light
/// of the view's visible-light list by 0x140830D30) submits a light's flare
/// when its tag has a `Lens Flare` (datum `+168` not NONE) and the light is
/// active (datum flag 0x2, which `light_update_active_status` 0x140D63420
/// clears for an attached light of colour 0 and a loose weapon's light not
/// `always on for weapon`), and only while the view lists the light
/// ([`ListedLight`]: no channel above 0.01 keeps it out of every list, its
/// sphere and priority decide per view). The light's method does not
/// matter. An attached
/// light (attachment index at datum `+88`) puts its flare at the first
/// marker of its attachment's marker name (0x140D5BEB0 asks for two and
/// keeps one), facing that marker's forward; there is no offset (the
/// lighting info's near-attenuation offset is for `stli` lights only). Every
/// light of a many-marker attachment thus submits its flare at the first
/// marker. The scale passed is the datum's `+176`, which
/// `light_new_attached` (0x140D603E0) sets to 1 and `light_update_state`
/// (0x140D61E60) to the primary scale's value, and the colour its `+180`.
///
/// [`ListedLight`]: crate::render::render_lens_flares_reach::ListedLight
pub fn reach_object_light_flares(objects: &LevelObjects, reader: &TagLoader) -> Vec<ObjectLightFlare> {
    let mut out = Vec::new();
    for (index, object) in objects.objects.iter().enumerate() {
        let Some(ObjectLights { tag, markers, lights, .. }) = object_lights(objects, reader, index) else { continue };
        for (light_index, light) in lights.iter().enumerate() {
            let Some(lens_flare) = &light.tag.lens_flare else { continue };
            if dark_as_loose_weapon(object, reader, &tag, light) {
                continue;
            }
            let Some(((color, scale), live)) = light_flare_shown(light, object.change_colors, NamedFunctions::of(objects, index, light.inputs())) else { continue };
            let Some(first) = crate::objects::object_attachments::placed_at_markers(&markers, &light.marker, &world_frame).into_iter().next() else { continue };
            // The light's bounds sit on its own marker (datum `+124`/`+164`).
            let listed = crate::render::render_lens_flares_reach::ListedLight { sphere: light.bounds(light.position, unit_unless_under_micro(light.forward)), priority: light.listed_priority() };
            if listed.sphere.radius <= SMALLEST {
                continue;
            }
            out.push(ObjectLightFlare {
                object: index as u32,
                light: light_index as u32,
                lens_flare: lens_flare.clone(),
                position: first.place.position,
                forward: unit_unless_under_micro(first.place.axes[0]),
                color,
                scale,
                live,
                listed,
                search: None,
            });
        }
    }
    out
}

/// The color and scale a flare is submitted with, and as they change.
type ShownFlare = (([f32; 3], f32), Option<LiveFlare>);

/// The color and scale `light`'s flare is submitted with by its object's
/// `functions`, and as they change.
fn light_flare_shown(light: &ReachLight, change_colors: [[f32; 3]; 4], functions: NamedFunctions) -> Option<ShownFlare> {
    let light = light.clone();
    let shown = Shown::of(functions, light.animates(), move |values, time| {
        // Active (a channel not 0) and bright enough to be listed (a channel
        // above 0.01, `light_visible` 0x140D61670).
        let color = light.datum_color(Some(values), &change_colors, OBJECT_FUNCTION_TIME + time).filter(|c| c.iter().any(|channel| *channel > 0.01))?;
        Some((color, attachment_scale(Some(values), &light.scale_by)))
    })?;
    Some(shown.or_off(FLARE_OFF))
}

/// How much brighter a cheap light's colour is exposed than a tag light's:
/// `render_cheap_screenspace_lights` takes the exposure whole, a tag light
/// `g_exposure.r` (the exposure over the HDR target's dark multiple). The screen lights' material
/// exposes every colour by `g_exposure.r`, so a cheap light's carries the
/// ratio.
pub fn cheap_exposure_ratio() -> f32 {
    let [scaled, _, whole, _] = crate::render::render_exposure::stops_exposure(0.0);
    whole / scaled
}

/// The cheap lights object `index`'s started effects place
/// (reach_tag_test 0x140372B60, run every frame over each live effect: for
/// each running event's `gldf` part, at each of its location's markers, a
/// cheap screen-space light of the part's colour × intensity, radius and
/// falloff, each function at the event's age over its duration, faded by
/// its `closeup fading distance`). An effect runs while
/// its attachment's primary scale is unset or on (`attachments_update`);
/// an event effect (`once`) waits on its event, which a level at rest
/// never sends. Markers follow Reach's rule ([`world_markers`]).
fn effect_cheap_lights(objects: &LevelObjects, index: usize, tag: &blam_tags::TagFile, reader: &TagLoader) -> Vec<(Shown<ReachLitLight>, f32)> {
    let Some(object) = objects.objects.get(index) else { return Vec::new() };
    let cheap_group = u32::from_be_bytes(*b"gldf");
    let markers = effect_markers(objects, index, tag, reader);
    let mut out = Vec::new();
    crate::effects::effects::for_each_attached_part(reader, tag, |part| {
        if part.group != cheap_group || part.effect.once {
            return;
        }
        // The part's event is running and lasts (`*(event + 0x10) > 0`, its
        // duration); its functions read the event's age over its duration
        // (`*(event + 0xC) / *(event + 0x10)`), the range input 1
        // (0x140372E0C–0x140372E1D), not the clock.
        if part.times.duration(part.event).is_none_or(|duration| duration <= 0.0) {
            return;
        }
        let Some(runs) = EffectRuns::of(objects, index, &part.effect.scale_by) else { return };
        let Some(light) = crate::objects::object_lights_reach::read_cheap_light(reader, &part.path) else { return };
        for marker in part.effect.locations(&markers, &part.marker, &world_frame) {
            let (placed, change_colors) = (light.placed_at(marker.position), object.change_colors);
            let (runs, times, event) = (runs.clone(), Arc::clone(&part.times), part.event);
            // No object scale reaches it (`lit` takes its input as the
            // functions' input: here the event's age).
            let shown = Shown::of(NamedFunctions::default(), true, move |_, time| placed.lit(None, &change_colors, None, runs.event_age(&times, event, time)?));
            out.extend(shown.map(|shown| (shown, light.near_fading)));
        }
    });
    out
}

/// The lights the started effects of object `index` make with their `ligh`
/// parts (REACH-FX-AUDIT). `event_generate_part`'s
/// `ligh` case (the 360's 0x82EB4FB8) makes one with `light_new_unattached`
/// (0x82B73578) at each of the part's locations as its event's pass starts
/// (`effect_start_event` → `event_generate_parts`), only while the event has
/// not run already unless the part is `create even when event loops back to
/// self` ([`EffectLightClock`], Halo 3's rule, which Reach's code shares:
/// `effect_start_event` 0x82EB1890 sets the running bit after the parts).
/// Each is valued by [`ReachLight::lit_effect`]; an effect runs while its
/// attachment's primary scale is unset or on, and an event effect waits on
/// its event, which a level at rest never sends.
fn effect_part_lights(objects: &LevelObjects, index: usize, tag: &blam_tags::TagFile, reader: &TagLoader, level: Option<&Level>) -> Vec<(Shown<ReachLitLight>, [f32; 3])> {
    use crate::effects::effects::part_frame;
    use crate::effects::effects::read_part_placement;
    use crate::objects::lights::EffectLightClock;
    use crate::objects::object_lights_reach::ReachLight;
    let light_group = u32::from_be_bytes(*b"ligh");
    let markers = effect_markers(objects, index, tag, reader);
    let mut out = Vec::new();
    crate::effects::effects::for_each_attached_part(reader, tag, |part| {
        if part.group != light_group || part.effect.once {
            return;
        }
        let Some(runs) = EffectRuns::of(objects, index, &part.effect.scale_by) else { return };
        let Ok(effect) = reader.load(&part.effect.path, "effect", *b"effe") else { return };
        let reuse = !crate::tag_files::tag_fields::has_flag(effect.root(), "flags", "do not re-use parts when looping");
        let every_pass = crate::tag_files::tag_fields::has_flag(part.part, "flags", "create even when event loops back to self");
        let clock = EffectLightClock { times: std::sync::Arc::clone(&part.times), event: part.event, first_only: reuse && !every_pass && part.times.loops_back_to_itself(part.event) };
        let (offset, yaw, pitch) = read_part_placement(part.part);
        for marker in part.effect.locations(&markers, &part.marker, &world_frame) {
            let (place, node) = world_frame(&marker);
            let (place, _, _) = part.placed(place, node);
            let mut place = part_frame(&place, offset, yaw, pitch);
            // `offset origin away from geometry`: a radius drawn from the
            // part's `radius modifier bounds` (from the global seed: a light
            // part makes its effect deterministic, so the preview's stand-in
            // stream draws it), the origin moved off what that sphere meets.
            if let Some(level) = level
                && crate::tag_files::tag_fields::has_flag(part.part, "flags", "offset origin away from geometry (lights)")
            {
                let bounds = part.part.read_real_bounds("radius modifier bounds");
                let seed = crate::effects::effects::effect_seed(effect.root(), &part.effect.path) ^ (part.event as u32).wrapping_mul(0x9E37_79B9);
                let radius = crate::math::random_math::Random(seed).range(bounds.lower, bounds.upper);
                let (center, _, _) = crate::physics::collisions::level_unobstructed_point(&level.collision, level.active, place.position, radius);
                place.position = center;
            }
            let Some(light) = ReachLight::effect_light(reader, &part.path, &place) else { continue };
            if light.first_person_only() {
                continue;
            }
            let functions = NamedFunctions::of(objects, index, light.inputs());
            let (runs, clock) = (runs.clone(), clock.clone());
            let shown = Shown::of(functions, true, move |values, time| light.lit_effect(Some(values), clock.age_under(runs.gate(), time, light.destroy_after())?));
            out.extend(shown.map(|shown| (shown, place.axes[2])));
        }
    });
    out
}

/// Whether any `light` this object attaches under the scale `scale` is
/// `always on for weapon` (the reader keeps no flags, so the tag is asked).
fn always_on_for_weapon(reader: &TagLoader, object: &blam_tags::TagFile, scale: &str) -> bool {
    let light = u32::from_be_bytes(*b"ligh");
    crate::objects::object_attachments::attachments_of(object, light).any(|(path, attachment)| {
        attachment.read_string_id("primary scale").unwrap_or_default() == scale
            && reader
                .load(&path, "light", *b"ligh")
                .is_ok_and(|tag| crate::tag_files::tag_fields::has_flag(tag.root(), "flags", "always on for weapon"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::matrix_math::frame;
    use crate::objects::object_definitions::ModelMarker;
    use crate::objects::object_placement::LevelObject;

    fn one_object(markers: Vec<ModelMarker>) -> LevelObjects {
        let transform = frame([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [10.0, 0.0, 0.0], 1.0);
        LevelObjects {
            objects: vec![LevelObject {
                created: 0,
                placement: 0,
                kind: ObjectType::Vehicle,
                definition: None,
                model: Some(0),
                name: None,
                variant: String::new(),
                permutations: vec![Some(0)],
                change_colors: [[1.0; 3]; 4],
                transform,
                sphere: Default::default(),
                parent: None,
                root: 0,
                bsps: Default::default(),
                cluster: None,
                device: None,
                light: 0,
                casts_shadow: false,
                cubemap: None,
                fade: Default::default(),
                pose: None,
            }],
            definitions: Vec::new(),
            models: vec![Halo3ObjectModel { regions: vec![("hull".to_owned(), vec!["base".to_owned()])], markers, ..Halo3ObjectModel::default() }],
            ..LevelObjects::default()
        }
    }

    fn marker(group: &str, at: [f32; 3], region: Option<u16>, permutation: Option<u16>) -> ModelMarker {
        ModelMarker { group: group.to_owned(), region, permutation, frame: frame([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], at, 1.0) }
    }

    /// Every marker of the name the regions draw lands in the world (the
    /// object turned a quarter about z); one under a permutation not drawn
    /// does not; a missing name gives nothing (Reach's rule; the control:
    /// Halo 3's lookup gives the root node), and `root` or no name the
    /// object's origin.
    #[test]
    fn markers_follow_reachs_lookup() {
        let objects = one_object(vec![
            marker("headlight", [1.0, 0.0, 0.0], None, None),
            marker("headlight", [2.0, 0.0, 0.0], Some(0), Some(0)),
            marker("headlight", [3.0, 0.0, 0.0], Some(0), Some(1)),
        ]);
        let found = world_markers(&objects, 0, "headlight");
        assert_eq!(found.len(), 2, "the third's permutation is not drawn");
        assert!((found[0].position[0] - 10.0).abs() < 1e-5 && (found[0].position[1] - 1.0).abs() < 1e-5, "{:?}", found[0].position);
        assert!((found[1].position[1] - 2.0).abs() < 1e-5);
        assert!(world_markers(&objects, 0, "brakelight").is_empty(), "no marker of the name: none");
        assert!(objects.models[0].marker("brakelight", &objects.objects[0].permutations).is_some(), "the control: Halo 3's lookup gives the root node");
        for root in ["", "root"] {
            let at = world_markers(&objects, 0, root);
            assert_eq!(at.len(), 1);
            assert_eq!(at[0].position, [10.0, 0.0, 0.0]);
        }
    }

    /// A white light of intensity 1 on `scale_by`, and a cheap one.
    fn white_lights(scale_by: &str) -> (ReachLight, CheapLight) {
        let constant = |low: [u8; 4], high: [u8; 4]| {
            let mut bytes = [0u8; 32];
            bytes[0] = 1; // Constant, unranged.
            bytes[4..8].copy_from_slice(&low);
            bytes[8..12].copy_from_slice(&high);
            Arc::new(TagFunction::parse(&bytes).expect("a constant parses"))
        };
        let (white, one) = (constant([0xFF; 4], [0; 4]), constant(1f32.to_le_bytes(), 1f32.to_le_bytes()));
        let named = |function: &Arc<TagFunction>| NamedFunction { input: String::new(), range: String::new(), function: Arc::clone(function) };
        let tag = ReachLightTag {
            method: ReachLightMethod::Screenspace,
            first_person_only: false,
            specular: false,
            frustum: false,
            end: 5.0,
            start: 1.0,
            near_width: 0.0,
            height_scale: 1.0,
            field_of_view: 0.0,
            hotspot: 0.0,
            falloff_speed: 5.0,
            near_fading: 0.0,
            color: named(&white),
            intensity: named(&one),
            intensity_scale: 1.0,
            destroy_after: 0.0,
            lens_flare: None,
            priority: (0, 0),
            never_priority_cull: false,
        };
        let light = ReachLight {
            object: 0,
            node: 0,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            only_under: None,
            marker: String::new(),
            scale_by: scale_by.to_owned(),
            change_color: None,
            tag: Arc::new(tag),
        };
        let cheap = CheapLight {
            object: 0,
            node: 0,
            position: [0.0; 3],
            only_under: None,
            scale_by: scale_by.to_owned(),
            secondary_by: String::new(),
            change_color: None,
            color: white,
            intensity: Arc::clone(&one),
            radius: one,
            falloff: 1.0,
            near_fading: 0.0,
        };
        (light, cheap)
    }

    /// A light, its flare and a cheap light follow the scale they are
    /// attached by, a variant child's the one its parent makes. Controls:
    /// with a scale that holds still, or none, nothing changes.
    #[test]
    fn attached_lights_follow_a_moving_scale() {
        const WHITE: [[f32; 3]; 4] = [[1.0; 3]; 4];
        let objects = crate::objects::object_functions::live::blinking_test_level();
        for object in [0, 1] {
            let named = |light: &ReachLight| NamedFunctions::of(&objects, object, light.inputs());
            let (light, cheap) = white_lights("blink");
            let up = objects.function_at(object, "blink", 0.75).0;
            assert!(up > 0.5, "{up}");
            let lit = light_shown(&light, WHITE, named(&light)).expect("it shines in time");
            assert!(!lit.in_a_still());
            let live = lit.live.expect("its scale moves");
            assert_eq!((live.at(0.25), live.at(0.75).map(|lit| lit.color)), (None, Some([up; 3])));
            let (_, flare) = light_flare_shown(&light, WHITE, named(&light)).expect("it shines in time");
            let flare = flare.expect("its scale moves");
            assert_eq!((flare.at(0.25), flare.at(0.75)), (FLARE_OFF, ([up; 3], up)));
            // The scale only turns a cheap light on and off.
            let lit = cheap_light_shown(&cheap, WHITE, NamedFunctions::of(&objects, object, cheap.inputs())).expect("it shines in time");
            let live = lit.live.expect("its scale moves");
            assert_eq!((live.at(0.25), live.at(0.75).map(|lit| lit.color)), (None, Some([1.0; 3])));
            for (scale, value) in [("steady", 0.5), ("", 1.0)] {
                let (light, cheap) = white_lights(scale);
                let lit = light_shown(&light, WHITE, named(&light)).expect("it shines");
                assert_eq!((lit.first.color, lit.live), ([value; 3], None), "control: {scale:?}");
                assert_eq!(light_flare_shown(&light, WHITE, named(&light)), Some((([value; 3], value), None)), "control: {scale:?}");
                assert!(cheap_light_shown(&cheap, WHITE, NamedFunctions::of(&objects, object, cheap.inputs())).is_some_and(|lit| lit.live.is_none()));
            }
        }
    }
}
