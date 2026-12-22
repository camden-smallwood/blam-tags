//! Placing Halo 2's flares and lights on an object's markers, and the function values that scale them.

use crate::objects::attachment_markers_halo2::LENS_FLARE_MARKERS;
use crate::objects::attachment_markers_halo2::LIGHT_MARKERS;
use crate::objects::attachment_markers_halo2::h2_attachments;
use crate::objects::attachment_markers_halo2::h2_markers;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::effects::effect_parts_halo2::H2PartPlacement;
use crate::objects::lights_halo2::flares::H2Flare;
use crate::objects::lights_halo2::flares::H2FlareAt;
use crate::objects::lights_halo2::flares::H2FlareEffect;
use crate::objects::lights_halo2::flares::read_h2_flare;
use crate::objects::lights_halo2::light::H2GelLight;
use crate::objects::lights_halo2::light::H2Light;
use crate::objects::lights_halo2::light::H2PointLight;
use crate::objects::lights_halo2::light::ReadLight;
use crate::objects::lights_halo2::light::read_h2_light;
use crate::objects::lights_halo2::FunctionValues;
use crate::objects::lights_halo2::H2EffectLight;
use crate::objects::lights_halo2::H2EffectPart;
use crate::objects::lights_halo2::MarkerFrame;
use crate::objects::lights_halo2::elements;
use crate::objects::lights_halo2::for_each_attached_part;
use crate::objects::lights_halo2::object_input;
use crate::objects::lights_halo2::part_markers;
use crate::objects::lights_halo2::tag_function_at;
use crate::objects::object_edits::ObjectMove;
use blam_tags::{TagFile, TagFunction, TagStruct};
use std::sync::Arc;

/// `sub_946960`'s divisor for the near plane's edge, `dword_EB9D38`.
pub const NEAR_EDGE_DIVISOR: f32 = 40.0;

/// What `sub_946960` leaves between the apex and the near plane's edge.
pub const NEAR_EDGE_BIAS: f32 = 0.0078125;

/// The bounds tool's postprocess holds `field of view` to, in degrees.
pub const FIELD_OF_VIEW: [f32; 2] = [1.0, 120.0];

/// What the brightness of `sub_8ED2A0` comes to, at most.
pub const BRIGHTEST: f32 = 4.0;

/// The second of two fields that share a name, by its place in the struct.
pub fn second_field_int(root: TagStruct<'_>, name: &str) -> Option<i128> {
    let field = root.fields().filter(|field| field.name() == name).nth(1)?;
    root.read_int_any(&format!("{name}#{}", field.ordinal()))
}

/// What a light's colors and size interpolate by: its attachment's function,
/// or for an effect's light, its clock. None while that light does not exist.
pub fn light_value(
    light: &H2Light,
    effect: Option<&H2EffectLight>,
    scale_by: &str,
    values: Option<&FunctionValues>,
    time: f32,
    onset: f32,
) -> Option<f32> {
    let on = attachment_value(scale_by, values);
    match effect {
        Some(effect) => effect.value(light, on, time, onset),
        None => Some(on),
    }
}

/// What an attachment's `scale by` reads: full with none named, and the
/// idle object's input for a name nothing gave a value.
pub fn attachment_value(
    name: &str,
    values: Option<&FunctionValues>,
) -> f32 {
    if name.is_empty() {
        return 1.0;
    }
    let known = values.and_then(|values| values.get(name)).copied();
    known.unwrap_or_else(|| object_input(name))
}

pub fn scale_function(entry: TagStruct<'_>, block: &str) -> Option<Arc<TagFunction>> {
    let element = *elements(entry, block).first()?;
    tag_function_at(&element, "function").map(Arc::new)
}

/// Where one light goes, and what drives it.
pub struct H2LightPlace {
    pub place: MarkerFrame,
    pub node: usize,
    pub marker_scale: f32,
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    pub change_color: Option<usize>,
    pub effect: Option<H2EffectLight>,
}

/// What [`read_h2_flares`] finds on an object.
#[derive(Default)]
pub struct H2LightsFound {
    pub flares: Vec<H2FlareAt>,
    pub points: Vec<H2PointLight>,
    pub gels: Vec<H2GelLight>,
}

/// What a light puts on the object: a sphere's light, a frustum's gel pass,
/// and the flare `light_submit_lens_flares` submits for it.
pub fn place_h2_light(
    reader: &TagLoader,
    path: &str,
    owner: u8,
    at: H2LightPlace,
    found: &mut H2LightsFound,
) {
    let Some(ReadLight {
        light,
        lights_model,
        frustum,
        flare,
    }) = read_h2_light(reader, path)
    else {
        return;
    };
    let (place, node) = (at.place, at.node);
    if let Some(frustum) = frustum {
        found.gels.push(H2GelLight {
            object: owner,
            node,
            position: place.position,
            forward: place.axes[0],
            up: place.axes[2],
            scale_by: at.scale_by.clone(),
            light: light.clone(),
            frustum,
            effect: at.effect.clone(),
            only_under: at.only_under.clone(),
        });
    }
    if lights_model {
        found.points.push(H2PointLight {
            object: owner,
            node,
            position: place.position,
            scale_by: at.scale_by.clone(),
            light: light.clone(),
            effect: at.effect.clone(),
            only_under: at.only_under.clone(),
        });
    }
    // A preview is a third person view.
    let Some(flare) = flare.filter(|flare| !flare.flags.only_first_person) else {
        return;
    };
    found.flares.push(H2FlareAt {
        object: owner,
        node,
        position: place.position,
        forward: place.axes[0],
        marker_scale: at.marker_scale,
        only_under: at.only_under,
        scale_by: at.scale_by,
        change_color: at.change_color,
        light: Some(light),
        effect: at.effect.map(H2FlareEffect::Light),
        flare,
    });
}

/// `render_submit_object_attachments`' `lens_flare`s, at each marker of their
/// names (up to [`LENS_FLARE_MARKERS`]), and `light_submit_lens_flares`' lights, which take the
/// first; no name is the object's origin (`h2_markers`). Then
/// the lights its effects' events make, `effect_generate_part`'s only light,
/// and their `lens_flare` parts, which `sub_515280` submits at every marker
/// of their location: scale 1, tinted by the effect's color (its object's
/// change color, or white).
pub fn read_h2_flares(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> H2LightsFound {
    let mut found = H2LightsFound::default();
    let lens_group = u32::from_be_bytes(*b"lens");
    let light_group = u32::from_be_bytes(*b"ligh");
    for attachment in h2_attachments(object) {
        let (group, path) = (attachment.group, attachment.path);
        let (scale_by, change_color) = (attachment.scale_by, attachment.change_color);
        if group == light_group {
            let Some(marker) = h2_markers(markers, &attachment.marker, LIGHT_MARKERS)
                .into_iter()
                .next()
            else {
                continue;
            };
            let (place, node) = frame(&marker);
            let at = H2LightPlace {
                place,
                node,
                marker_scale: marker.scale,
                only_under: marker.only_under,
                scale_by,
                change_color,
                effect: None,
            };
            place_h2_light(reader, &path, owner, at, &mut found);
            continue;
        }
        if group != lens_group {
            continue;
        }
        let Some(flare) = read_h2_flare(reader, &path).map(Arc::new) else {
            continue;
        };
        if flare.flags.only_first_person {
            continue;
        }
        for marker in h2_markers(markers, &attachment.marker, LENS_FLARE_MARKERS) {
            let (place, node) = frame(&marker);
            found.flares.push(H2FlareAt {
                object: owner,
                node,
                position: place.position,
                forward: place.axes[0],
                marker_scale: marker.scale,
                only_under: marker.only_under,
                scale_by: scale_by.clone(),
                change_color,
                light: None,
                effect: None,
                flare: Arc::clone(&flare),
            });
        }
    }
    for_each_attached_part(reader, object, |part| {
        if part.group == lens_group {
            let third_person = |flare: &H2Flare| !flare.flags.only_first_person;
            let Some(flare) = read_h2_flare(reader, &part.path).filter(third_person) else {
                return;
            };
            let flare = Arc::new(flare);
            let change_color = part.effect.change_color;
            for marker in part_markers(markers, &part.marker, part.effect.once) {
                let (place, node) = frame(&marker);
                let (place, node) = H2PartPlacement::Drawn.placed(place, node);
                found.flares.push(H2FlareAt {
                    object: owner,
                    node,
                    position: place.position,
                    forward: place.axes[0],
                    marker_scale: 1.0,
                    only_under: marker.only_under,
                    scale_by: part.effect.scale_by.clone(),
                    change_color,
                    light: None,
                    effect: Some(H2FlareEffect::Part(H2EffectPart::new(&part))),
                    flare: Arc::clone(&flare),
                });
            }
            return;
        }
        if part.group != light_group {
            return;
        }
        // `sub_8EBD10` takes the location's node, or none if not attached.
        let placement = H2PartPlacement::of(&part, true);
        let Some(marker) = part_markers(markers, &part.marker, part.effect.once)
            .into_iter()
            .next()
        else {
            return;
        };
        let (place, node) = frame(&marker);
        let (place, node) = placement.placed(place, node);
        let at = H2LightPlace {
            place,
            node,
            marker_scale: 1.0,
            only_under: marker.only_under,
            scale_by: part.effect.scale_by.clone(),
            change_color: None,
            effect: Some(H2EffectLight::new(
                Arc::clone(&part.times),
                part.event,
                part.scaled,
            )),
        };
        place_h2_light(reader, &part.path, owner, at, &mut found);
    });
    found
}

// A Halo 2 level's dynamic lights as `render_lights` hands them to their
// passes (W9d; moved from Baboon's next/games/halo2/dynamic_lights): the
// scenario's `light volumes` and placed objects' `light` attachments
// (`object_attachments_halo2`), and the lights effects' `light` parts make
// on level objects (H2-FX-AUDIT).

/// What a dynamic light hands its passes (W9d, `rasterizer_light_begin` M
/// `0x947870`): its position and radius (the light stages' `to_light ×
/// −0.5/radius + 0.5` into the `LIGHT falloff` volume, as the GL preview's
/// `Dx9Light`), and its colours (`LIGHT diffuse color`, `LIGHT specular
/// color`), each already scaled by its brightness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2DrawLight {
    pub position: [f32; 3],
    pub radius: f32,
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
}

/// One dynamic light placed in the level.
#[derive(Debug, Clone)]
pub struct H2DynamicLight {
    pub source: crate::objects::object_attachments_halo2::Halo2LightSource,
    pub definition: Arc<crate::objects::object_attachments_halo2::Halo2LightDefinition>,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// The value its colours and size interpolate by (1 for a scenario
    /// light).
    pub value: f32,
    pub shine: crate::objects::object_attachments_halo2::Halo2LightShine,
    pub cluster: (crate::scenario::scenario_constants::BspIndex, u16),
    /// How a view collects it, and fades it by its distance.
    pub collected: crate::objects::object_attachments_halo2::Halo2FlareLight,
    /// An effect's light (H2-FX-AUDIT): lit on the level's clock by its
    /// effect's events ([`H2LevelEffectLight`]); its `shine` then holds only
    /// the largest radius it reaches, for what it is drawn on.
    pub effect: Option<Arc<H2LevelEffectLight>>,
}

/// A light an effect's `light` part makes on a level object
/// (`effect_generate_part` MCC halo2_mcc_tool `0x7CEB90` → `sub_A861F0`):
/// the object preview's reading of it, attached to its object's node unless
/// the part is `never attached to object` or `offset origin away from
/// geometry (lights)` (`sub_7CF420` passes either as unattached), valued
/// on the level's clock by `H2EffectLight::value` (it comes on with its
/// event, falls off over its `duration` and goes out after; with none it
/// stays), at the object's values at rest.
#[derive(Debug, Clone)]
pub struct H2LevelEffectLight {
    pub point: crate::objects::lights_halo2::H2PointLight,
    /// The object's function values at rest (its `primary scale`).
    pub values: Option<Arc<crate::objects::object_functions::FunctionValues>>,
    /// The object's rest-pose skinning rows.
    pub rows: Option<Arc<[[f32; 4]]>>,
    /// The object's placement.
    pub transform: [f32; 12],
}

impl H2LevelEffectLight {
    /// What its passes read at the level's clock `time`, or none while it
    /// does not exist (`sub_8ED2A0` through the object preview's `lit`).
    pub fn draw_light(&self, time: f32) -> Option<H2DrawLight> {
        use blam_tags::math::matrix_math::transform_point;
        let lit = self.point.lit(self.values.as_deref(), self.rows.as_deref(), time, 0.0)?;
        Some(H2DrawLight { position: transform_point(&self.transform, lit.position), radius: lit.radius, diffuse: lit.color, specular: lit.specular })
    }

    /// What a receiver's passes read at `time`: the light, or one that adds
    /// nothing (black, at its place) while it does not exist.
    pub fn draw_light_or_out(&self, time: f32) -> H2DrawLight {
        use blam_tags::math::matrix_math::transform_point;
        self.draw_light(time).unwrap_or_else(|| H2DrawLight {
            position: transform_point(&self.transform, self.point.posed_position(self.rows.as_deref())),
            radius: 1.0,
            diffuse: [0.0; 3],
            specular: [0.0; 3],
        })
    }
}

impl H2DynamicLight {
    /// What its passes read (`rasterizer_light_begin`).
    pub fn draw_light(&self) -> H2DrawLight {
        H2DrawLight { position: self.position, radius: self.shine.radius, diffuse: self.shine.diffuse, specular: self.shine.specular }
    }

    /// Whether its passes draw here: a sphere's do, but for one only a
    /// dynamic environment map is to show (MCC Sapien `0xAA68D0`). The rest
    /// still count among the lights a view chooses from.
    pub fn is_drawn(&self) -> bool {
        use crate::objects::object_attachments_halo2::{Halo2LightType, light_flags};
        self.definition.kind == Halo2LightType::Sphere && !self.definition.has(light_flags::ONLY_DYNAMIC_ENVMAP)
    }

    /// Whether it leaves object `object` unlit: the one it hangs on, with
    /// both `ignore parent object` and `ignore all parents` (MCC Sapien
    /// `0x814DC0`).
    pub fn ignores_object(&self, object: usize) -> bool {
        use crate::objects::object_attachments_halo2::light_flags;
        self.source.parent() == Some(object) && self.definition.has(light_flags::IGNORE_PARENT_OBJECT) && self.definition.has(light_flags::IGNORE_ALL_PARENTS)
    }

    /// The light after its object's move, its cluster still the old one's.
    /// Its reach is its tag's, whatever the object's scale.
    pub fn moved(&self, by: &ObjectMove) -> Self {
        let effect = self.effect.as_ref().map(|effect| Arc::new(H2LevelEffectLight { transform: by.transform(&effect.transform), ..(**effect).clone() }));
        Self { position: by.point(self.position), forward: by.direction(self.forward), collected: self.collected.moved(by), effect, ..self.clone() }
    }
}

/// The marker an attachment light hangs on (`object_get_markers_by_string_id`
/// taking the first, the GL preview's `h2_markers`): the first called
/// `name`, letter case aside; the origin for an empty name; none for a name
/// the model lacks.
pub fn attachment_marker(markers: &[RenderModelPreviewMarker], name: &str) -> Option<([f32; 3], [f32; 3])> {
    if name.is_empty() {
        return Some(([0.0; 3], [1.0, 0.0, 0.0]));
    }
    markers.iter().find(|m| m.name.eq_ignore_ascii_case(name)).map(|m| (m.position, m.axes[0]))
}

/// Whether the sphere at `center` of `radius` meets `bounds` placed by
/// `transform` (the placed box's closest point).
pub fn light_reaches(center: [f32; 3], radius: f32, bounds: &blam_tags::math::real_math::Aabb, transform: &[f32; 12]) -> bool {
    if bounds.is_empty() {
        return false;
    }
    let placed = bounds.transformed(transform);
    let mut d2 = 0.0;
    for k in 0..3 {
        let d = if center[k] < placed.min[k] {
            placed.min[k] - center[k]
        } else if center[k] > placed.max[k] {
            center[k] - placed.max[k]
        } else {
            0.0
        };
        d2 += d * d;
    }
    d2 <= radius * radius
}

#[cfg(test)]
mod level_light_tests {
    use super::*;
    use crate::objects::object_attachments_halo2::{Halo2LightDefinition, Halo2LightSource, Halo2LightType, light_flags};

    /// A sphere meets a box it touches; the control: past its reach it does
    /// not; the box is placed by the transform first.
    #[test]
    fn spheres_meet_placed_boxes() {
        let unit = blam_tags::math::real_math::Aabb { min: [0.0; 3], max: [1.0; 3] };
        let identity = blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
        assert!(light_reaches([2.0, 0.5, 0.5], 1.5, &unit, &identity));
        assert!(!light_reaches([3.0, 0.5, 0.5], 1.5, &unit, &identity), "the control: out of reach");
        let moved = blam_tags::math::matrix_math::translation([10.0, 0.0, 0.0]);
        assert!(light_reaches([11.0, 0.5, 0.5], 0.1, &unit, &moved));
        assert!(!light_reaches([11.0, 0.5, 0.5], 0.1, &unit, &identity));
    }

    fn light(source: Halo2LightSource, kind: Halo2LightType, flags: u32) -> H2DynamicLight {
        let definition = Halo2LightDefinition { kind, flags, size: [1.0; 2], radius: 4.0, specular_radius: 4.0, diffuse: [[1.0; 3]; 2], brightness: [0.5; 2], ..Halo2LightDefinition::default() };
        H2DynamicLight {
            source,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            value: 1.0,
            shine: definition.shine(1.0).expect("lit"),
            cluster: (0, 0),
            collected: definition.flare_light([0.0; 3], [1.0, 0.0, 0.0], None, None).expect("collected"),
            effect: None,
            definition: Arc::new(definition),
        }
    }

    /// A light leaves the object it hangs on unlit only with both of its
    /// parent flags: Halo 2's `monitor_dynamic` has the first alone and
    /// lights the monitor. An effect's light hangs on nothing.
    #[test]
    fn a_light_ignores_its_object_with_both_flags() {
        let both = light_flags::IGNORE_PARENT_OBJECT | light_flags::IGNORE_ALL_PARENTS;
        let hung = || Halo2LightSource::Object { object: 3, attachment: 0 };
        for (source, flags, ignores) in [
            (hung(), both, true),
            (hung(), light_flags::IGNORE_PARENT_OBJECT, false),
            (hung(), light_flags::IGNORE_ALL_PARENTS, false),
            (Halo2LightSource::Effect { object: 3, light: 0 }, both, false),
            (Halo2LightSource::Scenario(3), both, false),
        ] {
            let light = light(source, Halo2LightType::Sphere, flags);
            assert_eq!(light.ignores_object(3), ignores, "{:?} {flags:#x}", light.source);
            assert!(!light.ignores_object(4), "another object");
        }
    }

    /// A light turns and moves with its object, what collects it too, at its
    /// tag's own reach.
    #[test]
    fn a_light_goes_with_its_object() {
        let still = H2DynamicLight { position: [1.0, 0.0, 0.0], ..light(Halo2LightSource::Object { object: 3, attachment: 0 }, Halo2LightType::Sphere, 0) };
        // A quarter turn about +z, twice the size, then 10 along +x.
        let by = ObjectMove([0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 0.0]);
        let moved = still.moved(&by);
        assert_eq!((moved.position, moved.forward), ([10.0, 2.0, 0.0], [0.0, 1.0, 0.0]));
        assert_eq!((moved.shine.radius, &moved.source), (still.shine.radius, &still.source));
        assert_eq!(moved.collected, still.collected.moved(&by));
        assert_ne!(moved.collected, still.collected);
    }

    /// Only a sphere's passes draw, and not one kept for a dynamic
    /// environment map.
    #[test]
    fn a_frustum_or_envmap_light_draws_nothing() {
        let drawn = |kind, flags| light(Halo2LightSource::Scenario(0), kind, flags).is_drawn();
        assert!(drawn(Halo2LightType::Sphere, light_flags::NO_SHADOW));
        assert!(!drawn(Halo2LightType::Projective, 0));
        assert!(!drawn(Halo2LightType::Sphere, light_flags::ONLY_DYNAMIC_ENVMAP));
    }

    /// The first marker of the name, letter case aside; the origin for none;
    /// nothing for a name the model lacks (the control).
    #[test]
    fn markers_are_found_by_name() {
        let marker = |name: &str, x: f32| RenderModelPreviewMarker {
            name: name.to_owned(),
            node_index: 0,
            position: [x, 0.0, 0.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            scale: 1.0,
            only_under: None,
        };
        let markers = [marker("Driver_Enter", 1.0), marker("driver_enter", 2.0)];
        assert_eq!(attachment_marker(&markers, "driver_enter").map(|m| m.0[0]), Some(1.0));
        assert_eq!(attachment_marker(&markers, "").map(|m| m.0), Some([0.0; 3]));
        assert!(attachment_marker(&markers, "exhaust").is_none());
    }
}
