//! Reach's structure lighting info (`scenario_structure_lighting_info`,
//! `stli`): its light definitions and instances finished as at the tag's
//! load, the runtime lights the game makes of them at BSP activation, and the
//! analytical-light ids the lightmap records name.
//!
//! Sources:
//! - group load step `0x140647090`: every instance's `shader reference index`
//!   = NONE, `has lens flare` = the flare reference resolved, spots moved back
//!   to the apex of their cone;
//! - per element: definition tool `0x140DDD180`, instance `0x140DDD2A0`
//!   (Sapien `0x140646E90`, `0x140646FB0`);
//! - runtime lights: `lights_add_max_light_in_lighting_info` 360
//!   `0x82B74B18`, `lighting_info_light_place` 360 `0x82B74BA0`, MCC
//!   `0x140D620E0`; inline-light parameters 360 `0x826A4C90`; lens flares at
//!   max lights 360 `0x82B7AED0`;
//! - analytical-light ids: `build_max_light_unique_id` /
//!   `decode_max_light_unique_id` (tool `0x141169A80`, `0x14116A820`), the
//!   `0xFFBEEF00 | sky` form (`get_lightmap_analytical_light` 360
//!   `0x826DF298`, MCC `0x14087D370`).
//!
//! Loose kit tags hold the raw values and no `has lens flare` bit (m35_080:
//! flags 0x2 on all 35 instances, 19 with a flare reference): tool saves them
//! with the reference unresolved `[inferred for the cause]`. Here a reference
//! that names a tag counts as resolved.

use blam_tags::TagStruct;
use blam_tags::math::{RealBounds, RealPoint3d, RealRgbColor, RealVector3d};
use blam_tags_definitions::runtime::{TagReference, fold};

use crate::scenario::scenario_constants::BspIndex;
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `structure_lighting_generic_light_type_enum`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GenericLightType {
    #[default]
    Omni,
    Spot,
    Directional,
}

/// `structure_lighting_generic_light_shape_enum`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GenericLightShape {
    #[default]
    Rectangle,
    Circle,
}

/// `structure_lighting_bungie_light_type_enum`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BungieLightType {
    /// `default ligthmap light`: baked only.
    #[default]
    DefaultLightmapLight,
    UberLight,
    InlinedLight,
    ScreenSpaceLight,
    RerenderLights,
}

/// `structure_lighting_generic_light_flags`, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenericLightFlags {
    pub use_near_attenuation: bool,
    pub use_far_attenuation: bool,
    /// `invere squared falloff` (sic).
    pub inverse_squared_falloff: bool,
    pub light_version_1: bool,
    pub has_clipping_planes: bool,
}

/// `light_instance_flags`, the field the definitions name `screen space
/// specular`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LightInstanceFlags {
    pub screen_space_light_has_specular: bool,
    pub version_1_instances: bool,
    pub rain_volume: bool,
    pub has_lens_flare: bool,
}

/// One `generic light definitions` element.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenericLightDefinition {
    pub light_type: GenericLightType,
    pub flags: GenericLightFlags,
    pub shape: GenericLightShape,
    pub color: RealRgbColor,
    pub intensity: f32,
    pub hotspot_size: f32,
    pub hotspot_cutoff_size: f32,
    pub hotspot_falloff_speed: f32,
    pub near_attenuation_bounds: RealBounds,
    pub far_attenuation_bounds: RealBounds,
    pub aspect: f32,
}

/// One `generic light instances` element.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenericLightInstance {
    /// `definition index`; negative is none.
    pub definition_index: i32,
    pub shader_reference_index: i32,
    /// Where the light's cone begins: for a spot behind the authored point by
    /// the near attenuation's start.
    pub origin: RealPoint3d,
    pub forward: RealVector3d,
    pub up: RealVector3d,
    pub bungie_light_type: BungieLightType,
    pub flags: LightInstanceFlags,
    pub bounce_light_control: f32,
    pub light_volume_distance: f32,
    pub light_volume_intensity_scalar: f32,
    pub fade_out_distance: f32,
    pub fade_start_distance: f32,
    pub user_control: Option<TagReference>,
    pub shader_reference: Option<TagReference>,
    pub gel_reference: Option<TagReference>,
    pub lens_flare_reference: Option<TagReference>,
}

/// A BSP's `stli`, finished: units of the world, radians, intensities, fade
/// distances and the apex of every spot. The scenario's BSP row names it; one
/// without a reference has no lighting info, whatever the BSP itself names
/// (`0x14042E7E0`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StructureLightingInfo {
    pub definitions: Vec<GenericLightDefinition>,
    pub instances: Vec<GenericLightInstance>,
}

impl StructureLightingInfo {
    /// Instance `instance`'s definition.
    pub fn definition_of(&self, instance: &GenericLightInstance) -> Option<&GenericLightDefinition> {
        usize::try_from(instance.definition_index).ok().and_then(|d| self.definitions.get(d))
    }

    fn read(root: &TagStruct<'_>) -> Self {
        let mut info = StructureLightingInfo {
            definitions: root.elements("generic light definitions").iter().map(generic_light_definition_read).collect(),
            instances: root.elements("generic light instances").iter().map(generic_light_instance_read).collect(),
        };
        info.definitions.iter_mut().for_each(generic_light_definition_postprocess);
        info.instances.iter_mut().for_each(generic_light_instance_postprocess);
        structure_lighting_info_group_postprocess(&mut info);
        info
    }
}

impl RuntimeTag for StructureLightingInfo {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        Ok(Self::read(&cx.own()?.root()))
    }

    fn heap_bytes(&self) -> usize {
        let names: usize = self
            .instances
            .iter()
            .flat_map(|i| [&i.user_control, &i.shader_reference, &i.gel_reference, &i.lens_flare_reference])
            .flatten()
            .map(|reference| reference.path.capacity())
            .sum();
        names
            + self.definitions.capacity() * size_of::<GenericLightDefinition>()
            + self.instances.capacity() * size_of::<GenericLightInstance>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn reference(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    s.reference(name).map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() })
}

/// A definition as stored.
fn generic_light_definition_read(e: &TagStruct<'_>) -> GenericLightDefinition {
    let has = |option: &str| e.has_flag("flags", option);
    let light_type = match fold(&e.option("type")).as_str() {
        "spot" => GenericLightType::Spot,
        "directional" => GenericLightType::Directional,
        _ => GenericLightType::Omni,
    };
    let shape = match fold(&e.option("shape")).as_str() {
        "circle" => GenericLightShape::Circle,
        _ => GenericLightShape::Rectangle,
    };
    GenericLightDefinition {
        light_type,
        flags: GenericLightFlags {
            use_near_attenuation: has("use near attenuation"),
            use_far_attenuation: has("use far attenuation"),
            inverse_squared_falloff: has("invere squared falloff"),
            light_version_1: has("light version 1"),
            has_clipping_planes: has("has clipping planes"),
        },
        shape,
        color: e.read_rgb("color"),
        intensity: e.real("intensity"),
        hotspot_size: e.real("hotspot size"),
        hotspot_cutoff_size: e.real("hotspot cutoff size"),
        hotspot_falloff_speed: e.real("hotspot falloff speed"),
        near_attenuation_bounds: e.read_real_bounds("near attenuation bounds"),
        far_attenuation_bounds: e.read_real_bounds("far attenuation bounds"),
        aspect: e.real("aspect"),
    }
}

/// An instance as stored.
fn generic_light_instance_read(e: &TagStruct<'_>) -> GenericLightInstance {
    let has = |option: &str| e.has_flag("screen space specular", option);
    let bungie_light_type = match fold(&e.option("bungie light type")).as_str() {
        "uberlight" => BungieLightType::UberLight,
        "inlinedlight" => BungieLightType::InlinedLight,
        "screenspacelight" => BungieLightType::ScreenSpaceLight,
        "rerenderlights" => BungieLightType::RerenderLights,
        _ => BungieLightType::DefaultLightmapLight,
    };
    GenericLightInstance {
        definition_index: e.int_or("definition index", -1) as i32,
        shader_reference_index: e.int_or("shader reference index", -1) as i32,
        origin: e.read_point3d("origin"),
        forward: e.read_vec3("forward"),
        up: e.read_vec3("up"),
        bungie_light_type,
        flags: LightInstanceFlags {
            screen_space_light_has_specular: has("screen space light has specular"),
            version_1_instances: has("version 1 instances"),
            rain_volume: has("rain volume"),
            has_lens_flare: has("has lens flare"),
        },
        bounce_light_control: e.real("bounce light control"),
        light_volume_distance: e.real("light volume distance"),
        light_volume_intensity_scalar: e.real("light volume intensity scalar"),
        fade_out_distance: e.real("fade out distance"),
        fade_start_distance: e.real("fade start distance"),
        user_control: reference(e, "user control"),
        shader_reference: reference(e, "shader reference"),
        gel_reference: reference(e, "gel reference"),
        lens_flare_reference: reference(e, "lens flare reference"),
    }
}

/// `k_degrees_to_radians`.
const DEGREES_TO_RADIANS: f32 = std::f32::consts::PI / 180.0;
/// Centimeters to world units, as the tool writes it (`0.0099999998f`).
const CENTIMETERS: f32 = 0.01;

/// `s_structure_lighting_generic_light_definition::postprocess_proc` (tool
/// `0x140DDD180`).
fn generic_light_definition_postprocess(d: &mut GenericLightDefinition) {
    if !d.flags.light_version_1 {
        d.flags.light_version_1 = true;
        if !d.flags.use_far_attenuation {
            d.flags.use_far_attenuation = true;
            let start = if d.flags.use_near_attenuation && d.near_attenuation_bounds.upper >= 900.0 { d.near_attenuation_bounds.upper } else { 900.0 };
            d.far_attenuation_bounds = RealBounds { lower: start, upper: 4000.0 };
        }
        let scale = match d.light_type {
            GenericLightType::Spot => 0.025,
            GenericLightType::Directional => 0.005,
            GenericLightType::Omni => 0.003,
        };
        d.flags.inverse_squared_falloff = true;
        d.intensity = d.intensity * 125.786_16 * scale;
    }
    if d.hotspot_falloff_speed == 0.0 {
        d.hotspot_falloff_speed = 5.0;
    }
    for b in [&mut d.near_attenuation_bounds, &mut d.far_attenuation_bounds] {
        b.lower *= CENTIMETERS;
        b.upper *= CENTIMETERS;
    }
    match d.light_type {
        GenericLightType::Spot => {
            d.hotspot_size *= DEGREES_TO_RADIANS;
            d.hotspot_cutoff_size *= DEGREES_TO_RADIANS;
        }
        GenericLightType::Directional => {
            d.hotspot_size *= CENTIMETERS;
            d.hotspot_cutoff_size *= CENTIMETERS;
        }
        GenericLightType::Omni => {}
    }
}

/// `s_structure_lighting_generic_light_instance::postprocess_proc` (tool
/// `0x140DDD2A0`). `lightmap_light_preview_mode` (which turns bake-only and
/// uber lights into screen-space ones) is taken as off.
fn generic_light_instance_postprocess(i: &mut GenericLightInstance) {
    if !i.flags.version_1_instances {
        i.flags.version_1_instances = true;
        i.bounce_light_control = 1.0;
    }
    if i.fade_out_distance == 0.0 && i.fade_start_distance == 0.0 {
        i.fade_out_distance = 255.0;
        i.fade_start_distance = 200.0;
    }
    i.flags.rain_volume = i.light_volume_distance > 0.0 && i.light_volume_intensity_scalar > 0.0;
}

/// The group's load step (`0x140647090`): the shader index cleared (rebuilt
/// for screen-space lights, whose shaders this crate does not load), `has lens
/// flare` from the flare reference, and every spot moved back along its axis
/// by the near attenuation's start (loop `0x1406478A0`-`0x14064790E`): the
/// authored point is where its light begins, the cone's apex lies behind it.
fn structure_lighting_info_group_postprocess(info: &mut StructureLightingInfo) {
    let StructureLightingInfo { definitions, instances } = info;
    for i in instances {
        i.shader_reference_index = -1;
        i.flags.has_lens_flare = i.lens_flare_reference.is_some();
        let definition = usize::try_from(i.definition_index).ok().and_then(|d| definitions.get(d));
        if let Some(spot) = definition.filter(|d| d.light_type == GenericLightType::Spot) {
            // The light looks along −up.
            let near = spot.near_attenuation_bounds.lower;
            i.origin.x += i.up.i * near;
            i.origin.y += i.up.j * near;
            i.origin.z += i.up.k * near;
        }
    }
}

// ---------------------------------------------------------------- ids

/// `build_max_light_unique_id` (tool `0x141169A80`): the instance index with
/// the inverted BSP index in the top byte, so a BSP-0 light is never 0.
pub fn build_max_light_unique_id(bsp: BspIndex, instance: u32) -> i32 {
    let modified = !bsp;
    ((u32::from(modified) << 24) | (instance & 0x00FF_FFFF)) as i32
}

/// `decode_max_light_unique_id` (tool `0x14116A820`): `(bsp, instance)`.
pub fn decode_max_light_unique_id(id: i32) -> (BspIndex, u32) {
    let id = id as u32;
    (!((id >> 24) as u8), id & 0x00FF_FFFF)
}

/// What an `analytical light index` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyticalLightIndex {
    /// 0: no analytical light. A probe with 0 zeroes its sun visibility; an
    /// instance record with 0 makes no call.
    None,
    /// `0xFFBEEF00 | sky`: scenario `skies[sky mod count]`'s render-model
    /// `sun`. Any value with all of `0xFFBEEF00`'s bits takes this form,
    /// −1 included (sky 255), as `fix_analytical_light_unique_id` treats it.
    Sky(u8),
    /// An `stli` instance through [`decode_max_light_unique_id`].
    Uber { bsp: BspIndex, instance: u32 },
}

/// `k_subpart_no_analytical_light_index` / the sky form's mask.
pub const SKY_ANALYTICAL_LIGHT: u32 = 0xFFBE_EF00;

impl AnalyticalLightIndex {
    pub fn from_raw(v: i32) -> AnalyticalLightIndex {
        let u = v as u32;
        if u == 0 {
            AnalyticalLightIndex::None
        } else if u & SKY_ANALYTICAL_LIGHT == SKY_ANALYTICAL_LIGHT {
            AnalyticalLightIndex::Sky(u as u8)
        } else {
            let (bsp, instance) = decode_max_light_unique_id(v);
            AnalyticalLightIndex::Uber { bsp, instance }
        }
    }
}

// ---------------------------------------------------------------- runtime lights

/// What a created max light does, by its `bungie light type`
/// (`fade_and_process_highest_priority_visible_lights` 360 `0x826A4280`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxLightKind {
    /// Type 0, created only for its rain volume or lens flare: lights
    /// nothing.
    BakeOnly,
    /// Type 1: lights only as the analytical light of what was baked with it.
    Uber,
    /// Type 2: constants inside the lit shaders.
    Inlined,
    /// Type 3: the screen-space pass.
    ScreenSpace,
    /// Type 4: the re-render pass.
    Rerender,
}

/// An inline light's parameters (360 `0x826A4C90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InlineLightParameters {
    /// `far attenuation bounds` after the postprocess.
    pub range: RealBounds,
    /// `hotspot falloff speed`.
    pub falloff: f32,
    /// Non-omni: `(cos(cutoff / 2), 1 / (cos(size / 2) − cos(cutoff / 2)))`,
    /// the second 1 when the difference is 1e-4 or less.
    pub cone: Option<(f32, f32)>,
}

/// One runtime light made from an `stli` instance
/// (`lighting_info_light_place`).
#[derive(Debug, Clone, PartialEq)]
pub struct MaxLight {
    pub bsp: BspIndex,
    pub instance: u32,
    pub unique_id: i32,
    pub kind: MaxLightKind,
    pub origin: RealPoint3d,
    /// −`up`.
    pub forward: RealVector3d,
    /// (−`up`) × `forward`.
    pub up: RealVector3d,
    /// Definition color × intensity (`light_update_max_light`); black when
    /// the definition is missing.
    pub color: RealRgbColor,
    pub light_type: GenericLightType,
    /// The `user control` light tag `light_new_unattached` receives.
    pub user_control: Option<TagReference>,
    /// `lens flare reference`: shown whatever the kind (360 `0x82B7AED0`).
    pub lens_flare: Option<TagReference>,
    /// Where the flare is created (`0x1410A2B60`): the origin, moved along
    /// `forward` by the near attenuation minimum for a spot, which is the
    /// authored point.
    pub lens_flare_position: RealPoint3d,
    pub fade_out_distance: f32,
    pub fade_start_distance: f32,
    pub inline: Option<InlineLightParameters>,
}

/// The inline parameters of a definition.
pub fn inline_light_parameters(d: &GenericLightDefinition) -> InlineLightParameters {
    let cone = (d.light_type != GenericLightType::Omni).then(|| {
        let cutoff = (d.hotspot_cutoff_size * 0.5).cos();
        let diff = (d.hotspot_size * 0.5).cos() - cutoff;
        (cutoff, if diff <= 1e-4 { 1.0 } else { 1.0 / diff })
    });
    InlineLightParameters { range: d.far_attenuation_bounds, falloff: d.hotspot_falloff_speed, cone }
}

/// Whether an instance becomes a runtime light: `bungie light type ≠ 0`, or
/// `rain volume`, or `has lens flare` (360 `0x82B74BA0`).
pub fn creates_max_light(i: &GenericLightInstance) -> bool {
    i.bungie_light_type != BungieLightType::DefaultLightmapLight || i.flags.rain_volume || i.flags.has_lens_flare
}

/// `lights_add_max_light_in_lighting_info(bsp)` (360 `0x82B74B18`, MCC
/// `0x140D620E0`; `debug_load_lighting_info_lights` is 1 in MCC).
pub fn lights_add_max_light_in_lighting_info(bsp: BspIndex, info: &StructureLightingInfo) -> Vec<MaxLight> {
    let mut out = Vec::new();
    for (ii, i) in info.instances.iter().enumerate() {
        if !creates_max_light(i) {
            continue;
        }
        let definition = info.definition_of(i);
        let forward = -i.up;
        let up = forward.cross(i.forward);
        let color = definition.map_or(RealRgbColor::default(), |d| RealRgbColor {
            red: d.color.red * d.intensity,
            green: d.color.green * d.intensity,
            blue: d.color.blue * d.intensity,
        });
        let light_type = definition.map_or(GenericLightType::Omni, |d| d.light_type);
        let mut lens_flare_position = i.origin;
        if let Some(d) = definition.filter(|d| d.light_type == GenericLightType::Spot) {
            let s = d.near_attenuation_bounds.lower;
            lens_flare_position = RealPoint3d { x: i.origin.x + forward.i * s, y: i.origin.y + forward.j * s, z: i.origin.z + forward.k * s };
        }
        let kind = match i.bungie_light_type {
            BungieLightType::DefaultLightmapLight => MaxLightKind::BakeOnly,
            BungieLightType::UberLight => MaxLightKind::Uber,
            BungieLightType::InlinedLight => MaxLightKind::Inlined,
            BungieLightType::ScreenSpaceLight => MaxLightKind::ScreenSpace,
            BungieLightType::RerenderLights => MaxLightKind::Rerender,
        };
        out.push(MaxLight {
            bsp,
            instance: ii as u32,
            unique_id: build_max_light_unique_id(bsp, ii as u32),
            kind,
            origin: i.origin,
            forward,
            up,
            color,
            light_type,
            user_control: i.user_control.clone(),
            lens_flare: i.lens_flare_reference.clone(),
            lens_flare_position,
            fade_out_distance: i.fade_out_distance,
            fade_start_distance: i.fade_start_distance,
            inline: definition.map(inline_light_parameters),
        });
    }
    out
}

/// An uber light as an analytical light (`get_lightmap_analytical_light` 360
/// `0x826DF298`): `(position or direction, color, directional)`. A
/// `directional` definition (enum value 2) gives the light's forward (−`up`);
/// omni and spot (0, 1) give the origin. The color is definition color ×
/// intensity; the 360 build seems to take the gamma off the color first, and
/// that curve is not applied here `[inferred: not read]`.
pub fn uber_light(info: &StructureLightingInfo, instance: u32) -> Option<([f32; 3], [f32; 3], bool)> {
    let i = info.instances.get(instance as usize)?;
    let d = info.definition_of(i)?;
    let directional = d.light_type == GenericLightType::Directional;
    let v = if directional {
        let f = -i.up;
        [f.i, f.j, f.k]
    } else {
        [i.origin.x, i.origin.y, i.origin.z]
    };
    Some((v, [d.color.red * d.intensity, d.color.green * d.intensity, d.color.blue * d.intensity], directional))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn def(light_type: GenericLightType, near: Option<f32>) -> GenericLightDefinition {
        GenericLightDefinition {
            light_type,
            flags: GenericLightFlags { use_near_attenuation: near.is_some(), ..GenericLightFlags::default() },
            intensity: 10.0,
            hotspot_size: 60.0,
            hotspot_cutoff_size: 90.0,
            near_attenuation_bounds: RealBounds { lower: 100.0, upper: near.unwrap_or(0.0) },
            ..GenericLightDefinition::default()
        }
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * b.abs().max(1.0)
    }

    #[test]
    fn old_definitions_convert_by_type() {
        for (t, s) in [(GenericLightType::Spot, 0.025), (GenericLightType::Omni, 0.003), (GenericLightType::Directional, 0.005)] {
            let mut d = def(t, None);
            generic_light_definition_postprocess(&mut d);
            assert!(close(d.intensity, 10.0 * 125.786_16 * s), "{t:?} {}", d.intensity);
            assert!(d.flags.light_version_1 && d.flags.use_far_attenuation && d.flags.inverse_squared_falloff);
            assert_eq!(d.hotspot_falloff_speed, 5.0);
            // 900 and 4000 centimeters.
            assert!(close(d.far_attenuation_bounds.lower, 9.0) && close(d.far_attenuation_bounds.upper, 40.0));
        }
        // One already converted keeps its intensity and far bounds.
        let mut v = def(GenericLightType::Omni, None);
        v.flags.light_version_1 = true;
        generic_light_definition_postprocess(&mut v);
        assert_eq!(v.far_attenuation_bounds, RealBounds::default());
        assert_eq!(v.intensity, 10.0);
    }

    #[test]
    fn far_attenuation_starts_at_a_large_near_maximum() {
        for (near, far) in [(1200.0, 12.0), (800.0, 9.0)] {
            let mut d = def(GenericLightType::Omni, Some(near));
            generic_light_definition_postprocess(&mut d);
            assert!(close(d.far_attenuation_bounds.lower, far));
        }
        // Centimeters to world units, spot degrees to radians, directional
        // hotspot × 0.01.
        let mut s = def(GenericLightType::Spot, None);
        generic_light_definition_postprocess(&mut s);
        assert!(close(s.near_attenuation_bounds.lower, 1.0));
        assert!(close(s.hotspot_size, std::f32::consts::FRAC_PI_3));
        let mut d = def(GenericLightType::Directional, None);
        generic_light_definition_postprocess(&mut d);
        assert!(close(d.hotspot_size, 0.6));
    }

    #[test]
    fn instances_get_fade_defaults_and_rain_volumes() {
        let mut i = GenericLightInstance { light_volume_distance: 2.0, light_volume_intensity_scalar: 1.0, ..GenericLightInstance::default() };
        generic_light_instance_postprocess(&mut i);
        assert_eq!((i.fade_out_distance, i.fade_start_distance), (255.0, 200.0));
        assert!(i.flags.rain_volume && i.flags.version_1_instances);
        assert_eq!(i.bounce_light_control, 1.0);
        let mut j = GenericLightInstance { fade_out_distance: 50.0, light_volume_distance: 2.0, ..GenericLightInstance::default() };
        generic_light_instance_postprocess(&mut j);
        assert_eq!((j.fade_out_distance, j.fade_start_distance), (50.0, 0.0));
        assert!(!j.flags.rain_volume);
    }

    #[test]
    fn unique_ids_round_trip() {
        let id = build_max_light_unique_id(0, 5);
        assert_eq!(id as u32, 0xFF00_0005);
        assert_eq!(decode_max_light_unique_id(id), (0, 5));
        assert_eq!(decode_max_light_unique_id(build_max_light_unique_id(12, 0x1234)), (12, 0x1234));
        assert_ne!(build_max_light_unique_id(0, 0), 0);
    }

    #[test]
    fn analytical_indices_decode() {
        assert_eq!(AnalyticalLightIndex::from_raw(0xFFBE_EF00_u32 as i32), AnalyticalLightIndex::Sky(0));
        assert_eq!(AnalyticalLightIndex::from_raw(0xFFBE_EF03_u32 as i32), AnalyticalLightIndex::Sky(3));
        assert_eq!(AnalyticalLightIndex::from_raw(0), AnalyticalLightIndex::None);
        assert_eq!(AnalyticalLightIndex::from_raw(build_max_light_unique_id(2, 7)), AnalyticalLightIndex::Uber { bsp: 2, instance: 7 });
        // A near miss of the sky mask is an uber id.
        assert!(matches!(AnalyticalLightIndex::from_raw(0xFFBE_0000_u32 as i32), AnalyticalLightIndex::Uber { .. }));
    }

    #[test]
    fn only_lights_rain_and_flares_are_created() {
        let flare = TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: "fx\\flare".into() };
        let mut info = StructureLightingInfo {
            definitions: vec![GenericLightDefinition { light_type: GenericLightType::Spot, color: RealRgbColor { red: 1.0, green: 0.5, blue: 0.0 }, intensity: 2.0, near_attenuation_bounds: RealBounds { lower: 3.0, upper: 4.0 }, ..GenericLightDefinition::default() }],
            instances: vec![
                GenericLightInstance { definition_index: 0, ..GenericLightInstance::default() },
                GenericLightInstance { definition_index: 0, up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 }, forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 }, lens_flare_reference: Some(flare.clone()), ..GenericLightInstance::default() },
                GenericLightInstance { definition_index: 0, bungie_light_type: BungieLightType::ScreenSpaceLight, ..GenericLightInstance::default() },
            ],
        };
        structure_lighting_info_group_postprocess(&mut info);
        let lights = lights_add_max_light_in_lighting_info(1, &info);
        assert_eq!(lights.iter().map(|l| (l.instance, l.kind)).collect::<Vec<_>>(), [(1, MaxLightKind::BakeOnly), (2, MaxLightKind::ScreenSpace)]);
        let l = &lights[0];
        assert_eq!(l.lens_flare.as_ref(), Some(&flare));
        assert_eq!(l.forward, RealVector3d { i: 0.0, j: 0.0, k: -1.0 });
        // The spot's cone begins 3 units behind the authored point, where its
        // flare stays.
        assert_eq!(l.origin, RealPoint3d { x: 0.0, y: 0.0, z: 3.0 });
        assert_eq!(l.lens_flare_position, RealPoint3d { x: 0.0, y: 0.0, z: 0.0 });
        assert_eq!(l.color, RealRgbColor { red: 2.0, green: 1.0, blue: 0.0 });
        assert_eq!(decode_max_light_unique_id(l.unique_id), (1, 1));
    }

    #[test]
    fn inline_cones() {
        let d = GenericLightDefinition { light_type: GenericLightType::Spot, hotspot_size: 1.0, hotspot_cutoff_size: 2.0, ..GenericLightDefinition::default() };
        let (c, k) = inline_light_parameters(&d).cone.unwrap();
        assert!(close(c, 1f32.cos()));
        assert!(close(k, 1.0 / (0.5f32.cos() - 1f32.cos())));
        let flat = GenericLightDefinition { light_type: GenericLightType::Spot, hotspot_size: 1.0, hotspot_cutoff_size: 1.0, ..GenericLightDefinition::default() };
        assert_eq!(inline_light_parameters(&flat).cone.unwrap().1, 1.0);
        assert!(inline_light_parameters(&GenericLightDefinition::default()).cone.is_none());
    }
}
