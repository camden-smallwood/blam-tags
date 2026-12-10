//! Reach's structure lighting info (`scenario_structure_lighting_info`,
//! `stli`): its light definitions and instances after the tag postprocess,
//! the runtime lights the game makes of them at BSP activation, and the
//! analytical-light ids the lightmap records name.
//!
//! Sources:
//! - group postprocess M `0x1402A6B20` (3-reach §3), faux
//!   `structures/structure_lighting_definitions.cpp:131-143`
//!   (`s_structure_lighting_info::structure_lighting_info_postprocess`,
//!   tool `0x140DDD380`): every instance's `shader reference index` = NONE and
//!   `has lens flare` = the flare reference resolved;
//! - per-element postprocesses (not in the editor), faux `:27-112`
//!   (definition tool `0x140DDD180`, instance `0x140DDD2A0`);
//! - runtime lights: `lights_add_max_light_in_lighting_info` X `0x82B74B18`,
//!   `lighting_info_light_place` X `0x82B74BA0`, M `0x140D620E0`; inline-light
//!   parameters X `0x826A4C90`; lens flares at max lights X `0x82B7AED0`
//!   (3-reach §3, 2-reach §7);
//! - analytical-light ids: `build_max_light_unique_id` /
//!   `decode_max_light_unique_id` (faux `render/lightmap_sample.cpp`, tool
//!   `0x141169A80`, `0x14116A820`), the `0xFFBEEF00 | sky` form
//!   (`get_lightmap_analytical_light` X `0x826DF298`, M `0x14087D370`;
//!   1-reach §3.6; faux `scenario_lightmap_definitions.cpp:141`).
//!
//! Loose kit tags hold the raw values and no `has lens flare` bit (m35_080:
//! flags 0x2 on all 35 instances, 19 with a flare reference): tool saves them
//! with the reference unresolved `[inferred for the cause]`. Here a reference
//! that names a tag counts as resolved.

use blam_tags::TagStruct;
use blam_tags::math::{RealBounds, RealPoint3d, RealRgbColor, RealVector3d};
use blam_tags_definitions::runtime::fold;

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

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
    pub user_control: Option<TagRef>,
    pub shader_reference: Option<TagRef>,
    pub gel_reference: Option<TagRef>,
    pub lens_flare_reference: Option<TagRef>,
}

/// A BSP's `stli` after the postprocess.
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
}

fn flag_set(s: &TagStruct<'_>, field: &str) -> Vec<String> {
    s.read_flag_names(field).unwrap_or_default().iter().map(|(_, n)| fold(n)).collect()
}

fn enum_folded(s: &TagStruct<'_>, field: &str) -> Option<String> {
    s.read_enum_name(field).map(|n| fold(&n))
}

fn rgb(s: &TagStruct<'_>, field: &str) -> RealRgbColor {
    s.read_rgb(field)
}

/// A definition as stored.
pub fn generic_light_definition_read(e: &TagStruct<'_>) -> GenericLightDefinition {
    let set = flag_set(e, "flags");
    let has = |n: &str| set.contains(&fold(n));
    let light_type = match enum_folded(e, "type").as_deref() {
        Some("spot") => GenericLightType::Spot,
        Some("directional") => GenericLightType::Directional,
        _ => GenericLightType::Omni,
    };
    let shape = match enum_folded(e, "shape").as_deref() {
        Some("circle") => GenericLightShape::Circle,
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
        color: rgb(e, "color"),
        intensity: e.read_real("intensity").unwrap_or(0.0),
        hotspot_size: e.read_real("hotspot size").unwrap_or(0.0),
        hotspot_cutoff_size: e.read_real("hotspot cutoff size").unwrap_or(0.0),
        hotspot_falloff_speed: e.read_real("hotspot falloff speed").unwrap_or(0.0),
        near_attenuation_bounds: e.read_real_bounds("near attenuation bounds"),
        far_attenuation_bounds: e.read_real_bounds("far attenuation bounds"),
        aspect: e.read_real("aspect").unwrap_or(0.0),
    }
}

/// An instance as stored.
pub fn generic_light_instance_read(e: &TagStruct<'_>) -> GenericLightInstance {
    let set = flag_set(e, "screen space specular");
    let has = |n: &str| set.contains(&fold(n));
    let bungie_light_type = match enum_folded(e, "bungie light type").as_deref() {
        Some("uberlight") => BungieLightType::UberLight,
        Some("inlinedlight") => BungieLightType::InlinedLight,
        Some("screenspacelight") => BungieLightType::ScreenSpaceLight,
        Some("rerenderlights") => BungieLightType::RerenderLights,
        _ => BungieLightType::DefaultLightmapLight,
    };
    GenericLightInstance {
        definition_index: e.read_int_any("definition index").map_or(-1, |v| v as i32),
        shader_reference_index: e.read_int_any("shader reference index").map_or(-1, |v| v as i32),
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
        bounce_light_control: e.read_real("bounce light control").unwrap_or(0.0),
        light_volume_distance: e.read_real("light volume distance").unwrap_or(0.0),
        light_volume_intensity_scalar: e.read_real("light volume intensity scalar").unwrap_or(0.0),
        fade_out_distance: e.read_real("fade out distance").unwrap_or(0.0),
        fade_start_distance: e.read_real("fade start distance").unwrap_or(0.0),
        user_control: tag_ref_field(e, "user control"),
        shader_reference: tag_ref_field(e, "shader reference"),
        gel_reference: tag_ref_field(e, "gel reference"),
        lens_flare_reference: tag_ref_field(e, "lens flare reference"),
    }
}

/// `k_degrees_to_radians`.
const DEGREES_TO_RADIANS: f32 = std::f32::consts::PI / 180.0;
/// Centimetres to world units, as the tool writes it (`0.0099999998f`).
const CENTIMETRES: f32 = 0.01;

/// `s_structure_lighting_generic_light_definition::postprocess_proc` (tool
/// `0x140DDD180`, faux `:27-85`).
pub fn generic_light_definition_postprocess(d: &mut GenericLightDefinition, for_editor: bool) {
    if !d.flags.light_version_1 {
        d.flags.light_version_1 = true;
        if !d.flags.use_far_attenuation {
            d.flags.use_far_attenuation = true;
            let start = if d.flags.use_near_attenuation && d.near_attenuation_bounds.upper >= 900.0 { d.near_attenuation_bounds.upper } else { 900.0 };
            d.far_attenuation_bounds = RealBounds { lower: start, upper: 4000.0 };
        }
        let scale = match d.light_type {
            GenericLightType::Spot => 0.025,
            GenericLightType::Directional => 0.004_999_999_9,
            GenericLightType::Omni => 0.003,
        };
        d.flags.inverse_squared_falloff = true;
        d.intensity = d.intensity * 125.786_16 * scale;
    }
    if d.hotspot_falloff_speed == 0.0 {
        d.hotspot_falloff_speed = 5.0;
    }
    if for_editor {
        return;
    }
    for b in [&mut d.near_attenuation_bounds, &mut d.far_attenuation_bounds] {
        b.lower *= CENTIMETRES;
        b.upper *= CENTIMETRES;
    }
    match d.light_type {
        GenericLightType::Spot => {
            d.hotspot_size *= DEGREES_TO_RADIANS;
            d.hotspot_cutoff_size *= DEGREES_TO_RADIANS;
        }
        GenericLightType::Directional => {
            d.hotspot_size *= CENTIMETRES;
            d.hotspot_cutoff_size *= CENTIMETRES;
        }
        GenericLightType::Omni => {}
    }
}

/// `s_structure_lighting_generic_light_instance::postprocess_proc` (tool
/// `0x140DDD2A0`, faux `:87-112`). `lightmap_light_preview_mode` (which
/// turns bake-only and uber lights into screen-space ones) is taken as off.
pub fn generic_light_instance_postprocess(i: &mut GenericLightInstance, for_editor: bool) {
    if !i.flags.version_1_instances {
        i.flags.version_1_instances = true;
        i.bounce_light_control = 1.0;
    }
    if for_editor {
        return;
    }
    if i.fade_out_distance == 0.0 && i.fade_start_distance == 0.0 {
        i.fade_out_distance = 255.0;
        i.fade_start_distance = 200.0;
    }
    i.flags.rain_volume = i.light_volume_distance > 0.0 && i.light_volume_intensity_scalar > 0.0;
}

/// The group postprocess's per-instance part (M `0x1402A6B20`, faux
/// `:131-143`), run on every load: the shader index cleared (rebuilt for
/// screen-space lights, whose shaders this crate does not load) and `has
/// lens flare` from the flare reference.
pub fn structure_lighting_info_group_postprocess(info: &mut StructureLightingInfo) {
    for i in &mut info.instances {
        i.shader_reference_index = -1;
        i.flags.has_lens_flare = i.lens_flare_reference.is_some();
    }
}

/// A `stli` root read and postprocessed as a load does (`for_editor` skips
/// the per-element steps the editor skips).
pub fn structure_lighting_info_read(root: TagStruct<'_>, for_editor: bool) -> StructureLightingInfo {
    let block = |name: &str| root.field(name).and_then(|f| f.as_block());
    let mut info = StructureLightingInfo {
        definitions: block("generic light definitions").map(|b| b.iter().map(|e| generic_light_definition_read(&e)).collect()).unwrap_or_default(),
        instances: block("generic light instances").map(|b| b.iter().map(|e| generic_light_instance_read(&e)).collect()).unwrap_or_default(),
    };
    for d in &mut info.definitions {
        generic_light_definition_postprocess(d, for_editor);
    }
    for i in &mut info.instances {
        generic_light_instance_postprocess(i, for_editor);
    }
    structure_lighting_info_group_postprocess(&mut info);
    info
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

/// What an `analytical light index` names (1-reach §3.6).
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
/// (`fade_and_process_highest_priority_visible_lights` X `0x826A4280`).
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

/// An inline light's parameters (X `0x826A4C90`).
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
    /// Definition colour × intensity (`light_update_max_light`); black when
    /// the definition is missing.
    pub color: RealRgbColor,
    pub light_type: GenericLightType,
    /// The `user control` light tag `light_new_unattached` receives.
    pub user_control: Option<TagRef>,
    /// `lens flare reference`: shown whatever the kind (X `0x82B7AED0`).
    pub lens_flare: Option<TagRef>,
    /// Where the flare is created: the origin, moved along `forward` by the
    /// near attenuation minimum for a spot.
    pub lens_flare_position: RealPoint3d,
    pub fade_out_distance: f32,
    pub fade_start_distance: f32,
    pub inline: Option<InlineLightParameters>,
}

fn neg(v: RealVector3d) -> RealVector3d {
    RealVector3d { i: -v.i, j: -v.j, k: -v.k }
}

fn cross(a: RealVector3d, b: RealVector3d) -> RealVector3d {
    RealVector3d { i: a.j * b.k - a.k * b.j, j: a.k * b.i - a.i * b.k, k: a.i * b.j - a.j * b.i }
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
/// `rain volume`, or `has lens flare` (X `0x82B74BA0`).
pub fn creates_max_light(i: &GenericLightInstance) -> bool {
    i.bungie_light_type != BungieLightType::DefaultLightmapLight || i.flags.rain_volume || i.flags.has_lens_flare
}

/// `lights_add_max_light_in_lighting_info(bsp)` (X `0x82B74B18`, M
/// `0x140D620E0`; `debug_load_lighting_info_lights` is 1 in MCC).
pub fn lights_add_max_light_in_lighting_info(bsp: BspIndex, info: &StructureLightingInfo) -> Vec<MaxLight> {
    let mut out = Vec::new();
    for (ii, i) in info.instances.iter().enumerate() {
        if !creates_max_light(i) {
            continue;
        }
        let definition = info.definition_of(i);
        let forward = neg(i.up);
        let up = cross(forward, i.forward);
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

/// An uber light as an analytical light (`get_lightmap_analytical_light` X
/// `0x826DF298`): `(position or direction, colour, directional)`. A
/// `directional` definition (enum value 2, R1 §3.6's "type 2") gives the
/// light's forward (−`up`); omni and spot (0, 1) give the origin. The colour
/// is definition colour × intensity; R1 §3.6 reads it as de-gamma'd first,
/// and that curve is not applied here `[inferred: not read]`.
pub fn uber_light(info: &StructureLightingInfo, instance: u32) -> Option<([f32; 3], [f32; 3], bool)> {
    let i = info.instances.get(instance as usize)?;
    let d = info.definition_of(i)?;
    let directional = d.light_type == GenericLightType::Directional;
    let v = if directional {
        let f = neg(i.up);
        [f.i, f.j, f.k]
    } else {
        [i.origin.x, i.origin.y, i.origin.z]
    };
    Some((v, [d.color.red * d.intensity, d.color.green * d.intensity, d.color.blue * d.intensity], directional))
}

/// Each active BSP's `structure lighting_info`, read and postprocessed as
/// the game loads it.
pub fn reach_lighting_info_load(p: &mut dyn TagProvider, level: &Level, warnings: &mut Vec<String>) -> Vec<(BspIndex, StructureLightingInfo)> {
    let mut out = Vec::new();
    for b in &level.bsps {
        let Some(r) = level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.lighting_info.as_ref()) else { continue };
        match p.read_tag(&r.group, &r.path) {
            Ok(t) => out.push((b.index, structure_lighting_info_read(t.root(), false))),
            Err(e) => warnings.push(format!("structure lighting info {}: {e}", r.path)),
        }
    }
    out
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
    fn definitions_convert_once_by_type() {
        for (t, s) in [(GenericLightType::Spot, 0.025), (GenericLightType::Omni, 0.003), (GenericLightType::Directional, 0.005)] {
            let mut d = def(t, None);
            generic_light_definition_postprocess(&mut d, true);
            assert!(close(d.intensity, 10.0 * 125.786_16 * s), "{t:?} {}", d.intensity);
            assert!(d.flags.light_version_1 && d.flags.use_far_attenuation && d.flags.inverse_squared_falloff);
            assert_eq!(d.hotspot_falloff_speed, 5.0);
            // Editor: units untouched.
            assert_eq!(d.far_attenuation_bounds, RealBounds { lower: 900.0, upper: 4000.0 });
            // A second pass does not scale again.
            let before = d.intensity;
            generic_light_definition_postprocess(&mut d, true);
            assert_eq!(d.intensity, before);
        }
    }

    #[test]
    fn far_attenuation_starts_at_a_large_near_maximum() {
        let mut a = def(GenericLightType::Omni, Some(1200.0));
        generic_light_definition_postprocess(&mut a, true);
        assert_eq!(a.far_attenuation_bounds.lower, 1200.0);
        let mut b = def(GenericLightType::Omni, Some(800.0));
        generic_light_definition_postprocess(&mut b, true);
        assert_eq!(b.far_attenuation_bounds.lower, 900.0);
        // Not for the editor: centimetres to world units, spot degrees to
        // radians, directional hotspot × 0.01.
        let mut s = def(GenericLightType::Spot, None);
        generic_light_definition_postprocess(&mut s, false);
        assert!(close(s.far_attenuation_bounds.upper, 40.0));
        assert!(close(s.near_attenuation_bounds.lower, 1.0));
        assert!(close(s.hotspot_size, std::f32::consts::FRAC_PI_3));
        let mut d = def(GenericLightType::Directional, None);
        generic_light_definition_postprocess(&mut d, false);
        assert!(close(d.hotspot_size, 0.6));
        // An already-converted definition keeps its far bounds.
        let mut v = def(GenericLightType::Omni, None);
        v.flags.light_version_1 = true;
        generic_light_definition_postprocess(&mut v, true);
        assert_eq!(v.far_attenuation_bounds, RealBounds::default());
        assert_eq!(v.intensity, 10.0);
    }

    #[test]
    fn instances_get_fade_defaults_and_rain_volumes() {
        let mut i = GenericLightInstance { light_volume_distance: 2.0, light_volume_intensity_scalar: 1.0, ..GenericLightInstance::default() };
        generic_light_instance_postprocess(&mut i, false);
        assert_eq!((i.fade_out_distance, i.fade_start_distance), (255.0, 200.0));
        assert!(i.flags.rain_volume && i.flags.version_1_instances);
        assert_eq!(i.bounce_light_control, 1.0);
        let mut j = GenericLightInstance { fade_out_distance: 50.0, light_volume_distance: 2.0, ..GenericLightInstance::default() };
        generic_light_instance_postprocess(&mut j, false);
        assert_eq!((j.fade_out_distance, j.fade_start_distance), (50.0, 0.0));
        assert!(!j.flags.rain_volume);
        // The editor stops after the version step.
        let mut k = GenericLightInstance { light_volume_distance: 2.0, light_volume_intensity_scalar: 1.0, ..GenericLightInstance::default() };
        generic_light_instance_postprocess(&mut k, true);
        assert_eq!(k.fade_out_distance, 0.0);
        assert!(!k.flags.rain_volume);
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
        let flare = TagRef { group: "lens_flare".into(), path: "fx\\flare".into() };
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
        // The spot's flare sits 3 units along −up.
        assert_eq!(l.lens_flare_position, RealPoint3d { x: 0.0, y: 0.0, z: -3.0 });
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
