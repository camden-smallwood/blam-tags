//! Halo 4's `scenario_structure_lighting_info` (`stli`): the generic light
//! definitions and instances a BSP names, the Dynamic instances the game
//! turns into lights (`lights_initialize_for_new_structure_bsp` M
//! `0x140E62590` → `lighting_info_light_place_instance` M `0x140E61790` →
//! `light_new_unattached` M `0x140E5F960`; 2-h4 §8.2), and the analytic
//! light an `analytical light index` names
//! (`s_geometry_sample::SetAnalyticLightInfo` M `0x1404F1B40`, decompiled
//! this round; `GetAnalyticLightData` M `0x1408C2550`). Package H4-A.

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::TagStruct;

use crate::render::render_objects_static_lighting_halo2::mapping_function_bytes;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap_halo4::SUN_ANALYTICAL_LIGHT;
use crate::scenario::scenario_zone_state::Level;
use crate::objects::object_lights_halo4::H4LightFunction;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{BackendTags, TagRef};
use blam_tags::math::real_math::cross;

/// `midnight_light_type_enum_definition`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Halo4LightType {
    #[default]
    Point,
    Spot,
    Directional,
    Area,
    Sun,
}

/// `structure_lighting_light_mode_enum`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Halo4LightMode {
    #[default]
    Dynamic,
    Static,
    Analytic,
}

/// The functions of a definition's `Midnight_Light_Parameters`, kept so a
/// light can be evaluated as the game does: `light_function::EvaluateFunction`
/// (X `0x84BCA490`, MCC Sapien `0x14131EEF0`) on `game seconds − at`, never at
/// a fixed 0 (see [`Halo4LightDefinition::at`]).
#[derive(Debug, Clone, Default)]
pub struct Halo4LightFunctions {
    pub intensity: Option<H4LightFunction>,
    pub attenuation_end: Option<H4LightFunction>,
    pub outer_cone: Option<H4LightFunction>,
    pub rotation: Option<H4LightFunction>,
    pub offset_x: Option<H4LightFunction>,
    pub offset_y: Option<H4LightFunction>,
}

impl PartialEq for Halo4LightFunctions {
    /// The same functions: the same variable names and the same shared
    /// mapping (definitions read apart compare unequal).
    fn eq(&self, other: &Self) -> bool {
        fn same(a: &Option<H4LightFunction>, b: &Option<H4LightFunction>) -> bool {
            match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => a.input == b.input && a.range == b.range && std::sync::Arc::ptr_eq(&a.function, &b.function),
                _ => false,
            }
        }
        same(&self.intensity, &other.intensity)
            && same(&self.attenuation_end, &other.attenuation_end)
            && same(&self.outer_cone, &other.outer_cone)
            && same(&self.rotation, &other.rotation)
            && same(&self.offset_x, &other.offset_x)
            && same(&self.offset_y, &other.offset_y)
    }
}

/// One `generic light definitions` element: its `Midnight_Light_Parameters`
/// (a whole `light` tag) and the bake flags. The scalar fields hold the
/// functions evaluated at game time 0 with the game's ranges (Intensity 0.5,
/// the rest 1); [`Self::at`] evaluates them at a frame's time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4LightDefinition {
    pub light_type: Halo4LightType,
    pub color: [f32; 3],
    /// `Intensity` at game time 0 (see the type's doc).
    pub intensity: f32,
    pub target_color: [f32; 3],
    /// `Lighting Mode` Artistic (else Physically Correct).
    pub artistic: bool,
    pub attenuation_start: f32,
    /// `Distance Attenuation End` at 0: the radius.
    pub attenuation_end: f32,
    pub camera_fade: (f32, f32),
    /// Degrees.
    pub inner_cone: f32,
    /// `Outer Cone End` at 0, degrees.
    pub outer_cone: f32,
    pub shadows: bool,
    /// `Cone Projection Shape` other than `Cone` (def +160, copied to the
    /// light datum +84 by `MidnightLightFromDefinition` M `0x1408DD5A0`):
    /// the shadow projection's scale takes √2 (`sub_1408E0490` M, the
    /// shadow matrices of `RenderSpotlight`).
    pub frustum_projection: bool,
    /// `Shadow Near Clip Plane`, `Shadow Far Clip Plane` and `Shadow Bias
    /// Offset` (def +164 / +168 / +172 → datum +152 / +156 / +160, the same
    /// function): a near or far that is not 0 replaces the shadow
    /// projection's own; the bias adds to the casters' depth bias
    /// (`MidnightLightParfait::RenderShadow` M `0x1408DED10`).
    pub shadow_near: f32,
    pub shadow_far: f32,
    pub shadow_bias: f32,
    pub screenspace: bool,
    pub ignore_dynamic_objects: bool,
    pub cinema_only: bool,
    pub cinema_exclude: bool,
    pub gobo: Option<TagRef>,
    /// The gobo's placement (`Dynamic Gobo`, copied into the light datum by
    /// `MidnightLightFromDefinition` X `0x83AE3488`).
    pub gobo_placement: Halo4GoboPlacement,
    /// `Specular Contribution` (def +198, copied to the light datum +95 by
    /// `MidnightLightFromDefinition` M `0x1408DD5A0`): the technique's
    /// specular bit (×8, 2-h4 §8.4).
    pub specular: bool,
    /// `Diffuse Contribution` (+199 → datum +96).
    pub diffuse: bool,
    pub light_channels: u32,
    pub shadow_channels: u32,
    pub lens_flare: Option<TagRef>,
    /// The definition's `sun`.
    pub sun: bool,
    /// The functions the scalars above were evaluated from.
    pub functions: Halo4LightFunctions,
}

/// `Tile Behavior` (`midnight_gobo_tile_behavior_enum_definition`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Halo4GoboTile {
    #[default]
    Clamp,
    Repeat,
    Mirror,
}

/// A light definition's gobo fields, functions at input 0, as the light
/// datum holds them (`MidnightLightFromDefinition` X `0x83AE3488`): datum
/// +164 rotation (`EvaluateRotationInRadians`: the function × π/180), +168
/// `Aspect Ratio`, +172 `Tile Behavior`, +176 / +180 `Repeat X` / `Y`,
/// +184 / +188 `Offset X` / `Y` (`EvaluateOffsetX` / `Y`, unscaled), +192 the
/// frame (0 at creation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4GoboPlacement {
    /// Radians.
    pub rotation: f32,
    pub aspect: f32,
    pub tile: Halo4GoboTile,
    pub repeat: [f32; 2],
    pub offset: [f32; 2],
}

impl Default for Halo4GoboPlacement {
    /// The tag defaults a light without the fields reads as.
    fn default() -> Self {
        Halo4GoboPlacement { rotation: 0.0, aspect: 1.0, tile: Halo4GoboTile::Clamp, repeat: [1.0, 1.0], offset: [0.0, 0.0] }
    }
}

/// One `generic light instances` element.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4LightInstance {
    pub definition: Option<u32>,
    pub mode: Halo4LightMode,
    pub origin: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub fade: (f32, f32),
}

/// A BSP's `stli`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4LightingInfo {
    pub tag: Option<TagRef>,
    pub definitions: Vec<Halo4LightDefinition>,
    pub instances: Vec<Halo4LightInstance>,
}

/// The analytic light of a sample or an instance (sample +84…+112).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4AnalyticLight {
    /// Direction the light comes from (the sun: −`Lbsp +36`) or position.
    pub vector: [f32; 3],
    /// Colour × intensity.
    pub colour: [f32; 3],
    pub is_sun: bool,
    /// +112: 0xFFFF the sun, else the `stli` instance index.
    pub index: i32,
}

/// A Dynamic instance as `light_new_unattached` creates it.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4DynamicLight {
    pub bsp: BspIndex,
    pub instance: u32,
    pub position: [f32; 3],
    /// −`up` of the instance.
    pub forward: [f32; 3],
    /// The instance's `forward`, or a perpendicular when it is not one
    /// `[inferred: the fallback's exact form]`.
    pub up: [f32; 3],
    /// `Area` and `Sun` become `Point` (`MidnightLightFromDefinition`, M
    /// `0x1408DD5A0`).
    pub light_type: Halo4LightType,
    pub definition: Halo4LightDefinition,
    /// Colour × intensity at age 0.
    pub colour: [f32; 3],
    /// Screen-space (Point always, else `Screenspace Light`), else forward.
    pub screen_space: bool,
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

fn vec3(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let v = s.read_vec3(name);
    [v.i, v.j, v.k]
}

/// A Halo 4 mapping struct's function blob. Halo 4's `data` is a data
/// field holding the bytes (the kit's `stli` `Intensity`, `Distance
/// Attenuation End` and `Outer Cone End` mappings, read with the Python
/// `blam_tags`); Halo 2's is a block of byte elements
/// ([`mapping_function_bytes`]), kept as the fallback. Reading only the
/// block left every Halo 4 function unread: no light had an attenuation end
/// or an outer cone.
pub fn halo4_function_bytes(mapping: &TagStruct<'_>) -> Option<Vec<u8>> {
    let field = mapping.field("data")?;
    match field.as_data() {
        Some(bytes) => Some(bytes.to_vec()),
        None => mapping_function_bytes(mapping),
    }
}

/// `EvaluateFunction`'s range for Intensity (`EvaluateIntensity` passes 0.5);
/// every other light function is evaluated with 1.
const INTENSITY_RANGE: f32 = 0.5;

impl Halo4LightDefinition {
    /// The definition's functions evaluated at `game_seconds`, for a light
    /// whose `at` is `at`: a Dynamic level light is a light datum whose `at` is
    /// its placement tick (`lighting_info_light_place_instance`, MCC
    /// `0x1412FCBB0`); an Analytic one is evaluated each pass with `at` 0
    /// (`GetAnalyticLightData`, MCC `0x140C4CD80`). Static lights are baked.
    pub fn at(&self, game_seconds: f32, at: f32) -> Self {
        let mut out = self.clone();
        let f = &self.functions;
        let eval = |function: &Option<H4LightFunction>, range: f32| function.as_ref().map(|function| function.evaluate(game_seconds, at, range));
        if let Some(v) = eval(&f.intensity, INTENSITY_RANGE) {
            out.intensity = v;
        }
        if let Some(v) = eval(&f.attenuation_end, 1.0) {
            out.attenuation_end = v;
        }
        if let Some(v) = eval(&f.outer_cone, 1.0) {
            out.outer_cone = v;
        }
        if let Some(v) = eval(&f.rotation, 1.0) {
            out.gobo_placement.rotation = v.to_radians();
        }
        if let Some(v) = eval(&f.offset_x, 1.0) {
            out.gobo_placement.offset[0] = v;
        }
        if let Some(v) = eval(&f.offset_y, 1.0) {
            out.gobo_placement.offset[1] = v;
        }
        out
    }
}

fn on(s: &TagStruct<'_>, name: &str) -> bool {
    s.read_int_any(name) == Some(1)
}

fn read_definition(e: &TagStruct<'_>) -> Halo4LightDefinition {
    let sun = on(e, "sun");
    let Some(l) = e.field("Midnight_Light_Parameters").and_then(|f| f.as_struct()) else {
        return Halo4LightDefinition { sun, ..Halo4LightDefinition::default() };
    };
    let real = |n: &str| l.read_real(n).unwrap_or(0.0);
    let functions = Halo4LightFunctions {
        intensity: H4LightFunction::read(l, "Intensity"),
        attenuation_end: H4LightFunction::read(l, "Distance Attenuation End"),
        outer_cone: H4LightFunction::read(l, "Outer Cone End"),
        rotation: H4LightFunction::read(l, "Rotation"),
        offset_x: H4LightFunction::read(l, "Offset X"),
        offset_y: H4LightFunction::read(l, "Offset Y"),
    };
    let at_zero = |function: &Option<H4LightFunction>, range: f32| function.as_ref().map(|function| function.evaluate(0.0, 0.0, range));
    let light_type = match l.read_int_any("Light Type") {
        Some(1) => Halo4LightType::Spot,
        Some(2) => Halo4LightType::Directional,
        Some(3) => Halo4LightType::Area,
        Some(4) => Halo4LightType::Sun,
        _ => Halo4LightType::Point,
    };
    let mut d = Halo4LightDefinition {
        light_type,
        color: rgb(&l, "Light Color"),
        intensity: at_zero(&functions.intensity, INTENSITY_RANGE).unwrap_or(1.0),
        target_color: rgb(&l, "Target Color"),
        artistic: l.read_int_any("Lighting Mode") == Some(1),
        attenuation_start: real("Distance Attenuation Start"),
        attenuation_end: at_zero(&functions.attenuation_end, 1.0).unwrap_or(0.0),
        camera_fade: (real("Camera Distance Fade Start"), real("Camera Distance Fade End")),
        inner_cone: real("Inner Cone Angle"),
        outer_cone: at_zero(&functions.outer_cone, 1.0).unwrap_or(0.0),
        shadows: on(&l, "Shadows"),
        frustum_projection: l.read_int_any("Cone Projection Shape").is_some_and(|shape| shape != 0),
        shadow_near: real("Shadow Near Clip Plane"),
        shadow_far: real("Shadow Far Clip Plane"),
        shadow_bias: real("Shadow Bias Offset"),
        screenspace: on(&l, "Screenspace Light"),
        ignore_dynamic_objects: on(&l, "Ignore Dynamic Objects"),
        cinema_only: on(&l, "Cinema Only"),
        cinema_exclude: on(&l, "Cinema Exclude"),
        gobo: tag_ref_field(&l, "Gobo Tag Path"),
        gobo_placement: Halo4GoboPlacement {
            rotation: at_zero(&functions.rotation, 1.0).unwrap_or(0.0).to_radians(),
            aspect: real("Aspect Ratio"),
            tile: match l.read_int_any("Tile Behavior") {
                Some(1) => Halo4GoboTile::Repeat,
                Some(2) => Halo4GoboTile::Mirror,
                _ => Halo4GoboTile::Clamp,
            },
            repeat: [real("Repeat X"), real("Repeat Y")],
            offset: [at_zero(&functions.offset_x, 1.0).unwrap_or(0.0), at_zero(&functions.offset_y, 1.0).unwrap_or(0.0)],
        },
        specular: on(&l, "Specular Contribution"),
        diffuse: on(&l, "Diffuse Contribution"),
        light_channels: l.read_int_any("Light Channels").unwrap_or(0) as u32,
        shadow_channels: l.read_int_any("Shadow Channels").unwrap_or(0) as u32,
        lens_flare: tag_ref_field(&l, "Lens Flare"),
        sun,
        functions,
    };
    // The definition postprocess (X `0x831DDDF0`): a Point light casts no
    // shadow.
    if d.light_type == Halo4LightType::Point {
        d.shadows = false;
    }
    d
}

/// Read an `stli` root.
pub fn halo4_lighting_info_read(root: TagStruct<'_>) -> Halo4LightingInfo {
    let definitions = root.field("generic light definitions").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| read_definition(&e)).collect()).unwrap_or_default();
    let instances = root
        .field("generic light instances")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| Halo4LightInstance {
                    definition: e.read_int_any("Light Definition Index").and_then(|i| u32::try_from(i).ok()),
                    mode: match e.read_int_any("light mode") {
                        Some(1) => Halo4LightMode::Static,
                        Some(2) => Halo4LightMode::Analytic,
                        _ => Halo4LightMode::Dynamic,
                    },
                    origin: {
                        let p = e.read_point3d("origin");
                        [p.x, p.y, p.z]
                    },
                    forward: vec3(&e, "forward"),
                    up: vec3(&e, "up"),
                    fade: (e.read_real("fade out distance").unwrap_or(0.0), e.read_real("fade start distance").unwrap_or(0.0)),
                })
                .collect()
        })
        .unwrap_or_default();
    Halo4LightingInfo { tag: None, definitions, instances }
}

/// Every active BSP's `structure lighting_info`, each read once.
pub fn halo4_lighting_info_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Vec<(BspIndex, Halo4LightingInfo)> {
    let mut out = Vec::new();
    for b in &level.bsps {
        // Halo 4 names the stli from the sbsp (`structure lighting_info`,
        // sbsp +52; 1-h4 §3.1), not the scenario entry: the scenario's when
        // set, else the sbsp re-read for that one reference (`LoadedBsp`
        // does not keep it).
        let from_entry = level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.lighting_info.clone());
        let r = from_entry.or_else(|| {
            let s = level.scenario.bsps.get(usize::from(b.index))?.structure.clone()?;
            match p.read_tag_shared(&s.group, &s.path) {
                Ok(t) => tag_ref_field(&t.root(), "structure lighting_info"),
                Err(e) => {
                    warnings.push(format!("bsp {} {}: {e}", b.index, s.path));
                    None
                }
            }
        });
        let Some(r) = r else { continue };
        match p.read_tag_shared(&r.group, &r.path) {
            Ok(t) => {
                let mut info = halo4_lighting_info_read(t.root());
                info.tag = Some(r);
                out.push((b.index, info));
            }
            Err(e) => warnings.push(format!("bsp {} lighting info {}: {e}", b.index, r.path)),
        }
    }
    out
}

/// Gamma 2.2 to linear (`sub_14041A4E0`, not read: `[inferred]` the
/// exponent).
pub fn degamma(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| v.max(0.0).powf(2.2))
}

/// `SetAnalyticLightInfo` (M `0x1404F1B40`): 0xFFFF with a sun (the BSP's
/// `Lbsp` flag 0x200) → direction `−Lbsp +36`, colour `Lbsp +48`, the sun;
/// another index below the instance count whose definition index is valid
/// → its `origin`, colour = `Light Color` × the intensity, de-gammaed when
/// the instance's mode is Analytic; else none.
pub fn analytic_light_info(index: i32, info: Option<&Halo4LightingInfo>, sun: Option<([f32; 3], [f32; 3])>) -> Option<Halo4AnalyticLight> {
    if index == SUN_ANALYTICAL_LIGHT {
        let (d, c) = sun?;
        return Some(Halo4AnalyticLight { vector: [-d[0], -d[1], -d[2]], colour: c, is_sun: true, index });
    }
    if index < 0 {
        return None;
    }
    let info = info?;
    let instance = info.instances.get(index as usize)?;
    let def = info.definitions.get(instance.definition? as usize)?;
    let base = if instance.mode == Halo4LightMode::Analytic { degamma(def.color) } else { def.color };
    Some(Halo4AnalyticLight { vector: instance.origin, colour: base.map(|c| c * def.intensity), is_sun: false, index })
}

impl Halo4DynamicLight {
    /// The screen-space pass's technique (explicit 187 / 204,
    /// `RenderSSLightInternal` M `0x1408DE5C0`; 2-h4 §8.4): gobo·1 +
    /// shadow·2 + spot·4 + specular·8.
    ///
    /// A spot (`RenderSpotlight` X `0x83ADEC20`) takes the gobo bit when it
    /// names a gobo (datum +160 ≠ −1), the shadow bit when it casts shadows
    /// (+92), the spot bit and the specular bit (+95). A point
    /// (`RenderPointLight` X `0x82A6EB60`, the same pass) takes the specular
    /// bit alone: it binds no gobo and no shadow map.
    pub fn screen_space_technique(&self) -> u8 {
        let specular = u8::from(self.definition.specular) << 3;
        if self.light_type != Halo4LightType::Spot {
            return specular;
        }
        u8::from(self.definition.gobo.is_some()) | (u8::from(self.definition.shadows) << 1) | (1 << 2) | specular
    }
}

fn normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l > 1e-6).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

/// The lights a BSP's `stli` creates (2-h4 §8.2): Dynamic instances with a
/// valid definition; forward = −`up`, up = `forward` (a perpendicular when
/// it is not one); Area and Sun as Point; colour × intensity; lights with
/// no colour, radius or cone are kept (the draw list's rejection is per
/// view).
pub fn halo4_dynamic_lights(bsp: BspIndex, info: &Halo4LightingInfo) -> Vec<Halo4DynamicLight> {
    let mut out = Vec::new();
    for (k, i) in info.instances.iter().enumerate() {
        if i.mode != Halo4LightMode::Dynamic {
            continue;
        }
        let Some(def) = i.definition.and_then(|d| info.definitions.get(d as usize)) else { continue };
        let forward = normalize([-i.up[0], -i.up[1], -i.up[2]]).unwrap_or([0.0, 0.0, -1.0]);
        let mut up = normalize(i.forward).unwrap_or([0.0, 0.0, 1.0]);
        let d = forward[0] * up[0] + forward[1] * up[1] + forward[2] * up[2];
        if d.abs() > 1e-3 {
            up = normalize(cross(cross(forward, up), forward)).unwrap_or([0.0, 0.0, 1.0]);
        }
        let light_type = match def.light_type {
            Halo4LightType::Area | Halo4LightType::Sun => Halo4LightType::Point,
            t => t,
        };
        out.push(Halo4DynamicLight {
            bsp,
            instance: k as u32,
            position: i.origin,
            forward,
            up,
            light_type,
            colour: def.color.map(|c| c * def.intensity),
            screen_space: light_type == Halo4LightType::Point || def.screenspace,
            definition: def.clone(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> Halo4LightingInfo {
        let def = Halo4LightDefinition { color: [0.5, 0.5, 0.5], intensity: 2.0, light_type: Halo4LightType::Spot, ..Halo4LightDefinition::default() };
        let instance = |mode| Halo4LightInstance { definition: Some(0), mode, origin: [1.0, 2.0, 3.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], fade: (0.0, 0.0) };
        Halo4LightingInfo {
            tag: None,
            definitions: vec![def],
            instances: vec![instance(Halo4LightMode::Dynamic), instance(Halo4LightMode::Static), instance(Halo4LightMode::Analytic)],
        }
    }

    #[test]
    fn only_dynamic_instances_become_lights_facing_down_their_up() {
        let lights = halo4_dynamic_lights(0, &info());
        assert_eq!(lights.len(), 1, "Static and Analytic instances make no light");
        assert_eq!(lights[0].forward, [0.0, 0.0, -1.0]);
        assert_eq!(lights[0].up, [1.0, 0.0, 0.0]);
        assert_eq!(lights[0].colour, [1.0, 1.0, 1.0]);
        assert!(!lights[0].screen_space, "a spot without Screenspace Light is forward");
    }

    #[test]
    fn the_technique_carries_the_specular_bit() {
        let mut i = info();
        i.definitions[0].specular = true;
        let with = halo4_dynamic_lights(0, &i)[0].screen_space_technique();
        i.definitions[0].specular = false;
        let without = halo4_dynamic_lights(0, &i)[0].screen_space_technique();
        assert_eq!(with, 4 | 8, "a spot with specular");
        assert_eq!(without, 4);
    }

    /// A spot naming a gobo takes the gobo bit; a point naming one does not
    /// (the control: `RenderPointLight` binds none).
    #[test]
    fn only_spots_take_the_gobo_bit() {
        let mut i = info();
        i.definitions[0].gobo = Some(TagRef { group: "bitmap".into(), path: "a\\gobo".into() });
        assert_eq!(halo4_dynamic_lights(0, &i)[0].screen_space_technique(), 1 | 4);
        i.definitions[0].light_type = Halo4LightType::Point;
        i.definitions[0].specular = true;
        assert_eq!(halo4_dynamic_lights(0, &i)[0].screen_space_technique(), 8);
    }

    #[test]
    fn analytic_info_names_the_sun_or_an_instance() {
        let sun = Some(([0.6, 0.8, 0.0], [10.0, 5.0, 2.0]));
        let s = analytic_light_info(SUN_ANALYTICAL_LIGHT, None, sun).unwrap();
        assert!(s.is_sun && s.vector == [-0.6, -0.8, -0.0]);
        // No sun flag, no sun.
        assert!(analytic_light_info(SUN_ANALYTICAL_LIGHT, None, None).is_none());
        let i = info();
        let a = analytic_light_info(2, Some(&i), sun).unwrap();
        // The Analytic instance's colour is de-gammaed; the Dynamic one's is not.
        let d = analytic_light_info(0, Some(&i), sun).unwrap();
        assert_eq!(d.colour, [1.0, 1.0, 1.0]);
        assert!(a.colour[0] < d.colour[0]);
        assert!(analytic_light_info(-1, Some(&i), sun).is_none());
        assert!(analytic_light_info(9, Some(&i), sun).is_none());
    }
}

// Halo 4's forward spots as their pass reads them (from Baboon's
// next/games/halo4/forward_lights, the engine half): which Dynamic lights
// draw forward, each spot's registers, reach and camera fade.

use blam_tags::math::real_math::BoundingSphere;

/// The angle falloff power (`MidnightLightFromDefinition` +112).
pub const ANGLE_FALLOFF_POWER: f32 = 2.0;

/// The smallest ramp a distance or cone falloff divides by `[inferred]`.
const FORWARD_SMALLEST: f32 = 1e-4;

/// Whether a Dynamic light draws forward (module doc): a spot, not
/// screen-space, artistic.
pub fn draws_forward(light: &Halo4DynamicLight) -> bool {
    light.light_type == Halo4LightType::Spot && !light.definition.screenspace && light.definition.artistic
}

/// One forward spot as its pass reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct H4ForwardSpot {
    pub position: [f32; 3],
    /// Unit, the way the spot points.
    pub forward: [f32; 3],
    /// Colour × intensity.
    pub colour: [f32; 3],
    pub start: f32,
    pub end: f32,
    /// Whole cone angles, radians; the inner no wider than the outer.
    pub inner: f32,
    pub outer: f32,
    pub specular: f32,
    pub diffuse: f32,
    /// The camera fade's start and end (`ApplyThrottles`).
    pub camera_fade: (f32, f32),
    pub ignore_objects: bool,
    /// The stli instance, for notes.
    pub instance: u32,
    /// The gobo it projects (the compose clears it when the bitmap does not
    /// load).
    pub gobo: Option<H4ForwardGobo>,
}

/// A forward spot's gobo: its bitmap, tile behaviour and rows.
#[derive(Debug, Clone, PartialEq)]
pub struct H4ForwardGobo {
    pub path: String,
    pub tile: Halo4GoboTile,
    pub rows: [[f32; 4]; 3],
}

impl H4ForwardGobo {
    /// `ps_dynamic_light_gobo_rotation` as the block's `float4x3` holds it:
    /// its four HLSL rows, row `i` = `(rows[0][i], rows[1][i], rows[2][i])`
    /// (the registers are its columns).
    pub fn rotation(&self) -> Vec<[f32; 4]> {
        (0..4).map(|i| [self.rows[0][i], self.rows[1][i], self.rows[2][i], 0.0]).collect()
    }
}

impl H4ForwardSpot {
    /// The spot of `light`, or `None` when it does not draw forward, adds no
    /// light (too dark, `light_color_too_dark`), or takes light away
    /// (`SetBlendReturnColor`'s subtract, not drawn here: no kit forward
    /// spot is negative).
    pub fn of(light: &Halo4DynamicLight) -> Option<Self> {
        if !draws_forward(light) || light.colour.iter().map(|c| c.abs()).sum::<f32>() <= FORWARD_SMALLEST || light.colour.iter().any(|c| *c < 0.0) {
            return None;
        }
        let d = &light.definition;
        let end = d.attenuation_end;
        let outer = d.outer_cone.to_radians();
        if end <= FORWARD_SMALLEST || outer <= FORWARD_SMALLEST {
            return None;
        }
        Some(Self {
            position: light.position,
            forward: light.forward,
            colour: light.colour,
            start: d.attenuation_start.min(end),
            end,
            inner: d.inner_cone.to_radians().min(outer),
            outer,
            specular: if d.specular { 1.0 } else { 0.0 },
            diffuse: if d.diffuse { 1.0 } else { 0.0 },
            camera_fade: d.camera_fade,
            ignore_objects: d.ignore_dynamic_objects,
            instance: light.instance,
            gobo: d.gobo.as_ref().map(|gobo| H4ForwardGobo { path: gobo.path.clone(), tile: d.gobo_placement.tile, rows: crate::objects::object_lights_halo4::gobo_rows(light) }),
        })
    }

    /// The light's reach: its position and attenuation end.
    pub fn sphere(&self) -> BoundingSphere {
        BoundingSphere { center: self.position, radius: self.end }
    }

    /// `ApplyThrottles`' camera fade from `eye`: 1 inside the start, 0 at
    /// or past a non-zero end, linear between.
    pub fn camera_fade(&self, eye: [f32; 3]) -> f32 {
        let (start, end) = self.camera_fade;
        let distance = (0..3).map(|k| (self.position[k] - eye[k]).powi(2)).sum::<f32>().sqrt();
        if end != 0.0 && distance >= end {
            return 0.0;
        }
        if distance > start && end > start { 1.0 - (distance - start) / (end - start) } else { 1.0 }
    }

    /// `ps_dynamic_lights[5]` (module doc), the colour scaled by `fade`.
    pub fn registers(&self, fade: f32) -> [[f32; 4]; 5] {
        let [x, y, z] = self.position;
        let [fx, fy, fz] = self.forward;
        let [r, g, b] = self.colour.map(|c| c * fade);
        let cutoff = (self.outer * 0.5).cos();
        let spread = (self.inner * 0.5).cos() - cutoff;
        let angle_ratio = if spread <= FORWARD_SMALLEST { f32::MAX } else { 1.0 / spread };
        let far_ratio = 1.0 / (self.end - self.start).max(FORWARD_SMALLEST);
        [
            [x, y, z, 0.0],
            [-fx, -fy, -fz, self.specular],
            [r, g, b, self.diffuse / std::f32::consts::PI],
            [cutoff, angle_ratio, ANGLE_FALLOFF_POWER, 0.0],
            [self.end * self.end, self.end, far_ratio, 0.0],
        ]
    }

    /// Whether a sphere can take this spot's light: it meets the reach and
    /// the cone widened by the sphere's angular size.
    pub fn reaches(&self, sphere: &BoundingSphere) -> bool {
        let d: [f32; 3] = std::array::from_fn(|k| sphere.center[k] - self.position[k]);
        let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if distance > self.end + sphere.radius {
            return false;
        }
        if distance <= sphere.radius {
            return true;
        }
        let along = (d[0] * self.forward[0] + d[1] * self.forward[1] + d[2] * self.forward[2]) / distance;
        let widened = (self.outer * 0.5 + (sphere.radius / distance).clamp(-1.0, 1.0).asin()).min(std::f32::consts::PI);
        along >= widened.cos()
    }
}

/// The spots among `lights` that draw forward, with what was left out and
/// why (one note per light).
pub fn h4_forward_spots<'a>(lights: impl IntoIterator<Item = &'a Halo4DynamicLight>, notes: &mut Vec<String>) -> Vec<H4ForwardSpot> {
    let mut spots = Vec::new();
    for light in lights {
        if !draws_forward(light) {
            continue;
        }
        match H4ForwardSpot::of(light) {
            Some(spot) => spots.push(spot),
            None => notes.push(format!("forward spot {} left out: no light, no reach, or negative", light.instance)),
        }
    }
    spots
}

#[cfg(test)]
mod forward_spot_tests {
    use super::*;
    use blam_tags::math::real_math::BoundingSphere;

    fn light(light_type: Halo4LightType, screenspace: bool, artistic: bool) -> Halo4DynamicLight {
        Halo4DynamicLight {
            bsp: 0,
            instance: 3,
            position: [1.0, 2.0, 3.0],
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            light_type,
            definition: Halo4LightDefinition {
                light_type,
                screenspace,
                artistic,
                attenuation_start: 2.0,
                attenuation_end: 10.0,
                inner_cone: 30.0,
                outer_cone: 60.0,
                specular: true,
                diffuse: true,
                ..Halo4LightDefinition::default()
            },
            colour: [2.0, 1.0, 0.5],
            screen_space: light_type == Halo4LightType::Point || screenspace,
        }
    }

    /// `RenderSpotlight`'s branch: an artistic spot that is not screen-space
    /// draws forward; the controls (a point light, a screen-space spot, a
    /// physically correct spot) do not.
    #[test]
    fn only_artistic_non_screen_spots_draw_forward() {
        assert!(draws_forward(&light(Halo4LightType::Spot, false, true)));
        assert!(!draws_forward(&light(Halo4LightType::Point, false, true)));
        assert!(!draws_forward(&light(Halo4LightType::Spot, true, true)));
        assert!(!draws_forward(&light(Halo4LightType::Spot, false, false)), "physically correct spots take the screen-space pass");
    }

    /// The five registers: position, −forward with the specular, colour
    /// with diffuse / π, the cone terms, the reach. The control: a closed
    /// cone (inner = outer) divides by nothing and takes `FLT_MAX`.
    #[test]
    fn the_registers_follow_set_light_pixel_shader_constants() {
        let spot = H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a forward spot");
        let r = spot.registers(1.0);
        assert_eq!(r[0], [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(r[1], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(&r[2][..3], &[2.0, 1.0, 0.5]);
        assert!((r[2][3] - 1.0 / std::f32::consts::PI).abs() < 1e-6);
        let cutoff = 30f32.to_radians().cos();
        assert!((r[3][0] - cutoff).abs() < 1e-6);
        assert!((r[3][1] - 1.0 / (15f32.to_radians().cos() - cutoff)).abs() < 1e-3);
        assert_eq!(r[3][2], ANGLE_FALLOFF_POWER);
        assert_eq!(r[4], [100.0, 10.0, 1.0 / 8.0, 0.0]);
        let closed = H4ForwardSpot { inner: spot.outer, ..spot.clone() };
        assert_eq!(closed.registers(1.0)[3][1], f32::MAX);
        assert_eq!(spot.registers(0.5)[2][0], 1.0, "the camera fade scales the colour");
    }

    /// A sphere under the cone and inside the reach is lit; the controls,
    /// one behind the spot and one past its end, are not.
    #[test]
    fn the_reach_is_the_cone_and_the_end() {
        let spot = H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a forward spot");
        let at = |center: [f32; 3], radius| BoundingSphere { center, radius };
        assert!(spot.reaches(&at([1.0, 2.0, -3.0], 0.5)), "below the spot, in the cone");
        assert!(!spot.reaches(&at([1.0, 2.0, 9.0], 0.5)), "behind it");
        assert!(!spot.reaches(&at([1.0, 2.0, -20.0], 0.5)), "past its end");
        assert!(spot.reaches(&at([1.0, 2.0, 3.0], 0.1)), "around the light itself");
    }

    /// The camera fade: whole inside the start, half way at the middle, none
    /// at the end; a zero end never fades (the control).
    #[test]
    fn the_camera_fade_follows_apply_throttles() {
        let spot = H4ForwardSpot { camera_fade: (10.0, 20.0), ..H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a spot") };
        let eye = |d: f32| [1.0 + d, 2.0, 3.0];
        assert_eq!(spot.camera_fade(eye(5.0)), 1.0);
        assert!((spot.camera_fade(eye(15.0)) - 0.5).abs() < 1e-6);
        assert_eq!(spot.camera_fade(eye(20.0)), 0.0);
        let never = H4ForwardSpot { camera_fade: (0.0, 0.0), ..spot };
        assert_eq!(never.camera_fade(eye(500.0)), 1.0);
    }
}
