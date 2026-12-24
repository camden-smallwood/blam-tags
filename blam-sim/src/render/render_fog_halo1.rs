//! Halo CE fog: the `fog` tag after its load step, the atmospheric and planar
//! fog of a view, the constants every world and model shader reads, the
//! structure fog pass and the per-object fog.
//!
//! A view's fog, which [`FogEase::step`] gives:
//!
//! 1. the atmospheric fog is the sky's (`scenario_get_atmospheric_fog` MCC
//!    `0x8707E0`): the camera cluster's sky, else `skies[0]`; its `outdoor`
//!    fields when that cluster sees a sky, its `indoor` ones when not;
//! 2. the window's last atmospheric fog moves toward it as far as the camera
//!    traveled (Sapien `0x4B3A80`);
//! 3. the planar fog is the camera cluster's `fog` (`structure_get_planar_fog`
//!    MCC `0x8977E0`): none, a fog plane's front region (mode 1, under the
//!    plane), or a region the cluster is wholly inside (mode 2);
//! 4. `render_player_frame` (MCC `0x826C30`) caps the planar opaque distance
//!    indoors and pulls the far distance in, then `_rasterizer_window_set_fog`
//!    (MCC `0x83F4D0`) substitutes the "no fog" values and writes c6–c9.
//!
//! [`Halo1ViewFog`] holds the result; its methods give the vertex constants
//! (c6–c9), the structure fog pass's pixel constants, one object's fog
//! constants and the fog of the sky's blended parts.

use blam_tags::math::RealPlane3d;
use blam_tags::math::real_math::{distance, dot};
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::{TagField, TagLoadError, TagStruct};
use blam_tags_definitions::runtime::{TagReference, fold};

use crate::camera::camera_rules::CameraRules;
use crate::render::render_view::View;
use crate::scenario::scenario_level_assembly_halo1::Halo1LevelAssembly;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;

/// An atmospheric fog parameter block of a `sky` (`outdoor fog *` or
/// `indoor fog *`), as the tag stores it. The sky's load step, which makes a
/// maximum density of 0 one, is the sky reader's
/// ([`Halo1Sky`](crate::scenario::scenario_level_assembly_halo1::Halo1Sky)).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AtmosphericFog {
    pub color: [f32; 3],
    pub maximum_density: f32,
    pub start_distance: f32,
    pub opaque_distance: f32,
}

impl AtmosphericFog {
    /// The block whose field names start with `prefix` (`"outdoor fog "`,
    /// `"indoor fog "`).
    pub fn read(s: &TagStruct<'_>, prefix: &str) -> AtmosphericFog {
        AtmosphericFog {
            color: s.rgb(&format!("{prefix}color")),
            maximum_density: s.real(&format!("{prefix}maximum density")),
            start_distance: s.real(&format!("{prefix}start distance")),
            opaque_distance: s.real(&format!("{prefix}opaque distance")),
        }
    }

    /// The opaque distance `scenario_get_atmospheric_fog` hands on: 0 stays
    /// 0 (no fog), else at least `start + 0.0001`.
    pub fn effective_opaque_distance(&self) -> f32 {
        if self.opaque_distance == 0.0 { 0.0 } else { self.opaque_distance.max(self.start_distance + 0.0001) }
    }

    /// This fog moved toward `target` by a camera that `traveled` so far:
    /// the distances by at most that much, density and color by at most 0.05
    /// of it (Sapien `0x4B3A80`).
    fn toward(&self, target: &AtmosphericFog, traveled: f32) -> AtmosphericFog {
        let step = |from: f32, to: f32, limit: f32| from + (to - from).clamp(-limit, limit);
        let small = traveled * 0.05;
        AtmosphericFog {
            color: [0, 1, 2].map(|k| step(self.color[k], target.color[k], small)),
            maximum_density: step(self.maximum_density, target.maximum_density, small),
            start_distance: step(self.start_distance, target.start_distance, traveled),
            opaque_distance: step(self.opaque_distance, target.opaque_distance, traveled),
        }
    }
}

/// The fog screen block of a `fog` tag (tag offset 132).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FogScreen {
    pub no_environment_multipass: bool,
    pub no_model_multipass: bool,
    pub no_texture_based_falloff: bool,
    /// Clamped to `[0, 4]` at load.
    pub layer_count: u16,
    /// `distance gradient`: `(near, far)`.
    pub distance: (f32, f32),
    /// `density gradient`: `(near, far)`.
    pub density: (f32, f32),
    pub start_distance_from_fog_plane: f32,
    /// `color`; `None` when 0 (the planar fog color is used).
    pub color: Option<[f32; 3]>,
    pub rotation_multiplier: f32,
    pub strafing_multiplier: f32,
    pub zoom_multiplier: f32,
    /// As stored: the definition's "0 defaults to 1" is applied by no code.
    pub map_scale: f32,
    pub map: Option<TagReference>,
    pub animation_period: f32,
    pub wind_velocity: (f32, f32),
    pub wind_period: (f32, f32),
    pub wind_acceleration_weight: f32,
    pub wind_perpendicular_weight: f32,
}

/// A `fog` tag after its load step (`fog_postprocess_halo1`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FogDefinition {
    pub tag: TagReference,
    pub is_water: bool,
    pub atmosphere_dominant: bool,
    pub fog_screen_only: bool,
    pub maximum_density: f32,
    pub opaque_distance: f32,
    pub opaque_depth: f32,
    pub distance_to_water_plane: f32,
    pub color: [f32; 3],
    pub screen: FogScreen,
}

/// The `n`th field of `s` named `name` (the `fog` tag names two fields
/// `flags` and two `color`).
fn nth_field<'a>(s: &TagStruct<'a>, name: &str, n: usize) -> Option<TagField<'a>> {
    s.fields().filter(|f| f.clean_name() == name).nth(n)
}

fn flag_set(field: Option<TagField<'_>>, name: &str) -> bool {
    field.is_some_and(|f| f.flag_names().any(|(_, n)| fold(n) == fold(name)))
}

/// A `fog` tag's root, after the load step.
pub fn fog_definition_read(tag: TagReference, root: &TagStruct<'_>) -> FogDefinition {
    let mut fog = fog_stored(tag, root);
    fog_postprocess_halo1(&mut fog);
    fog
}

/// The `fog_block` load step (MCC `0x870160`, Sapien `0x5A6DF0`): `opaque
/// depth` and `opaque distance` at or below 0 become 1, `layer count` is
/// clamped to `[0, 4]`, a `wind period` bound of 0 becomes 1. `maximum
/// density` keeps its 0: the view turns it into 1.
fn fog_postprocess_halo1(fog: &mut FogDefinition) {
    for distance in [&mut fog.opaque_depth, &mut fog.opaque_distance] {
        if *distance <= 0.0 {
            *distance = 1.0;
        }
    }
    let screen = &mut fog.screen;
    screen.layer_count = screen.layer_count.min(4);
    for period in [&mut screen.wind_period.0, &mut screen.wind_period.1] {
        if *period == 0.0 {
            *period = 1.0;
        }
    }
}

/// A `fog` tag's fields as they are stored.
fn fog_stored(tag: TagReference, root: &TagStruct<'_>) -> FogDefinition {
    let flags = nth_field(root, "flags", 0);
    let screen_flags = nth_field(root, "flags", 1);
    let screen_color = match nth_field(root, "color", 1).and_then(|f| f.value()) {
        Some(TagFieldData::RgbColor(c)) if c.0 & 0x00FF_FFFF != 0 => {
            let byte = |shift: u32| ((c.0 >> shift) & 0xFF) as f32 / 255.0;
            Some([byte(16), byte(8), byte(0)])
        }
        _ => None,
    };
    let pair = |name: &str| -> (f32, f32) { root.bounds(name).into() };
    FogDefinition {
        tag,
        is_water: flag_set(flags, "is water"),
        atmosphere_dominant: flag_set(flags, "atmosphere dominant"),
        fog_screen_only: flag_set(flags, "fog screen only"),
        maximum_density: root.real("maximum density"),
        opaque_distance: root.real("opaque distance"),
        opaque_depth: root.real("opaque depth"),
        distance_to_water_plane: root.real("distance to water plane"),
        color: root.rgb("color"),
        screen: FogScreen {
            no_environment_multipass: flag_set(screen_flags, "no environment multipass"),
            no_model_multipass: flag_set(screen_flags, "no model multipass"),
            no_texture_based_falloff: flag_set(screen_flags, "no texture-based falloff"),
            layer_count: root.int("layer count").clamp(0, i64::from(u16::MAX)) as u16,
            distance: pair("distance gradient"),
            density: pair("density gradient"),
            start_distance_from_fog_plane: root.real("start distance from fog plane"),
            color: screen_color,
            rotation_multiplier: root.real("rotation multiplier"),
            strafing_multiplier: root.real("strafing multiplier"),
            zoom_multiplier: root.real("zoom multiplier"),
            map_scale: root.real("map scale"),
            map: reference(root, "map"),
            animation_period: root.real("animation period"),
            wind_velocity: pair("wind velocity"),
            wind_period: pair("wind period"),
            wind_acceleration_weight: root.real("wind acceleration weight"),
            wind_perpendicular_weight: root.real("wind perpendicular weight"),
        },
    }
}

fn reference(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    s.reference(name).map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() })
}

/// How the camera cluster's planar fog is chosen (`structure_get_planar_fog`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlanarFogSource {
    /// Mode 1: under `plane`, a fog plane whose front region names `fog`.
    Plane { plane: RealPlane3d, fog: usize },
    /// Mode 2: the whole cluster is inside fog `fog`.
    Region { fog: usize },
}

/// The planar fog of a view after `_rasterizer_window_set_fog`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlanarFogState {
    /// 0 none, 1 plane, 2 region.
    pub mode: u8,
    /// `(n, d)`: above the plane where `n·p − d > 0`.
    pub plane: [f32; 4],
    pub color: [f32; 3],
    pub maximum_density: f32,
    pub opaque_distance: f32,
    pub opaque_depth: f32,
}

/// What a view's fog comes from.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FogInputs<'a> {
    /// The sky's block for this view (outdoor when the cluster sees a sky),
    /// moved from the last frame's.
    atmospheric: AtmosphericFog,
    /// Whether the camera's cluster sees a sky.
    sky_visible: bool,
    planar: Option<(PlanarFogSource, &'a FogDefinition)>,
    eye: [f32; 3],
    /// Unit camera forward.
    forward: [f32; 3],
    z_near: f32,
    z_far: f32,
}

/// The atmospheric fog of a view as it was the last frame (kept for each
/// window by the game, Sapien `0x4B3A80`): it moves to the fog of another
/// cluster as far as the camera moves, and jumps there when the camera itself
/// jumps.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FogEase {
    last: Option<LastFog>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct LastFog {
    fog: AtmosphericFog,
    eye: [f32; 3],
}

/// How far a camera has to move in one frame for its fog to jump.
const FOG_JUMP_DISTANCE: f32 = 15.0;

impl FogEase {
    /// This frame's fog of a camera in `cluster` (module doc). A second call
    /// from the same place gives the same fog: the camera did not travel.
    pub fn step(&mut self, assembly: &Halo1LevelAssembly, cluster: Option<ClusterReference>, view: &View) -> Halo1ViewFog {
        let (target, sky_visible) = assembly.atmospheric_fog(cluster);
        let planes = &CameraRules::HALO1;
        view_fog(&FogInputs {
            atmospheric: self.toward(target, view.position),
            sky_visible,
            planar: cluster.and_then(|cluster| assembly.planar_fog(cluster)),
            eye: view.position,
            forward: view.forward,
            z_near: planes.near,
            z_far: planes.far.unwrap_or(f32::MAX),
        })
    }

    fn toward(&mut self, target: AtmosphericFog, eye: [f32; 3]) -> AtmosphericFog {
        let fog = match &self.last {
            Some(last) if last.fog.opaque_distance != 0.0 && target.opaque_distance != 0.0 => {
                let traveled = distance(eye, last.eye);
                if traveled < FOG_JUMP_DISTANCE { last.fog.toward(&target, traveled) } else { target }
            }
            Some(_) | None => target,
        };
        self.last = Some(LastFog { fog, eye });
        fog
    }
}

/// One view's fog, as `global_window_parameters.fog` holds it after
/// `_rasterizer_window_set_fog` (MCC `0x83F4D0`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo1ViewFog {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    /// How far the view's visibility and its mirrors reach: the opaque
    /// distance of a fog that hides what is behind it, else the picture's far
    /// plane. The picture itself keeps the far plane of
    /// [`CameraRules::HALO1`].
    pub z_far: f32,
    pub atmospheric_color: [f32; 3],
    pub atmospheric_density: f32,
    pub atmospheric_start: f32,
    pub atmospheric_end: f32,
    pub planar: PlanarFogState,
    /// The planar fog tag's `atmosphere dominant`.
    pub atmosphere_dominant: bool,
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// The plane of planar fog that has none of its own, across the camera's
/// forward: at the far distance in a region (mode 2), at the eye with no
/// planar fog (mode 0).
fn camera_fog_plane(mode: u8, eye: [f32; 3], forward: [f32; 3], z_far: f32) -> [f32; 4] {
    let distance = dot(forward, eye) + if mode == 2 { z_far } else { 0.0 };
    [forward[0], forward[1], forward[2], distance]
}

/// The fog of one view (module doc, steps 3 and 4).
fn view_fog(i: &FogInputs<'_>) -> Halo1ViewFog {
    let atm = i.atmospheric;
    let atm_opaque = atm.effective_opaque_distance();
    let fog = i.planar.map(|(_, f)| f);
    let mut planar_opaque = fog.map_or(1.0, |f| f.opaque_distance);
    // `render_player_frame`: indoors the planar fog never reaches past the
    // atmospheric.
    if !i.sky_visible && atm_opaque != 0.0 {
        planar_opaque = planar_opaque.min(atm_opaque);
    }
    let mut z_far = i.z_far;
    if atm.maximum_density == 1.0 && atm_opaque != 0.0 {
        z_far = z_far.min(atm_opaque);
    }
    if matches!(i.planar, Some((PlanarFogSource::Region { .. }, _))) && planar_opaque != 0.0 {
        z_far = z_far.min(planar_opaque);
    }
    if z_far <= i.z_near {
        z_far = i.z_near + 0.01;
    }

    // `_rasterizer_window_set_fog`.
    let mut atmospheric_density = if atm.maximum_density <= 0.0 { 1.0 } else { atm.maximum_density };
    let (atmospheric_start, atmospheric_end) = if atm_opaque == 0.0 {
        atmospheric_density = 0.0;
        (z_far, 2.0 * z_far)
    } else {
        (atm.start_distance, atm_opaque)
    };
    let screen_only = fog.is_some_and(|f| f.fog_screen_only);
    let planar = match i.planar {
        Some((source, fog)) if !screen_only => {
            let density = if fog.maximum_density <= 0.0 { 1.0 } else { fog.maximum_density };
            match source {
                PlanarFogSource::Plane { plane, .. } => PlanarFogState {
                    mode: 1,
                    plane: [plane.i, plane.j, plane.k, plane.d],
                    color: fog.color,
                    maximum_density: density,
                    opaque_distance: planar_opaque,
                    opaque_depth: fog.opaque_depth,
                },
                PlanarFogSource::Region { .. } => PlanarFogState {
                    mode: 2,
                    plane: camera_fog_plane(2, i.eye, i.forward, z_far),
                    color: fog.color,
                    maximum_density: density,
                    opaque_distance: planar_opaque,
                    opaque_depth: 1.0,
                },
            }
        }
        _ => PlanarFogState {
            mode: 0,
            plane: camera_fog_plane(0, i.eye, i.forward, z_far),
            color: [1.0; 3],
            maximum_density: 0.0,
            opaque_distance: 1.0,
            opaque_depth: 1.0,
        },
    };
    Halo1ViewFog {
        eye: i.eye,
        forward: i.forward,
        z_far,
        atmospheric_color: atm.color,
        atmospheric_density,
        atmospheric_start,
        atmospheric_end,
        planar,
        atmosphere_dominant: fog.is_some_and(|f| f.atmosphere_dominant),
    }
}

/// The world and model vertex shaders' fog constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogVertexConstants {
    /// `C_ATMOSPHERIC_FOG_GRADIENT`.
    pub c6: [f32; 4],
    /// `C_PLANAR_FOG_GRADIENT1`.
    pub c7: [f32; 4],
    /// `C_PLANAR_FOG_GRADIENT2`.
    pub c8: [f32; 4],
    /// Atmospheric density, planar eye density, planar density, 3.
    pub c9: [f32; 4],
}

impl Halo1ViewFog {
    /// This fog in a window drawn from another camera (a mirror's). The game
    /// chooses the settings and the far distance once, from the real camera
    /// (`render_window_setup_camera`, CE Sapien `0x504B40`), and each window
    /// then measures them from its own camera (`_rasterizer_window_set_fog`,
    /// tag_test `0x83F4D0`).
    pub fn seen_from(&self, eye: [f32; 3], forward: [f32; 3]) -> Halo1ViewFog {
        let mut fog = Halo1ViewFog { eye, forward, ..*self };
        if fog.planar.mode != 1 {
            fog.planar.plane = camera_fog_plane(fog.planar.mode, eye, forward, fog.z_far);
        }
        fog
    }

    /// `N·E − d`: the eye's height above the fog plane.
    pub fn eye_height(&self) -> f32 {
        let p = self.planar.plane;
        dot([p[0], p[1], p[2]], self.eye) - p[3]
    }

    /// The clear color: the atmospheric color.
    pub fn clear_color(&self) -> [f32; 3] {
        self.atmospheric_color
    }

    /// c6–c9.
    pub fn vertex_constants(&self) -> FogVertexConstants {
        let f = self.forward;
        let fe = dot(f, self.eye);
        let span = self.atmospheric_end - self.atmospheric_start;
        let k = if span != 0.0 { 1.0 / span } else { 0.0 };
        let p = &self.planar;
        let depth = if p.opaque_depth != 0.0 { 1.0 / p.opaque_depth } else { 0.0 };
        let distance = if p.opaque_distance != 0.0 { 1.0 / p.opaque_distance } else { 0.0 };
        FogVertexConstants {
            c6: [f[0] * k, f[1] * k, f[2] * k, -(self.atmospheric_start + fe) * k],
            c7: [-p.plane[0] * depth, -p.plane[1] * depth, -p.plane[2] * depth, p.plane[3] * depth],
            c8: [f[0] * distance, f[1] * distance, f[2] * distance, -fe * distance],
            c9: [clamp01(self.atmospheric_density), clamp01(-self.eye_height() * depth), clamp01(p.maximum_density), 3.0],
        }
    }

    /// The fog blend of the structure fog pass and the objects: the eye's
    /// height over the atmospheric maximum distance, 1 with `atmosphere
    /// dominant`.
    fn blend(&self) -> f32 {
        if self.atmosphere_dominant {
            return 1.0;
        }
        if self.atmospheric_end == 0.0 { 0.0 } else { clamp01(self.eye_height() / self.atmospheric_end) }
    }

    /// The planar fog on the sky's alpha-blended parts, which no vertex fog
    /// reaches: the color they are mixed with and by how much. The eye's depth
    /// under the plane over the opaque depth, times the maximum density
    /// (Sapien, chicago `0x7B22D0` and generic `0x7B7E90`; chicago extended
    /// shaders and the other blend functions do not ask). 0 without planar fog.
    pub fn sky_planar_fog(&self) -> ([f32; 3], f32) {
        let p = &self.planar;
        (p.color, self.eye_density() * p.maximum_density)
    }

    /// How deep the eye is in the planar fog: 0 above the plane, 1 at the
    /// opaque depth under it.
    fn eye_density(&self) -> f32 {
        let depth = self.planar.opaque_depth;
        if depth == 0.0 { 0.0 } else { clamp01(-self.eye_height() / depth) }
    }

    /// The structure fog pass's pixel c0–c3 (`_rasterizer_environment_fog_draw`
    /// MCC `0x849330`).
    pub fn structure_fog_pass_constants(&self) -> [[f32; 4]; 4] {
        let blend = self.blend();
        let p = &self.planar;
        let eye = self.eye_density();
        let a = self.atmospheric_density;
        let pd = p.maximum_density;
        let c = self.atmospheric_color;
        [
            [a, a, a, blend * a],
            [(1.0 - eye) * pd, (1.0 - eye) * pd, (1.0 - eye) * pd, eye * pd],
            [c[0], c[1], c[2], blend],
            [p.color[0], p.color[1], p.color[2], 1.0 - blend],
        ]
    }

    /// Whether an object with this bounding sphere draws with the planar fog
    /// (`model_fogged.vsh`; MCC `0x852CA0`, `0x82FDE0`): the eye is under the
    /// plane, or the fog has a plane and the object is not wholly above it.
    pub fn planar_fog_reaches(&self, center: [f32; 3], radius: f32) -> bool {
        let p = &self.planar;
        let height = dot([p.plane[0], p.plane[1], p.plane[2]], center) - p.plane[3];
        p.mode != 0 && (self.eye_height() < 0.0 || p.mode == 1 && height <= radius)
    }

    /// One object's pixel fog constants `c_fog_color_correction_0`, `_E`,
    /// `_1` and `c_fog_color`, from its bounding-sphere center (the camera
    /// itself for first person and the sky).
    pub fn object_fog_constants(&self, center: [f32; 3]) -> [[f32; 4]; 4] {
        let blend = self.blend();
        let span = self.atmospheric_end - self.atmospheric_start;
        let depth = dot(self.forward, [center[0] - self.eye[0], center[1] - self.eye[1], center[2] - self.eye[2]]);
        let a = (if span != 0.0 { clamp01((depth - self.atmospheric_start) / span) } else { 0.0 }) * self.atmospheric_density;
        let atm = self.atmospheric_color;
        let planar = self.planar.color;
        let t = [0, 1, 2].map(|k| planar[k] - (planar[k] * blend + atm[k] * (1.0 - blend)) * a);
        [
            [clamp01(t[0]), clamp01(t[1]), clamp01(t[2]), 1.0 - a],
            [clamp01(-t[0]), clamp01(-t[1]), clamp01(-t[2]), 1.0],
            [atm[0] * a, atm[1] * a, atm[2] * a, 1.0],
            [atm[0], atm[1], atm[2], 0.0],
        ]
    }
}

/// What survives the vertex fog block at a point: `F = (1 − Af)(1 − Pf)`, 1
/// for no fog. The shaders' own arithmetic, for what is fogged before it is
/// drawn (sprites).
pub fn vertex_fog_survival(c: &FogVertexConstants, p: [f32; 3]) -> f32 {
    let d = |v: [f32; 4]| v[0] * p[0] + v[1] * p[1] + v[2] * p[2] + v[3];
    let (x, y, z) = (d(c.c7), d(c.c8), d(c.c6));
    let a = (1.0 - x).max(0.0).powi(2).min(1.0);
    let b = (1.0 - y).max(0.0).powi(2).min(1.0);
    let above = (1.0 - (a + b).min(1.0)).powi(2);
    let inside = (1.0 - b).powi(2);
    let pf = (above + (inside - above) * c.c9[1]) * c.c9[2];
    let af = clamp01(z) * c.c9[0];
    (1.0 - af) * (1.0 - pf)
}

// ---------------------------------------------------------------- fog screen

/// The fog screen's per-slot phase table (MCC `0xB341C0`).
pub const SLOT_PHASE: [f32; 4] = [0.0, 0.7135, 0.3422, 0.5798];

/// The fog screen's eye density (`local_fog_eye_density`): 0 at
/// `start distance from fog plane` above the plane, 1 at the opaque depth
/// below it. `external` is `screen_external_intensity` when the screen comes
/// from the sky's `indoor fog screen`.
pub fn fog_screen_eye_density(view: &Halo1ViewFog, screen: &FogScreen, external: Option<f32>) -> f32 {
    if let Some(v) = external {
        return clamp01(v);
    }
    let depth = view.planar.opaque_depth;
    let mut start = screen.start_distance_from_fog_plane;
    if start == -depth {
        start = 0.0001 - depth;
    }
    ((view.eye_height() - start) / (-depth - start)).min(1.0)
}

/// Whether the fog screen draws (`rasterizer_environment_fog_screen_active`
/// MCC `0x84AEC0`): layers, a map, a far distance and a far density, and an
/// eye density above 0.
pub fn fog_screen_active(screen: &FogScreen, eye_density: f32) -> bool {
    screen.layer_count > 0 && screen.map.is_some() && screen.distance.1 != 0.0 && screen.density.1 != 0.0 && eye_density > 0.0
}

/// `globals\\globals`' `rasterizer data` `atmospheric fog density` and
/// `planar fog density` maps, in this order. The structure fog pass reads both,
/// the fog screen the second.
pub fn read_fog_maps(tags: &Tags) -> Result<[TagReference; 2], TagLoadError> {
    let globals = tags.tag((b"matg", "globals\\globals"))?;
    let missing = |what: &str| TagLoadError::NotUsable { file: "globals\\globals.globals".into(), why: format!("its rasterizer data has no {what}").into() };
    let data = globals.root().elements("rasterizer data");
    let map = |name: &str| data.first().and_then(|data| reference(data, name)).ok_or_else(|| missing(name));
    Ok([map("atmospheric fog density")?, map("planar fog density")?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fog(opaque_distance: f32, opaque_depth: f32) -> FogDefinition {
        FogDefinition { maximum_density: 1.0, opaque_distance, opaque_depth, color: [0.2, 0.3, 0.4], ..FogDefinition::default() }
    }

    fn inputs<'a>(atmospheric: AtmosphericFog, planar: Option<(PlanarFogSource, &'a FogDefinition)>, eye: [f32; 3]) -> FogInputs<'a> {
        FogInputs { atmospheric, sky_visible: true, planar, eye, forward: [1.0, 0.0, 0.0], z_near: 0.0625, z_far: 1024.0 }
    }

    #[test]
    fn no_fog_lets_everything_through() {
        let v = view_fog(&inputs(AtmosphericFog::default(), None, [3.0, 4.0, 5.0]));
        assert_eq!(v.atmospheric_density, 0.0);
        assert_eq!((v.atmospheric_start, v.atmospheric_end), (1024.0, 2048.0));
        let c = v.vertex_constants();
        assert_eq!(c.c9, [0.0, 0.0, 0.0, 3.0]);
        for p in [[3.0, 4.0, 5.0], [500.0, -20.0, 7.0], [3000.0, 0.0, -100.0]] {
            assert_eq!(vertex_fog_survival(&c, p), 1.0);
        }
    }

    #[test]
    fn atmospheric_fog_is_linear_from_start_to_opaque() {
        let atm = AtmosphericFog { color: [0.5; 3], maximum_density: 0.5, start_distance: 10.0, opaque_distance: 110.0 };
        let v = view_fog(&inputs(atm, None, [0.0; 3]));
        let c = v.vertex_constants();
        // Halfway: z = 0.5, Af = 0.25.
        assert!((vertex_fog_survival(&c, [60.0, 0.0, 0.0]) - 0.75).abs() < 1e-6);
        assert_eq!(vertex_fog_survival(&c, [5.0, 0.0, 0.0]), 1.0);
        // A full-density sky pulls z_far in to its opaque distance.
        let dense = view_fog(&inputs(AtmosphericFog { maximum_density: 1.0, ..atm }, None, [0.0; 3]));
        assert_eq!(dense.z_far, 110.0);
        assert_eq!(v.z_far, 1024.0);
    }

    #[test]
    fn planar_fog_reaches_the_objects_not_wholly_above_its_plane() {
        let valley = fog(20.0, 4.0);
        let plane = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 };
        let at = |source, z: f32| view_fog(&inputs(AtmosphericFog::default(), Some((source, &valley)), [0.0, 0.0, z]));
        let above = at(PlanarFogSource::Plane { plane, fog: 0 }, 10.0);
        assert!(above.planar_fog_reaches([5.0, 0.0, -3.0], 1.0), "under the plane");
        assert!(above.planar_fog_reaches([5.0, 0.0, 0.5], 1.0), "through the plane");
        assert!(!above.planar_fog_reaches([5.0, 0.0, 1.5], 1.0), "wholly above");
        let under = at(PlanarFogSource::Plane { plane, fog: 0 }, -1.0);
        assert!(under.planar_fog_reaches([5.0, 0.0, 1.5], 1.0), "seen from under the plane");
        let clear = view_fog(&inputs(AtmosphericFog::default(), None, [0.0, 0.0, 10.0]));
        assert!(!clear.planar_fog_reaches([5.0, 0.0, -3.0], 1.0), "control: no planar fog");
    }

    #[test]
    fn the_eye_density_reaches_one_at_the_opaque_depth() {
        let water = fog(20.0, 4.0);
        let plane = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 };
        let source = PlanarFogSource::Plane { plane, fog: 0 };
        let at = |z: f32| view_fog(&inputs(AtmosphericFog::default(), Some((source, &water)), [0.0, 0.0, z]));
        let c = at(-2.0).vertex_constants();
        assert_eq!(c.c9[1], 0.5);
        assert_eq!(at(-8.0).vertex_constants().c9[1], 1.0);
        // The disagreeing case: above the plane the eye is not in the fog.
        assert_eq!(at(3.0).vertex_constants().c9[1], 0.0);
        // A vertex one opaque depth down and one opaque distance away is
        // fully fogged when the eye is below the plane.
        let below = at(-8.0).vertex_constants();
        assert!(vertex_fog_survival(&below, [20.0, 0.0, -12.0]) < 1e-6);
        let screen = FogScreen { start_distance_from_fog_plane: 0.0, ..FogScreen::default() };
        assert_eq!(fog_screen_eye_density(&at(-2.0), &screen, None), 0.5);
        assert!(fog_screen_eye_density(&at(2.0), &screen, None) < 0.0);
    }

    #[test]
    fn the_sky_tint_tracks_eye_depth_and_caps_at_maximum_density() {
        let fog = FogDefinition { maximum_density: 0.75, ..fog(20.0, 4.0) };
        let plane = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 2.0 };
        let source = PlanarFogSource::Plane { plane, fog: 0 };
        let tint = |z| view_fog(&inputs(AtmosphericFog::default(), Some((source, &fog)), [0.0, 0.0, z])).sky_planar_fog();

        assert_eq!(tint(3.0), (fog.color, 0.0));
        assert_eq!(tint(2.0), (fog.color, 0.0));
        assert_eq!(tint(0.0), (fog.color, 0.375));
        assert_eq!(tint(-6.0), (fog.color, 0.75));
    }

    #[test]
    fn a_region_fills_the_cluster_and_pulls_z_far_in() {
        let f = fog(50.0, 4.0);
        let v = view_fog(&inputs(AtmosphericFog::default(), Some((PlanarFogSource::Region { fog: 0 }, &f)), [0.0; 3]));
        assert_eq!(v.planar.mode, 2);
        assert_eq!(v.z_far, 50.0);
        assert_eq!(v.vertex_constants().c9[1], 1.0);
        // The sky's blended parts take all of it.
        assert_eq!(v.sky_planar_fog(), ([0.2, 0.3, 0.4], 1.0));
        // `fog screen only` turns the planar fog off.
        let only = FogDefinition { fog_screen_only: true, ..f };
        let off = view_fog(&inputs(AtmosphericFog::default(), Some((PlanarFogSource::Region { fog: 0 }, &only)), [0.0; 3]));
        assert_eq!(off.planar.mode, 0);
        assert_eq!(off.sky_planar_fog().1, 0.0);
    }

    /// Why no object is asked whether it is above a fog plane: with the eye
    /// above it, a vertex above it is not fogged.
    #[test]
    fn what_is_above_the_plane_is_not_fogged_while_the_eye_is_above() {
        let f = fog(20.0, 4.0);
        let plane = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 };
        let source = PlanarFogSource::Plane { plane, fog: 0 };
        let at = |z: f32| view_fog(&inputs(AtmosphericFog::default(), Some((source, &f)), [0.0, 0.0, z]));
        let above = at(5.0);
        assert_eq!(vertex_fog_survival(&above.vertex_constants(), [30.0, 0.0, 3.0]), 1.0);
        assert!(vertex_fog_survival(&above.vertex_constants(), [30.0, 0.0, -4.0]) < 1e-6);
        assert!(vertex_fog_survival(&at(-1.0).vertex_constants(), [30.0, 0.0, 3.0]) < 1.0);
        // With no atmospheric fog an object's constants pass its color
        // through: (lit × 1) + 0.
        let k = above.object_fog_constants([30.0, 0.0, 0.0]);
        assert_eq!(k[2], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(k[0][3], 1.0);
    }

    /// The last fog moves toward the new one as far as the camera traveled,
    /// density and color a twentieth of that, and jumps with a camera that
    /// jumps or when one of the two is no fog.
    #[test]
    fn the_atmospheric_fog_follows_the_distance_the_camera_traveled() {
        let near = AtmosphericFog { color: [0.0; 3], maximum_density: 1.0, start_distance: 10.0, opaque_distance: 100.0 };
        let far = AtmosphericFog { color: [1.0; 3], maximum_density: 0.5, start_distance: 11.0, opaque_distance: 400.0 };
        let none = AtmosphericFog::default();
        let mut ease = FogEase::default();
        assert_eq!(ease.toward(near, [0.0; 3]), near, "the first frame has no last fog");
        assert_eq!(ease.toward(far, [0.0; 3]), near, "a camera that stands still keeps it");
        let moved = ease.toward(far, [2.0, 0.0, 0.0]);
        assert_eq!((moved.start_distance, moved.opaque_distance), (11.0, 102.0));
        assert!((moved.maximum_density - 0.9).abs() < 1e-6 && (moved.color[0] - 0.1).abs() < 1e-6, "{moved:?}");
        assert_eq!(ease.toward(far, [2.0, 0.0, 0.0]), moved, "twice from one place is once");
        assert_eq!(ease.toward(far, [17.0, 0.0, 0.0]), far, "15 units are a jump");
        assert_eq!(ease.toward(none, [17.5, 0.0, 0.0]), none);
        assert_eq!(ease.toward(near, [18.0, 0.0, 0.0]), near);
    }

    /// A mirror's window keeps the real camera's settings and measures them
    /// from the reflected camera, for every planar mode.
    #[test]
    fn a_mirror_window_measures_the_real_cameras_fog_from_its_own_camera() {
        let atm = AtmosphericFog { color: [0.5; 3], maximum_density: 1.0, start_distance: 0.0, opaque_distance: 100.0 };
        let water = fog(20.0, 4.0);
        let plane = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 };
        let modes = [None, Some((PlanarFogSource::Plane { plane, fog: 0 }, &water)), Some((PlanarFogSource::Region { fog: 0 }, &water))];
        // The real camera looks along +x at a mirror on x = 10; the
        // reflected one stands at x = 20 and looks back along −x.
        let (eye, forward) = ([20.0, 0.0, 5.0], [-1.0, 0.0, 0.0]);
        for (mode, planar) in modes.into_iter().enumerate() {
            let real = view_fog(&inputs(atm, planar, [0.0, 0.0, 5.0]));
            let mirrored = real.seen_from(eye, forward);
            assert_eq!(usize::from(mirrored.planar.mode), mode);
            // The same as a camera standing there in the same fog.
            let there = view_fog(&FogInputs { eye, forward, ..inputs(atm, planar, eye) });
            assert_eq!(mirrored, there, "mode {mode}");
            assert_eq!(real.seen_from(real.eye, real.forward), real, "mode {mode}");
            // A point 50 units in front of the reflected camera is behind
            // the real one: only the reflected window fogs it.
            let point = [-30.0, 0.0, 5.0];
            assert_eq!(mirrored.object_fog_constants(point)[0][3], 0.5, "mode {mode}");
            assert_eq!(real.object_fog_constants(point)[0][3], 1.0, "mode {mode}");
        }
        // A fog plane stays where the level has it.
        let real = view_fog(&inputs(atm, modes[1], [0.0, 0.0, 5.0]));
        assert_eq!(real.seen_from(eye, forward).planar.plane, real.planar.plane);
    }
}
