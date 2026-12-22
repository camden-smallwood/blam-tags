//! Halo CE fog: the `fog` tag after its load postprocess, the atmospheric
//! and planar fog of a view, the constants every world and model shader
//! reads, the structure fog pass, the per-object fog, and the fog screen of
//! a still frame. Package CE-E (no Ares counterpart: Halo CE's
//! `render.c`, `rasterizer_dx9_fog.c`).
//!
//! A view's fog (1-ce §5, 3-ce §A):
//!
//! 1. the atmospheric fog is the sky's (`scenario_get_atmospheric_fog` MCC
//!    `0x8707E0`): the camera cluster's sky, else `skies[0]`; its `outdoor`
//!    fields when that cluster sees a sky, its `indoor` ones when not;
//! 2. the planar fog is the camera cluster's `fog` (`structure_get_planar_fog`
//!    MCC `0x8977E0`): none, a fog plane's front region (mode 1, under the
//!    plane), or a region the cluster is wholly inside (mode 2);
//! 3. `render_player_frame` (MCC `0x826C30`) caps the planar opaque distance
//!    indoors and pulls `z_far` in, then `_rasterizer_window_set_fog` (MCC
//!    `0x83F4D0`) substitutes the "no fog" values and writes c6–c9.
//!
//! [`Halo1ViewFog`] holds the result; its methods give the vertex constants
//! (c6–c9), the structure fog pass's pixel constants, one object's fog
//! constants and its `model_fogged` choice, and the fog screen.

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::math::RealPlane3d;
use blam_tags_definitions::runtime::fold;

use crate::structures::structures::tag_ref_field;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::dot;

/// A Halo CE tag reference. The shared FOURCC table resolves five CE groups
/// to the later game that reuses the FOURCC (`fog ` → `planar_fog`, `rain` →
/// `rain_definition`, `mode`, `coll`, `smet`); a reference keeps the tag, and
/// a read names CE's own group from the game's table
/// ([`BackendTags::group_name`](crate::tag_files::BackendTags::group_name),
/// `definitions/haloce_mcc/_meta.json` `tag_index`).
pub fn halo1_tag_ref_field(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    tag_ref_field(s, name)
}

/// An atmospheric fog parameter block of a `sky` (`outdoor fog *` or
/// `indoor fog *`).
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
        let c = s.read_rgb(&format!("{prefix}color"));
        AtmosphericFog {
            color: [c.red, c.green, c.blue],
            maximum_density: s.read_real(&format!("{prefix}maximum density")).unwrap_or(0.0),
            start_distance: s.read_real(&format!("{prefix}start distance")).unwrap_or(0.0),
            opaque_distance: s.read_real(&format!("{prefix}opaque distance")).unwrap_or(0.0),
        }
    }

    /// The opaque distance `scenario_get_atmospheric_fog` hands on: 0 stays
    /// 0 (no fog), else at least `start + 0.0001`.
    pub fn effective_opaque_distance(&self) -> f32 {
        if self.opaque_distance == 0.0 { 0.0 } else { self.opaque_distance.max(self.start_distance + 0.0001) }
    }
}

/// The fog screen block of a `fog` tag (tag offset 132; 3-ce §A.1.1).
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
    /// `color`; `None` when 0 (the planar fog colour is used).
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

/// A `fog` tag after its load postprocess (the `fog_block` proc, MCC
/// `0x870160`, 3-ce §A.1.1): `opaque depth` and `opaque distance` at or
/// below 0 become 1, `layer count` is clamped to `[0, 4]`, a `wind period`
/// bound of 0 becomes 1.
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
fn nth_field<'a>(s: &TagStruct<'a>, name: &str, n: usize) -> Option<blam_tags::TagField<'a>> {
    s.fields().filter(|f| f.clean_name() == name).nth(n)
}

fn flag_set(field: Option<blam_tags::TagField<'_>>, name: &str) -> bool {
    field.is_some_and(|f| f.flag_names().any(|(_, n)| fold(n) == fold(name)))
}

/// A `fog` tag's root, postprocessed.
pub fn fog_definition_read(tag: TagReference, root: &TagStruct<'_>) -> FogDefinition {
    let flags = nth_field(root, "flags", 0);
    let screen_flags = nth_field(root, "flags", 1);
    let c = root.read_rgb("color");
    let screen_color = match nth_field(root, "color", 1).and_then(|f| f.value()) {
        Some(TagFieldData::RgbColor(c)) if c.0 & 0x00FF_FFFF != 0 => {
            let byte = |shift: u32| ((c.0 >> shift) & 0xFF) as f32 / 255.0;
            Some([byte(16), byte(8), byte(0)])
        }
        _ => None,
    };
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let positive_or_one = |v: f32| if v <= 0.0 { 1.0 } else { v };
    let zero_to_one = |v: f32| if v == 0.0 { 1.0 } else { v };
    let distance = root.read_real_bounds("distance gradient");
    let density = root.read_fraction_bounds("density gradient");
    let wind_velocity = root.read_real_bounds("wind velocity");
    let wind_period = root.read_real_bounds("wind period");
    FogDefinition {
        tag,
        is_water: flag_set(flags, "is water"),
        atmosphere_dominant: flag_set(flags, "atmosphere dominant"),
        fog_screen_only: flag_set(flags, "fog screen only"),
        maximum_density: real("maximum density"),
        opaque_distance: positive_or_one(real("opaque distance")),
        opaque_depth: positive_or_one(real("opaque depth")),
        distance_to_water_plane: real("distance to water plane"),
        color: [c.red, c.green, c.blue],
        screen: FogScreen {
            no_environment_multipass: flag_set(screen_flags, "no environment multipass"),
            no_model_multipass: flag_set(screen_flags, "no model multipass"),
            no_texture_based_falloff: flag_set(screen_flags, "no texture-based falloff"),
            layer_count: root.read_int_any("layer count").map_or(0, |v| v.clamp(0, 4) as u16),
            distance: (distance.lower, distance.upper),
            density: (density.lower, density.upper),
            start_distance_from_fog_plane: real("start distance from fog plane"),
            color: screen_color,
            rotation_multiplier: real("rotation multiplier"),
            strafing_multiplier: real("strafing multiplier"),
            zoom_multiplier: real("zoom multiplier"),
            map_scale: real("map scale"),
            map: tag_ref_field(root, "map"),
            animation_period: real("animation period"),
            wind_velocity: (wind_velocity.lower, wind_velocity.upper),
            wind_period: (zero_to_one(wind_period.lower), zero_to_one(wind_period.upper)),
            wind_acceleration_weight: real("wind acceleration weight"),
            wind_perpendicular_weight: real("wind perpendicular weight"),
        },
    }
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
pub struct Halo1FogInputs<'a> {
    /// The sky's block for this view (outdoor when the cluster sees a sky).
    pub atmospheric: AtmosphericFog,
    /// Whether the camera's cluster sees a sky.
    pub sky_visible: bool,
    pub planar: Option<(PlanarFogSource, &'a FogDefinition)>,
    pub eye: [f32; 3],
    /// Unit camera forward.
    pub forward: [f32; 3],
    pub z_near: f32,
    pub z_far: f32,
}

/// One view's fog, as `global_window_parameters.fog` holds it after
/// `_rasterizer_window_set_fog` (MCC `0x83F4D0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1ViewFog {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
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

/// The fog of one view (module doc, steps 1–3).
pub fn halo1_view_fog(i: &Halo1FogInputs<'_>) -> Halo1ViewFog {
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

    /// The clear colour: the atmospheric colour (3-ce §A.2.8).
    pub fn clear_color(&self) -> [f32; 3] {
        self.atmospheric_color
    }

    /// c6–c9 (3-ce §A.2.1).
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

    /// The structure fog pass's pixel c0–c3 (`_rasterizer_environment_fog_draw`
    /// MCC `0x849330`, 1-ce §5.4).
    pub fn structure_fog_pass_constants(&self) -> [[f32; 4]; 4] {
        let blend = self.blend();
        let p = &self.planar;
        let eye = if p.opaque_depth == 0.0 { 0.0 } else { clamp01(-self.eye_height() / p.opaque_depth) };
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

    /// Whether an object with bounding sphere `(center, radius)` draws with
    /// `model_fogged` (`local_planar_fog_flag`, 3-ce §A.2.5): planar fog is
    /// on, and the object is not wholly above a fog plane or the eye is
    /// below it.
    pub fn object_takes_planar_fog(&self, center: [f32; 3], radius: f32) -> bool {
        let p = &self.planar;
        if p.mode == 0 {
            return false;
        }
        let above = p.mode != 1 || dot([p.plane[0], p.plane[1], p.plane[2]], center) - p.plane[3] > radius;
        !above || self.eye_height() < 0.0
    }

    /// One object's pixel fog constants `c_fog_color_correction_0`, `_E`,
    /// `_1` and `c_fog_color` (3-ce §A.2.5), from its bounding-sphere centre
    /// (the camera itself for first person and the sky).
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

/// What survives the vertex fog block at a point (3-ce §A.2.2): `F = (1 −
/// Af)(1 − Pf)`, 1 for no fog. A check of the constants against the
/// shaders' own arithmetic.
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

/// The fog screen's eye density (`local_fog_eye_density`, 3-ce §A.1.3): 0 at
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

/// One fog screen layer of a frame (3-ce §A.1.7–A.1.8).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogScreenLayer {
    /// The weights of the map's R, G and B for this layer.
    pub weights: [f32; 3],
    /// The image of `map` the layer samples.
    pub bitmap: usize,
    /// The texture transform rows (`XFORM_X`, `XFORM_Y`): the layer samples
    /// at `(dot((x, y, 0, 1), xform_x), dot((x, y, 0, 1), xform_y))` for
    /// clip-space `(x, y)`.
    pub xform_x: [f32; 4],
    pub xform_y: [f32; 4],
}

/// The fog screen of a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct FogScreenFrame {
    pub eye_density: f32,
    pub layers: Vec<FogScreenLayer>,
    /// `c4`: the screen's colour, else the planar fog colour.
    pub color: [f32; 3],
    /// `C_FOG_SCREEN_GRADIENT`: `dot((p, 1), c10)` is `(view depth − near) /
    /// (far − near)`.
    pub gradient: [f32; 4],
    /// `near density / far density`: the depth ramp's floor.
    pub ramp_floor: f32,
    /// Whether the multipass depth ramp applies (`near ≠ far` density; every
    /// kit fog).
    pub multipass: bool,
}


/// The fog screen of a still frame (no camera motion, no wind): the state
/// the first frame starts with (layer index 0, rotation 0, depth fraction 0,
/// offsets from the generator seeded with `seed`), at `game_seconds`, for a
/// viewport of `aspect` = height / width with `map_bitmaps` images in the
/// map. `None` when the screen is not active.
pub fn fog_screen_still_frame(view: &Halo1ViewFog, screen: &FogScreen, eye_density: f32, map_bitmaps: usize, game_seconds: f64, aspect: f32, seed: u32) -> Option<FogScreenFrame> {
    if !fog_screen_active(screen, eye_density) || map_bitmaps == 0 {
        return None;
    }
    let count = usize::from(screen.layer_count);
    let (near, far) = screen.distance;
    let spacing = (far - near) / count as f32;
    let mut rng = crate::math::random_math::Random(seed);
    // the fog screen's generator: `real_random`, `(seed >> 16) / 65535`
    let offsets: Vec<[f32; 2]> = (0..count).map(|_| [rng.next(), rng.next()]).collect();
    let (cs, sn) = (1.0f32, 0.0f32);
    let layers = (0..count)
        .map(|i| {
            let slot = i % count;
            let (frac, bitmap) = if screen.animation_period > 0.0 {
                let x = f64::from(map_bitmaps as f32 * SLOT_PHASE[slot]) + game_seconds / f64::from(screen.animation_period);
                (((x - x.floor()) as f32).clamp(0.0, 1.0), (x.floor() as i64).rem_euclid(map_bitmaps as i64) as usize)
            } else {
                (0.0, slot % map_bitmaps)
            };
            let dist = i as f32 * spacing + near;
            let span = far - near;
            let t = if span != 0.0 { (dist - near) / span } else { 0.0 };
            let d = (1.0 - (2.0 * t - 1.0).abs().powi(3)).powi(2) * eye_density * screen.density.1;
            let weights = if screen.animation_period == 0.0 { [0.0, d, 0.0] } else { [(1.0 - frac).powi(2) * d, 2.0 * frac * (1.0 - frac) * d, frac * frac * d] };
            let s = screen.map_scale * dist / far;
            let [u, v] = offsets[slot];
            FogScreenLayer { weights, bitmap, xform_x: [s * cs / 2.0, s * sn / 2.0 * aspect, 0.0, u], xform_y: [-s * sn / 2.0, s * cs / 2.0 * aspect, 0.0, v] }
        })
        .collect();
    let f = view.forward;
    let fe = dot(f, view.eye);
    let span = far - near;
    let k = if span != 0.0 { 1.0 / span } else { 0.0 };
    Some(FogScreenFrame {
        eye_density,
        layers,
        color: screen.color.unwrap_or(view.planar.color),
        gradient: [f[0] * k, f[1] * k, f[2] * k, -(fe + near) * k],
        ramp_floor: if screen.density.1 != 0.0 { screen.density.0 / screen.density.1 } else { 0.0 },
        multipass: screen.density.0 != screen.density.1,
    })
}

/// `globals\\globals`' `rasterizer data` `atmospheric fog density` and
/// `planar fog density` maps.
pub fn read_fog_maps(reader: &crate::tag_files::tag_loader::TagLoader) -> Result<[std::sync::Arc<crate::bitmaps::bitmap_images::Image>; 2], String> {
    let globals = reader.load("globals\\globals", "globals", *b"matg").map_err(|error| error.to_string())?;
    let data = crate::tag_files::tag_fields::elements(globals.root(), "rasterizer data");
    let first = data.first().ok_or("globals has no rasterizer data")?;
    let map = |name: &str| -> Result<std::sync::Arc<crate::bitmaps::bitmap_images::Image>, String> {
        let path = first.read_tag_ref_path(name).filter(|path| !path.is_empty()).ok_or_else(|| format!("rasterizer data has no {name}"))?;
        crate::bitmaps::bitmap_images::decode_game_image(reader, &path, blam_tags::bitmap::SamplerKind::Texture2D, 0).ok_or_else(|| format!("{path} did not decode"))
    };
    Ok([map("atmospheric fog density")?, map("planar fog density")?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fog(opaque_distance: f32, opaque_depth: f32) -> FogDefinition {
        FogDefinition { maximum_density: 1.0, opaque_distance, opaque_depth, color: [0.2, 0.3, 0.4], ..FogDefinition::default() }
    }

    fn inputs<'a>(atmospheric: AtmosphericFog, planar: Option<(PlanarFogSource, &'a FogDefinition)>, eye: [f32; 3]) -> Halo1FogInputs<'a> {
        Halo1FogInputs { atmospheric, sky_visible: true, planar, eye, forward: [1.0, 0.0, 0.0], z_near: 0.0625, z_far: 1024.0 }
    }

    #[test]
    fn no_fog_lets_everything_through() {
        let v = halo1_view_fog(&inputs(AtmosphericFog::default(), None, [3.0, 4.0, 5.0]));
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
        let v = halo1_view_fog(&inputs(atm, None, [0.0; 3]));
        let c = v.vertex_constants();
        // Halfway: z = 0.5, Af = 0.25.
        assert!((vertex_fog_survival(&c, [60.0, 0.0, 0.0]) - 0.75).abs() < 1e-6);
        assert_eq!(vertex_fog_survival(&c, [5.0, 0.0, 0.0]), 1.0);
        // A full-density sky pulls z_far in to its opaque distance.
        let dense = halo1_view_fog(&inputs(AtmosphericFog { maximum_density: 1.0, ..atm }, None, [0.0; 3]));
        assert_eq!(dense.z_far, 110.0);
        assert_eq!(v.z_far, 1024.0);
    }

    #[test]
    fn the_eye_density_reaches_one_at_the_opaque_depth() {
        let water = fog(20.0, 4.0);
        let plane = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 };
        let source = PlanarFogSource::Plane { plane, fog: 0 };
        let at = |z: f32| halo1_view_fog(&inputs(AtmosphericFog::default(), Some((source, &water)), [0.0, 0.0, z]));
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
    fn a_region_fills_the_cluster_and_pulls_z_far_in() {
        let f = fog(50.0, 4.0);
        let v = halo1_view_fog(&inputs(AtmosphericFog::default(), Some((PlanarFogSource::Region { fog: 0 }, &f)), [0.0; 3]));
        assert_eq!(v.planar.mode, 2);
        assert_eq!(v.z_far, 50.0);
        assert_eq!(v.vertex_constants().c9[1], 1.0);
        // Every object is in it: `model_fogged`.
        assert!(v.object_takes_planar_fog([10.0, 0.0, 1000.0], 1.0));
        // `fog screen only` turns the planar fog off.
        let only = FogDefinition { fog_screen_only: true, ..f };
        let off = halo1_view_fog(&inputs(AtmosphericFog::default(), Some((PlanarFogSource::Region { fog: 0 }, &only)), [0.0; 3]));
        assert_eq!(off.planar.mode, 0);
        assert!(!off.object_takes_planar_fog([10.0, 0.0, 0.0], 1.0));
    }

    #[test]
    fn an_object_above_the_plane_takes_no_planar_fog_while_the_eye_is_above() {
        let f = fog(20.0, 4.0);
        let plane = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 };
        let source = PlanarFogSource::Plane { plane, fog: 0 };
        let above = halo1_view_fog(&inputs(AtmosphericFog::default(), Some((source, &f)), [0.0, 0.0, 5.0]));
        assert!(!above.object_takes_planar_fog([0.0, 0.0, 3.0], 1.0));
        assert!(above.object_takes_planar_fog([0.0, 0.0, 0.5], 1.0));
        let below = halo1_view_fog(&inputs(AtmosphericFog::default(), Some((source, &f)), [0.0, 0.0, -1.0]));
        assert!(below.object_takes_planar_fog([0.0, 0.0, 3.0], 1.0));
        // With no atmospheric fog an object's constants pass its colour
        // through: (lit × 1) + 0.
        let k = above.object_fog_constants([30.0, 0.0, 0.0]);
        assert_eq!(k[2], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(k[0][3], 1.0);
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
            let real = halo1_view_fog(&inputs(atm, planar, [0.0, 0.0, 5.0]));
            let mirrored = real.seen_from(eye, forward);
            assert_eq!(usize::from(mirrored.planar.mode), mode);
            // The same as a camera standing there in the same fog.
            let there = halo1_view_fog(&Halo1FogInputs { eye, forward, ..inputs(atm, planar, eye) });
            assert_eq!(mirrored, there, "mode {mode}");
            assert_eq!(real.seen_from(real.eye, real.forward), real, "mode {mode}");
            // A point 50 units in front of the reflected camera is behind
            // the real one: only the reflected window fogs it.
            let point = [-30.0, 0.0, 5.0];
            assert_eq!(mirrored.object_fog_constants(point)[0][3], 0.5, "mode {mode}");
            assert_eq!(real.object_fog_constants(point)[0][3], 1.0, "mode {mode}");
        }
        // A fog plane stays where the level has it.
        let real = halo1_view_fog(&inputs(atm, modes[1], [0.0, 0.0, 5.0]));
        assert_eq!(real.seen_from(eye, forward).planar.plane, real.planar.plane);
    }

    #[test]
    fn fog_screen_layers_fade_in_and_out_across_the_gradient() {
        let v = halo1_view_fog(&inputs(AtmosphericFog::default(), None, [0.0; 3]));
        let screen = FogScreen {
            layer_count: 4,
            distance: (1.0, 4.0),
            density: (0.5, 0.9),
            map: Some(TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "levels\\c10\\bitmaps\\fog_noise".into() }),
            map_scale: 1.0,
            animation_period: 0.0,
            ..FogScreen::default()
        };
        let frame = fog_screen_still_frame(&v, &screen, 1.0, 5, 0.0, 0.75, 7).unwrap();
        assert_eq!(frame.layers.len(), 4);
        // Layer 0 sits at the near distance: weight 0.
        assert_eq!(frame.layers[0].weights, [0.0; 3]);
        // Layer 2 sits in the middle: the full far density.
        assert!((frame.layers[2].weights[1] - 0.9).abs() < 1e-6);
        assert_eq!(frame.layers[3].bitmap, 3);
        assert!(frame.multipass);
        // Inactive at eye density 0.
        assert!(fog_screen_still_frame(&v, &screen, 0.0, 5, 0.0, 0.75, 7).is_none());
    }
}
