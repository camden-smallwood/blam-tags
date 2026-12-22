//! Patchy fog (`c_patchy_fog`, Ares `render/render_patchy_fog.cpp`): eight
//! sheets of noise that stand in the world ahead of the camera, of Halo 3,
//! ODST, Reach, Halo 4 and Halo 2 Anniversary; and Reach's planar fogs.
//!
//! One state per view ([`PatchyFogState`]) moves as the view draws the fog,
//! and [`patchy_constants`] gives the pixel shader's block for it.
//!
//! # The motion (`c_patchy_fog::evaluate_shader_constants`: Halo 3 MCC
//! `0x140841470`, ODST `0x1408C9730`, Reach X `0x8277A920`, Halo 4 X
//! `0x82B335C8`)
//!
//! The eye's movement since the last view and the wind (`−dt · wind`) scroll
//! the sheets' noise, and so does the camera's turn, by each sheet's
//! distance; a turn about forward turns the texture basis. The movement along
//! the view moves the sheets themselves, which step a whole spacing at once to
//! keep the first just past the near plane. Halo 3 and ODST take all of it
//! whole; from Reach on it is damped ([`PatchyMotion::REACH`]), and the wind's
//! sideways share is scaled for each sheet by `wind strength across distance`.
//!
//! The turn (`get_relative_movement`, `find_euler_angles`: Halo 3 MCC
//! `0x1806B31B0`, Reach X `0x8277A758`, Halo 4 X `0x82978E80`) is read as
//! `[yaw, up or down, about forward]` in the last view's basis. Halo 3's
//! `quaternion_to_euler_angles` returns the last two the other way round; the
//! numbers each is used for are the same.
//!
//! Nothing moves while no fog is drawn, and from Reach on nothing moves while
//! the eye is far above the fog: the first view after such a gap takes the
//! whole movement at once, and the wind of the time between is lost.

use blam_tags::TagFunction;
use blam_tags::TagStruct;
use blam_tags::math::RealQuaternion;
use blam_tags::math::matrix_math::{matrix3x3_rotation_to_quaternion, quaternion_to_euler_angles};
use blam_tags::math::real_math::{Aabb, cross, dot, unit_or_unchanged};
use blam_tags::render_method::GlobalSortLayer;
use blam_tags_definitions::runtime::TagReference;

use super::atmosphere::{LevelAtmosphere, SettingWeights, accumulate, dense_weights};
use super::atmosphere_fog_reach::PatchyFog;
use super::patchy_fog_halo4::Halo4PatchyFog;
use super::sky_rules::{PatchyAdvance, SkyRules};
use crate::render::render_view::View;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::{Level, LoadedLevel};
use crate::tag_files::Tags;

/// Sheets drawn (`render_patchy_fog` sets 8; the form with four is a debug
/// switch).
pub const SHEETS: usize = 8;
/// `c_patchy_fog::k_fog_sheet_types` (Halo 4 X `0x8202BFD4`).
const FOG_SHEET_TYPES: u32 = 100;
/// `c_patchy_fog::k_fog_sheet_offset_steps` (Halo 4 X `0x8202BFD0`).
const FOG_SHEET_OFFSET_STEPS: u32 = 10;
/// `render_patchy_fog`'s density floor.
const DENSITY_FLOOR: f32 = 0.001;
/// `evaluate_shader_constants`' floor of what the fog still gives far below
/// the eye.
const ATTENUATION_FLOOR: f32 = 1e-4;

// ---------------------------------------------------------------- the tags

/// What the level's tags say about every patchy fog in it: `sky_atm_parameters`
/// in Halo 3 and ODST, `atmosphere_globals` from Reach on.
#[derive(Debug, Clone)]
pub struct PatchyFogGlobals {
    pub fog_bitmap: Option<TagReference>,
    pub texture_repeat_rate: f32,
    pub distance_between_sheets: f32,
    pub depth_fade_factor: f32,
    /// How far ahead of the eye the fog sorts among the transparents.
    pub transparent_sort_distance: f32,
    pub sort_layer: GlobalSortLayer,
    /// `wind strength across distance`: the wind's share by a sheet's distance
    /// over all eight. `None`: the whole wind at every sheet.
    pub wind_strength: Option<TagFunction>,
    pub motion: PatchyMotion,
}

/// How one game's patchy fog follows the view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchyMotion {
    pub advance: PatchyAdvance,
    /// A view's first frame moves nothing. The games start from a cleared
    /// state, whose first frame reads the eye's distance from the origin and
    /// a half turn.
    pub first_view_still: bool,
    /// Shares of the turn sideways, the turn up, and the movement forward, up
    /// and to the right that reach the sheets.
    pub yaw: f32,
    pub pitch: f32,
    pub forward: f32,
    pub up: f32,
    pub right: f32,
}

impl PatchyMotion {
    /// Halo 3 and ODST damp nothing (ODST `atlas_tag_test` `0x14095C870`).
    pub const HALO3: Self =
        Self { advance: PatchyAdvance::WhenDrawn, first_view_still: true, yaw: 1.0, pitch: 1.0, forward: 1.0, up: 1.0, right: 1.0 };

    /// Reach X `0x85212A98..0x85212AA8`; Halo 4 X `0x86E99CD8..0x86E99CEC`
    /// holds the same five.
    pub const REACH: Self =
        Self { advance: PatchyAdvance::WhenDrawnAndNear, first_view_still: false, yaw: 0.87, pitch: 0.94, forward: 1.0, up: 0.85, right: 0.7 };
}

impl PatchyFogGlobals {
    /// Halo 3 and ODST: from the finished `sky_atm_parameters`. A sort layer
    /// of 0 is the normal one (ODST `0x1408751C3`).
    pub fn of_sky(sky: &LevelAtmosphere) -> Self {
        Self {
            fog_bitmap: sky.fog_bitmap.clone(),
            texture_repeat_rate: sky.texture_repeat_rate,
            distance_between_sheets: sky.distance_between_sheets,
            depth_fade_factor: sky.depth_fade_factor,
            transparent_sort_distance: sky.transparent_sort_distance,
            sort_layer: match sky.sort_layer {
                GlobalSortLayer::Invalid => GlobalSortLayer::Normal,
                layer @ (GlobalSortLayer::PrePass | GlobalSortLayer::Normal | GlobalSortLayer::PostPass) => layer,
            },
            wind_strength: None,
            motion: PatchyMotion::HALO3,
        }
    }

    /// Reach, Halo 4 and Halo 2 Anniversary: from the scenario's `atmosphere
    /// globals`. The load step makes the sort layer the normal one whatever
    /// the tag stores (Reach `0x140B3AFF0`, Halo 4 `0x140C08870`, Halo 2
    /// Anniversary `0x140C07310`), and gives a wind function that is not there
    /// the constant 1 (Halo 4 `0x1405A4B50`). Reach has no such function.
    pub fn read(tags: &Tags, globals: Option<&TagReference>) -> Option<Self> {
        let tag = tags.noted(tags.tag(globals?))?;
        let root = tag.root();
        let wind_strength = root
            .field("wind strength across distance")
            .and_then(|f| f.as_struct())
            .and_then(|s| s.holder_of("data"))
            .and_then(|mapping| mapping.field("data"))
            .and_then(|data| data.as_function());
        Some(Self {
            fog_bitmap: tag_reference(&root, "Fog Bitmap"),
            texture_repeat_rate: root.real("Texture repeat rate"),
            distance_between_sheets: root.real("Distance between sheets"),
            depth_fade_factor: root.real("Depth fade factor"),
            transparent_sort_distance: root.real("Transparent sort distance"),
            sort_layer: GlobalSortLayer::Normal,
            wind_strength,
            motion: PatchyMotion::REACH,
        })
    }
}

/// The tag a reference field names, as other forms hold it.
pub(super) fn tag_reference(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    s.reference(name).map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() })
}

/// The patchy fog at the camera, blended by the view's weights
/// (`s_weighted_atmosphere_parameters` +0x58, +0x64..+0x70 in Halo 3).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PatchyFogWeighted {
    /// `Sea Level` in Halo 3 and ODST, `Reference plane height` later: the
    /// heights are above it.
    pub reference_datum_plane: f32,
    pub density: f32,
    pub full_intensity_height: f32,
    pub half_intensity_height: f32,
    pub wind_direction: [f32; 3],
    /// `Color tint` and `Color tint inner` times their intensity, Reach on.
    /// Halo 3 and ODST color the fog by the atmosphere.
    pub tint: [f32; 3],
    pub tint_inner: [f32; 3],
}

impl PatchyFogWeighted {
    /// The fog of `level` for a view's `weights`; no density where the level
    /// has none.
    pub fn at(level: &LoadedLevel, weights: &SettingWeights) -> Self {
        if let Some(atmosphere) = level.assembly.halo3().and_then(|own| own.atmosphere.as_ref()) {
            // The sun takes no part in the fields read here.
            let blend = accumulate(atmosphere, &dense_weights(atmosphere, weights), None);
            return Self {
                reference_datum_plane: blend.reference_datum_plane,
                density: blend.patchy_fog_density,
                full_intensity_height: blend.full_intensity_height,
                half_intensity_height: blend.half_intensity_height,
                wind_direction: blend.wind_direction,
                ..Self::default()
            };
        }
        if let Some(own) = level.assembly.reach() {
            return own.atmosphere.blend(&weights.atmosphere).map_or_else(Self::default, |p| Self::from(&p.patchy));
        }
        if let Some(own) = level.assembly.halo4() {
            return Self::from(&own.patchy.sample(&own.atmosphere, &weights.atmosphere, None).patchy);
        }
        Self::default()
    }

    /// Whether the fog is drawn at all: a density above 0.001, a fog bitmap
    /// and a sheet distance (Halo 3 `0x140841470`).
    pub fn draws(&self, globals: &PatchyFogGlobals) -> bool {
        self.density > DENSITY_FLOOR && globals.fog_bitmap.is_some() && globals.distance_between_sheets > 0.0
    }

    /// The heights of full and half intensity in the world.
    fn heights(&self) -> (f32, f32) {
        (self.full_intensity_height + self.reference_datum_plane, self.half_intensity_height + self.reference_datum_plane)
    }

    /// How fast the fog thins with height.
    fn attenuation(&self) -> f32 {
        let (full, half) = self.heights();
        if half == full { 10000.0 } else { std::f32::consts::LN_2 / (half - full) }
    }

    /// Nothing of the fog is left below an eye this high: the lowest sheets
    /// thin to under 1e-4 (Reach X `0x8277A920`, Halo 4 X `0x82B335C8`).
    fn is_far_below(&self, globals: &PatchyFogGlobals, eye: [f32; 3]) -> bool {
        let lowest = eye[2] - globals.distance_between_sheets * SHEETS as f32;
        (-self.attenuation() * (lowest - self.heights().0).max(0.0)).exp() < ATTENUATION_FLOOR
    }
}

impl From<&PatchyFog> for PatchyFogWeighted {
    /// Reach's blend, whose tints stand beside their intensity.
    fn from(p: &PatchyFog) -> Self {
        Self {
            reference_datum_plane: p.reference_plane_height,
            density: p.sheet_density,
            full_intensity_height: p.full_intensity_height,
            half_intensity_height: p.half_intensity_height,
            wind_direction: p.wind_direction,
            tint: p.color_tint.map(|c| c * p.intensity),
            tint_inner: p.color_tint_inner.map(|c| c * p.intensity),
        }
    }
}

impl From<&Halo4PatchyFog> for PatchyFogWeighted {
    /// Halo 4's blend, whose tints carry their intensity since the load step.
    fn from(p: &Halo4PatchyFog) -> Self {
        Self {
            reference_datum_plane: p.reference_plane_height,
            density: p.sheet_density,
            full_intensity_height: p.full_intensity_height,
            half_intensity_height: p.half_intensity_height,
            wind_direction: p.wind,
            tint: p.tint,
            tint_inner: p.tint_inner,
        }
    }
}

// ---------------------------------------------------------------- the view

/// The camera as the fog reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchyCamera {
    pub eye: [f32; 3],
    /// Unit forward and up, world space.
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The near plane's distance.
    pub near: f32,
    /// The tangents of the half fields of view, across and up.
    pub tan: [f32; 2],
}

impl PatchyCamera {
    pub fn of(view: &View) -> Self {
        // Depth 1 is the near plane.
        let k = view.depth_to_distance();
        let near = (k[0] + k[1]) / (k[2] + k[3]);
        let tan = [0, 1].map(|axis| 1.0 / view.projection[axis][axis].abs().max(1e-6));
        let up = unit_or_unchanged(std::array::from_fn(|k| view.view[k][1]));
        Self { eye: view.position, forward: view.forward, up, near: near.abs(), tan }
    }
}

/// Where the fog last saw the camera.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct LastView {
    eye: [f32; 3],
    forward: [f32; 3],
    up: [f32; 3],
}

impl LastView {
    /// `get_relative_movement`: the eye's movement, and the turn in this
    /// view's basis as `[yaw, turn up or down, turn about forward]`. A zero
    /// basis, the game's cleared state, is not special: it reads as a half
    /// turn about forward.
    fn relative_movement(&self, view: &PatchyCamera) -> ([f32; 3], [f32; 3]) {
        let left = cross(self.up, self.forward);
        let relative = |v: [f32; 3]| [dot(self.forward, v), dot(left, v), dot(self.up, v)];
        let [yaw, pitch, roll] = find_euler_angles(relative(view.forward), relative(view.up));
        (std::array::from_fn(|k| view.eye[k] - self.eye[k]), [yaw, -pitch, roll])
    }
}

/// `find_euler_angles` (Halo 4 X `0x82978F70`): the basis forward, `left = up
/// × forward`, up as rows, to a quaternion, to `[yaw, pitch, roll]`.
fn find_euler_angles(forward: [f32; 3], up: [f32; 3]) -> [f32; 3] {
    let left = cross(up, forward);
    let [i, j, k, w] = matrix3x3_rotation_to_quaternion([forward, left, up]);
    let angles = quaternion_to_euler_angles(RealQuaternion { i, j, k, w });
    [angles.yaw, angles.pitch, angles.roll]
}

/// The first sheet's distance is kept within one `spacing` past `near`: the
/// whole sheets it moves by are taken at once and the starting attribute
/// stepped by `(int)(count + 1e-6)` with a **signed** `% 100`, so a net retreat
/// past 0 leaves it negative (halo3.dll `0x18029D34E..0x18029D3D1`, the same in
/// Reach and Halo 4).
fn step_first_sheet(distance_to_first_sheet: &mut f32, starting_sheet: &mut i32, near: f32, spacing: f32) {
    if *distance_to_first_sheet < near {
        let advance = ((near - *distance_to_first_sheet) / spacing).ceil();
        *distance_to_first_sheet += advance * spacing;
        *starting_sheet = starting_sheet.wrapping_add((advance + 1e-6) as i32) % FOG_SHEET_TYPES as i32;
    } else if *distance_to_first_sheet > spacing + near {
        let retreat = ((*distance_to_first_sheet - near) / spacing).floor();
        *distance_to_first_sheet -= retreat * spacing;
        *starting_sheet = starting_sheet.wrapping_sub((retreat + 1e-6) as i32) % FOG_SHEET_TYPES as i32;
    }
}

/// Sheet `index`'s attribute: `(start + index)` as an unsigned `% 100` (2³²
/// mod 100 is 96, so a start of −1 reads attribute 95 at sheet 0).
fn sheet_attribute(starting_sheet: i32, index: usize) -> u32 {
    (starting_sheet.wrapping_add(index as i32) as u32) % FOG_SHEET_TYPES
}

/// `c_patchy_fog::get_patchy_fog_sheet_offset` (Halo 4 X `0x83B53FB8`): where
/// in the noise a sheet of this attribute starts.
fn sheet_offset(attribute: u32) -> [f32; 2] {
    let index = attribute.wrapping_mul(77) % FOG_SHEET_TYPES;
    [(index % FOG_SHEET_OFFSET_STEPS) as f32 * 0.1, (index / FOG_SHEET_OFFSET_STEPS) as f32 * 0.1]
}

/// `c_patchy_fog` of one view. The default has seen nothing yet.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchyFogState {
    last: Option<LastView>,
    /// The texture basis' turn.
    roll: f32,
    distance_to_first_sheet: f32,
    /// Signed, as the game keeps it.
    starting_sheet: i32,
    /// How far each attribute's noise has scrolled, across and up.
    lateral: [f32; FOG_SHEET_TYPES as usize],
    vertical: [f32; FOG_SHEET_TYPES as usize],
}

impl Default for PatchyFogState {
    fn default() -> Self {
        Self {
            last: None,
            roll: 0.0,
            distance_to_first_sheet: 0.0,
            starting_sheet: 0,
            lateral: [0.0; FOG_SHEET_TYPES as usize],
            vertical: [0.0; FOG_SHEET_TYPES as usize],
        }
    }
}

impl PatchyFogState {
    /// The view has moved to `view` in `dt` seconds. Nothing changes where the
    /// fog is not `drawn` (its layer is off) or draws nothing by itself.
    pub fn advance(&mut self, globals: &PatchyFogGlobals, patchy: &PatchyFogWeighted, view: &PatchyCamera, dt: f32, drawn: bool) {
        if !drawn || !patchy.draws(globals) {
            return;
        }
        let motion = &globals.motion;
        match motion.advance {
            PatchyAdvance::WhenDrawn => {}
            PatchyAdvance::WhenDrawnAndNear => {
                if patchy.is_far_below(globals, view.eye) {
                    return;
                }
            }
        }
        let (movement, turn) = match self.last {
            Some(last) => last.relative_movement(view),
            None if motion.first_view_still => ([0.0; 3], [0.0; 3]),
            None => LastView::default().relative_movement(view),
        };
        let spacing = globals.distance_between_sheets;
        let theta = -turn[0] * motion.yaw;
        let phi = -turn[1] * motion.pitch;
        self.roll -= turn[2];
        // The wind blows the fog the other way to the eye's movement.
        let wind = patchy.wind_direction.map(|c| c * -dt.max(0.0));
        let right = cross(view.forward, view.up);
        let forward_motion = (dot(movement, view.forward) + dot(wind, view.forward)) * motion.forward;
        let (camera_up, wind_up) = (dot(movement, view.up) * motion.up, dot(wind, view.up) * motion.up);
        let (camera_right, wind_right) = (dot(movement, right) * motion.right, dot(wind, right) * motion.right);
        self.distance_to_first_sheet -= forward_motion;
        step_first_sheet(&mut self.distance_to_first_sheet, &mut self.starting_sheet, view.near, spacing);
        let basis = self.basis();
        for sheet in 0..SHEETS {
            let distance = self.sheet_distance(sheet, spacing);
            let strength = globals.wind_strength.as_ref().map_or(1.0, |f| f.evaluate(distance / (spacing * SHEETS as f32), 0.0));
            let scale = distance / spacing;
            let across = (camera_right + wind_right * strength) / spacing + theta * scale;
            let up = (camera_up + wind_up * strength) / spacing + phi * scale;
            let attribute = sheet_attribute(self.starting_sheet, sheet) as usize;
            self.lateral[attribute] += across * basis[0] + up * basis[2];
            self.vertical[attribute] += across * basis[1] + up * basis[3];
        }
        self.last = Some(LastView { eye: view.eye, forward: view.forward, up: view.up });
    }

    fn basis(&self) -> [f32; 4] {
        let (sin, cos) = self.roll.sin_cos();
        [cos, sin, -sin, cos]
    }

    fn sheet_distance(&self, sheet: usize, spacing: f32) -> f32 {
        self.distance_to_first_sheet + sheet as f32 * spacing
    }
}

// ---------------------------------------------------------------- the block

/// What the fog's pixel shaders read of the state, by the engine's names: Halo
/// 3's `patchy_fog_hlsl` takes `sheet_fade_factors0/1`, `sheet_depths0/1` and
/// `tex_coord_transform0..7`, the later games the paired form after them. Where
/// a pixel's distance and place on screen come from is the pass's to say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchyConstants {
    pub texcoord_basis: [f32; 4],
    /// Full intensity height, attenuation, depth fade factor, sheet distance.
    pub attenuation_data: [f32; 4],
    pub eye_position: [f32; 4],
    pub tint_color: [f32; 4],
    pub tint_color2: [f32; 4],
    /// `−density`, the sphere warp's scale, the half fields of view's
    /// tangents.
    pub optical_depth_scale: [f32; 4],
    pub sheet_fade_factors: [[f32; 4]; 2],
    pub sheet_depths: [[f32; 4]; 2],
    pub tex_coord_transform: [[f32; 4]; 8],
    /// Two sheets a row from here on.
    pub texcoord_offsets: [[f32; 4]; 4],
    pub texcoord_x_scale: [[f32; 4]; 4],
    pub texcoord_y_scale: [[f32; 4]; 4],
    pub height_fade_scales: [[f32; 4]; 2],
    pub height_fade_offset: [[f32; 4]; 2],
    pub depth_fade_scales: [[f32; 4]; 2],
    pub depth_fade_offset: [[f32; 4]; 2],
    pub sheet_fade: [[f32; 4]; 2],
}

impl PatchyConstants {
    /// Every row, in the order of the fields.
    pub fn rows(&self) -> [[f32; 4]; 40] {
        let single = [self.texcoord_basis, self.attenuation_data, self.eye_position, self.tint_color, self.tint_color2, self.optical_depth_scale];
        let groups: [&[[f32; 4]]; 12] = [
            &single,
            &self.sheet_fade_factors,
            &self.sheet_depths,
            &self.tex_coord_transform,
            &self.texcoord_offsets,
            &self.texcoord_x_scale,
            &self.texcoord_y_scale,
            &self.height_fade_scales,
            &self.height_fade_offset,
            &self.depth_fade_scales,
            &self.depth_fade_offset,
            &self.sheet_fade,
        ];
        let mut out = [[0.0; 4]; 40];
        for (to, from) in out.iter_mut().zip(groups.into_iter().flatten()) {
            *to = *from;
        }
        out
    }
}

/// The shader's block for `state` as [`PatchyFogState::advance`] left it, or
/// `None` where the game draws nothing: no bitmap, a density at or under the
/// floor, or, from Reach on, an eye far above the fog.
pub fn patchy_constants(rules: &SkyRules, globals: &PatchyFogGlobals, patchy: &PatchyFogWeighted, state: &PatchyFogState, view: &PatchyCamera) -> Option<PatchyConstants> {
    if !patchy.draws(globals) {
        return None;
    }
    match rules.patchy_advance {
        PatchyAdvance::WhenDrawn => {}
        PatchyAdvance::WhenDrawnAndNear => {
            if patchy.is_far_below(globals, view.eye) {
                return None;
            }
        }
    }
    let spacing = globals.distance_between_sheets;
    let density = patchy.density;
    let (full, half) = patchy.heights();
    let basis = state.basis();
    let by_sheet = |value: &dyn Fn(usize) -> f32| -> [[f32; 4]; 2] { std::array::from_fn(|four| std::array::from_fn(|lane| value(four * 4 + lane))) };
    // The nearest sheet fades in as it leaves the near plane, the furthest
    // fades out with it.
    let nearest = ((state.distance_to_first_sheet - view.near) / spacing).min(1.0);
    let sheet_fade = by_sheet(&|sheet| match sheet {
        0 => nearest,
        7 => 1.0 - nearest,
        _ => 1.0,
    });
    let repeat = globals.texture_repeat_rate / std::f32::consts::TAU;
    let half_fov = view.tan.map(f32::atan);
    let transforms: [[f32; 4]; SHEETS] = std::array::from_fn(|sheet| {
        let attribute = sheet_attribute(state.starting_sheet, sheet);
        let offset = sheet_offset(attribute);
        let scale = state.sheet_distance(sheet, spacing) / spacing;
        [
            repeat * state.lateral[attribute as usize] + offset[0],
            repeat * state.vertical[attribute as usize] + offset[1],
            repeat * half_fov[0] * scale,
            repeat * half_fov[1] * scale,
        ]
    });
    let by_pair = |value: &dyn Fn(&[f32; 4]) -> [f32; 2]| -> [[f32; 4]; 4] {
        std::array::from_fn(|pair| {
            let (a, b) = (value(&transforms[pair * 2]), value(&transforms[pair * 2 + 1]));
            [a[0], a[1], b[0], b[1]]
        })
    };
    // Reaches the fourth root of a half at the height of half intensity.
    let slope = if (half - full).abs() <= 1e-4 { 0.0 } else { -0.5f32.sqrt().sqrt() / (half - full) };
    Some(PatchyConstants {
        texcoord_basis: basis,
        attenuation_data: [full, patchy.attenuation(), globals.depth_fade_factor, spacing],
        eye_position: [view.eye[0], view.eye[1], view.eye[2], 1.0],
        tint_color: [patchy.tint[0], patchy.tint[1], patchy.tint[2], 0.0],
        tint_color2: [patchy.tint_inner[0], patchy.tint_inner[1], patchy.tint_inner[2], 1.0],
        optical_depth_scale: [-density, 1.0, view.tan[0], view.tan[1]],
        sheet_fade_factors: sheet_fade.map(|row| row.map(|fade| fade * density)),
        sheet_depths: by_sheet(&|sheet| state.sheet_distance(sheet, spacing)),
        tex_coord_transform: transforms,
        texcoord_offsets: by_pair(&|t| [t[0], t[1]]),
        texcoord_x_scale: by_pair(&|t| [t[2] * basis[0], t[2] * basis[1]]),
        texcoord_y_scale: by_pair(&|t| [t[3] * basis[2], t[3] * basis[3]]),
        height_fade_scales: by_sheet(&|sheet| slope * state.sheet_distance(sheet, spacing)),
        height_fade_offset: by_sheet(&|_| slope * view.eye[2] + 1.0 - slope * full),
        depth_fade_scales: by_sheet(&|_| globals.depth_fade_factor),
        depth_fade_offset: by_sheet(&|sheet| -state.sheet_distance(sheet, spacing) * globals.depth_fade_factor),
        sheet_fade,
    })
}

// ---------------------------------------------------------------- planar fogs

/// A `planar_fog_parameters` tag, as `submit_shader_constants` reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanarFogAppearance {
    pub path: String,
    pub thickness: f32,
    pub full_fog_depth: f32,
    pub color: [f32; 3],
    pub color_intensity: f32,
    pub palette: Option<String>,
    pub enable_patchy_effect: bool,
    pub enable_color_palette: bool,
    pub enable_alpha_palette: bool,
    pub patchy_texture: Option<String>,
}

/// One `planar fogs` element of a structure design.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanarFog {
    /// The design's index in the scenario's `structure designs`.
    pub design: u16,
    /// The fog's index in its design's `planar fogs`.
    pub index: u16,
    pub name: Option<String>,
    pub appearance: Option<PlanarFogAppearance>,
    /// The triangle list (`vertices*`, three a triangle).
    pub vertices: Vec<[f32; 3]>,
    /// Per triangle, its prism's planes `(i, j, k, d)`, the distance to a
    /// point `n · p − d`.
    pub triangles: Vec<Vec<[f32; 4]>>,
    pub normal: [f32; 3],
}

/// The constants one planar fog's draw takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanarFogConstants {
    pub settings: [[f32; 4]; 3],
    pub palette_settings: [f32; 4],
    pub enable_color_palette: bool,
    pub enable_alpha_palette: bool,
}

impl PlanarFog {
    /// `submit_shader_constants(fog, ..., per vertex: false)` for a camera at
    /// `eye`; `None` without an appearance or a vertex (the game draws nothing
    /// then).
    pub fn constants(&self, eye: [f32; 3]) -> Option<PlanarFogConstants> {
        let a = self.appearance.as_ref()?;
        let v0 = *self.vertices.first()?;
        let surface = dot(self.normal, v0);
        let camera_depth = surface - dot(self.normal, eye);
        let inverse_depth = if a.full_fog_depth <= 0.0001 { 10000.0 } else { 1.0 / a.full_fog_depth };
        let palette = a.enable_color_palette && a.palette.is_some();
        Some(PlanarFogConstants {
            settings: [
                [a.color[0] * a.color_intensity, a.color[1] * a.color_intensity, a.color[2] * a.color_intensity, a.thickness],
                [-self.normal[0], -self.normal[1], -self.normal[2], surface],
                [inverse_depth, camera_depth, -911.0, -911.0],
            ],
            palette_settings: if palette { [0.0, a.color_intensity, 0.0, 0.0] } else { [0.0; 4] },
            enable_color_palette: palette,
            enable_alpha_palette: palette && a.enable_alpha_palette,
        })
    }

    /// `check_position` for `point`: inside some triangle's prism, every plane
    /// within `radius`.
    pub fn contains(&self, point: [f32; 3], radius: f32) -> bool {
        self.triangles.iter().any(|planes| !planes.is_empty() && planes.iter().all(|p| dot([p[0], p[1], p[2]], point) - p[3] <= radius))
    }

    pub fn bounds(&self) -> Aabb {
        Aabb::from_points(self.vertices.iter().copied())
    }

    /// The points the visibility test places: every vertex and every
    /// triangle's center.
    fn test_points(&self) -> impl Iterator<Item = [f32; 3]> + '_ {
        let centers = self.vertices.as_chunks::<3>().0.iter().map(|t| std::array::from_fn(|i| (t[0][i] + t[1][i] + t[2][i]) / 3.0));
        self.vertices.iter().copied().chain(centers)
    }
}

/// Reach's planar fogs of the structure designs in the zone set (every design
/// where one BSP is loaded alone), each with a point in a cluster of an active
/// BSP and with its appearance.
pub fn planar_fogs(level: &Level, tags: &Tags) -> Vec<PlanarFog> {
    let mask = match level.selection {
        BspSelection::ZoneSet(index) => level.scenario.zone_sets.get(usize::from(index)).map_or(0, |set| set.designs),
        BspSelection::SingleBsp(_) => u32::MAX,
    };
    let mut out = Vec::new();
    for (design, row) in level.scenario.settings.structure_designs.iter().enumerate().take(u32::BITS as usize) {
        if mask & (1 << design) == 0 || row.tag.path.is_empty() {
            continue;
        }
        let Some(tag) = tags.noted(tags.tag(&row.tag)) else { continue };
        for (index, fog) in tag.root().elements("planar fog set/planar fogs").iter().enumerate() {
            let fog = planar_fog_read(design as u16, index as u16, fog, tags);
            // `render` refuses an appearance of NONE and a vertex count that is
            // not a whole number of triangles.
            let drawable = fog.appearance.is_some() && fog.vertices.len() >= 3 && fog.vertices.len().is_multiple_of(3);
            if drawable && fog.test_points().any(|p| level.cluster_at(p).is_some()) {
                out.push(fog);
            }
        }
    }
    out
}

fn planar_fog_read(design: u16, index: u16, fog: &TagStruct<'_>, tags: &Tags) -> PlanarFog {
    let vertices = fog.elements("vertices").iter().map(|v| v.read_point3d("position")).map(|p| [p.x, p.y, p.z]).collect();
    let planes = |triangle: &TagStruct<'_>| -> Vec<[f32; 4]> {
        triangle.elements("planes").iter().map(|p| p.read_plane3d("plane")).map(|p| [p.i, p.j, p.k, p.d]).collect()
    };
    let normal = fog.read_vec3("normal");
    PlanarFog {
        design,
        index,
        name: fog.read_string_id("name"),
        appearance: tag_reference(fog, "appearance settings").and_then(|settings| planar_fog_appearance_read(&settings, tags)),
        vertices,
        triangles: fog.elements("triangles").iter().map(planes).collect(),
        normal: [normal.i, normal.j, normal.k],
    }
}

fn planar_fog_appearance_read(settings: &TagReference, tags: &Tags) -> Option<PlanarFogAppearance> {
    let tag = tags.noted(tags.tag(settings))?;
    let root = tag.root();
    let bitmap = |name: &str| root.reference(name).map(|r| r.name.to_owned());
    Some(PlanarFogAppearance {
        path: settings.path.clone(),
        thickness: root.real("fog thickness [0.0 to 1.0]"),
        full_fog_depth: root.real("full fog depth"),
        color: root.rgb("fog color"),
        color_intensity: root.real("fog color intensity"),
        palette: bitmap("palette texture"),
        enable_patchy_effect: root.has_flag("flags", "enable patchy effect"),
        enable_color_palette: root.has_flag("flags", "enable color palette"),
        enable_alpha_palette: root.has_flag("flags", "enable alpha palette"),
        patchy_texture: bitmap("patchy texture"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn globals(motion: PatchyMotion) -> PatchyFogGlobals {
        PatchyFogGlobals {
            fog_bitmap: Some(TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: r"fx\fog\noise".into() }),
            texture_repeat_rate: 3.0,
            distance_between_sheets: 50.0,
            depth_fade_factor: 0.001,
            transparent_sort_distance: 100.0,
            sort_layer: GlobalSortLayer::Normal,
            wind_strength: None,
            motion,
        }
    }

    fn weighted() -> PatchyFogWeighted {
        PatchyFogWeighted {
            reference_datum_plane: 0.0,
            density: 8.0,
            full_intensity_height: -125.0,
            half_intensity_height: -25.0,
            wind_direction: [-15.0, 15.0, 0.0],
            tint: [0.9, 0.5, 0.1],
            tint_inner: [0.3, 0.0, 0.0],
        }
    }

    fn camera(eye: [f32; 3]) -> PatchyCamera {
        PatchyCamera { eye, forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], near: 0.05, tan: [1.0 / 0.75, 1.0 / 1.33] }
    }

    fn turned(yaw: f32, pitch: f32, roll: f32) -> PatchyCamera {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let forward = [cy * cp, sy * cp, sp];
        let up0 = [-cy * sp, -sy * sp, cp];
        let left0 = cross(up0, forward);
        let (sr, cr) = roll.sin_cos();
        let up = std::array::from_fn(|k| up0[k] * cr + left0[k] * sr);
        PatchyCamera { forward, up, ..camera([0.0; 3]) }
    }

    /// One drawn frame of Reach's rule.
    fn frame(state: &mut PatchyFogState, view: &PatchyCamera, dt: f32) -> Option<PatchyConstants> {
        let globals = globals(PatchyMotion::REACH);
        state.advance(&globals, &weighted(), view, dt, true);
        patchy_constants(&SkyRules::REACH, &globals, &weighted(), state, view)
    }

    /// A retreat of one sheet from attribute 0 leaves −1, which the draw reads
    /// as attribute 95 (not 99: 2³² mod 100 is 96); whole sheets move at once;
    /// a distance within one spacing past near steps nothing.
    #[test]
    fn the_sheet_step_keeps_the_games_signed_index() {
        let (mut distance, mut start) = (6.0, 0);
        step_first_sheet(&mut distance, &mut start, 1.0, 4.0);
        assert_eq!((distance, start), (2.0, -1));
        assert_eq!(sheet_attribute(start, 0), 95);
        assert_eq!(sheet_attribute(start, 1), 0);
        let (mut distance, mut start) = (-7.5, 98);
        step_first_sheet(&mut distance, &mut start, 1.0, 4.0);
        assert_eq!((distance, start), (4.5, 1), "three sheets forward at once, wrapping");
        let (mut distance, mut start) = (3.0, 7);
        step_first_sheet(&mut distance, &mut start, 1.0, 4.0);
        assert_eq!((distance, start), (3.0, 7));
    }

    /// The sheet offsets walk the 10×10 grid by 77.
    #[test]
    fn sheet_offsets_follow_the_engine_grid() {
        assert_eq!(sheet_offset(0), [0.0, 0.0]);
        assert_eq!(sheet_offset(1), [0.7, 0.7]);
        let wrapped = sheet_offset(u32::MAX - 2);
        assert!(wrapped.iter().all(|v| (0.0..1.0).contains(v)), "an unsigned wrap still lands on the grid");
    }

    /// A first view puts the first sheet past the near plane within one
    /// spacing; a still second view changes no constant, while wind over a
    /// second scrolls the sheets.
    #[test]
    fn a_still_view_holds_its_sheets_and_wind_scrolls_them() {
        let mut state = PatchyFogState::default();
        let v = camera([10.0, 20.0, 5.0]);
        let first = frame(&mut state, &v, 0.0).expect("the fog draws");
        assert!(state.distance_to_first_sheet >= v.near && state.distance_to_first_sheet <= v.near + 50.0);
        assert_eq!(first.sheet_depths[0][0], state.distance_to_first_sheet);
        assert_eq!(first.optical_depth_scale[0], -8.0);
        let again = frame(&mut state, &v, 0.0).expect("the fog draws");
        assert_eq!(again, first, "a still view keeps its constants");
        let scrolled = frame(&mut state, &v, 1.0).expect("the fog draws");
        assert_ne!(scrolled.tex_coord_transform, first.tex_coord_transform, "the wind scrolls the sheets");
    }

    /// Nothing drawn, nothing moves: the layer off, no density, no bitmap;
    /// from Reach on also an eye far above the fog, which Halo 3 does not ask.
    #[test]
    fn the_state_stands_still_while_nothing_is_drawn() {
        let mut state = PatchyFogState::default();
        frame(&mut state, &camera([0.0, 0.0, -125.0]), 0.0).expect("the fog draws");
        let kept = state.clone();
        let near = camera([30.0, 0.0, -125.0]);
        let far = camera([0.0, 0.0, 10_000.0]);
        let reach = globals(PatchyMotion::REACH);
        state.advance(&reach, &weighted(), &near, 1.0, false);
        state.advance(&reach, &PatchyFogWeighted { density: 0.001, ..weighted() }, &near, 1.0, true);
        state.advance(&PatchyFogGlobals { fog_bitmap: None, ..reach.clone() }, &weighted(), &near, 1.0, true);
        state.advance(&reach, &weighted(), &far, 1.0, true);
        assert_eq!(state, kept);
        assert!(patchy_constants(&SkyRules::REACH, &reach, &weighted(), &state, &far).is_none());
        let halo3 = globals(PatchyMotion::HALO3);
        state.advance(&halo3, &weighted(), &far, 1.0, true);
        assert_ne!(state, kept);
        assert!(patchy_constants(&SkyRules::HALO3, &halo3, &weighted(), &state, &far).is_some());
    }

    /// The angle order: a turn about z is `[0]` alone, a turn up `[1]` alone, a
    /// roll about forward `[2]` alone; a zero basis reads a half turn about
    /// forward (the engine's quaternion of a zero matrix).
    #[test]
    fn the_angles_follow_the_engine_order() {
        let a = 0.3f32;
        let [yaw, up, roll] = find_euler_angles([a.cos(), a.sin(), 0.0], [0.0, 0.0, 1.0]);
        assert!((yaw - a).abs() < 1e-5 && up.abs() < 1e-5 && roll.abs() < 1e-5, "{yaw} {up} {roll}");
        let [yaw, up, roll] = find_euler_angles([a.cos(), 0.0, a.sin()], [-a.sin(), 0.0, a.cos()]);
        assert!(yaw.abs() < 1e-5 && (up - a).abs() < 1e-5 && roll.abs() < 1e-5, "{yaw} {up} {roll}");
        let [yaw, up, roll] = find_euler_angles([1.0, 0.0, 0.0], [0.0, -a.sin(), a.cos()]);
        assert!(yaw.abs() < 1e-5 && up.abs() < 1e-5 && (roll.abs() - a).abs() < 1e-5, "{yaw} {up} {roll}");
        let zero = find_euler_angles([0.0; 3], [0.0; 3]);
        assert!(zero[0] == 0.0 && zero[1] == 0.0 && (zero[2] - std::f32::consts::PI).abs() < 1e-6, "{zero:?}");
    }

    /// Turning up or sideways scrolls the sheets and leaves their texture basis
    /// as it was; only a roll about forward turns it, by the roll. A sideways
    /// turn moves the texture `0.87 · turn / half fov` half widths, a turn up
    /// `0.94 · turn / half fov` half heights.
    #[test]
    fn turning_up_or_sideways_keeps_the_texture_basis() {
        let mut state = PatchyFogState::default();
        let start = frame(&mut state, &turned(0.0, 0.0, 0.0), 0.0).expect("the fog draws");
        let half_fov = camera([0.0; 3]).tan.map(f32::atan);
        let turn = 0.2f32;
        let after = |view: PatchyCamera| frame(&mut state.clone(), &view, 0.0).expect("the fog draws");
        let yawed = after(turned(turn, 0.0, 0.0));
        let pitched = after(turned(0.0, turn, 0.0));
        for turned in [&yawed, &pitched] {
            assert!((0..4).all(|k| (turned.texcoord_basis[k] - start.texcoord_basis[k]).abs() < 1e-5), "{:?} vs {:?}", turned.texcoord_basis, start.texcoord_basis);
        }
        for sheet in 0..SHEETS {
            let (a, b, c) = (start.tex_coord_transform[sheet], yawed.tex_coord_transform[sheet], pitched.tex_coord_transform[sheet]);
            let side = (b[0] - a[0]) * start.texcoord_basis[0] + (b[1] - a[1]) * start.texcoord_basis[1];
            let up = (c[0] - a[0]) * start.texcoord_basis[2] + (c[1] - a[1]) * start.texcoord_basis[3];
            assert!((side.abs() / a[2] - 0.87 * turn / half_fov[0]).abs() < 1e-3, "sheet {sheet}: sideways {side} of {}", a[2]);
            assert!((up.abs() / a[3] - 0.94 * turn / half_fov[1]).abs() < 1e-3, "sheet {sheet}: up {up} of {}", a[3]);
        }
        let rolled = after(turned(0.0, 0.0, turn));
        let angle = |b: [f32; 4]| b[1].atan2(b[0]);
        let d = (angle(rolled.texcoord_basis) - angle(start.texcoord_basis)).rem_euclid(std::f32::consts::TAU);
        assert!((d - turn).abs() < 1e-4 || (d - (std::f32::consts::TAU - turn)).abs() < 1e-4, "the roll turns the basis by {d}");
    }

    /// A view's first frame: Halo 3's lays its sheets where the camera is,
    /// unturned; Reach's comes from the game's cleared state, a half turn.
    #[test]
    fn the_first_frame_follows_the_games_start() {
        let v = camera([10.0, 20.0, 5.0]);
        let mut halo3 = PatchyFogState::default();
        halo3.advance(&globals(PatchyMotion::HALO3), &weighted(), &v, 0.0, true);
        assert_eq!(halo3.roll, 0.0);
        assert!(halo3.lateral.iter().chain(&halo3.vertical).all(|v| *v == 0.0));
        let mut reach = PatchyFogState::default();
        reach.advance(&globals(PatchyMotion::REACH), &weighted(), &v, 0.0, true);
        assert!((reach.roll.abs() - std::f32::consts::PI).abs() < 1e-5);
    }

    /// The rows are the fields in their order, none left out.
    #[test]
    fn the_rows_follow_the_fields() {
        let c = frame(&mut PatchyFogState::default(), &camera([0.0; 3]), 0.0).expect("the fog draws");
        let rows = c.rows();
        assert_eq!(rows[0], c.texcoord_basis);
        assert_eq!(rows[5], c.optical_depth_scale);
        assert_eq!(rows[8], c.sheet_depths[0]);
        assert_eq!(rows[10..18], c.tex_coord_transform);
        assert_eq!(rows[38..], c.sheet_fade);
    }
}
