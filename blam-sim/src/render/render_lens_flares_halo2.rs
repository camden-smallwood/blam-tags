//! Halo 2's lens flares: the `lens_flare` tag, the sky's flares submitted
//! each frame, and the sprites one submitted flare draws (MCC
//! `halo2_tag_test.exe`, `render\render_sky.cpp`,
//! `rasterizer\rasterizer_lens_flares.cpp`). Package F-H2.
//!
//! - [`LensFlareDefinition`]: the tag after its postprocess (`sub_91E9F0`,
//!   the group's postprocess slot at 0xEBB4B4): `corona scale` 0 → 1 per
//!   axis; `occlusion radius` exactly 50 sets the `sun` flag; runtime +8/+12
//!   take `cos(falloff angle)` / `cos(cutoff angle)`; runtime +50 bit 0 is
//!   set when no reflection has both a radius and a brightness lower bound.
//! - [`sky_lens_flares`]: `render_sky_submit_lens_flares` (M `0x6BCD90`):
//!   per sky light (≤ 64) with a flare, the direction from its `direction`
//!   (yaw, pitch; not `direction vector`) turned by the sky's `global sky
//!   rotation` about z, the flare at `camera + dir·1023.875` facing `−dir`,
//!   brightness `1 − dword_11EDCD8` (passed in: the game's sky flare fade).
//! - [`lens_flare_accepts`]: `lens_flare_submit` (M `0x92DA00`): brightness
//!   above 0; the first/third person flags; runtime "no reflection"
//!   unless the scale input is above 0; near = far fade, or the far fade
//!   beyond the flare's view depth.
//! - [`lens_flare_sprites`]: `lens_flare_draw_callback` (M `0x92C920`) on
//!   the packed submission (`sub_92D7A0`: the forward as bytes
//!   `clamp((v + 1)·128, 0, 255)` read back as `b/127.5 − 1`; brightness and
//!   scale as bytes), with the two occlusion results as inputs
//!   (`rasterizer_occlusion_get_result` 0 and 1; `no occlusion test` takes
//!   result 0 as 1).
//!
//! Camera vectors (`0x11EDB20` position, `0x11EDB2C` forward, and the
//! camera-to-world matrix at `0x11EDBC8` whose columns are screen right
//! `+4`, screen up `+16` and back `+28`, read from its use on the frustum
//! corners in `sub_587B20`).
//!
//! - [`lens_flare_occlusion_patches`], from `lens_flare_occlusion_callback`
//!   (M `0x92DCD0`, package G-FL): the camera-facing squares the occlusion
//!   queries draw, and [`lens_flare_occlusion_results`] the two results the
//!   draw reads (`rasterizer_occlusion_get_result` M `0x9432B0`: a record's
//!   own share, times its chained parent's unless asked for its own).
//! - [`light_lens_flare_submit`]: `light_submit_lens_flares` (M `0x8EC8C0`,
//!   G-FL) for a light not on a marker.
//!
//! Not ported (labelled): the `brightness`, `color` and `rotation` animation
//! functions (`sub_5D0010` / `sub_5CF760` by time: taken as 1, white and
//! 0), the per-flare time phase, the queries' history filter (a still takes
//! the steady state: the share itself), and the `sun` record for the scene.
//! `[as read]`: the angle fade uses the flare-to-camera vector unnormalised
//! (`v85`, `v71 − camera`), so it is all or nothing.

use blam_tags::TagStruct;

use crate::objects::lights_halo2::H2FlareSubmitter;
use crate::objects::object_attachments_halo2::Halo2FlareLight;
use crate::objects::object_edits::ObjectMove;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::minus as sub;
use blam_tags::math::real_math::unit_unless_tiny;

/// `k_maximum_lens_flares_per_sky`.
pub const MAXIMUM_LENS_FLARES_PER_SKY: usize = 64;
/// How far out a sky flare sits (`render_sky_submit_lens_flares`).
pub const SKY_FLARE_DISTANCE: f32 = 1023.875;

/// `lens_flare` flags (+48).
pub mod flare_flags {
    pub const SUN: u16 = 1 << 0;
    pub const NO_OCCLUSION_TEST: u16 = 1 << 1;
    pub const ONLY_FIRST_PERSON: u16 = 1 << 2;
    pub const ONLY_THIRD_PERSON: u16 = 1 << 3;
    pub const SCALE_BY_MARKER: u16 = 1 << 6;
}

/// Reflection flags (+0).
pub mod reflection_flags {
    pub const ALIGN_ROTATION_WITH_SCREEN_CENTER: u16 = 1 << 0;
    pub const RADIUS_NOT_SCALED_BY_DISTANCE: u16 = 1 << 1;
    pub const RADIUS_SCALED_BY_OCCLUSION: u16 = 1 << 2;
    pub const OCCLUDED_BY_SOLID_OBJECTS: u16 = 1 << 3;
    pub const IGNORE_LIGHT_COLOR: u16 = 1 << 4;
    /// The draw takes occlusion result 1 for these (`[as read]`).
    pub const NOT_AFFECTED_BY_INNER_OCCLUSION: u16 = 1 << 5;
}

/// One `reflections` element (48 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LensFlareReflection {
    pub flags: u16,
    pub bitmap_index: i16,
    /// Along the flare axis: 0 on the light, 0.5 the screen centre.
    pub position: f32,
    /// Degrees, as the tag stores it.
    pub rotation_offset: f32,
    pub radius: (f32, f32),
    pub brightness: (f32, f32),
    pub modulation_factor: f32,
    pub color: [f32; 3],
}

/// A `lens_flare` tag after its postprocess (module doc).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LensFlareDefinition {
    pub tag: TagReference,
    /// Radians.
    pub falloff_angle: f32,
    pub cutoff_angle: f32,
    /// Runtime +8 / +12: their cosines.
    pub cos_falloff: f32,
    pub cos_cutoff: f32,
    pub occlusion_radius: f32,
    /// `occlusion offset direction` (+20): 0 toward the viewer, 1 marker
    /// forward, else none (`lens_flare_occlusion_callback`'s switch).
    pub occlusion_offset_direction: i16,
    pub occlusion_inner_radius_scale: i16,
    pub near_fade_distance: f32,
    pub far_fade_distance: f32,
    pub bitmap: Option<TagReference>,
    pub flags: u16,
    /// Runtime +50 bit 0: no reflection has both a radius and a brightness.
    pub no_visible_reflection: bool,
    pub rotation_function: i16,
    /// Radians.
    pub rotation_function_scale: f32,
    pub corona_scale: [f32; 2],
    pub reflections: Vec<LensFlareReflection>,
    /// Animation blocks present (their functions are not evaluated).
    pub animated: [bool; 3],
    /// Images in `bitmap` (`bitmaps.count`; filled by
    /// [`halo2_lens_flare_load`]): a reflection whose `bitmap index` is not
    /// below it draws nothing (`sub_9373A0` refuses the bind, and
    /// `lens_flare_draw_callback` skips the sprite).
    pub bitmap_images: usize,
}

fn bounds_of(s: &TagStruct<'_>, name: &str) -> (f32, f32) {
    use blam_tags::tag_files::tag_fields::TagFieldData;
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealBounds(b) | TagFieldData::FractionBounds(b) | TagFieldData::AngleBounds(b)) => (b.lower, b.upper),
        _ => (0.0, 0.0),
    }
}

fn int_of(s: &TagStruct<'_>, name: &str) -> i128 {
    s.read_int_any(name).unwrap_or(0)
}

impl LensFlareDefinition {
    pub fn from_tag(r: &TagReference, root: &TagStruct<'_>) -> LensFlareDefinition {
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        let reflections: Vec<LensFlareReflection> = root
            .field("reflections")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|e| {
                        let c = e.read_rgb("color");
                        LensFlareReflection {
                            flags: int_of(&e, "flags") as u16,
                            bitmap_index: int_of(&e, "bitmap index") as i16,
                            position: e.read_real("position").unwrap_or(0.0),
                            rotation_offset: e.read_real("rotation offset").unwrap_or(0.0),
                            radius: bounds_of(&e, "radius"),
                            brightness: bounds_of(&e, "brightness"),
                            modulation_factor: e.read_real("modulation factor").unwrap_or(0.0),
                            color: [c.red, c.green, c.blue],
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let corona = root.read_vec2("corona scale");
        let has = |name: &str| root.field(name).and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty());
        let mut d = LensFlareDefinition {
            tag: r.clone(),
            falloff_angle: real("falloff angle"),
            cutoff_angle: real("cutoff angle"),
            occlusion_radius: real("occlusion radius"),
            occlusion_offset_direction: int_of(root, "occlusion offset direction") as i16,
            occlusion_inner_radius_scale: int_of(root, "occlusion inner radius scale") as i16,
            near_fade_distance: real("near fade distance"),
            far_fade_distance: real("far fade distance"),
            bitmap: tag_ref_field(root, "bitmap"),
            flags: int_of(root, "flags") as u16,
            rotation_function: int_of(root, "rotation function") as i16,
            rotation_function_scale: real("rotation function scale"),
            corona_scale: [corona.i, corona.j],
            reflections,
            animated: [has("brightness"), has("color"), has("rotation")],
            ..LensFlareDefinition::default()
        };
        lens_flare_postprocess(&mut d);
        d
    }
}

/// The group's postprocess (`sub_91E9F0`, module doc).
pub fn lens_flare_postprocess(d: &mut LensFlareDefinition) {
    for s in &mut d.corona_scale {
        if *s == 0.0 {
            *s = 1.0;
        }
    }
    if d.occlusion_radius == 50.0 {
        d.flags |= flare_flags::SUN;
    }
    d.no_visible_reflection = !d.reflections.iter().any(|r| r.brightness.0 != 0.0 && r.radius.0 != 0.0);
    d.cos_falloff = d.falloff_angle.cos();
    d.cos_cutoff = d.cutoff_angle.cos();
}

/// The `lens_flare` tag `r`.
pub fn halo2_lens_flare_load(p: &BackendTags, r: &TagReference) -> Result<LensFlareDefinition, String> {
    let tag = p.read_tag_shared("lens_flare", &r.path).map_err(|e| format!("lens flare {}: {e}", r.path))?;
    let mut d = LensFlareDefinition::from_tag(r, &tag.root());
    d.bitmap_images = d
        .bitmap
        .as_ref()
        .and_then(|b| p.read_tag_shared("bitmap", &b.path).ok())
        .map_or(0, |bitmap| bitmap.root().field("bitmaps").and_then(|f| f.as_block()).map_or(0, |b| b.len()));
    Ok(d)
}

/// One sky light's flare: its `lens flare` and the direction from its
/// `direction` angles (before the sky's rotation).
#[derive(Debug, Clone, PartialEq)]
pub struct SkyLensFlare {
    pub light: usize,
    pub flare: TagReference,
    pub direction: [f32; 3],
}

/// The sky's lights that carry a flare (at most 64; the game warns and
/// stops past it).
pub fn read_sky_lens_flares(sky: &TagStruct<'_>) -> Vec<SkyLensFlare> {
    let Some(b) = sky.field("lights").and_then(|f| f.as_block()) else { return Vec::new() };
    b.iter()
        .enumerate()
        .take(MAXIMUM_LENS_FLARES_PER_SKY)
        .filter_map(|(light, l)| {
            let flare = tag_ref_field(&l, "lens flare")?;
            let e = l.read_euler2d("direction");
            let (sy, cy) = e.yaw.sin_cos();
            let (sp, cp) = e.pitch.sin_cos();
            Some(SkyLensFlare { light, flare, direction: [cy * cp, sy * cp, sp] })
        })
        .collect()
}

/// The camera as the flare code reads it (module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareCamera {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// Screen right and up (the camera-to-world matrix's first two columns).
    pub right: [f32; 3],
    pub up: [f32; 3],
}

/// One submission (`lens_flare_submit`'s arguments, packed as the draw
/// reads them).
#[derive(Debug, Clone, PartialEq)]
pub struct LensFlareSubmit {
    pub flare: TagReference,
    pub position: [f32; 3],
    /// The flare's facing, through its byte packing.
    pub forward: [f32; 3],
    /// The brightness input (`a9` low) and the scale input (`a9` high).
    pub brightness: f32,
    pub scale: f32,
    pub color: [f32; 3],
    /// The radius multiplier (the last argument, read under `scale by marker`).
    pub radius_scale: f32,
}

impl LensFlareSubmit {
    /// The submission after its object's move, as [`object_flare_submit`]
    /// places it.
    pub fn moved(&self, by: &ObjectMove) -> Self {
        Self { position: by.point(self.position), forward: by.direction(self.forward), radius_scale: self.radius_scale * by.scale(), ..self.clone() }
    }
}

/// A forward component through `sub_92D7A0`'s byte and back.
pub fn pack_forward(v: f32) -> f32 {
    let b = ((v + 1.0) * 128.0).clamp(0.0, 255.0) as u8;
    f32::from(b) / 127.5 - 1.0
}

/// A brightness through its byte (`× 256` clamped to 255, read `/ 255`).
pub fn pack_unit(v: f32) -> f32 {
    f32::from((v * 256.0).clamp(0.0, 255.0) as u8) / 255.0
}

/// `render_sky_submit_lens_flares` (module doc): one submission per sky
/// flare, none when `fade` reaches 1. `rotation` is the sky's `global sky
/// rotation` (radians).
pub fn sky_lens_flares(flares: &[SkyLensFlare], rotation: f32, camera: &FlareCamera, fade: f32) -> Vec<LensFlareSubmit> {
    if fade >= 1.0 {
        return Vec::new();
    }
    let (s, c) = rotation.sin_cos();
    flares
        .iter()
        .map(|f| {
            let d = f.direction;
            let dir = [c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]];
            let position = [0, 1, 2].map(|k| dir[k] * SKY_FLARE_DISTANCE + camera.position[k]);
            let len = dot(dir, dir).sqrt();
            let forward = if len.abs() >= 1e-4 { dir.map(|v| -v / len) } else { dir.map(|v| -v) };
            LensFlareSubmit { flare: f.flare.clone(), position, forward, brightness: 1.0 - fade, scale: 1.0, color: [1.0; 3], radius_scale: 1.0 }
        })
        .collect()
}

/// Whether `lens_flare_submit` queues `s` (module doc). `first_person` is
/// the submit's own flag (false for the sky).
pub fn lens_flare_accepts(d: &LensFlareDefinition, s: &LensFlareSubmit, camera: &FlareCamera, first_person: bool) -> bool {
    if s.brightness <= 0.0 {
        return false;
    }
    if s.scale <= 0.0 && d.no_visible_reflection {
        return false;
    }
    let only = if first_person { flare_flags::ONLY_THIRD_PERSON } else { flare_flags::ONLY_FIRST_PERSON };
    if d.flags & only != 0 {
        return false;
    }
    let depth = dot(sub(s.position, camera.position), camera.forward);
    d.near_fade_distance == d.far_fade_distance || d.far_fade_distance > depth
}

/// `lens_flare_corona_rotation` (M `0x92D350`): radians, from the
/// `rotation function` (0 none, 1 rotation A, 2 rotation B,
/// 3 rotation-translation, 4 translation) and its scale.
pub fn corona_rotation(function: i16, scale: f32, position: [f32; 3], forward: [f32; 3], camera: &FlareCamera) -> f32 {
    let back = camera.forward.map(|v| -v);
    let (x, y) = match function {
        1 => {
            let e = cross(cross(forward, camera.right), forward);
            (dot(e, camera.forward), dot(forward, camera.forward))
        }
        2 => {
            let v = forward.map(|v| -v);
            (dot(v, camera.right), dot(v, back))
        }
        3 => {
            let e = cross(cross(forward, camera.right), forward);
            let d = sub(position, camera.position);
            (dot(d, e), dot(d, forward))
        }
        4 => {
            let d = sub(position, camera.position);
            (dot(d, camera.right), dot(d, back))
        }
        _ => return 0.0,
    };
    if x == 0.0 {
        return 0.0;
    }
    x.atan2(-y) * scale / std::f32::consts::PI
}

/// One sprite a flare draws (`rasterizer_widget_draw_sprite3d`'s inputs and
/// the reflection's pixel constants).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LensFlareSprite {
    pub reflection: usize,
    pub bitmap_index: i16,
    pub position: [f32; 3],
    /// World units.
    pub width: f32,
    pub height: f32,
    /// Radians.
    pub rotation: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    /// `clamp(1 − modulation factor)`: the tint constant's alpha.
    pub tint: f32,
    /// Render state 7 (the depth test) on.
    pub depth_tested: bool,
}

/// `lens_flare_draw_callback` (module doc): the sprites of one submission,
/// with `occlusion` the two query results (each 0..1).
pub fn lens_flare_sprites(d: &LensFlareDefinition, s: &LensFlareSubmit, camera: &FlareCamera, occlusion: (f32, f32)) -> Vec<LensFlareSprite> {
    let mut out = Vec::new();
    if d.reflections.is_empty() {
        return out;
    }
    let forward = s.forward.map(pack_forward);
    // The packed brightness and scale (module doc).
    let (color, brightness, scale, radius_scale) = if d.flags & flare_flags::SCALE_BY_MARKER != 0 {
        ([1.0; 3], pack_unit(s.brightness), 1.0, s.radius_scale)
    } else {
        // pixel32 alpha byte = brightness·255 (`sub_4B7870`).
        (s.color, f32::from((s.brightness.clamp(0.0, 1.0) * 255.0) as u8) / 255.0, pack_unit(s.scale), 1.0)
    };
    let outer = if d.flags & flare_flags::NO_OCCLUSION_TEST != 0 { 1.0 } else { occlusion.0 };
    if outer <= 0.0 {
        return out;
    }
    let inner = occlusion.1;
    let to = sub(s.position, camera.position);
    let depth = dot(to, camera.forward);
    let axis = [0, 1, 2].map(|k| 2.0 * (camera.forward[k] * depth - to[k]));
    let mut fade = if d.near_fade_distance == d.far_fade_distance { 1.0 } else { ((depth - d.far_fade_distance) / (d.near_fade_distance - d.far_fade_distance)).clamp(0.0, 1.0) };
    if d.cos_falloff != d.cos_cutoff {
        let k = 1.0 / (d.cos_falloff - d.cos_cutoff);
        fade *= (-(d.cos_cutoff * k) - dot(forward, to) * k).clamp(0.0, 1.0);
    }
    let base = brightness.clamp(0.0, 1.0) * fade;
    let (alpha_outer, alpha_inner) = (base * outer, base * inner);
    // Brightness animation: not ported (1).
    if alpha_outer <= 0.0 {
        return out;
    }
    let corona = corona_rotation(d.rotation_function, d.rotation_function_scale, s.position, forward, camera);
    let screen_angle = dot(to, camera.right).atan2(dot(to, camera.up));
    // Colour animation: white; rotation animation: 0 (not ported).
    for (i, r) in d.reflections.iter().enumerate() {
        let b = (r.brightness.0 + (r.brightness.1 - r.brightness.0) * scale).clamp(0.0, 1.0);
        let mut size = (r.radius.0 + (r.radius.1 - r.radius.0) * scale) * radius_scale;
        let occluded = if r.flags & reflection_flags::NOT_AFFECTED_BY_INNER_OCCLUSION != 0 { alpha_inner } else { alpha_outer };
        let alpha = occluded * b;
        if alpha <= 0.0 || size <= 0.0 {
            continue;
        }
        let mut rotation = r.rotation_offset.to_radians();
        let mut stretch = [1.0, 1.0];
        if i == 0 {
            rotation += corona;
            stretch = d.corona_scale;
        }
        let mut c = r.color;
        if r.flags & reflection_flags::IGNORE_LIGHT_COLOR == 0 {
            c = [0, 1, 2].map(|k| c[k] * color[k]);
        }
        if r.flags & reflection_flags::ALIGN_ROTATION_WITH_SCREEN_CENTER != 0 {
            rotation += screen_angle;
        }
        if r.flags & reflection_flags::RADIUS_SCALED_BY_OCCLUSION != 0 {
            size *= (outer * 0.5 + 0.5).clamp(0.0, 1.0);
        }
        if r.flags & reflection_flags::RADIUS_NOT_SCALED_BY_DISTANCE != 0 {
            size *= depth;
        }
        out.push(LensFlareSprite {
            reflection: i,
            bitmap_index: r.bitmap_index,
            position: [0, 1, 2].map(|k| axis[k] * r.position + s.position[k]),
            width: stretch[0] * size,
            height: stretch[1] * size,
            rotation,
            color: c,
            alpha,
            tint: (1.0 - r.modulation_factor).clamp(0.0, 1.0),
            depth_tested: r.flags & reflection_flags::OCCLUDED_BY_SOLID_OBJECTS != 0,
        });
    }
    out
}

/// One corner of a sprite's quad (`rasterizer_widget_draw_sprite3d`'s
/// vertex: its place and texture coordinate; the vertex colour it also
/// writes is read by no lens flare pixel shader).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LensFlareCorner {
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

/// The quad's two triangles over [`lens_flare_sprite_corners`]'s strip
/// order (`sub_921E00(5, 2, …)`: a strip of two; nothing is culled, so the
/// winding is free).
pub const SPRITE_TRIANGLES: [usize; 6] = [0, 1, 2, 2, 1, 3];

/// `rasterizer_widget_draw_sprite3d` (M `0x936EC0`, read in
/// `halo2_tag_test.exe`): the sprite's centre projected by `sub_937170`
/// (screen point and `P₀₀/w`, `P₁₁/w`, so the half extents are world units
/// at the centre's depth), then four corners at `±width` along the turned
/// screen x and `±height` along the turned screen y, in strip order:
///
/// | corner | offset (x, y) | uv |
/// |---|---|---|
/// | 0 | `(w·c − h·s, −(w·s + h·c))` | (1, 0) |
/// | 1 | `(−(w·c + h·s), w·s − h·c)` | (0, 0) |
/// | 2 | `(w·c + h·s, −(w·s − h·c))` | (1, 1) |
/// | 3 | `(−(w·c − h·s), w·s + h·c)` | (0, 1) |
///
/// with `c, s = cos, sin(rotation)` and nothing drawn when either extent is
/// not above 0. A screen offset at the centre's depth is a world offset
/// along the camera's right and up, so the corners are returned in world
/// space. `[inferred]` the projection's screen y is the camera's up (the
/// matrix at `0x1B9C9F8` was not traced to its builder): the table's signs
/// are kept as read, so if it were down the sprite would be mirrored
/// vertically (a flare's sprites are near symmetric).
pub fn lens_flare_sprite_corners(sprite: &LensFlareSprite, camera: &FlareCamera) -> Option<[LensFlareCorner; 4]> {
    let (w, h) = (sprite.width, sprite.height);
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let (s, c) = if sprite.rotation == 0.0 { (0.0, 1.0) } else { sprite.rotation.sin_cos() };
    let offsets = [
        ((w * c - h * s, -(w * s + h * c)), [1.0, 0.0]),
        ((-(w * c + h * s), w * s - h * c), [0.0, 0.0]),
        ((w * c + h * s, -(w * s - h * c)), [1.0, 1.0]),
        ((-(w * c - h * s), w * s + h * c), [0.0, 1.0]),
    ];
    Some(offsets.map(|((x, y), uv)| LensFlareCorner { position: [0, 1, 2].map(|k| sprite.position[k] + camera.right[k] * x + camera.up[k] * y), uv }))
}

/// The sprites one sky flare draws this view: [`sky_lens_flares`] for the
/// one light, [`lens_flare_accepts`] (third person), then
/// [`lens_flare_sprites`] with `occlusion`. Empty when the fade reaches 1 or
/// the submit is refused.
pub fn sky_flare_view_sprites(d: &LensFlareDefinition, flare: &SkyLensFlare, rotation: f32, camera: &FlareCamera, fade: f32, occlusion: (f32, f32)) -> Vec<LensFlareSprite> {
    sky_lens_flares(std::slice::from_ref(flare), rotation, camera, fade)
        .into_iter()
        .filter(|s| lens_flare_accepts(d, s, camera, false))
        .flat_map(|s| lens_flare_sprites(d, &s, camera, occlusion))
        .collect()
}

/// `occlusion inner radius scale`'s factors (`lens_flare_occlusion_callback`:
/// `xmmword_D76610` then the three it writes after: 1, 1/2 … 1/64).
pub const OCCLUSION_INNER_RADIUS_SCALES: [f32; 7] = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.031_25, 0.015_625];

/// One square an occlusion query draws: camera facing, `radius` its half
/// side in world units at `center`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LensFlareOcclusionPatch {
    pub center: [f32; 3],
    pub radius: f32,
    /// A `sun` flare's square is moved onto the far plane along the eye's
    /// line to it (`v21 = dot(dir, forward)`, the point at `far / v21`):
    /// it passes only where nothing is drawn nearer than the far plane.
    pub at_far_plane: bool,
}

/// `lens_flare_occlusion_callback` (M `0x92DCD0`, read in
/// `halo2_tag_test.exe`): the outer square and, when the flare has an inner
/// test, the inner one; none for `no occlusion test` (the callback returns 0
/// and queries nothing).
///
/// - The radius is `occlusion radius` × the submit's radius scale under
///   `scale by marker` (else 1); the inner query (record type 4) takes it ×
///   [`OCCLUSION_INNER_RADIUS_SCALES`]`[occlusion inner radius scale]`.
///   `[inferred: the GL preview's rule]` a flare whose inner scale is 0 has
///   no inner record (the record's creation was not read).
/// - Moved by `occlusion offset direction`: 0 toward the viewer along the
///   camera's forward (`centre − forward·r`), 1 along the flare's packed
///   forward by `r·√2`, else not.
/// - `sun`: the offset is dropped, the square put on the far plane along the
///   eye's line through the flare (a square of radius 0, nothing seen, when
///   that line is behind the eye). The renderer keeps the square's size at
///   the flare's own distance (its projection has no far plane:
///   `[deviation]`) and tests it at the far plane's depth.
pub fn lens_flare_occlusion_patches(d: &LensFlareDefinition, s: &LensFlareSubmit, camera: &FlareCamera) -> Option<(LensFlareOcclusionPatch, Option<LensFlareOcclusionPatch>)> {
    if d.flags & flare_flags::NO_OCCLUSION_TEST != 0 {
        return None;
    }
    let outer = d.occlusion_radius * if d.flags & flare_flags::SCALE_BY_MARKER != 0 { s.radius_scale } else { 1.0 };
    let forward = s.forward.map(pack_forward);
    let sun = d.flags & flare_flags::SUN != 0;
    if sun {
        let to = sub(s.position, camera.position);
        let len = dot(to, to).sqrt();
        let dir = if len.abs() >= 1e-4 { to.map(|v| v / len) } else { to };
        if dot(dir, camera.forward) <= 0.0 {
            // The callback returns 0 (no query): nothing of it is seen.
            return Some((LensFlareOcclusionPatch { center: s.position, radius: 0.0, at_far_plane: true }, None));
        }
    }
    let patch = |radius: f32| {
        let offset = match d.occlusion_offset_direction {
            _ if sun => [0.0; 3],
            0 => camera.forward.map(|v| -v * radius),
            1 => forward.map(|v| v * radius * std::f32::consts::SQRT_2),
            _ => [0.0; 3],
        };
        LensFlareOcclusionPatch { center: [0, 1, 2].map(|k| s.position[k] + offset[k]), radius, at_far_plane: sun }
    };
    let inner = usize::try_from(d.occlusion_inner_radius_scale)
        .ok()
        .filter(|&k| k > 0)
        .map(|k| patch(outer * OCCLUSION_INNER_RADIUS_SCALES[k.min(OCCLUSION_INNER_RADIUS_SCALES.len() - 1)]));
    Some((patch(outer), inner))
}

/// The two results `lens_flare_draw_callback` reads from the flare's
/// record (`rasterizer_occlusion_get_result(record, 0)` and `(record, 1)`,
/// M `0x9432B0`): the record's share times its chained (inner) record's,
/// and its own alone, each the visible share of its square; `None` for a
/// flare that takes no test (both 1).
pub fn lens_flare_occlusion_results(outer: Option<f32>, inner: Option<f32>) -> (f32, f32) {
    match outer {
        None => (1.0, 1.0),
        Some(outer) => {
            let outer = outer.clamp(0.0, 1.0);
            (outer * inner.map_or(1.0, |i| i.clamp(0.0, 1.0)), outer)
        }
    }
}

/// `light_submit_lens_flares` (M `0x8EC8C0`) for an active light not on an
/// object's marker: its definition's `lens flare` (+164) at the light's
/// position (+132) and forward (+172), its colour (+212), brightness `1 −`
/// its fade (+200), scale its function value (+208), radius scale 1, third
/// person. A light on a marker submits at each of up to one marker's frame
/// instead (warning past one); not handled here.
pub fn light_lens_flare_submit(flare: &TagReference, position: [f32; 3], forward: [f32; 3], color: [f32; 3], fade: f32, value: f32) -> LensFlareSubmit {
    LensFlareSubmit { flare: flare.clone(), position, forward, brightness: 1.0 - fade, scale: value, color, radius_scale: 1.0 }
}

/// The sprites one submission draws this view: [`lens_flare_accepts`]
/// (third person), then [`lens_flare_sprites`] with `occlusion`.
pub fn submit_view_sprites(d: &LensFlareDefinition, s: &LensFlareSubmit, camera: &FlareCamera, occlusion: (f32, f32)) -> Vec<LensFlareSprite> {
    if !lens_flare_accepts(d, s, camera, false) {
        return Vec::new();
    }
    lens_flare_sprites(d, s, camera, occlusion)
}

/// One scenario light's flare: its `light volumes` index, its submit and
/// the light a view must collect to submit it.
#[derive(Debug, Clone, PartialEq)]
pub struct LightLensFlare {
    pub light: usize,
    pub submit: LensFlareSubmit,
    pub collected: Halo2FlareLight,
}

/// Every scenario light's flare at rest: each `light volumes` placement
/// whose light `light_new_from_scenario` creates (M `0x8EB8E0`: a light with
/// a `lens flare` is created even with `no illumination`; the placement's
/// own `lightmap type` is not read, as `object_attachments_halo2` says) and
/// whose light names a `lens flare`, submitted by [`light_lens_flare_submit`]
/// at the placement's position and forward, its colour the light's diffuse
/// at the scenario light's value 1 (`sub_8ED2A0` clamps it to 0..1;
/// `[inferred]` datum +212 is that colour), no fade. A light no view
/// collects has none (`Halo2ScenarioLight::flare_light`).
pub fn scenario_light_lens_flares(level: &crate::scenario::scenario_zone_state::Level, p: &BackendTags, warnings: &mut Vec<String>) -> Vec<LightLensFlare> {
    use crate::objects::object_attachments_halo2::{halo2_light_load, halo2_scenario_lights};
    let mut out = Vec::new();
    for light in halo2_scenario_lights(level) {
        let Some(definition) = halo2_light_load(p, &light.tag, warnings) else { continue };
        if !definition.has_lens_flare || !definition.scenario_light_created(light.lightmaps_only) {
            continue;
        }
        let definition = light.as_placed(&definition);
        let Some(collected) = light.flare_light(level, &definition) else { continue };
        let flare = match p.read_tag_shared("light", &light.tag.path) {
            Ok(file) => tag_ref_field(&file.root(), "lens flare"),
            Err(error) => {
                warnings.push(format!("light {}: {error}", light.tag.path));
                None
            }
        };
        let Some(flare) = flare else { continue };
        let color = definition.diffuse[1].map(|c| c.clamp(0.0, 1.0));
        out.push(LightLensFlare { light: light.index, submit: light_lens_flare_submit(&flare, light.position, light.forward, color, 0.0, 1.0), collected });
    }
    out
}

/// The moment an object's flares are worked at (the dynamic lights' too).
pub const OBJECT_FLARE_TIME: f32 = 0.0;
/// `render_submit_object_attachments`' cap on an object's `lens_flare`
/// attachment flares (S `0x8208A0`).
pub const MAXIMUM_ATTACHMENT_FLARES_PER_OBJECT: usize = 64;

/// One flare an object submits at rest.
#[derive(Debug, Clone, PartialEq)]
pub struct H2ObjectFlare {
    /// [`Level::objects`](crate::scenario::scenario_zone_state::Level)'s index.
    pub object: usize,
    /// Which of its model's flares (the object preview's `h2.flares`).
    pub flare: usize,
    pub submitter: H2FlareSubmitter,
    pub submit: LensFlareSubmit,
}

/// `parts` (model space) placed by the object's `transform`: the submit
/// `lens_flare_submit` is handed.
pub fn object_flare_submit(parts: &crate::objects::lights_halo2::H2FlareSubmitParts, transform: &[f32; 12]) -> LensFlareSubmit {
    LensFlareSubmit {
        flare: TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: parts.path.clone() },
        position: blam_tags::math::matrix_math::transform_point(transform, parts.position),
        forward: blam_tags::math::real_math::unit_or_unchanged(blam_tags::math::matrix_math::transform_vector(transform, parts.forward)),
        brightness: parts.brightness,
        scale: parts.value,
        color: parts.color,
        radius_scale: parts.radius_scale * blam_tags::math::matrix_math::max_axis_scale(transform),
    }
}

/// Object `object`'s flares at rest (module doc): `flares` its model's
/// (the object preview's reading), `rows` its rest pose's skinning rows
/// (none: the default pose), `transform` its placement, `state` its
/// functions and change colours. A flare that is out at rest (its light
/// dark, its effect's event not begun) submits nothing; past
/// [`MAXIMUM_ATTACHMENT_FLARES_PER_OBJECT`] attachment flares, none more.
pub fn object_flares(object: usize, flares: &[crate::objects::lights_halo2::H2FlareAt], rows: Option<&[[f32; 4]]>, transform: &[f32; 12], state: Option<&crate::objects::objects_halo2::H2ObjectState>) -> Vec<H2ObjectFlare> {
    let mut attached = 0usize;
    let mut out = Vec::new();
    for (index, at) in flares.iter().enumerate() {
        let names: Vec<&str> = at.input_names().into_iter().filter(|name| !name.is_empty()).collect();
        let values = state.and_then(|state| state.values(OBJECT_FLARE_TIME, &names));
        let colors = state.map_or([[1.0; 3]; 4], |state| state.change_colors(values.as_deref()));
        let Some(parts) = at.submit_parts(values.as_deref(), &colors, rows, OBJECT_FLARE_TIME, 0.0) else { continue };
        if parts.submitter == H2FlareSubmitter::Object {
            if attached == MAXIMUM_ATTACHMENT_FLARES_PER_OBJECT {
                continue;
            }
            attached += 1;
        }
        let submit = object_flare_submit(&parts, transform);
        out.push(H2ObjectFlare { object, flare: index, submitter: parts.submitter, submit });
    }
    out
}

// The sun's glow square and fade (`suns_draw`, H2-SUN, `sub_952F70`; from
// Baboon's next/games/halo2/sun_glow).

/// `sub_937170`'s size argument (`0xEBC954`).
pub const SUN_GLOW_SIZE: f32 = 64.0;

/// The square as `sub_952F70` works it out for a view, in the game's NDC
/// (y up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunGlowSquare {
    pub centre: [f32; 2],
    /// Half its width and height.
    pub extent: [f32; 2],
    /// The far plane's depth in the view's depth (wgpu's `0..1`).
    pub depth: f32,
    /// [`sun_glow_fade`] (before the sky fog).
    pub fade: f32,
}

impl SunGlowSquare {
    /// `[l, r, b, t]`.
    pub fn sides(&self) -> [f32; 4] {
        let ([x, y], [ex, ey]) = (self.centre, self.extent);
        [x - ex, x + ex, y - ey, y + ey]
    }

    /// The square's pixels (`v64`: left, top, right, bottom; y down) in a
    /// `size` view.
    pub fn pixels(&self, size: [u32; 2]) -> [i32; 4] {
        let [w, h] = size.map(|side| side.max(1) as f32);
        let [l, r, b, t] = self.sides();
        let (hw, hh) = ((size[0] / 2) as f32, (size[1] / 2) as f32);
        [(w * l * 0.5 + hw) as i32, (h - (h * t * 0.5 + hh)) as i32, (w * r * 0.5 + hw) as i32, (h - (h * b * 0.5 + hh)) as i32]
    }
}

/// `sub_442A20`: the fixed 35° (`qword_BB2F40`) worked through the 4:3 and
/// 0.85 conversions, a full angle.
fn reference_angle() -> f32 {
    let four_thirds = 4.0f32 / 3.0;
    let a = (35f32.to_radians().tan() / four_thirds).atan() * 2.0 * 0.785 * 0.5;
    let b = (a.tan() / 0.85).atan();
    (b.tan() * four_thirds).atan() * 2.0
}

/// The fade of a sun in direction `to_sun` from the eye (module doc), the
/// view's own fields of view standing for the render camera's.
pub fn sun_glow_fade(view: &crate::render::render_view::View, to_sun: [f32; 3]) -> f32 {
    let four_thirds = 4.0f32 / 3.0;
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    let aspect = w / h;
    let cosine = blam_tags::math::real_math::dot(unit_unless_tiny(to_sun), unit_unless_tiny(view.forward)).clamp(-1.0, 1.0);
    let angle = cosine.acos();
    let half_v = (1.0 / view.projection[1][1].abs().max(1e-6)).atan();
    let half_h = (half_v.tan() * aspect).atan();
    let a = reference_angle() * 0.5;
    let p = (a.tan() / four_thirds).atan() * 2.0 * 0.785 * 0.5;
    let q = (p.tan() * four_thirds).atan();
    let reference = (q.sin().powi(2) + p.sin().powi(2)).sqrt();
    let viewed = (half_h.sin().powi(2) + half_v.sin().powi(2)).sqrt();
    let ratio = (reference / viewed * four_thirds / aspect).min(1.0);
    let x = (ratio * angle.sin()).clamp(-1.0, 1.0);
    let cos45 = std::f32::consts::FRAC_PI_4.cos();
    ((x.asin().cos() - cos45) / (1.0 - cos45)).clamp(0.0, 1.0)
}

/// The square of a sun in direction `to_sun` from `view`'s eye, the far
/// plane `z_far` away; `None` where the game draws none.
pub fn sun_glow_square(view: &crate::render::render_view::View, to_sun: [f32; 3], z_far: f32) -> Option<SunGlowSquare> {
    let d = unit_unless_tiny(to_sun);
    let along = blam_tags::math::real_math::dot(d, unit_unless_tiny(view.forward));
    if along <= 0.0 {
        return None;
    }
    let point: [f32; 3] = std::array::from_fn(|k| view.position[k] + d[k] * (z_far / along));
    let c = view.clip(point);
    if c[3] <= 0.0 {
        return None;
    }
    let centre = [c[0] / c[3], c[1] / c[3]];
    let extent = [view.projection[0][0].abs() * SUN_GLOW_SIZE / c[3], view.projection[1][1].abs() * SUN_GLOW_SIZE / c[3]];
    let z = c[2] / c[3];
    let depth = if view.depth == crate::render::render_view::DepthConvention::GlFixup { (z + 1.0) * 0.5 } else { z }.clamp(0.0, 1.0);
    let square = SunGlowSquare { centre, extent, depth, fade: sun_glow_fade(view, to_sun) };
    let [l, r, b, t] = square.sides();
    (l < 1.0 && b < 1.0 && r > -1.0 && t > -1.0).then_some(square)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The submit takes the object's placement: moved, turned, its forward
    /// unit, the radius scale grown by the object's scale; the flare is the
    /// `lens_flare` of the path. The control: the identity placement leaves
    /// the model-space values.
    #[test]
    fn a_submit_is_placed_by_its_object() {
        let parts = crate::objects::lights_halo2::H2FlareSubmitParts {
            path: "effects\\lens_flares\\fire_looping_medium".to_owned(),
            position: [1.0, 0.0, 0.0],
            forward: [1.0, 0.0, 0.0],
            brightness: 1.0,
            value: 0.5,
            color: [1.0, 0.5, 0.25],
            radius_scale: 3.0,
            submitter: H2FlareSubmitter::Object,
        };
        // A quarter turn about z, scale 2, at (10, 20, 30).
        let transform = [0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 10.0, 20.0, 30.0];
        let submit = object_flare_submit(&parts, &transform);
        assert_eq!(submit.flare, TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: parts.path.clone() });
        assert_eq!(submit.position, [10.0, 22.0, 30.0]);
        assert_eq!(submit.forward, [0.0, 1.0, 0.0]);
        assert_eq!(submit.radius_scale, 6.0);
        assert_eq!((submit.brightness, submit.scale, submit.color), (1.0, 0.5, [1.0, 0.5, 0.25]));
        let identity = object_flare_submit(&parts, &blam_tags::math::matrix_math::IDENTITY_TRANSFORM);
        assert_eq!((identity.position, identity.radius_scale), ([1.0, 0.0, 0.0], 3.0));
        assert_ne!(identity.position, submit.position);
        // An edit that takes the object there takes the submission too.
        assert_eq!(identity.moved(&ObjectMove(transform)), submit);
    }

    fn sun_view(forward: [f32; 3], size: [u32; 2]) -> crate::render::render_view::View {
        use crate::render::render_view::{DepthConvention, View, look_along, reversed_infinite_projection};
        View {
            position: [0.0; 3],
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(1.0, size[0] as f32 / size[1] as f32, 0.05),
            size,
            forward,
            depth: DepthConvention::Direct,
        }
    }

    /// A sun straight ahead: its square is centred, `P₀₀·64/1024` by
    /// `P₁₁·64/1024` in NDC, at full fade, its depth the far plane's (the
    /// near over 1024 on the reversed infinite depth). Behind the eye, or
    /// wholly off screen, there is none (the controls).
    #[test]
    fn a_sun_ahead_is_centred_at_full_fade() {
        let v = sun_view([1.0, 0.0, 0.0], [2460, 1568]);
        let s = sun_glow_square(&v, [1.0, 0.0, 0.0], 1024.0).expect("ahead");
        assert!(s.centre[0].abs() < 1e-5 && s.centre[1].abs() < 1e-5, "{s:?}");
        assert!((s.extent[0] - v.projection[0][0] * 64.0 / 1024.0).abs() < 1e-6, "{s:?}");
        assert!((s.extent[1] - v.projection[1][1] * 64.0 / 1024.0).abs() < 1e-6, "{s:?}");
        assert!((s.fade - 1.0).abs() < 1e-5, "{}", s.fade);
        assert!((s.depth - 0.05 / 1024.0).abs() < 1e-6, "{}", s.depth);
        assert!(sun_glow_square(&v, [-1.0, 0.0, 0.0], 1024.0).is_none(), "behind the eye");
        assert!(sun_glow_square(&v, [1.0, 3.0, 0.0], 1024.0).is_none(), "off screen to the left");
        // The square's pixels: centred, y down.
        let [l, t, r, b] = s.pixels(v.size);
        assert!(l < 1230 && r > 1230 && t < 784 && b > 784, "{:?}", [l, t, r, b]);
    }
}
