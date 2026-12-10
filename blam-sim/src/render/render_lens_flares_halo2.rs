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
//! Not ported (labelled): the `brightness`, `color` and `rotation` animation
//! functions (`sub_5D0010` / `sub_5CF760` by time: taken as 1, white and
//! 0), the per-flare time phase, the occlusion queries themselves
//! (`lens_flare_occlusion_callback` M `0x92DCD0`), the `sun` record for the
//! scene, and flares other than the sky's (`light_submit_lens_flares`
//! M `0x8EC8C0`). `[as read]`: the angle fade uses the flare-to-camera
//! vector unnormalised (`v85`, `v71 − camera`), so it is all or nothing.

use blam_tags::TagStruct;

use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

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
    pub tag: TagRef,
    /// Radians.
    pub falloff_angle: f32,
    pub cutoff_angle: f32,
    /// Runtime +8 / +12: their cosines.
    pub cos_falloff: f32,
    pub cos_cutoff: f32,
    pub occlusion_radius: f32,
    pub occlusion_inner_radius_scale: i16,
    pub near_fade_distance: f32,
    pub far_fade_distance: f32,
    pub bitmap: Option<TagRef>,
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
    use blam_tags::fields::TagFieldData;
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealBounds(b) | TagFieldData::FractionBounds(b) | TagFieldData::AngleBounds(b)) => (b.lower, b.upper),
        _ => (0.0, 0.0),
    }
}

fn int_of(s: &TagStruct<'_>, name: &str) -> i128 {
    s.read_int_any(name).unwrap_or(0)
}

impl LensFlareDefinition {
    pub fn from_tag(r: &TagRef, root: &TagStruct<'_>) -> LensFlareDefinition {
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
pub fn halo2_lens_flare_load(p: &mut dyn TagProvider, r: &TagRef) -> Result<LensFlareDefinition, String> {
    let tag = p.read_tag("lens_flare", &r.path).map_err(|e| format!("lens flare {}: {e}", r.path))?;
    let mut d = LensFlareDefinition::from_tag(r, &tag.root());
    d.bitmap_images = d
        .bitmap
        .as_ref()
        .and_then(|b| p.read_tag("bitmap", &b.path).ok())
        .map_or(0, |bitmap| bitmap.root().field("bitmaps").and_then(|f| f.as_block()).map_or(0, |b| b.len()));
    Ok(d)
}

/// One sky light's flare: its `lens flare` and the direction from its
/// `direction` angles (before the sky's rotation).
#[derive(Debug, Clone, PartialEq)]
pub struct SkyLensFlare {
    pub light: usize,
    pub flare: TagRef,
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
    pub flare: TagRef,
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

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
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
