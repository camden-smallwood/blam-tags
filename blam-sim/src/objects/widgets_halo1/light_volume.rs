//! Light volume widgets (`mgs2`): their frames, read and posed, drawn by
//! `light_volume_render` as a row of screen-facing sprites along a marker.
//! Read from the Xbox 360 build's symbols; what tool's postprocess
//! (`sub_5251C0`) fills in for the game is filled in here.

use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use blam_tags::math::real_math::dot;
use blam_tags::TagStruct;
use crate::effects::classic_effects::{CeSprite, CeSpriteLook};
use crate::objects::antennas::reference;
use crate::render::render_view::ViewFrame;
use crate::tag_files::runtime_tag::BuildContext;
use crate::tag_files::tag_fields::function_slot_of;
use super::{SpriteAt, additive};

/// One of `frames`, as tool leaves it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightVolumeFrame {
    pub offset: f32,
    pub offset_exponent: f32,
    pub length: f32,
    pub radius: [f32; 2],
    pub radius_exponent: f32,
    /// Red, green, blue and alpha, hither and yon.
    pub colors: [[f32; 4]; 2],
    pub color_exponent: f32,
    pub brightness_exponent: f32,
}

/// A `light_volume` widget at the first marker of its name.
#[derive(Debug, Clone, PartialEq)]
pub struct CeLightVolumeDefinition {
    pub marker: String,
    pub fade: [f32; 2],
    /// Perpendicular and parallel.
    pub brightness: [f32; 2],
    pub source: Option<usize>,
    pub count: usize,
    pub interpolation: RgbInterpolation,
    /// `light_volume_interpolate_frames` lerps the first frame with itself,
    /// so the first is the one that draws.
    pub frame: LightVolumeFrame,
    pub look: Arc<CeSpriteLook>,
    pub image: u16,
}

pub fn one_if_unset(value: f32) -> f32 {
    if value <= 0.0 { 1.0 } else { value }
}

pub fn read_frame(frame: TagStruct<'_>) -> LightVolumeFrame {
    let real = |name: &str| frame.read_real(name).unwrap_or(0.0);
    LightVolumeFrame {
        offset: real("offset from marker"),
        offset_exponent: one_if_unset(real("offset exponent")),
        length: real("length"),
        radius: [real("radius hither"), real("radius yon")],
        radius_exponent: one_if_unset(real("radius exponent")),
        colors: [
            frame.argb("tint color hither"),
            frame.argb("tint color yon"),
        ],
        color_exponent: one_if_unset(real("tint color exponent")),
        brightness_exponent: one_if_unset(real("brightness exponent")),
    }
}

pub(super) fn read_light_volume(cx: &BuildContext<'_>, root: TagStruct<'_>) -> Option<CeLightVolumeDefinition> {
    let frame = read_frame(*root.elements("frames").first()?);
    let count = root.read_int_any("count").unwrap_or(0).max(0) as usize;
    if count == 0 {
        return None;
    }
    let marker = root.read_string("attachment marker").unwrap_or_default();
    // `rasterizer_widget_set_texture`: no map is the globals' `glow`.
    let (bitmap, image) = if let Some(bitmap) = reference(root, "map") {
        let header = cx.noted(cx.runtime::<BitmapHeader>(&bitmap, &()))?;
        let sequence = root.read_int_any("sequence index").unwrap_or(0).max(0) as usize;
        let image = header.sequences.get(sequence).map_or(0, |sequence| sequence.first_bitmap_index as u16);
        (bitmap, image)
    } else {
        let glow = crate::render::rasterizer_glow::read_glow(cx)?;
        (glow.bitmap, glow.image as u16)
    };
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let mut brightness = [
        real("perpendicular brightness scale"),
        real("parallel brightness scale"),
    ];
    if brightness == [0.0; 2] {
        brightness = [1.0; 2];
    }
    let source_slot = function_slot_of(root, "brightness scale source");
    Some(CeLightVolumeDefinition {
        marker,
        fade: [real("near fade distance"), real("far fade distance")],
        brightness,
        source: source_slot,
        count,
        interpolation: RgbInterpolation {
            hsv: root.has_flag("flags", "interpolate color in hsv"),
            long_way: root.has_flag("flags", "...more colors"),
        },
        frame,
        look: additive(bitmap, true),
        image,
    })
}

impl CeLightVolumeDefinition {
    /// `light_volume_submit` and `light_volume_render`: sprites along the
    /// marker, brighter as it faces the camera the way the tag says.
    pub(super) fn quads(
        &self, outputs: &[f32; 4], active: [bool; 4], origin: [f32; 3], forward: [f32; 3],
        view: &ViewFrame, sprite: &SpriteAt<'_>, out: &mut Vec<CeSprite>,
    ) {
        let length = dot(forward, forward).sqrt().max(0.0001);
        let forward = forward.map(|axis| axis / length);
        let value = self.source.map(|slot| outputs[slot]);
        let depth = dot(
            view.forward,
            std::array::from_fn(|axis| origin[axis] - view.eye[axis]),
        );
        let [near, far] = self.fade;
        let mut fade = 1.0;
        if far > 0.0 {
            if depth >= far {
                return;
            }
            fade = ((depth - far) / (near - far)).clamp(0.0, 1.0);
        }
        let facing = dot(view.forward, forward).abs();
        let [perpendicular, parallel] = self.brightness;
        let mut brightness =
            (perpendicular * (1.0 - facing) + parallel * facing).clamp(0.0, 1.0) * fade;
        // `light_volume_render` scales by the output only while it is on.
        if let (Some(value), Some(slot)) = (value, self.source)
            && active[slot]
        {
            brightness *= value;
        }
        let frame = &self.frame;
        let [hither, yon] = frame.colors;
        if brightness <= 0.0
            || (hither[3] <= 0.0 && yon[3] <= 0.0)
            || (frame.radius[0] <= 0.0 && frame.radius[1] <= 0.0)
        {
            return;
        }
        let last = (self.count - 1).max(1) as f32;
        // The draw's stack colour each point interpolates into: a hue of
        // exactly 1 leaves the previous point's (`ida_q2_ce_hsv.md`, the
        // per-point loop `sub_80FF60` at tag_test `0x81039E`, taken to be
        // `light_volume_render`'s [inferred]); undefined before the first,
        // black here.
        let mut held = [0.0; 3];
        out.extend((0..self.count).map(|at| {
                let mut x = at as f32 / last;
                if frame.offset_exponent != 1.0 {
                    x = x.powf(frame.offset_exponent);
                }
                let radius_at = if frame.radius_exponent != 1.0 {
                    x.powf(frame.radius_exponent)
                } else {
                    x
                };
                let radius = (1.0 - radius_at) * frame.radius[0] + frame.radius[1] * radius_at;
                let color_at = if frame.color_exponent != 1.0 {
                    x.powf(frame.color_exponent)
                } else {
                    x
                };
                let brightness_at = if frame.brightness_exponent != 1.0 {
                    x.powf(frame.brightness_exponent)
                } else {
                    x
                };
                rgb_colors_interpolate_halo1(
                    self.interpolation,
                    [hither[0], hither[1], hither[2]],
                    [yon[0], yon[1], yon[2]],
                    color_at,
                    &mut held,
                );
                let rgb = held;
                let alpha =
                    ((1.0 - brightness_at) * hither[3] + yon[3] * brightness_at) * brightness;
                let along = frame.length * x + frame.offset;
                let center: [f32; 3] =
                    std::array::from_fn(|axis| origin[axis] + forward[axis] * along);
                let corner = |u: f32, v: f32| {
                    let place: [f32; 3] = std::array::from_fn(|axis| {
                        center[axis]
                            + view.right[axis] * radius * (u * 2.0 - 1.0)
                            + view.up[axis] * radius * (1.0 - v * 2.0)
                    });
                    [place[0], place[1], place[2], u, v]
                };
                sprite.quad([
                        corner(0.0, 1.0),
                        corner(1.0, 1.0),
                        corner(0.0, 0.0),
                        corner(1.0, 0.0),
                    ], [rgb[0], rgb[1], rgb[2], alpha.clamp(0.0, 1.0)])
            }));
    }
}
