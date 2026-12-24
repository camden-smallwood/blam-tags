//! Light volume widgets (`mgs2`): their frames, read and posed, drawn by
//! `light_volume_render` as a row of screen-facing sprites along a marker.
//! Read from the Xbox 360 build's symbols; what tool's postprocess
//! (`sub_5251C0`) fills in for the game is filled in here.

use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use blam_tags::math::real_math::dot;
use blam_tags::TagStruct;
use crate::effects::classic_effects::{CeSprite, CeSpriteLook};
use crate::objects::antennas::reference;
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
    // Halo CE Sapien's light volume draw (0x738840) hands the map, or the
    // globals' `glow` where it names none (0x738A62), and the stored
    // `sequence index` (0x738A6F) to the texture batch. Its flush
    // (0x61AD70) binds them through `rasterizer_set_texture` (0x61BAC0),
    // which takes that number as an image, not a sequence: its remainder by
    // the image count (signed, 0x61BB0A), an image under 0 binding nothing
    // (0x57C6D0), so the volume does not draw (0x61AE16); a bitmap without
    // images binds image 1 of the globals' `default 2D` (0x61BB60).
    let bitmap = match reference(root, "map") {
        Some(bitmap) => bitmap,
        None => crate::render::rasterizer_glow::read_glow(cx)?.bitmap,
    };
    let header = cx.noted(cx.runtime::<BitmapHeader>(&bitmap, &()))?;
    let index = root.read_int_any("sequence index").unwrap_or(0) as i16;
    let (bitmap, image) = match light_volume_image(index, header.images.len()) {
        VolumeImage::Image(image) => (bitmap, image),
        VolumeImage::Default => (default_2d(cx)?, 1),
        VolumeImage::Nothing => {
            cx.note(format!("light volume: image {index} of {} is none, as the game binds it; not drawn", bitmap.path));
            return None;
        }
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

/// What `rasterizer_set_texture` binds for a light volume's stored number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeImage {
    Image(u16),
    /// The bitmap has no images: the globals' `default 2D`, image 1.
    Default,
    /// An image under 0: nothing is bound and the volume does not draw.
    Nothing,
}

/// Halo CE Sapien 0x61BAC0: `index` as an image of a bitmap of `images`, its
/// remainder by the count as C takes it (sign of `index`).
pub fn light_volume_image(index: i16, images: usize) -> VolumeImage {
    if images == 0 {
        return VolumeImage::Default;
    }
    let image = i32::from(index) % images as i32;
    match u16::try_from(image) {
        Ok(image) => VolumeImage::Image(image),
        Err(_) => VolumeImage::Nothing,
    }
}

/// `default 2D` of the globals' `rasterizer data`.
fn default_2d(cx: &BuildContext<'_>) -> Option<TagReference> {
    let globals = cx.noted(cx.tag((b"matg", r"globals\globals")))?;
    let data = globals.root().elements("rasterizer data").into_iter().next()?;
    reference(data, "default 2D")
}

impl CeLightVolumeDefinition {
    /// `light_volume_submit` and `light_volume_render`: sprites along the
    /// marker, brighter as it faces the camera the way the tag says.
    pub(super) fn quads(
        &self, outputs: &[f32; 4], active: [bool; 4], forward: [f32; 3],
        sprite: &SpriteAt<'_>, out: &mut Vec<CeSprite>,
    ) {
        let (origin, view) = (sprite.center, sprite.view);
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

#[cfg(test)]
mod tests {
    use super::{VolumeImage, light_volume_image};

    /// Halo CE Sapien 0x61BAC0: a light volume's `sequence index` is an image,
    /// its remainder by the image count as C takes it (0x61BB0A); under 0 it
    /// binds nothing (0x57C6D0), and a bitmap without images binds the
    /// globals' `default 2D` (0x61BB60).
    #[test]
    fn a_ce_light_volume_takes_its_index_as_an_image() {
        assert_eq!(light_volume_image(0, 4), VolumeImage::Image(0));
        assert_eq!(light_volume_image(3, 4), VolumeImage::Image(3));
        assert_eq!(light_volume_image(5, 4), VolumeImage::Image(1));
        assert_eq!(light_volume_image(-1, 4), VolumeImage::Nothing);
        assert_eq!(light_volume_image(-5, 4), VolumeImage::Nothing);
        // -1 by 1 leaves no remainder.
        assert_eq!(light_volume_image(-1, 1), VolumeImage::Image(0));
        assert_eq!(light_volume_image(2, 0), VolumeImage::Default);
    }

    /// With `BLAM_TEST_HCEEK`: the number is an image, not a sequence.
    /// `d_dusk_too` stores 3 images and 4 sequences, its fourth empty (first
    /// image -1, which a read by sequence took as image 65535). The game's
    /// bitmap postprocess deletes that empty last sequence at load
    /// (0x57C298-0x57C2BB), so the loaded bitmap has 3; number 3 is image 0
    /// either way. The plasma cannon's volume names image 0 of its own map.
    #[test]
    fn kit_ce_light_volume_takes_its_index_as_an_image() {
        use blam_tags::bitmap::{BitmapHeader, PixelId};
        use blam_tags::game::GameId;
        use crate::objects::widgets_halo1::WidgetDefinition;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let name = (b"bitm", r"digsite\levels\dusk\_dig\d_dusk_too");
        let stored = BitmapHeader::read(&tags.skim(name).unwrap().root(), PixelId(0)).unwrap();
        assert_eq!((stored.images.len(), stored.sequences.len()), (3, 4));
        assert_eq!(stored.sequences[3].first_bitmap_index, -1);
        let dusk = tags.runtime::<BitmapHeader>(name, &()).unwrap();
        assert_eq!((dusk.images.len(), dusk.sequences.len()), (3, 3));
        assert_eq!(light_volume_image(3, dusk.images.len()), VolumeImage::Image(0));
        let volume = tags
            .runtime::<WidgetDefinition>((b"mgs2", r"weapons\plasma_cannon\plasma_cannon"), &())
            .unwrap();
        let WidgetDefinition::LightVolume(volume) = &*volume else { panic!("not a light volume: {volume:?}") };
        assert_eq!(volume.image, 0);
        assert_eq!(volume.count, 15);
    }
}
