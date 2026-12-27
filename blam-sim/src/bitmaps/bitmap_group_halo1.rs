//! Halo CE's sprite sheets and secondary maps, which effects, particle systems and contrails share.

use std::sync::Arc;

use blam_tags::{TagField, TagFieldData, TagStruct};
use blam_tags::bitmap::BitmapHeader;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::tag_image::TagImage;
use crate::render::pass_animation_halo1::{CeMapAnimation, read_effect_map_animation};
use crate::render::render_view::ViewFrame;
use crate::tag_files::Tags;
use crate::tag_files::tag_options_halo1::{CeOption, ce_options};

/// One sprite of a bitmap's sequence: its rect across the bitmap, the point
/// it hangs from, and the image it is cut from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeSpriteFrame {
    pub rect: [f32; 4],
    pub registration: [f32; 2],
    pub image: usize,
}

/// An effect shader's second map: drawn over the sprite where anchored to
/// it or to the screen, or read as depth for a `zsprite`.
#[derive(Debug, Clone, PartialEq)]
pub struct CeSecondaryMap {
    pub anchor: Anchor,
    pub image: TagImage,
    pub animation: CeMapAnimation,
    /// The secondary map's own `unfiltered` flag (`0x753E10`, +94).
    pub point_sampled: bool,
    /// `zsprite radius scale`, where nothing means one.
    pub zsprite_scale: f32,
}

ce_options! {
    /// A second map's `anchor`.
    pub enum Anchor {
        WithPrimary = "with primary",
        WithScreenSpace = "with screen space",
        Zsprite = "zsprite",
    }
}

impl Anchor {
    pub fn read_or_primary(holder: TagStruct<'_>) -> Self {
        Self::read(holder, "anchor").unwrap_or_default()
    }

    /// What the `effect` shader's `u_mode` switches on: 1 over the sprite,
    /// 2 over the screen, 3 as depth (0 is no second map).
    pub fn shader_mode(self) -> i32 {
        self.number() as i32 + 1
    }
}

/// What a sprite draws its second map with at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeSecondaryDraw {
    pub anchor: Anchor,
    /// `C_TEXTURE1_XFORM`'s two rows.
    pub rows: [[f32; 4]; 2],
    /// How far toward the camera the map's green moves a zsprite's pixels.
    pub radius: f32,
}

/// An effect shader's own `bitmap` and how `holder` lays it. `None`
/// when it names none, or one that cannot be loaded: that is noted, and the
/// sprite draws without it.
pub fn read_secondary_map(
    tags: &Tags,
    holder: TagStruct<'_>,
    bitmap: TagField<'_>,
) -> Option<Arc<CeSecondaryMap>> {
    let Some(TagFieldData::TagReference(reference)) = bitmap.value() else { return None };
    let path = reference.group_tag_and_name.map(|(_, path)| path).filter(|path| !path.is_empty())?;
    bitmap_header(tags, &path)?;
    // On a `particle`, the root also has `flags` before the primary bitmap.
    let point_sampled = holder.fields()
        .skip_while(|field| blam_tags::clean_field_name(field.name()) != "anchor")
        .find(|field| blam_tags::clean_field_name(field.name()) == "flags")
        .and_then(|field| field.flag("unfiltered"))
        .is_some_and(|flag| flag.is_set());
    Some(Arc::new(CeSecondaryMap {
        anchor: Anchor::read_or_primary(holder),
        image: TagImage { bitmap: bitmap_reference(&path), image: 0 },
        animation: read_effect_map_animation(holder),
        point_sampled,
        zsprite_scale: holder.read_real("zsprite radius scale").unwrap_or(0.0),
    }))
}

impl CeSecondaryMap {
    /// What `rasterizer_transparent_geometry_group_draw` sets for it, with
    /// the `secondary map radius` the draw gives the shader.
    /// Sprites draw with no object's animation, which reads every source as one.
    pub fn draw(&self, time: f64, radius: f32) -> CeSecondaryDraw {
        let scale = if self.zsprite_scale == 0.0 {
            1.0
        } else {
            self.zsprite_scale
        };
        CeSecondaryDraw {
            anchor: self.anchor,
            rows: self.animation.rows(time, &[1.0; 4]),
            radius: radius * scale,
        }
    }
}

/// A bitmap's sprites by sequence, and each image's size. Its pictures are the
/// images of `bitmap`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CeSpriteSheet {
    pub bitmap: TagReference,
    pub sizes: Vec<[f32; 2]>,
    pub sequences: Vec<Vec<CeSpriteFrame>>,
    /// The first of each of `sizes`.
    pub image_widths: Vec<f32>,
    /// The 1999 Halo CE: a sprite is as high as its image's height makes it,
    /// where the later game takes the width for both.
    pub by_height: bool,
}

/// `None` when the bitmap cannot be loaded, which is noted.
pub fn read_sprite_sheet(
    tags: &Tags,
    bitmap_path: &str,
) -> Option<CeSpriteSheet> {
    let header = bitmap_header(tags, bitmap_path)?;
    let (sizes, sequences) = read_sheet_layout(&header);
    let image_widths = sizes.iter().map(|size| size[0]).collect();
    Some(CeSpriteSheet {
        bitmap: bitmap_reference(bitmap_path),
        sizes,
        sequences,
        image_widths,
        by_height: false,
    })
}

/// The bitmap's header as the game finishes it; a failure is noted.
fn bitmap_header(tags: &Tags, path: &str) -> Option<Arc<BitmapHeader>> {
    tags.noted(tags.runtime::<BitmapHeader>((b"bitm", path), &()))
}

fn bitmap_reference(path: &str) -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.to_owned() }
}

/// A sheet's image sizes and its sprites by sequence.
pub fn read_sheet_layout(
    header: &BitmapHeader,
) -> (Vec<[f32; 2]>, Vec<Vec<CeSpriteFrame>>) {
    let sizes: Vec<[f32; 2]> = header
        .images
        .iter()
        .map(|image| [f32::from(image.width.max(1)), f32::from(image.height.max(1))])
        .collect();
    let sequences: Vec<Vec<CeSpriteFrame>> = header
        .sequences
        .iter()
        .map(|sequence| {
            sequence
                .sprites
                .iter()
                .map(|sprite| CeSpriteFrame {
                    rect: sprite.rect(),
                    registration: sprite.registration_point,
                    image: sprite.bitmap_index.max(0) as usize,
                })
                .collect()
        })
        .collect();
    (sizes, sequences)
}

/// Where a sprite is set out: about `center`, `scale` world units to a
/// pixel of its image, turned by `rotation` and mirrored across.
#[derive(Clone, Copy)]
pub struct SpritePlaced {
    pub center: [f32; 3],
    pub rotation: f32,
    pub scale: f32,
    pub mirror: bool,
}

impl CeSpriteSheet {
    /// How many sprites a sequence has; none past the end.
    pub fn count(&self, sequence: i32) -> usize {
        usize::try_from(sequence)
            .ok()
            .and_then(|at| self.sequences.get(at))
            .map_or(0, Vec::len)
    }

    /// `build_sprite` for one sprite, facing the view as mode 0 does: the
    /// corners (place, then u and v) as `placed` sets them out.
    pub fn corners(
        &self,
        sequence: i32,
        sprite: usize,
        placed: SpritePlaced,
        view: &ViewFrame,
    ) -> Option<(usize, [[f32; 5]; 4])> {
        let SpritePlaced {
            center,
            rotation,
            scale,
            mirror,
        } = placed;
        let frame = usize::try_from(sequence)
            .ok()
            .and_then(|at| self.sequences.get(at))
            .and_then(|frames| frames.get(sprite))?;
        let [wide, high] = self.sizes.get(frame.image).copied().unwrap_or([1.0; 2]);
        let high = if self.by_height { high / wide } else { 1.0 };
        let size = wide * scale;
        let [left, right, top, bottom] = frame.rect;
        let center_uv = [left + frame.registration[0], top + frame.registration[1]];
        let (sine, cosine) = rotation.sin_cos();
        let corner = |u: f32, v: f32| {
            let x0 = u - center_uv[0];
            let y0 = (center_uv[1] - v) * high;
            let mut x = x0 * cosine - y0 * sine;
            let y = y0 * cosine + x0 * sine;
            if mirror {
                x = -x;
            }
            let place: [f32; 3] = std::array::from_fn(|axis| {
                center[axis] + (view.right[axis] * x + view.up[axis] * y) * size
            });
            [place[0], place[1], place[2], u, v]
        };
        Some((
            frame.image,
            [
                corner(left, bottom),
                corner(right, bottom),
                corner(left, top),
                corner(right, top),
            ],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the Halo CE kit: `hud_msg_icons` keeps every sequence's sprites
    /// with the page each is cut from, the tag's own numbers; sequence 7's
    /// lies on the second page.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn ce_sprite_sheet_layout_reads_every_sequence_and_page() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::HaloCe) else { return };
        let tags = kit.tags();
        let sheet = read_sprite_sheet(&tags, r"ui\hud\bitmaps\combined\hud_msg_icons").expect("the sheet reads");
        assert_eq!(sheet.sizes, [[512.0, 512.0], [512.0, 512.0], [512.0, 512.0], [512.0, 256.0]]);
        assert_eq!(sheet.image_widths, [512.0; 4]);
        assert_eq!(sheet.sequences.len(), 25);
        assert_eq!(
            sheet.sequences[0],
            [CeSpriteFrame {
                rect: [0.375, 0.556_640_982_627_868_7, 0.773_437_976_837_158_2, 0.955_078_005_790_710_4],
                registration: [0.089_843_802_154_064_18, 0.111_327_998_340_129_85],
                image: 0,
            }]
        );
        assert_eq!(
            sheet.sequences[7],
            [CeSpriteFrame { rect: [0.0, 0.738_281_25, 0.0, 0.324_218_75], registration: [0.369_140_625, 0.212_890_625], image: 1 }]
        );
        assert_eq!((sheet.count(7), sheet.count(25), sheet.count(-1)), (1, 0, 0));
    }
}
