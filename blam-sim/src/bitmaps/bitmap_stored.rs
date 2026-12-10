//! A bitmap image as stored: format, kind, dimensions, mips, subresource
//! order and bytes, for a renderer to upload as is. No decode. Owned by
//! package E-B.
//!
//! The bytes are [`BitmapImage::pixel_bytes`](blam_tags::bitmap::BitmapImage::pixel_bytes):
//! the image's whole chain, every layer and level, sized from its format and
//! dimensions rather than its `pixels size` field (stale on some MCC tags).
//! The lightmaps the preview uploads this way are Halo 3's BC3 arrays (depth
//! 8 and 2, no mips), Reach's DXN + BC3 array pair, Halo 4's arrays, Halo 2's
//! `a8r8g8b8` pages and Halo CE's `r5g6b5` pages (1-h3 §3.9, 1-reach §3.2,
//! 1-h4 §3.6, 1-h2 §3.4, 1-ce §3.1).

use blam_tags::TagFile;
use blam_tags::bitmap::{Bitmap, BitmapDefinition, BitmapError, BitmapFormat, BitmapType, SubresourceOrder};

/// One image of a bitmap tag, its pixels as stored.
#[derive(Debug, Clone)]
pub struct StoredBitmap {
    pub format: BitmapFormat,
    pub kind: BitmapType,
    pub width: u32,
    pub height: u32,
    /// Depth for a 3D texture, faces for a cube map, layers for an array.
    pub depth: u32,
    pub mips: u32,
    pub order: SubresourceOrder,
    pub bytes: Vec<u8>,
    /// The tag's own `pixels size` for the image, when it has one: what the
    /// tag claims beside what the format computes.
    pub declared_size: Option<u32>,
}

impl StoredBitmap {
    /// The bytes the format, dimensions, mips and layers call for.
    pub fn computed_size(&self) -> u64 {
        let layers = match self.kind {
            BitmapType::CubeMap => 6,
            BitmapType::Array => self.depth.max(1),
            _ => 1,
        };
        match self.kind {
            BitmapType::ThreeDimensional => (0..self.mips.max(1))
                .map(|level| {
                    let side = |v: u32| (v >> level).max(1);
                    self.format.level_bytes(side(self.width), side(self.height)) * u64::from(side(self.depth))
                })
                .sum(),
            _ => self.format.surface_bytes(self.width, self.height, self.mips) * u64::from(layers),
        }
    }
}

/// Image `image` of a bitmap tag, its bytes as stored. An index past the
/// tag's images is [`BitmapError::NoSuchSurface`] with the index as `face`.
pub fn stored_bitmap(tag: &TagFile, image: usize) -> Result<StoredBitmap, BitmapError> {
    let bitmap = Bitmap::new(tag)?;
    let img = bitmap.image(image).ok_or(BitmapError::NoSuchSurface { face: image as u32, level: 0 })?;
    let kind = img.texture_type().unwrap_or_default();
    let bytes = img.pixel_bytes()?.to_vec();
    let declared_size = BitmapDefinition::from_tag(tag).images.get(image).and_then(|d| u32::try_from(d.pixels_size).ok());
    Ok(StoredBitmap {
        format: img.format()?,
        kind,
        width: img.width(),
        height: img.height(),
        depth: match kind {
            BitmapType::CubeMap => 6,
            _ => img.depth(),
        },
        mips: img.mipmap_levels(),
        order: img.subresource_order(),
        bytes,
        declared_size,
    })
}
