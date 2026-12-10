//! A bitmap image as stored: format, kind, dimensions, mips, subresource
//! order and bytes, for a renderer to upload as is. No decode. Owned by
//! package E-B.

use blam_tags::TagFile;
use blam_tags::bitmap::{BitmapError, BitmapFormat, BitmapType, SubresourceOrder};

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
}

/// Image `image` of a bitmap tag, its bytes as stored.
pub fn stored_bitmap(tag: &TagFile, image: usize) -> Result<StoredBitmap, BitmapError> {
    let _ = (tag, image);
    todo!("E-B")
}
