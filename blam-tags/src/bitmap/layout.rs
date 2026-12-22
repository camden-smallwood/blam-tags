//! How a bitmap's faces, layers, slices and levels lie: where each level of
//! an image is in its stored bytes ([`StoredShape`]), and the composition of
//! multi-layer bitmaps (cube maps and 2D arrays) into a single
//! Tool-importable RGBA8 layout.
//!
//! Two composed layouts, and what happens to the third type:
//!
//! - **Cube map** → 4×3 horizontal cross, Bungie color-plate
//!   convention. Six faces arranged with `+Y` on top, `-Y` on
//!   bottom, and the middle row as `+X +Z -X -Z` (DirectX storage
//!   order [+X, -X, +Y, -Y, +Z, -Z] mapped to display positions
//!   top=2, middle=`[0,4,1,5]`, bottom=3). Empty cells filled with
//!   Bungie's magic blue (R=0, G=0, B=255, A=255), the color-plate
//!   "ignore this region" marker.
//!
//! - **2D array** (`type = array`, `depth > 1`) → vertical strip
//!   `width × (height × depth)` with each array layer stacked
//!   top-to-bottom.
//!
//! - **3D volume** (`type = 3D`) has no layout here: the TIFF
//!   writer refuses it (`TiffLayoutDeferred`), so the strip is for
//!   arrays only.
//!
//! Each face / layer is decoded independently via
//! [`decode_to_rgba8`], so this module doesn't care about the
//! source pixel format.
//!
//! Engine-debug-plate caveat: `extract_build_debug_plate` in
//! ManagedBlam uses a different middle-row order (SSE constant at
//! `0x180D20B10` = `[4, 0, 1, 2]`). That's a runtime debug
//! visualization, not Tool's documented `Cube Map Slicer` input
//! format. We commit to the DX cross layout here and verify
//! re-import against Tool empirically (Phase 5).

use std::ops::Range;

use super::decode::decode_to_rgba8;
use super::format::mip_extent;
use super::level::smallest_mip_covering;
use super::{BitmapError, BitmapFormat, BitmapImage, BitmapImageDef, BitmapType, SubresourceOrder, subresource_offset};

/// An image's shape as its header gives it: what the places of its levels
/// follow from.
#[derive(Clone, Copy, Debug)]
pub(super) struct StoredShape {
    kind: BitmapType,
    width: u32,
    height: u32,
    depth: u32,
    /// Stored levels, the largest included.
    pub(super) levels: u32,
}

/// One level of an image in the image's own bytes, which start at the first
/// byte of its largest level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LevelPlace {
    /// From the first byte of the level's first layer to the last byte of its
    /// last. In a mipped array the smaller levels of the layers between lie in
    /// there too, because an array stores each layer's whole chain together.
    pub(super) all: Range<u64>,
    /// The first face, layer or slice alone.
    pub(super) first: Range<u64>,
    pub(super) width: u32,
    pub(super) height: u32,
    /// Slices of a volume at this level, else 1.
    pub(super) depth: u32,
    /// Faces of a cube, layers of an array, else 1.
    pub(super) layers: u32,
}

impl StoredShape {
    pub(super) fn of(image: &BitmapImageDef) -> Self {
        Self {
            kind: image.bitmap_type.get(),
            width: u32::from(image.width),
            height: u32::from(image.height),
            depth: u32::from(image.depth).max(1),
            levels: u32::from(image.mipmap_count_excluding_highest.max(0).unsigned_abs()) + 1,
        }
    }

    /// Bytes of the whole image in `format`: every level of every face, layer
    /// or slice.
    pub(super) fn bytes(&self, format: BitmapFormat) -> u64 {
        self.level(format, self.levels - 1).all.end
    }

    /// The smallest level whose longer side covers `edge`, else the largest.
    pub(super) fn covering(&self, edge: u32) -> u32 {
        smallest_mip_covering(self.width, self.height, self.levels as usize, edge) as u32
    }

    /// Whether all of the image must be there before any of it is read. A
    /// chain that is cut short says that the shape is wrong. A cube's and a
    /// volume's levels lie one behind the other, each whole, so those that are
    /// there can be read without the rest.
    pub(super) fn needs_every_level(&self) -> bool {
        match self.kind {
            BitmapType::TwoDimensional | BitmapType::Array => true,
            BitmapType::ThreeDimensional | BitmapType::CubeMap => false,
        }
    }

    /// Where level `level` lies in `format`.
    pub(super) fn level(&self, format: BitmapFormat, level: u32) -> LevelPlace {
        let (width, height) = (mip_extent(self.width, level), mip_extent(self.height, level));
        let one = format.level_bytes(width, height);
        let (order, layers) = match self.kind {
            BitmapType::ThreeDimensional => return self.volume_level(format, level),
            BitmapType::CubeMap => (SubresourceOrder::LevelMajor, 6),
            BitmapType::Array => (SubresourceOrder::ChainMajor, self.depth),
            BitmapType::TwoDimensional => (SubresourceOrder::ChainMajor, 1),
        };
        let start = |layer| subresource_offset(format, self.width, self.height, self.levels, layers, order, layer, level);
        LevelPlace {
            all: start(0)..start(layers - 1) + one,
            first: start(0)..start(0) + one,
            width,
            height,
            depth: 1,
            layers,
        }
    }

    /// [`Self::level`] of a volume: each level holds `max(depth >> level, 1)`
    /// slices ([`BitmapImage::volume_level_bytes`]).
    fn volume_level(&self, format: BitmapFormat, level: u32) -> LevelPlace {
        let one = |at: u32| format.level_bytes(mip_extent(self.width, at), mip_extent(self.height, at));
        let slices = |at: u32| mip_extent(self.depth, at);
        let start: u64 = (0..level).map(|at| one(at) * u64::from(slices(at))).sum();
        LevelPlace {
            all: start..start + one(level) * u64::from(slices(level)),
            first: start..start + one(level),
            width: mip_extent(self.width, level),
            height: mip_extent(self.height, level),
            depth: slices(level),
            layers: 1,
        }
    }
}

/// DX cube cross — `(column, row, storage_face_index)` for each of
/// the 6 occupied cells. Columns 0..3, rows 0..2. Storage faces
/// follow `e_cube_map_face` order:
/// 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z.
const CUBE_CROSS_CELLS: [(u32, u32, u32); 6] = [
    (1, 0, 2), // top:        +Y
    (0, 1, 0), // middle L:   +X
    (1, 1, 4), // middle:     +Z
    (2, 1, 1), // middle:     -X
    (3, 1, 5), // middle R:   -Z
    (1, 2, 3), // bottom:     -Y
];

/// RGBA8 fill for the unused cube-cross cells. Tool's color-plate
/// pipeline treats pure (0,0,255) blue as "skip" / "background".
const CROSS_BG: [u8; 4] = [0x00, 0x00, 0xFF, 0xFF];

/// Pull mip 0 of layer `layer_index` from a multi-layer bitmap.
/// Array layers in `processed pixel data` are laid out chain-major:
/// each layer holds its full mip chain contiguously, then the next
/// layer begins. A cube is not; see [`BitmapImage::cube_face_bytes`].
fn layer_mip0_bytes<'a>(
    image: &BitmapImage<'a>,
    layer_index: u32,
) -> Result<&'a [u8], BitmapError> {
    if image.is_cube() {
        return image.cube_face_bytes(layer_index);
    }
    let format = image.format()?;
    let width = image.width();
    let height = image.height();
    let bytes = image.pixel_bytes()?;

    let mip0_bytes = format.level_bytes(width, height) as usize;
    let start = subresource_offset(
        format,
        width,
        height,
        image.mipmap_levels(),
        image.layer_count(),
        image.subresource_order(),
        layer_index,
        0,
    ) as usize;
    Ok(crate::io::slice::bytes(bytes, start, mip0_bytes)?)
}

/// Decode `image`'s six cube-map faces and compose them into the
/// DX cross layout. Returns `(composite_width, composite_height,
/// rgba_bytes)`. Composite size is `(4 * width, 3 * height)`.
pub fn compose_cube_cross(
    image: &BitmapImage<'_>,
) -> Result<(u32, u32, Vec<u8>), BitmapError> {
    let format = image.format()?;
    let cell_w = image.width();
    let cell_h = image.height();
    let out_w = cell_w * 4;
    let out_h = cell_h * 3;

    let mut out = make_filled(out_w, out_h, CROSS_BG);

    for &(col, row, face) in &CUBE_CROSS_CELLS {
        let layer_bytes = layer_mip0_bytes(image, face)?;
        let face_rgba = decode_to_rgba8(format, cell_w, cell_h, layer_bytes, image.p8_palette)?;

        let dst_x = col * cell_w;
        let dst_y = row * cell_h;
        blit_rgba(&face_rgba, cell_w, cell_h, &mut out, out_w, dst_x, dst_y);
    }

    Ok((out_w, out_h, out))
}

/// Decode each array layer of `image` and stack them into a
/// vertical strip. Returns `(width, total_height, rgba_bytes)` with
/// `total_height = height * layer_count`.
pub fn compose_layer_strip(
    image: &BitmapImage<'_>,
) -> Result<(u32, u32, Vec<u8>), BitmapError> {
    let format = image.format()?;
    let width = image.width();
    let height = image.height();
    let layers = image.layer_count();
    let total_height = height.saturating_mul(layers);

    let mut out = vec![0u8; (width as usize) * (total_height as usize) * 4];

    for layer in 0..layers {
        let layer_bytes = layer_mip0_bytes(image, layer)?;
        let layer_rgba = decode_to_rgba8(format, width, height, layer_bytes, image.p8_palette)?;
        let dst_y = layer * height;
        blit_rgba(&layer_rgba, width, height, &mut out, width, 0, dst_y);
    }

    Ok((width, total_height, out))
}

/// Allocate a `width × height` RGBA8 buffer pre-filled with `pixel`.
fn make_filled(width: u32, height: u32, pixel: [u8; 4]) -> Vec<u8> {
    let len = (width as usize) * (height as usize) * 4;
    let mut out = vec![0u8; len];
    for chunk in out.as_chunks_mut::<4>().0.iter_mut() {
        chunk.copy_from_slice(&pixel);
    }
    out
}

/// Copy a `src_w × src_h` RGBA8 image into `dst` at `(dst_x, dst_y)`.
/// `dst` is a `dst_w × ?` row-major RGBA8 buffer.
fn blit_rgba(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst: &mut [u8],
    dst_w: u32,
    dst_x: u32,
    dst_y: u32,
) {
    let row_bytes = (src_w as usize) * 4;
    for y in 0..src_h {
        let src_offset = (y as usize) * row_bytes;
        let dst_offset = ((dst_y + y) as usize) * (dst_w as usize) * 4 + (dst_x as usize) * 4;
        let (Some(to), Some(from)) = (
            dst.get_mut(dst_offset..dst_offset + row_bytes),
            src.get(src_offset..src_offset + row_bytes),
        ) else {
            continue;
        };
        to.copy_from_slice(from);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(kind: BitmapType, width: u32, height: u32, depth: u32, levels: u32) -> StoredShape {
        StoredShape { kind, width, height, depth, levels }
    }

    /// `a8`, one byte a texel, so that every place can be counted by hand.
    fn place(shape: StoredShape, level: u32) -> LevelPlace {
        shape.level(BitmapFormat::A8, level)
    }

    /// Odd sizes halve down and stop at 1, side by side.
    #[test]
    fn a_flat_images_levels_follow_each_other() {
        let flat = shape(BitmapType::TwoDimensional, 5, 3, 1, 3);
        let expected = LevelPlace { all: 0..15, first: 0..15, width: 5, height: 3, depth: 1, layers: 1 };
        assert_eq!(place(flat, 0), expected);
        let expected = LevelPlace { all: 15..17, first: 15..17, width: 2, height: 1, depth: 1, layers: 1 };
        assert_eq!(place(flat, 1), expected);
        assert_eq!(flat.bytes(BitmapFormat::A8), 18);
    }

    /// A cube keeps a level's six faces together.
    #[test]
    fn a_cubes_level_is_six_faces_in_one_run() {
        let cube = shape(BitmapType::CubeMap, 4, 4, 1, 3);
        let expected = LevelPlace { all: 96..120, first: 96..100, width: 2, height: 2, depth: 1, layers: 6 };
        assert_eq!(place(cube, 1), expected);
        assert_eq!(cube.bytes(BitmapFormat::A8), 96 + 24 + 6);
    }

    /// An array keeps a layer's whole chain together, so a level's layers lie
    /// a chain apart: 16 + 4 bytes here.
    #[test]
    fn an_arrays_level_reaches_over_the_chains_of_its_layers() {
        let array = shape(BitmapType::Array, 4, 4, 3, 2);
        let expected = LevelPlace { all: 0..56, first: 0..16, width: 4, height: 4, depth: 1, layers: 3 };
        assert_eq!(place(array, 0), expected);
        let expected = LevelPlace { all: 16..60, first: 16..20, width: 2, height: 2, depth: 1, layers: 3 };
        assert_eq!(place(array, 1), expected);
        assert_eq!(array.bytes(BitmapFormat::A8), 60);
    }

    /// The level for an edge is asked of the longer side, and only the first
    /// face or layer of it is read. A picture smaller than the edge gives its
    /// largest level.
    #[test]
    fn the_level_for_an_edge_is_the_smallest_that_covers_it() {
        let first = |shape: StoredShape, edge: u32| {
            let place = place(shape, shape.covering(edge));
            (place.first, [place.width, place.height])
        };
        // 13x7, 6x3, 3x1, 1x1.
        let odd = shape(BitmapType::TwoDimensional, 13, 7, 1, 4);
        assert_eq!(first(odd, 6), (91..109, [6, 3]));
        assert_eq!(first(odd, 7), (0..91, [13, 7]));
        assert_eq!(first(odd, 99), (0..91, [13, 7]));
        let cube = shape(BitmapType::CubeMap, 8, 8, 1, 4);
        assert_eq!(first(cube, 4), (384..400, [4, 4]));
        let array = shape(BitmapType::Array, 8, 8, 5, 4);
        assert_eq!(first(array, 4), (64..80, [4, 4]));
        let single = shape(BitmapType::TwoDimensional, 64, 64, 1, 1);
        assert_eq!(first(single, 4), (0..4096, [64, 64]));
    }

    /// A volume loses slices as well: 4, then 2.
    #[test]
    fn a_volumes_level_starts_after_every_slice_of_the_level_above() {
        let volume = shape(BitmapType::ThreeDimensional, 4, 4, 4, 2);
        let expected = LevelPlace { all: 64..72, first: 64..68, width: 2, height: 2, depth: 2, layers: 1 };
        assert_eq!(place(volume, 1), expected);
        assert_eq!(volume.bytes(BitmapFormat::A8), 72);
    }
}
