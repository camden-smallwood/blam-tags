//! Halo 2 `bitmap_extract.cpp`: match source sprites in extraction order to
//! the page positions Tool already wrote in the tag.

use std::sync::Arc;

use super::decode::{decode_buffer, rgba_bytes};
use super::{BitmapError, BitmapSequence, BitmapSprite, ThumbnailImage, color_plate_rgba};

#[derive(Clone, Debug, Hash)]
pub struct SpritePlate {
    page: [u32; 2],
    keys: [[u8; 3]; 3],
    background: [u8; 4],
    blits: Arc<[SpriteBlit]>,
}

#[derive(Clone, Debug, Hash)]
struct SpriteBlit {
    source: [usize; 2],
    destination: [usize; 2],
    size: [usize; 2],
}

impl SpritePlate {
    /// The ordinary three-color plate header at 0x5F3FC0 names the blank,
    /// sequence divider and transparent colors. 0x5F7B80 visits bands from
    /// top to bottom; 0x5F5740 extracts the sprites left to right in each.
    /// 0x5F86D0 writes their packed rectangles (including spacing) back to
    /// the same sequence slots. Reuse those placements when all bounds agree.
    pub fn read(
        blob: &[u8],
        sheet: [u32; 2],
        page: [u32; 2],
        sequences: &[BitmapSequence],
        spacing: usize,
        background: [u8; 4],
    ) -> Option<Self> {
        let [width, height] = sheet.map(|side| side as usize);
        if width < 3 || height < 2 || !page.into_iter().all(|side| side <= 512 && side.is_power_of_two()) {
            return None;
        }
        let rgba = color_plate_rgba(blob, sheet[0], sheet[1]).ok()?;
        let mut rows = rgba.as_chunks::<4>().0.chunks_exact(width);
        let [blank, divider, transparent, rest @ ..] = rows.next()? else { return None };
        let keys = [rgb(*blank), rgb(*divider), rgb(*transparent)];
        let [blank, divider, transparent] = keys;
        if blank == divider || blank == transparent || divider == transparent
            || rest.iter().zip(rows.clone().next()?.iter().skip(3)).any(|(&top, &below)| rgb(top) != blank && rgb(below) != divider)
        {
            return None;
        }
        let mut bands = Vec::new();
        let mut start = 1;
        for (y, row) in rows.enumerate().map(|(y, row)| (y + 1, row)) {
            match row.first().copied().map(rgb)? {
                color if color == divider => {
                    if !row.iter().copied().all(|pixel| rgb(pixel) == divider) {
                        return None;
                    }
                    if start < y {
                        bands.push(start..y);
                    }
                    start = y + 1;
                }
                color if color == blank => {}
                _ => return None,
            }
        }
        if start < height {
            bands.push(start..height);
        }
        if bands.len() != sequences.len() {
            return None;
        }

        // Without the legacy sprite registration fix, a page with just one
        // sprite has unpadded stored UVs (0x5F86D0).
        let sprite_count: usize = sequences.iter().map(|sequence| sequence.sprites.len()).sum();
        let spacing = if sprite_count == 1 { 0 } else { spacing };
        let mut blits: Vec<SpriteBlit> = Vec::new();
        for (band, sequence) in bands.into_iter().zip(sequences) {
            let mut sprites = sequence.sprites.iter();
            let pixels = rgba.as_chunks::<4>().0.get(band.start * width..band.end * width)?;
            let mut columns = (0..width).map(|x| {
                let mut occupied = false;
                let mut bounds = band.end..band.start;
                for (y, row) in pixels.chunks_exact(width).enumerate() {
                    let Some(&pixel) = row.get(x) else { continue };
                    let color = rgb(pixel);
                    if color == blank || color == divider {
                        continue;
                    }
                    occupied = true;
                    if color != transparent {
                        let y = band.start + y;
                        bounds.start = bounds.start.min(y);
                        bounds.end = y + 1;
                    }
                }
                occupied.then_some(bounds)
            }).enumerate().peekable();

            while let Some((first, Some(mut bounds))) = columns.find(|(_, bounds)| bounds.is_some()) {
                let mut left = if bounds.is_empty() { width } else { first };
                let mut right = first + 1;
                while let Some((x, Some(next))) = columns.peek() {
                    if !next.is_empty() {
                        left = left.min(*x);
                        right = x + 1;
                        bounds.start = bounds.start.min(next.start);
                        bounds.end = bounds.end.max(next.end);
                    }
                    columns.next();
                }
                // MCC skips a completely blank cutout (0x5F4B30, 0x5F4CF0).
                if bounds.start >= bounds.end {
                    continue;
                }
                let size = [right - left, bounds.end - bounds.start];
                let destination = destination(sprites.next()?, page, size, spacing)?;
                if blits.iter().any(|other| {
                    destination.into_iter().zip(size).zip(other.destination.into_iter().zip(other.size))
                        .all(|((new, new_size), (old, old_size))| new < old + old_size && old < new + new_size)
                }) {
                    return None;
                }
                blits.push(SpriteBlit { source: [left, bounds.start], destination, size });
            }
            if sprites.next().is_some() {
                return None;
            }
        }
        (!blits.is_empty()).then(|| Self { page, keys, background, blits: blits.into() })
    }

    pub fn heap_bytes(&self) -> usize {
        std::mem::size_of_val(self.blits.as_ref())
    }

    pub(super) fn decode(&self, blob: &[u8], sheet: [u32; 2], level: u32) -> Result<ThumbnailImage, BitmapError> {
        let [sheet_width, sheet_height] = sheet.map(|side| side as usize);
        let plate = color_plate_rgba(blob, sheet[0], sheet[1])?;
        let [width, height] = self.page.map(|side| side as usize);
        let mut rgba = decode_buffer(rgba_bytes(self.page[0], self.page[1], 1)?)?;
        let pixels = rgba.as_chunks_mut::<4>().0;
        pixels.fill(self.background);
        for blit in self.blits.iter() {
            let [left, top] = blit.source;
            let [x, y] = blit.destination;
            let [w, h] = blit.size;
            if left + w > sheet_width || top + h > sheet_height {
                return Err(BitmapError::PixelSliceOutOfBounds {
                    offset: 0, size: 4 * (w * h) as u64, available: plate.len() as u64,
                });
            }
            let from = plate.as_chunks::<4>().0.chunks_exact(sheet_width).skip(top);
            let to = pixels.chunks_exact_mut(width).skip(y);
            for (from, to) in from.zip(to).take(h) {
                let src = from.get(left..left + w).into_iter().flatten();
                let dst = to.get_mut(x..x + w).into_iter().flatten();
                for (&src, dst) in src.zip(dst) {
                    *dst = if self.keys.contains(&rgb(src)) { [0; 4] } else { src };
                }
            }
        }
        if level == 0 {
            return Ok(ThumbnailImage { rgba, width, height });
        }

        // Default usage (0x5F6BD0 -> 0xA882F0): sample the original page with
        // a box of 2^level texels, including transparent texels. MCC averages
        // the RGB components in its 2.2-power space and alpha as integers.
        let scale = 1usize.checked_shl(level).unwrap_or(usize::MAX);
        let (step_x, step_y) = (scale.min(width), scale.min(height));
        let (mip_width, mip_height) = (width / step_x, height / step_y);
        let linear: [f32; 256] = std::array::from_fn(|value| (value as f64).powf(f64::from(1.0f32 / 2.2)) as f32);
        let area = (step_x * step_y) as u64;
        let mut mip = decode_buffer(rgba_bytes(mip_width as u32, mip_height as u32, 1)?)?;
        for (y, row) in mip.as_chunks_mut::<4>().0.chunks_exact_mut(mip_width).enumerate() {
            for (x, texel) in row.iter_mut().enumerate() {
                let [mut red, mut green, mut blue] = [0.0f32; 3];
                let mut alpha = 0u64;
                for source_row in pixels.chunks_exact(width).skip(y * step_y).take(step_y) {
                    for &[r, g, b, a] in source_row.iter().skip(x * step_x).take(step_x) {
                        red += linear_component(&linear, r);
                        green += linear_component(&linear, g);
                        blue += linear_component(&linear, b);
                        alpha += u64::from(a);
                    }
                }
                let encode = |sum: f32| (f64::from(sum / area as f32).powf(f64::from(2.2f32)) as f32) as u8;
                *texel = [encode(red), encode(green), encode(blue), ((alpha + area / 2) / area) as u8];
            }
        }
        Ok(ThumbnailImage { rgba: mip, width: mip_width, height: mip_height })
    }
}

fn rgb([r, g, b, _]: [u8; 4]) -> [u8; 3] {
    [r, g, b]
}

fn linear_component(linear: &[f32; 256], component: u8) -> f32 {
    linear.get(usize::from(component)).copied().unwrap_or_default()
}

fn destination(sprite: &BitmapSprite, [width, height]: [u32; 2], [w, h]: [usize; 2], spacing: usize) -> Option<[usize; 2]> {
    let edges = sprite.pixel_rect(width, height);
    let [left, right, top, bottom] = edges.map(|edge| edge as usize);
    let padding = spacing.checked_mul(2)?;
    if sprite.bitmap_index != 0
        || edges != [left as f32, right as f32, top as f32, bottom as f32]
        || right > width as usize || bottom > height as usize
        || right.checked_sub(left)? != w.checked_add(padding)?
        || bottom.checked_sub(top)? != h.checked_add(padding)?
    {
        return None;
    }
    Some([left + spacing, top + spacing])
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn keyed_sprites_follow_their_stored_uvs_instead_of_sheet_positions() {
        let blank = [0, 0, 255, 255];
        let divider = [255, 0, 255, 255];
        let transparent = [255, 255, 0, 255];
        let red = [200, 0, 0, 255];
        let green = [0, 23, 0, 255];
        let blue = [0, 0, 31, 255];
        let sheet = [
            [blank, divider, transparent, blank, blank, blank, blank, blank, blank],
            [divider; 9],
            [blank, blank, red, transparent, blank, blank, green, blue, blank],
            [blank, blank, green, blue, blank, blank, red, green, blank],
            [blank; 9],
        ];
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        for [r, g, b, a] in sheet.into_iter().flatten() {
            encoder.write_all(&[b, g, r, a]).unwrap();
        }
        let mut blob = (9u32 * 5 * 4).to_be_bytes().to_vec();
        blob.extend(encoder.finish().unwrap());
        let mut sequences = [BitmapSequence {
            sprites: vec![
                BitmapSprite { left: 0.5, right: 1.0, bottom: 0.5, ..Default::default() },
                BitmapSprite { right: 0.5, top: 0.5, bottom: 1.0, ..Default::default() },
            ],
            ..Default::default()
        }];
        let page = SpritePlate::read(&blob, [9, 5], [8, 8], &sequences, 1, [0; 4]).unwrap();
        let base = page.decode(&blob, [9, 5], 0).unwrap();
        let pixel = |x: usize, y: usize| base.rgba.as_chunks::<4>().0[8 * y + x];
        assert_eq!((base.width, base.height), (8, 8));
        assert_eq!(pixel(5, 1), red);
        assert_eq!(pixel(6, 1), [0; 4]);
        assert_eq!(pixel(5, 2), green);
        assert_eq!(pixel(1, 5), green);
        assert_eq!(pixel(2, 5), blue);
        assert_eq!(pixel(4, 0), [0; 4]);
        let mip = page.decode(&blob, [9, 5], 1).unwrap();
        assert_eq!((mip.width, mip.height), (4, 4));
        assert_eq!(mip.rgba.as_chunks::<4>().0[2], [9, 0, 0, 64]);

        sequences[0].sprites[0].left = 0.25;
        assert!(SpritePlate::read(&blob, [9, 5], [8, 8], &sequences, 1, [0; 4]).is_none());
    }
}
