//! Halo 2's fonts: one file per font in the kit's `h2_fonts` folder, listed
//! by engine font slot in `font_table.txt`.
//!
//! A file has a header at 0x200 (`0xF0000001`, ascent and descent, the
//! glyph count, then the font's kerning pairs), a table at 0x400 giving
//! each UTF-16 character its glyph, then 16-byte glyph records at 0x40400:
//! advance, compressed length, width, height, left and top origin, and
//! where its pixels start. The pixels are run-length coded 4-bit ARGB, top
//! row first, runs crossing rows. The format was learned from Lord Zedd's
//! FontPackager, not copied.

use std::path::Path;

use crate::tag_files::kit_files::kit_file;

use super::font_package::{FontInfo, Glyph, glyph_rgba, u16_at, u32_at};

const VERSION: u32 = 0xF000_0001;
const HEADER: usize = 0x200;
const CHARACTERS: usize = 0x400;
const RECORDS: usize = 0x40400;

/// One Halo 2 font file.
pub struct FontFile {
    data: Vec<u8>,
    pub info: FontInfo,
    count: usize,
}

impl FontFile {
    /// The font in engine slot `slot`: the file `font_table.txt`'s line of
    /// that number names, in `h2_fonts` under `kit_root`.
    pub fn load(kit_root: &Path, slot: usize) -> Option<Self> {
        let folder = kit_file(kit_root, &["h2_fonts"])?;
        let table = kit_file(&folder, &["font_table.txt"])?;
        let table = std::fs::read_to_string(table).ok()?;
        let name = table.lines().nth(slot)?.trim();
        if name.is_empty() {
            return None;
        }
        let path = kit_file(&folder, &[name])?;
        Self::read(name, std::fs::read(path).ok()?)
    }

    /// The font in `data`, called `name`, or `None` where it is not one.
    pub fn read(name: &str, data: Vec<u8>) -> Option<Self> {
        if u32_at(&data, HEADER)? != VERSION {
            return None;
        }
        let ascent = i32::from(u16_at(&data, HEADER + 4)? as i16);
        let descent = i32::from(u16_at(&data, HEADER + 6)? as i16);
        let count = usize::try_from(u32_at(&data, HEADER + 0xC)?).ok()?;
        Some(Self { info: FontInfo { name: name.to_owned(), ascent, descent, scale: 1 }, count, data })
    }

    /// `character`'s glyph, decoded; `None` where the font hasn't one.
    pub fn glyph(&self, character: char) -> Option<Glyph> {
        let code = usize::from(u16::try_from(u32::from(character)).ok()?);
        let index = usize::try_from(u32_at(&self.data, CHARACTERS + code * 4)?).ok()?;
        // Characters the font lacks share the glyph of character 0.
        if index >= self.count || (code != 0 && Some(index) == self.glyph_index(0)) {
            return None;
        }
        let at = RECORDS + index * 16;
        let field = |offset| u16_at(&self.data, at + offset);
        let (advance, length, width, height) = (field(0)?, field(2)?, usize::from(field(4)?), usize::from(field(6)?));
        let (left, top) = (field(8)? as i16, field(10)? as i16);
        let start = usize::try_from(u32_at(&self.data, at + 12)?).ok()?;
        let rgba = glyph_rgba(self.data.get(start..start.checked_add(usize::from(length))?)?, width, height)?;
        Some(Glyph { advance: i32::from(advance), width, height, origin: [i32::from(left), i32::from(top)], rgba })
    }

    fn glyph_index(&self, code: usize) -> Option<usize> {
        usize::try_from(u32_at(&self.data, CHARACTERS + code * 4)?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;

    #[test]
    fn halo_2s_fonts_read_their_glyphs() {
        let Some(tags) = crate::tag_files::test_kits::kit_root(GameId::Halo2) else { return };
        // The stock kit doesn't ship the folder.
        let Some(root) = tags.parent().filter(|root| kit_file(root, &["h2_fonts"]).is_some()) else {
            eprintln!("skipping: no h2_fonts folder in the Halo 2 kit");
            return;
        };
        let font = FontFile::load(root, 0).expect("font slot 0 loads");
        for digit in '0'..='9' {
            let glyph = font.glyph(digit).expect("every digit has a glyph");
            assert_eq!(glyph.rgba.len(), glyph.width * glyph.height * 4);
            assert!(glyph.rgba.as_chunks::<4>().0.iter().any(|texel| texel[3] > 200), "{digit} has ink");
        }
        assert!(font.glyph('\u{4e00}').is_none(), "a character the font lacks has no glyph");
    }
}
