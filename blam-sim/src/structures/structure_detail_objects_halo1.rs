//! Halo CE detail objects baked into a structure BSP: cells of 8 world
//! units, each holding up to 32 layers of instances (one per scenario
//! `detail object collection palette` entry). Package CE-E (no Ares
//! counterpart: Halo CE's `detail_objects.c`).
//!
//! Storage is `sbsp.detail objects[0]` (2-ce §4.1): `cells`, `instances`,
//! `counts`, `z reference vectors`. The decode is 2-ce §4.2 (MCC
//! `detail_object_build_vertices` `0x844470` and its z-reference lookup
//! `0x8916D0`). The load postprocess (3-ce §F.1.2 step 3, MCC `0x8906F0`)
//! empties the data unless the scenario's palette is non-empty and cells,
//! instances and counts all are.

use blam_tags::TagStruct;

/// One baked detail object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailObjectInstance {
    pub position: [f32; 3],
    /// The scenario `detail object collection palette` index (the cell's
    /// layer bit).
    pub layer: u8,
    /// The instance's `data` byte: `data >> 4` picks the type (modulo the
    /// collection's type count), `data & 15` the frame within the type's
    /// sequence.
    pub data: u8,
    /// `color`, r5g6b5 expanded to 8 bits by bit replication.
    pub color: [u8; 3],
    /// The cell, `(x, y, z)` in 8-unit steps.
    pub cell: [i16; 3],
}

impl DetailObjectInstance {
    /// The collection type, given the collection's type count
    /// (`(data >> 4) % count`).
    pub fn type_index(&self, type_count: usize) -> Option<usize> {
        (type_count > 0).then(|| usize::from(self.data >> 4) % type_count)
    }

    /// The frame index within the sprite plate, given the type's first frame
    /// and frame count (`first + (data & 15) % count`).
    pub fn frame(&self, first_frame: usize, frame_count: usize) -> usize {
        first_frame + usize::from(self.data & 15).checked_rem(frame_count).unwrap_or(0)
    }
}

/// A BSP's detail objects.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DetailObjects {
    pub instances: Vec<DetailObjectInstance>,
    pub cells: usize,
    /// The block held data the postprocess refused (an empty scenario
    /// palette, or one of cells, instances, counts empty).
    pub refused: bool,
    /// Layer runs that point past the instances, counts or z references.
    pub bad_runs: usize,
}

/// r5g6b5 to 8-bit channels with bit replication.
pub fn r5g6b5_to_rgb8(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 0x1F) as u8;
    let g = ((c >> 5) & 0x3F) as u8;
    let b = (c & 0x1F) as u8;
    [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)]
}

#[derive(Debug, Clone, Copy)]
struct Cell {
    xyz: [i16; 3],
    offset_z: i16,
    layers: u32,
    start: i64,
    count_index: i64,
}

/// The detail objects of a BSP's root, decoded. `palette_len` is the
/// scenario's `detail object collection palette` count.
pub fn structure_detail_objects_read(root: &TagStruct<'_>, palette_len: usize) -> DetailObjects {
    let Some(element) = root.field("detail objects").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { return DetailObjects::default() };
    let block = |name: &str| element.field(name).and_then(|f| f.as_block());
    let int = |s: &TagStruct<'_>, name: &str| s.read_int_any(name).unwrap_or(0);
    let cells: Vec<Cell> = block("cells")
        .map(|b| {
            b.iter()
                .map(|c| Cell {
                    xyz: [int(&c, "cell x") as i16, int(&c, "cell y") as i16, int(&c, "cell z") as i16],
                    offset_z: int(&c, "offset z") as i16,
                    layers: int(&c, "valid layers flags") as u32,
                    start: int(&c, "start index") as i64,
                    count_index: int(&c, "count index") as i64,
                })
                .collect()
        })
        .unwrap_or_default();
    let raw: Vec<([u8; 3], u8, u16)> = block("instances")
        .map(|b| {
            b.iter()
                .map(|i| {
                    let byte = |name: &str| (int(&i, name) & 0xFF) as u8;
                    ([byte("position x"), byte("position y"), byte("position z")], byte("data"), (int(&i, "color") & 0xFFFF) as u16)
                })
                .collect()
        })
        .unwrap_or_default();
    let counts: Vec<u16> = block("counts").map(|b| b.iter().map(|c| (int(&c, "count") & 0xFFFF) as u16).collect()).unwrap_or_default();
    let zref: Vec<[f32; 4]> = block("z reference vectors")
        .map(|b| {
            b.iter()
                .map(|z| {
                    let r = |name: &str| z.read_real(name).unwrap_or(0.0);
                    [r("z reference i"), r("z reference j"), r("z reference k"), r("z reference l")]
                })
                .collect()
        })
        .unwrap_or_default();

    let any = !cells.is_empty() || !raw.is_empty() || !counts.is_empty();
    if palette_len == 0 || cells.is_empty() || raw.is_empty() || counts.is_empty() {
        return DetailObjects { refused: any, ..DetailObjects::default() };
    }
    let mut out = DetailObjects { cells: cells.len(), ..DetailObjects::default() };
    for c in &cells {
        let cell_z = f32::from(c.xyz[2]) + f32::from(c.offset_z) / 255.0;
        let mut first = c.start;
        for (k, layer) in (0..32u8).filter(|&i| c.layers & (1 << i) != 0).enumerate() {
            let at = c.count_index + k as i64;
            let Some(&count) = usize::try_from(at).ok().and_then(|a| counts.get(a)) else {
                out.bad_runs += 1;
                continue;
            };
            let z = usize::try_from(at).ok().and_then(|a| zref.get(a)).copied().unwrap_or_default();
            let run = usize::try_from(first).ok().and_then(|f| raw.get(f..f + usize::from(count)));
            first += i64::from(count);
            let Some(run) = run else {
                out.bad_runs += 1;
                continue;
            };
            for &(p, data, color) in run {
                let f = p.map(|v| f32::from(v) / 255.0);
                out.instances.push(DetailObjectInstance {
                    position: [
                        8.0 * f32::from(c.xyz[0]) + 8.0 * f[0],
                        8.0 * f32::from(c.xyz[1]) + 8.0 * f[1],
                        8.0 * cell_z + 8.0 * (z[3] + z[0] * f[0] + z[1] * f[1] + z[2] * f[2]),
                    ],
                    layer,
                    data,
                    color: r5g6b5_to_rgb8(color),
                    cell: c.xyz,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r5g6b5_replicates_its_high_bits() {
        assert_eq!(r5g6b5_to_rgb8(0xFFFF), [255, 255, 255]);
        assert_eq!(r5g6b5_to_rgb8(0x0000), [0, 0, 0]);
        // Pure red 0b11111 → 255, green 0b100000 → 130.
        assert_eq!(r5g6b5_to_rgb8(0xF800 | (0x20 << 5)), [255, 130, 0]);
    }

    #[test]
    fn type_and_frame_wrap() {
        let i = DetailObjectInstance { position: [0.0; 3], layer: 0, data: 0x53, color: [0; 3], cell: [0; 3] };
        assert_eq!(i.type_index(3), Some(2));
        assert_eq!(i.type_index(0), None);
        assert_eq!(i.frame(10, 2), 11);
        assert_eq!(i.frame(10, 0), 10);
    }
}
