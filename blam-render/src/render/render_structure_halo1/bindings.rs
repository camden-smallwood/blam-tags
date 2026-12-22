//! Linked register locations and material layer selection for CE structure.

use blam_shade::interface::{UniformBlock, UniformMember};
use blam_shade::translate::translate_halo1::REGISTER_ARRAY;

use super::{
    DIFFUSE, EntryName, FOG, FOG_REGISTERS, Halo1ViewFog, LIGHTMAP, MIRROR,
    MIRROR_GLASS, REFLECTION, REFLECTION_MASK, TEXSCALE, VIEWPROJ, View, fog_rows, put_component,
    put_register, put_vertex_rows, view_rows,
};

pub(super) struct LayerSlots([Option<usize>; 7]);

impl LayerSlots {
    fn layer(entry: EntryName) -> Option<usize> {
        Some(match entry {
            LIGHTMAP => 0,
            DIFFUSE => 1,
            FOG => 2,
            REFLECTION_MASK => 3,
            REFLECTION => 4,
            MIRROR => 5,
            MIRROR_GLASS => 6,
            _ => return None,
        })
    }

    pub(super) fn new(entries: impl IntoIterator<Item = EntryName>) -> Self {
        let mut slots = [None; 7];
        for (index, entry) in entries.into_iter().enumerate() {
            let layer = Self::layer(entry).expect("CE structure pass has a layer slot");
            slots[layer].get_or_insert(index);
        }
        Self(slots)
    }

    pub(super) fn index(&self, entry: EntryName) -> Option<usize> {
        self.0[Self::layer(entry)?]
    }
}

const EYE_FORWARD: &str = "c_eye_forward";
const GLOW: [&str; 3] = ["c_plasma_animation", "c_primary_color", "c_secondary_color"];

/// Patches to the static material block. The recipes live on the linked
/// shader pair, so each material using it can write directly to the same
/// locations, independent of the material's maps and animation values.
pub(super) struct DrawLayout {
    view: VertexRows<6>,
    fog: VertexRows<4>,
    fog_pixels: [Option<usize>; 4],
    eye_forward: Option<usize>,
    uv: [Option<usize>; 2],
    glow: [Option<usize>; 3],
}

impl DrawLayout {
    pub(super) fn new(block: &UniformBlock, register: impl Fn(&str) -> Option<u32>) -> Self {
        let member = |name: &str| block.members.iter().find(|member| member.name == name);
        let vertex = member("c");
        let pixel_array = member(REGISTER_ARRAY);
        let pixel = |index: u32| {
            // `put_register` prefers the individually named pixel constant.
            element(member(&format!("c{index}")), 0).or_else(|| element(pixel_array, index))
        };
        let named = |name: &str| register(name).and_then(pixel);
        Self {
            view: VertexRows::new(vertex, VIEWPROJ),
            fog: VertexRows::new(vertex, FOG_REGISTERS),
            fog_pixels: [0, 1, 2, 3].map(pixel),
            eye_forward: named(EYE_FORWARD),
            uv: [TEXSCALE + 1, TEXSCALE + 2].map(|index| {
                // Unlike a full row, `put_component` requires a nonzero count.
                element(vertex.filter(|m| index < m.count), index).map(|offset| offset + 12)
            }),
            glow: GLOW.map(named),
        }
    }
}

fn element(member: Option<&UniformMember>, index: u32) -> Option<usize> {
    let member = member?;
    (index < member.count.max(1)).then(|| (member.offset + index * member.stride) as usize)
}

struct VertexRows<const N: usize> {
    offsets: [Option<usize>; N],
    packed: Option<usize>,
}

impl<const N: usize> VertexRows<N> {
    fn new(member: Option<&UniformMember>, first: u32) -> Self {
        let offsets = std::array::from_fn(|i| element(member, first + i as u32));
        let packed = element(member.filter(|m| m.stride == 16 && first + N as u32 <= m.count), first);
        Self { offsets, packed }
    }

    fn write(&self, bytes: &mut [u8], rows: [[f32; 4]; N]) {
        if cfg!(target_endian = "little")
            && let Some(at) = self.packed
            && let Some(target) = bytes.get_mut(at..at + N * 16)
        {
            target.copy_from_slice(bytemuck::cast_slice(&rows));
            return;
        }
        write_rows(bytes, self.offsets, rows);
    }
}

fn write_rows<const N: usize>(bytes: &mut [u8], offsets: [Option<usize>; N], rows: [[f32; 4]; N]) {
    for (offset, row) in offsets.into_iter().zip(rows) {
        write(bytes, offset, &row);
    }
}

fn write(bytes: &mut [u8], offset: Option<usize>, values: &[f32]) {
    if let Some(offset) = offset {
        for (i, value) in values.iter().enumerate() {
            let at = offset + 4 * i;
            if let Some(target) = bytes.get_mut(at..at + 4) {
                target.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
}

pub(super) struct DrawBlock<'a> {
    bytes: &'a mut [u8],
    layout: Option<&'a DrawLayout>,
    block: &'a UniformBlock,
    register: &'a dyn Fn(&str) -> Option<u32>,
}

impl<'a> DrawBlock<'a> {
    pub(super) fn new(
        bytes: &'a mut [u8], block: &'a UniformBlock, layout: Option<&'a DrawLayout>,
        register: &'a dyn Fn(&str) -> Option<u32>,
    ) -> Self {
        Self { bytes, layout, block, register }
    }

    pub(super) fn view(&mut self, view: &View) {
        let rows = view_rows(view);
        match self.layout {
            Some(layout) => layout.view.write(self.bytes, rows),
            None => put_vertex_rows(self.bytes, self.block, VIEWPROJ, &rows),
        }
    }

    pub(super) fn fog(&mut self, fog: &Halo1ViewFog) {
        let rows = fog_rows(fog);
        match self.layout {
            Some(layout) => layout.fog.write(self.bytes, rows),
            None => put_vertex_rows(self.bytes, self.block, FOG_REGISTERS, &rows),
        }
    }

    pub(super) fn fog_pixels(&mut self, rows: [[f32; 4]; 4]) {
        if let Some(layout) = self.layout {
            write_rows(self.bytes, layout.fog_pixels, rows);
        } else {
            for (index, row) in rows.into_iter().enumerate() {
                put_register(self.bytes, self.block, index as u32, row);
            }
        }
    }

    pub(super) fn eye_forward(&mut self, row: [f32; 4]) {
        if let Some(layout) = self.layout {
            write(self.bytes, layout.eye_forward, &row);
        } else if let Some(index) = (self.register)(EYE_FORWARD) {
            put_register(self.bytes, self.block, index, row);
        }
    }

    pub(super) fn uv(&mut self, values: [f32; 2]) {
        if let Some(layout) = self.layout {
            for (offset, value) in layout.uv.into_iter().zip(values) {
                write(self.bytes, offset, &[value]);
            }
        } else {
            for (i, value) in values.into_iter().enumerate() {
                put_component(self.bytes, self.block, TEXSCALE + 1 + i as u32, 3, value);
            }
        }
    }

    pub(super) fn glow(&mut self, rows: [[f32; 4]; 3]) {
        if let Some(layout) = self.layout {
            write_rows(self.bytes, layout.glow, rows);
        } else {
            for (name, row) in GLOW.into_iter().zip(rows) {
                if let Some(index) = (self.register)(name) {
                    put_register(self.bytes, self.block, index, row);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::interface::ValueType;
    use blam_sim::render::render_fog_halo1::PlanarFogState;

    #[test]
    fn layer_slots_keep_sparse_and_mirror_only_materials_distinct() {
        let layers = LayerSlots::new([LIGHTMAP, DIFFUSE, FOG, MIRROR, REFLECTION, MIRROR]);
        for (index, entry) in [LIGHTMAP, DIFFUSE, FOG, MIRROR, REFLECTION].into_iter().enumerate() {
            assert_eq!(layers.index(entry), Some(index));
        }
        assert_eq!(layers.index(REFLECTION_MASK), None);
        assert_eq!(layers.index(MIRROR_GLASS), None);
        assert_eq!(layers.index(EntryName("ce transparent")), None);

        let glass = LayerSlots::new([MIRROR_GLASS]);
        assert_eq!(glass.index(MIRROR_GLASS), Some(0));
        assert_eq!(glass.index(LIGHTMAP), None);
    }

    #[test]
    fn linked_patches_match_the_named_writer_byte_for_byte() {
        let member = |name: &str, offset, stride, count| UniformMember {
            name: name.to_owned(), ty: ValueType::Vec4, offset, stride, count,
        };
        let register = |name: &str| match name {
            EYE_FORWARD => Some(4),
            "c_plasma_animation" => Some(1),
            "c_primary_color" => Some(5),
            "c_secondary_color" => Some(99),
            _ => None,
        };
        let view = View { position: [1.0, -0.0, 3.0], forward: [0.0, 1.0, 0.0], ..View::default() };
        let fog = Halo1ViewFog {
            eye: view.position, forward: view.forward, z_far: 100.0,
            atmospheric_color: [0.25, 0.5, 0.75], atmospheric_density: 0.5,
            atmospheric_start: 5.0, atmospheric_end: 80.0, atmosphere_dominant: false,
            planar: PlanarFogState {
                mode: 1, plane: [0.0, 0.0, 1.0, 10.0], color: [1.0; 3],
                maximum_density: 0.75, opaque_distance: 60.0, opaque_depth: 25.0,
            },
        };
        for (stride, count) in [(16, 13), (24, 12), (16, 0)] {
            let block = UniformBlock {
                size: 440,
                members: vec![
                    member("c", 16, stride, count),
                    member(REGISTER_ARRAY, 336, 16, 6),
                    member("c1", 320, 0, 0),
                    member("c4", 432, 0, 1),
                ],
            };
            let layout = DrawLayout::new(&block, register);
            let render = |layout| {
                let mut bytes = vec![0xa5; block.size as usize];
                let mut writer = DrawBlock::new(&mut bytes, &block, layout, &register);
                writer.view(&view);
                writer.fog(&fog);
                writer.fog_pixels(fog.structure_fog_pass_constants());
                writer.eye_forward([1.0, 2.0, 3.0, 4.0]);
                writer.uv([-0.0, f32::from_bits(0x7fc0_0001)]);
                writer.glow([[5.0; 4], [6.0; 4], [7.0; 4]]);
                bytes
            };
            let prepared = render(Some(&layout));
            assert_eq!(prepared, render(None));
            assert_eq!(&prepared[0..16], &[0xa5; 16]);
            assert_eq!(&prepared[320..324], &5.0f32.to_le_bytes());
            assert_eq!(&prepared[352..368], &[0xa5; 16]);
            assert_eq!(&prepared[432..436], &1.0f32.to_le_bytes());
            assert_eq!(&prepared[436..440], &2.0f32.to_le_bytes());
        }
    }
}
