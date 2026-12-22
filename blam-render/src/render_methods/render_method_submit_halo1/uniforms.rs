//! Byte locations of the uniforms a linked CE object pass writes.

use std::collections::HashMap;

use blam_shade::interface::UniformBlock;
use blam_shade::translate::translate_halo1::REGISTER_ARRAY;

use super::materials::{put, put_register};

macro_rules! draw_uniforms {
    ($($field:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub(super) enum Uniform {
            $($field),+
        }

        impl Uniform {
            const NAMES: &'static [&'static str] = &[$($name),+];

            fn name(self) -> &'static str {
                Self::NAMES[self as usize]
            }
        }
    };
}

draw_uniforms! {
    ViewProjection => "u_view_projection",
    DepthFixup => "u_depth_fixup",
    Object => "u_object",
    Animated => "u_animated",
    Bones => "u_bones",
    Eye => "u_eye",
    ViewSize => "u_view_size",
    ViewRight => "u_view_right",
    ViewUp => "u_view_up",
    ViewBack => "u_view_back",
    ReflectionScale => "u_reflection_scale",
    LightDirect => "u_light_direct",
    LightIndirect => "u_light_indirect",
    Point => "u_ce_point",
    TextureRows => "u_texture_rows",
    TintFacing => "u_tint_facing",
    TintGlancing => "u_tint_glancing",
    GelRows => "u_gel_rows",
    ZWriteOut => "zwriteout",
}

#[derive(Clone, Copy)]
struct Slot {
    offset: u32,
    stride: u32,
    count: u32,
}

impl From<&blam_shade::interface::UniformMember> for Slot {
    fn from(member: &blam_shade::interface::UniformMember) -> Self {
        Self { offset: member.offset, stride: member.stride, count: member.count.max(1) }
    }
}

impl Slot {
    fn find(block: &UniformBlock, name: &str) -> Option<Self> {
        block.members.iter().find(|member| member.name == name).map(Self::from)
    }

    fn write(self, bytes: &mut [u8], element: u32, values: &[f32]) {
        if element < self.count {
            let at = (self.offset + element * self.stride) as usize;
            write_floats(bytes, at, values);
        }
    }

    fn write_rows(self, bytes: &mut [u8], rows: &[[f32; 4]]) {
        let rows = &rows[..rows.len().min(self.count as usize)];
        if self.stride == 16 {
            write_floats(bytes, self.offset as usize, rows.as_flattened());
        } else {
            for (index, row) in rows.iter().enumerate() {
                self.write(bytes, index as u32, row);
            }
        }
    }
}

fn write_floats(bytes: &mut [u8], at: usize, values: &[f32]) {
    #[cfg(target_endian = "little")]
    if let Some(target) = bytes.get_mut(at..at + std::mem::size_of_val(values)) {
        target.copy_from_slice(bytemuck::cast_slice(values));
        return;
    }
    for (index, value) in values.iter().enumerate() {
        if let Some(target) = bytes.get_mut(at + 4 * index..at + 4 * index + 4) {
            target.copy_from_slice(&value.to_le_bytes());
        }
    }
}

pub(super) struct DrawBlockLayout {
    uniforms: [Option<Slot>; Uniform::NAMES.len()],
    registers: HashMap<u32, Slot>,
    register_array: Option<Slot>,
}

impl DrawBlockLayout {
    pub(super) fn new(block: &UniformBlock) -> Self {
        let mut registers = HashMap::new();
        for member in &block.members {
            if let Some(register) = member.name.strip_prefix('c').and_then(|suffix| suffix.parse::<u32>().ok())
                && member.name == format!("c{register}")
            {
                registers.entry(register).or_insert_with(|| Slot::from(member));
            }
        }
        Self {
            uniforms: std::array::from_fn(|index| Slot::find(block, Uniform::NAMES[index])),
            registers,
            register_array: Slot::find(block, REGISTER_ARRAY),
        }
    }
}

/// Both writers apply the same values in the same order; the profiling
/// control selects the original name lookups instead of the resolved slots.
pub(super) struct DrawBlock<'a> {
    pub(super) bytes: Vec<u8>,
    block: &'a UniformBlock,
    layout: Option<&'a DrawBlockLayout>,
}

impl<'a> DrawBlock<'a> {
    pub(super) fn new(block: &'a UniformBlock, layout: Option<&'a DrawBlockLayout>) -> Self {
        Self { bytes: vec![0; block.size as usize], block, layout }
    }

    pub(super) fn put(&mut self, uniform: Uniform, element: u32, values: &[f32]) {
        if let Some(layout) = self.layout {
            if let Some(slot) = layout.uniforms[uniform as usize] {
                slot.write(&mut self.bytes, element, values);
            }
        } else {
            put(&mut self.bytes, self.block, uniform.name(), element, values);
        }
    }

    pub(super) fn rows(&mut self, uniform: Uniform, rows: &[[f32; 4]]) {
        if let Some(layout) = self.layout {
            if let Some(slot) = layout.uniforms[uniform as usize] {
                slot.write_rows(&mut self.bytes, rows);
            }
        } else {
            for (index, row) in rows.iter().enumerate() {
                put(&mut self.bytes, self.block, uniform.name(), index as u32, row);
            }
        }
    }

    pub(super) fn register(&mut self, register: u32, value: [f32; 4]) {
        if let Some(layout) = self.layout {
            if let Some(slot) = layout.registers.get(&register) {
                slot.write(&mut self.bytes, 0, &value);
            } else if let Some(slot) = layout.register_array {
                slot.write(&mut self.bytes, register, &value);
            }
        } else {
            put_register(&mut self.bytes, self.block, register, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::interface::{UniformMember, ValueType};

    #[test]
    fn ce_resolved_uniform_slots_preserve_padding_and_register_precedence() {
        let member = |name: &str, offset, stride, count| UniformMember {
            name: name.to_owned(),
            ty: ValueType::Vec4,
            offset,
            stride,
            count,
        };
        let block = UniformBlock {
            size: 164,
            members: vec![
                member("u_object", 0, 32, 2),
                member("u_bones", 64, 16, 2),
                member(REGISTER_ARRAY, 96, 16, 4),
                member("c1", 160, 0, 1),
                member("c02", 48, 0, 1),
            ],
        };
        let layout = DrawBlockLayout::new(&block);
        let write = |layout| {
            let mut writer = DrawBlock::new(&block, layout);
            let rows = [[-0.0, 1.0, f32::from_bits(0x7fc0_0001), 2.0]; 3];
            writer.rows(Uniform::Object, &rows);
            writer.rows(Uniform::Bones, &rows);
            writer.put(Uniform::TextureRows, 0, &[1.0]);
            writer.register(1, [3.0; 4]);
            writer.register(2, [4.0; 4]);
            writer.register(4, [5.0; 4]);
            writer.bytes
        };
        let prepared = write(Some(&layout));
        assert_eq!(prepared, write(None));
        assert_eq!(&prepared[16..32], &[0; 16]);
        assert_eq!(&prepared[48..64], &[0; 16]);
        assert_eq!(&prepared[112..128], &[0; 16]);
        assert_eq!(&prepared[128..132], &4.0f32.to_le_bytes());
        assert_eq!(&prepared[160..164], &3.0f32.to_le_bytes());
    }
}
