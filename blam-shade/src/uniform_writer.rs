//! Values into a uniform block, std140: the one place that knows how a member
//! takes a value of another kind than its own.

use crate::interface::{UniformBlock, UniformMember, ValueType};

/// What a caller has for a member.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UniformValue<'a> {
    Float(f32),
    Vec4([f32; 4]),
    /// One row an array element, or one a column of a matrix member.
    Rows(&'a [[f32; 4]]),
    Int(i32),
    Bool(bool),
    /// Column major. Written to `Mat4`, `Mat4x3` and `Mat3` members with 16
    /// bytes a column.
    Matrix(&'a [f32; 16]),
}

/// Writes one block's bytes. Members are written at their own offsets, so a
/// draw's inner loop holds the members it writes and looks up nothing.
pub struct UniformWriter<'a> {
    members: &'a [UniformMember],
    bytes: &'a mut [u8],
}

/// What a member's lanes hold.
#[derive(Clone, Copy, PartialEq)]
enum Lane {
    Float,
    Int,
    UInt,
}

/// A type as columns of 16 bytes: how many, lanes in each, and their kind.
fn shape(ty: ValueType) -> (usize, usize, Lane) {
    match ty {
        ValueType::Float => (1, 1, Lane::Float),
        ValueType::Vec2 => (1, 2, Lane::Float),
        ValueType::Vec3 => (1, 3, Lane::Float),
        ValueType::Vec4 => (1, 4, Lane::Float),
        ValueType::Int => (1, 1, Lane::Int),
        ValueType::IVec2 => (1, 2, Lane::Int),
        ValueType::IVec3 => (1, 3, Lane::Int),
        ValueType::IVec4 => (1, 4, Lane::Int),
        ValueType::UInt => (1, 1, Lane::UInt),
        ValueType::UVec2 => (1, 2, Lane::UInt),
        ValueType::UVec3 => (1, 3, Lane::UInt),
        ValueType::UVec4 => (1, 4, Lane::UInt),
        ValueType::Mat3 => (3, 3, Lane::Float),
        ValueType::Mat4 => (4, 4, Lane::Float),
        ValueType::Mat4x3 => (4, 3, Lane::Float),
    }
}

impl<'a> UniformWriter<'a> {
    /// `out` is exactly `block.size` long and is cleared to 0 first: a member
    /// nobody writes reads 0.
    pub fn new(block: &'a UniformBlock, out: &'a mut [u8]) -> Self {
        debug_assert!(out.len() >= block.size as usize, "{} bytes for a block of {}", out.len(), block.size);
        out.fill(0);
        Self::over(block, out)
    }

    /// Over bytes that already hold the block: a member nobody writes keeps its
    /// value.
    pub fn over(block: &'a UniformBlock, out: &'a mut [u8]) -> Self {
        Self { members: &block.members, bytes: out }
    }

    /// `value` as `member` takes it:
    /// - too many rows are cut, missing rows stay 0; array elements have
    ///   `stride` (16 for scalars too), and what lies past the block is left
    ///   out;
    /// - a float on an `int` or `uint` member is cut toward 0;
    /// - an int or a bool on a float member writes 0. The engine uploads the
    ///   integer's bits (Halo 3 Sapien `0x14081E420` for the pixel stage,
    ///   `0x14081E6A0` for the vertex stage; ODST `0x1408A7CD0` and
    ///   `0x1408A7F50`), and the bits of a small integer read as a float are
    ///   0 for every use a shader makes of them;
    /// - a bool on an `int` or `uint` member writes 0 or 1;
    /// - a matrix on a member that is none writes nothing.
    pub fn write(&mut self, member: &UniformMember, value: UniformValue<'_>) {
        match value {
            UniformValue::Float(value) => self.floats(member, 0, &[value]),
            UniformValue::Vec4(row) => self.floats(member, 0, &row),
            UniformValue::Rows(rows) => self.rows(member, rows),
            UniformValue::Int(value) => self.integer(member, value),
            UniformValue::Bool(value) => self.integer(member, i32::from(value)),
            UniformValue::Matrix(matrix) => {
                if matches!(member.ty, ValueType::Mat3 | ValueType::Mat4 | ValueType::Mat4x3) {
                    let (columns, ..) = shape(member.ty);
                    for (index, column) in matrix.as_chunks::<4>().0.iter().take(columns).enumerate() {
                        self.floats(member, index, column);
                    }
                }
            }
        }
    }

    /// False if the block has no such member. For hand-written code and tests,
    /// not for a draw's inner loop.
    pub fn write_named(&mut self, name: &str, value: UniformValue<'_>) -> bool {
        let members = self.members;
        let Some(member) = members.iter().find(|member| member.name == name) else { return false };
        self.write(member, value);
        true
    }

    /// Register `cN` of a DX9 bank: the member `cN`, else row N of the array
    /// member `bank`. Halo CE's pixel shaders and Halo 2's declare the
    /// registers they read one by one; an effect that indexes its registers
    /// has them as one array.
    pub fn write_register(&mut self, bank: &str, register: u32, value: [f32; 4]) {
        let members = self.members;
        let of_its_own = |member: &&UniformMember| member.name.strip_prefix('c').and_then(|digits| digits.parse::<u32>().ok()) == Some(register);
        if let Some(member) = members.iter().find(of_its_own) {
            self.floats(member, 0, &value);
        } else if let Some(member) = members.iter().find(|member| member.name == bank) {
            self.floats(member, register as usize, &value);
        }
    }

    fn rows(&mut self, member: &UniformMember, rows: &[[f32; 4]]) {
        // A pose or a register bank as one copy.
        let rows_wanted = rows.len().min(member.count.max(1) as usize);
        if member.ty == ValueType::Vec4 && (member.stride == 16 || rows_wanted <= 1) {
            let source: &[u8] = bytemuck::cast_slice(&rows[..rows_wanted]);
            let at = member.offset as usize;
            if let Some(target) = self.bytes.get_mut(at..at + source.len()) {
                target.copy_from_slice(source);
                return;
            }
        }
        for (index, row) in rows.iter().enumerate().take(member.count.max(1) as usize * shape(member.ty).0) {
            self.floats(member, index, row);
        }
    }

    /// `row` into column `index` of `member`, counted through its elements.
    fn floats(&mut self, member: &UniformMember, index: usize, row: &[f32]) {
        let (_, lanes, kind) = shape(member.ty);
        for (lane, value) in row.iter().take(lanes).enumerate() {
            let bytes = match kind {
                Lane::Float => value.to_ne_bytes(),
                Lane::Int => (*value as i32).to_ne_bytes(),
                // Through a wider integer: a negative value keeps its bits.
                Lane::UInt => (*value as i64 as u32).to_ne_bytes(),
            };
            self.put(member, index, lane, bytes);
        }
    }

    fn integer(&mut self, member: &UniformMember, value: i32) {
        let (columns, lanes, kind) = shape(member.ty);
        match kind {
            Lane::Int | Lane::UInt => self.put(member, 0, 0, value.to_ne_bytes()),
            Lane::Float => {
                for column in 0..member.count.max(1) as usize * columns {
                    for lane in 0..lanes {
                        self.put(member, column, lane, [0; 4]);
                    }
                }
            }
        }
    }

    fn put(&mut self, member: &UniformMember, index: usize, lane: usize, value: [u8; 4]) {
        let (columns, ..) = shape(member.ty);
        let element = index / columns;
        if element >= member.count.max(1) as usize {
            return;
        }
        let at = member.offset as usize + element * member.stride as usize + index % columns * 16 + lane * 4;
        if let Some(target) = self.bytes.get_mut(at..at + 4) {
            target.copy_from_slice(&value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(name: &str, ty: ValueType, offset: u32, stride: u32, count: u32) -> UniformMember {
        UniformMember { name: name.to_owned(), ty, offset, stride, count }
    }

    /// The block written by `write`, as the lanes of its rows.
    fn written(members: Vec<UniformMember>, size: u32, write: impl Fn(&mut UniformWriter<'_>)) -> Vec<u32> {
        let block = UniformBlock { size, members };
        // What stood there before must not show.
        let mut bytes = vec![0xCD; size as usize];
        write(&mut UniformWriter::new(&block, &mut bytes));
        bytes.as_chunks::<4>().0.iter().map(|lane| u32::from_ne_bytes(*lane)).collect()
    }

    fn floats(lanes: &[u32]) -> Vec<f32> {
        lanes.iter().map(|lane| f32::from_bits(*lane)).collect()
    }

    #[test]
    fn a_vector_takes_its_own_width() {
        let members = vec![member("v", ValueType::Vec3, 0, 0, 1), member("f", ValueType::Float, 12, 0, 1)];
        let lanes = written(members, 16, |writer| {
            assert!(writer.write_named("f", UniformValue::Float(7.0)));
            assert!(writer.write_named("v", UniformValue::Vec4([1.0, 2.0, 3.0, 4.0])));
            assert!(!writer.write_named("w", UniformValue::Float(1.0)));
        });
        assert_eq!(floats(&lanes), [1.0, 2.0, 3.0, 7.0], "the fourth lane is the next member's");
    }

    #[test]
    fn numbers_change_kind_as_the_engine_reads_them() {
        let members = vec![
            member("i", ValueType::Int, 0, 0, 1),
            member("u", ValueType::UInt, 4, 0, 1),
            member("f", ValueType::Float, 8, 0, 1),
            member("b", ValueType::UInt, 12, 0, 1),
        ];
        let lanes = written(members, 16, |writer| {
            writer.write_named("i", UniformValue::Float(-2.9));
            writer.write_named("u", UniformValue::Float(2.9));
            writer.write_named("f", UniformValue::Int(3));
            writer.write_named("b", UniformValue::Bool(true));
        });
        assert_eq!(lanes, [-2_i32 as u32, 2, 0, 1]);
        // An integer takes away what stood on a float member.
        let lanes = written(vec![member("f", ValueType::Vec4, 0, 0, 1)], 16, |writer| {
            writer.write_named("f", UniformValue::Vec4([1.0, 2.0, 3.0, 4.0]));
            writer.write_named("f", UniformValue::Bool(true));
        });
        assert_eq!(lanes, [0; 4]);
    }

    #[test]
    fn integer_vectors_take_every_lane() {
        let lanes = written(vec![member("v", ValueType::IVec3, 0, 0, 1)], 16, |writer| {
            writer.write_named("v", UniformValue::Vec4([1.5, -1.5, 2.0, 9.0]));
        });
        assert_eq!(lanes, [1, -1_i32 as u32, 2, 0]);
    }

    /// Too many rows are cut, missing ones stay 0, and an array of scalars has
    /// a row an element.
    #[test]
    fn rows_go_to_elements() {
        let rows = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0; 4]];
        let lanes = written(vec![member("a", ValueType::Vec4, 16, 16, 2)], 64, |writer| {
            writer.write_named("a", UniformValue::Rows(&rows));
        });
        assert_eq!(floats(&lanes[4..12]), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!((&lanes[..4], &lanes[12..]), (&[0; 4][..], &[0; 4][..]));
        let lanes = written(vec![member("a", ValueType::Vec4, 0, 16, 3)], 48, |writer| {
            writer.write_named("a", UniformValue::Rows(&rows[..1]));
        });
        assert_eq!(lanes[4..], [0; 8]);
        let lanes = written(vec![member("s", ValueType::Float, 0, 16, 3)], 48, |writer| {
            writer.write_named("s", UniformValue::Rows(&rows));
        });
        assert_eq!(floats(&lanes), [1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0]);
    }

    /// Every matrix has 16 bytes a column; a member that is none is left alone.
    #[test]
    fn matrices_go_by_columns() {
        let matrix: [f32; 16] = std::array::from_fn(|lane| lane as f32 + 1.0);
        let whole = written(vec![member("m", ValueType::Mat4, 0, 0, 1)], 64, |writer| {
            writer.write_named("m", UniformValue::Matrix(&matrix));
        });
        assert_eq!(floats(&whole), matrix);
        let narrow = written(vec![member("m", ValueType::Mat4x3, 0, 0, 1)], 64, |writer| {
            writer.write_named("m", UniformValue::Matrix(&matrix));
        });
        assert_eq!(floats(&narrow), [1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 7.0, 0.0, 9.0, 10.0, 11.0, 0.0, 13.0, 14.0, 15.0, 0.0]);
        let small = written(vec![member("m", ValueType::Mat3, 0, 0, 1)], 48, |writer| {
            writer.write_named("m", UniformValue::Rows(&[[1.0; 4], [2.0; 4], [3.0; 4], [4.0; 4]]));
        });
        assert_eq!(floats(&small), [1.0, 1.0, 1.0, 0.0, 2.0, 2.0, 2.0, 0.0, 3.0, 3.0, 3.0, 0.0]);
        let other = written(vec![member("v", ValueType::Vec4, 0, 0, 1)], 16, |writer| {
            writer.write_named("v", UniformValue::Matrix(&matrix));
        });
        assert_eq!(other, [0; 4]);
    }

    /// A register's own member wins over the bank.
    #[test]
    fn registers_have_a_member_or_a_row() {
        let members = vec![member("c5", ValueType::Vec4, 0, 0, 1), member("bank", ValueType::Vec4, 16, 16, 8)];
        let lanes = written(members, 144, |writer| {
            writer.write_register("bank", 5, [1.0; 4]);
            writer.write_register("bank", 2, [2.0; 4]);
            writer.write_register("bank", 40, [3.0; 4]);
        });
        let lanes = floats(&lanes);
        assert_eq!((lanes[0], lanes[4 + 2 * 4], lanes[4 + 5 * 4]), (1.0, 2.0, 0.0));
        assert!(!lanes.contains(&3.0), "a register past the bank is dropped");
    }
}
