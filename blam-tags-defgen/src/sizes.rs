//! The in-memory size of each field type, so a field's offset in its struct
//! can be computed and compared with Bungie's declarations.
//!
//! Checked by summing every struct of every game against the size the
//! definitions declare ([`check_struct_sizes`]).

use std::collections::HashMap;

use crate::definitions::{Field, Group, Struct};

/// Size of a field kind that doesn't depend on its definition, or `None`
/// for those that do (struct, array, pad, skip).
fn fixed_size(kind: &str) -> Option<u32> {
    Some(match kind {
        "explanation" | "custom" | "terminator" | "useless_pad" => 0,
        "char_integer" | "byte_integer" | "char_enum" | "byte_flags" | "char_block_index" | "byte_block_flags" => 1,
        "short_integer" | "word_integer" | "short_enum" | "word_flags" | "short_block_index"
        | "custom_short_block_index" | "word_block_flags" => 2,
        "real" | "angle" | "real_fraction" | "real_slider" | "long_integer" | "dword_integer" | "long_enum"
        | "long_flags" | "long_block_index" | "custom_long_block_index" | "long_block_flags" | "string_id"
        | "old_string_id" | "rgb_color" | "argb_color" | "short_bounds" | "point_2d" | "tag" | "pointer"
        | "non_cache_runtime_value" => 4,
        "int64_integer" | "qword_integer" | "real_point_2d" | "real_vector_2d" | "real_euler_angles_2d"
        | "real_bounds" | "angle_bounds" | "fraction_bounds" | "rectangle_2d" | "tag_resource" => 8,
        "real_point_3d" | "real_vector_3d" | "real_euler_angles_3d" | "real_plane_2d" | "real_rgb_color"
        | "real_hsv_color" | "block" | "tag_interop" => 12,
        "real_quaternion" | "real_plane_3d" | "real_argb_color" | "real_ahsv_color" | "tag_reference" => 16,
        "data" => 20,
        "string" => 32,
        "vertex_buffer" => 32,
        "long_string" => 256,
        _ => return None,
    })
}

/// Computes and caches struct sizes for one group.
pub struct Sizes<'a> {
    group: &'a Group,
    memo: HashMap<String, u32>,
}

impl<'a> Sizes<'a> {
    pub fn new(group: &'a Group) -> Self {
        Sizes { group, memo: HashMap::new() }
    }

    /// The size of a field, or `None` for a kind this table doesn't know.
    pub fn field(&mut self, field: &Field) -> Option<u32> {
        if let Some(size) = fixed_size(&field.kind) {
            return Some(size);
        }
        match field.kind.as_str() {
            "pad" | "skip" => field.definition.as_u64().map(|n| n as u32),
            "struct" => {
                let name = field.target()?.to_owned();
                self.structure(&name)
            }
            "array" => {
                let array = self.group.arrays.get(field.target()?)?.clone();
                Some(array.count * self.structure(&array.structure)?)
            }
            _ => None,
        }
    }

    /// The summed size of a struct's fields.
    pub fn structure(&mut self, name: &str) -> Option<u32> {
        if let Some(size) = self.memo.get(name) {
            return Some(*size);
        }
        let s: &Struct = self.group.structs.get(name)?;
        // Guard against a struct that reaches itself.
        self.memo.insert(name.to_owned(), s.size);
        let mut total = 0;
        for field in &s.fields {
            total += self.field(field)?;
        }
        self.memo.insert(name.to_owned(), total);
        Some(total)
    }

    /// Each field's offset in its struct, with its size; `None` where the
    /// size isn't known (the rest of the struct then has no offsets).
    pub fn offsets(&mut self, s: &Struct) -> Vec<Option<(u32, u32)>> {
        let mut offset = Some(0u32);
        s.fields
            .iter()
            .map(|field| {
                let size = self.field(field);
                let at = offset.zip(size);
                offset = offset.zip(size).map(|(o, n)| o + n);
                at
            })
            .collect()
    }
}

/// How many structs of a group match their declared size, and the names of
/// those that don't.
pub fn check_struct_sizes(group: &Group) -> (usize, Vec<String>) {
    let mut sizes = Sizes::new(group);
    let mut ok = 0;
    let mut wrong = Vec::new();
    for (name, s) in &group.structs {
        if sizes.structure(name) == Some(s.size) {
            ok += 1;
        } else {
            wrong.push(name.clone());
        }
    }
    wrong.sort();
    (ok, wrong)
}
