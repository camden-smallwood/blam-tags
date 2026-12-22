use super::{H4Material, H4ObjectValues, LOD_BIAS_SUFFIX, LazyGlobals, UniformBlock, UniformReads, View};
use std::sync::{Mutex, PoisonError};

/// One packed base per entry and vertex kind. The material, shader layout,
/// draw phase and LOD biases belong to the entry; the remaining inputs are
/// the exact clock, view matrices and resolved fog flag. Level-provider
/// answers and node placement always come from the current draw.
pub(super) struct PackedLevelUniforms {
    nodes: Vec<usize>,
    globals: Vec<(usize, usize)>,
    base: Mutex<Option<PackedBase>>,
}

struct PackedBase {
    view: View,
    time_bits: u32,
    fogged: bool,
    bytes: Vec<u8>,
}

impl PackedBase {
    fn matches(&self, reads: &UniformReads, view: &View, time: f32, fogged: bool) -> bool {
        if self.time_bits != time.to_bits() || self.fogged != fogged {
            return false;
        }
        // Bitwise comparisons matter for signed zeros and NaNs in values
        // submitted directly or used in matrix arithmetic.
        (!(reads.projection || reads.camera_to_world)
            || bytemuck::bytes_of(&self.view.view) == bytemuck::bytes_of(&view.view))
            && (!reads.projection || bytemuck::bytes_of(&self.view.projection) == bytemuck::bytes_of(&view.projection))
            && (!reads.camera_to_world || bytemuck::bytes_of(&self.view.forward) == bytemuck::bytes_of(&view.forward)
                && bytemuck::bytes_of(&self.view.position) == bytemuck::bytes_of(&view.position))
    }
}

impl PackedLevelUniforms {
    pub(super) fn new(block: &UniformBlock) -> Option<Self> {
        let mut nodes = Vec::new();
        let mut globals = Vec::new();
        for (index, member) in block.members.iter().enumerate() {
            // Shader blocks list their std140 members in offset order. A
            // global may replace only part of a baked array, or have a type
            // the writer ignores. The entire member must start at zero.
            let end = block.members.get(index + 1).map_or(block.size, |next| next.offset);
            if end <= member.offset || end > block.size || member.count == 0 {
                return None;
            }
            match member.name.as_str() {
                "vs_model_skinning_matrices" => nodes.push(index),
                "vs_view_view_projection_matrix" | "vs_view_camera_to_world_matrix"
                | "ps_camera_to_world_matrix" | "ps_worldspace_normal_axis" | "vs_time" | "ps_time" => {}
                name if name.ends_with(LOD_BIAS_SUFFIX) => {}
                _ => globals.push((index, end as usize)),
            }
        }
        Some(Self { nodes, globals, base: Mutex::new(None) })
    }

    pub(super) fn base_bytes(&self, reads: &UniformReads, view: &View, time: f32, fogged: bool, pack: impl FnOnce() -> Vec<u8>) -> Vec<u8> {
        let mut held = self.base.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(base) = held.as_ref().filter(|base| base.matches(reads, view, time, fogged)) {
            return base.bytes.clone();
        }
        let bytes = pack();
        *held = Some(PackedBase { view: *view, time_bits: time.to_bits(), fogged, bytes: bytes.clone() });
        bytes
    }

    pub(super) fn apply_draw_values(&self, bytes: &mut [u8], block: &UniformBlock, values: &H4ObjectValues, map: Option<&[usize]>, lazy: &LazyGlobals<'_>) {
        for &index in &self.nodes {
            H4Material::write_node_member(bytes, &block.members[index], values, map);
        }
        for &(index, end) in &self.globals {
            let member = &block.members[index];
            if let Some(value) = lazy.get(&member.name) {
                bytes[member.offset as usize..end].fill(0);
                H4Material::write_uniform_value(bytes, member, value);
            }
        }
    }
}
