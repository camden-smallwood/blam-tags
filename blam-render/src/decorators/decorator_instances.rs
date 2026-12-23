//! The game's 16-byte placement stream, and the separate plant vertices.

use std::ops::Range;

use blam_shade::hlsl::wgpu_layout::attribute_location;
use blam_sim::decorators::decorator_bake::{BspDecoratorSet, instance_transform};
use blam_sim::decorators::decorator_rules::InstanceEncoding;
use blam_tags::render_geometry::{RenderMeshView, VertexRange};

use crate::rasterizer::rasterizer_vertex_definitions::{VertexAttribute, VertexFormat, VertexLayout};

pub(super) const INSTANCE_BYTES: usize = 16;

/// The block-local bounds used by the shader to place one set of plant rows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlacementSpace {
    pub encoding: InstanceEncoding,
    pub min: [f32; 3],
    pub size: [f32; 3],
}

impl PlacementSpace {
    pub(crate) fn transform(self, bytes: &[u8], row: u32) -> Option<[f32; 12]> {
        let placements = bytes.as_chunks::<INSTANCE_BYTES>().0;
        instance_transform(self.encoding, placements.get(row as usize)?, self.min, self.size)
    }
}
/// TEXCOORD7 is unused on all decorator vertex layouts.
pub(super) const STRIP_PLACE: u32 = 14;

fn layout(stride: u32, fields: &[(&str, VertexFormat, u32)]) -> VertexLayout {
    let attributes = fields.iter().filter_map(|&(semantic, format, offset)| {
        attribute_location(semantic).map(|location| VertexAttribute { location, format, offset })
    }).collect();
    VertexLayout { stride, attributes }
}

pub(super) fn mesh_layout(encoding: InstanceEncoding) -> VertexLayout {
    use VertexFormat::*;
    match encoding {
        InstanceEncoding::Halo3 | InstanceEncoding::Odst => layout(32, &[("POSITION0", Float32x3, 0), ("TEXCOORD0", Float32x2, 12), ("NORMAL0", Float32x3, 20)]),
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => layout(40, &[("POSITION0", Float32x4, 0), ("TEXCOORD0", Float32x2, 16), ("NORMAL0", Float32x3, 24), ("TEXCOORD7", Uint32, 36)]),
    }
}

pub(super) fn instance_layout(encoding: InstanceEncoding) -> VertexLayout {
    use VertexFormat::*;
    let fields: &[(&str, VertexFormat, u32)] = match encoding {
        InstanceEncoding::Halo3 => &[("TEXCOORD1", Uint16x4, 0), ("TEXCOORD2", Unorm8x4, 8), ("TEXCOORD3", Unorm8x4, 12)],
        InstanceEncoding::Odst => &[("TEXCOORD1", Uint16x4, 0), ("TEXCOORD2", Snorm8x4, 8), ("TEXCOORD3", Unorm8x4, 12)],
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => &[("POSITION1", Uint32, 0), ("COLOR2", Uint8x4, 4), ("NORMAL1", Snorm8x4, 8), ("COLOR1", Unorm8x4, 12)],
    };
    layout(INSTANCE_BYTES as u32, fields)
}

pub(super) fn write_vertex(bytes: &mut Vec<u8>, encoding: InstanceEncoding, view: RenderMeshView<'_>, index: u32, strip_place: u32) {
    let modern = matches!(encoding, InstanceEncoding::Reach | InstanceEncoding::Halo4);
    let mut write = |number: f32| bytes.extend_from_slice(&number.to_le_bytes());
    view.position(index).into_iter().for_each(&mut write);
    if modern {
        write(1.0);
    }
    view.texcoord(index).into_iter().for_each(&mut write);
    view.normal(index).into_iter().for_each(&mut write);
    if modern {
        bytes.extend_from_slice(&strip_place.to_le_bytes());
    }
}

type BlockRanges = Vec<(u8, Range<u32>)>;

/// The bake sorts H3 and ODST by their mesh number already. Reach and Halo 4
/// need stable runs of each type for their indexed instanced draws. Reorder
/// those records once and move the packed allocation into the shared stream.
pub(super) fn placement_ranges(encoding: InstanceEncoding, baked: &BspDecoratorSet) -> (VertexRange, Vec<BlockRanges>) {
    let sorted = matches!(encoding, InstanceEncoding::Halo3 | InstanceEncoding::Odst);
    let rows = baked.instances.as_chunks::<INSTANCE_BYTES>().0;
    let mut packed = if sorted { Vec::new() } else { Vec::with_capacity(baked.instances.len()) };
    let ranges = baked.blocks.iter().map(|block| {
        let first = block.first as usize;
        let Some(plants) = rows.get(first..first + usize::from(block.count)) else { return Vec::new() };
        if sorted {
            return block.mesh_starts.iter().enumerate().filter_map(|(kind, &start)| {
                let end = block.mesh_starts.get(kind + 1).copied().unwrap_or(block.count);
                let kind = u8::try_from(kind).ok()?;
                (start < end && end <= block.count).then_some((kind, block.first + u32::from(start)..block.first + u32::from(end)))
            }).collect();
        }
        let mut counts = [0u16; 256];
        for plant in plants {
            counts[usize::from(plant[7])] += 1;
        }
        let mut next = packed.len() / INSTANCE_BYTES;
        let mut starts = [0; 256];
        let mut ranges = Vec::new();
        for (kind, count) in counts.into_iter().enumerate().filter(|&(_, count)| count != 0) {
            starts[kind] = next;
            let end = next + usize::from(count);
            ranges.push((kind as u8, next as u32..end as u32));
            next = end;
        }
        packed.resize(next * INSTANCE_BYTES, 0);
        for plant in plants {
            let next = &mut starts[usize::from(plant[7])];
            let offset = *next * INSTANCE_BYTES;
            packed[offset..offset + INSTANCE_BYTES].copy_from_slice(plant);
            *next += 1;
        }
        ranges
    }).collect();
    (if sorted { baked.instances.clone().into() } else { packed.into() }, ranges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use blam_sim::decorators::decorator_bake::DecoratorBlock;

    #[test]
    fn placement_records_stay_compact_in_stable_type_runs() {
        let plants = [(3, 1), (1, 2), (3, 4)].map(|(kind, id)| {
            let mut row = [0; INSTANCE_BYTES];
            row[0] = id;
            row[7] = kind;
            row
        });
        let set = BspDecoratorSet {
            set: 2, instances: Arc::from(plants.as_flattened()), lit: 0, dropped: 0,
            blocks: vec![DecoratorBlock {
                first: 0, count: 3, bounds_min: [0.0; 3], bounds_size: [1.0; 3], sphere: Default::default(), mesh_starts: Vec::new(), clusters: Vec::new(),
            }],
        };
        let (bytes, ranges) = placement_ranges(InstanceEncoding::Reach, &set);
        assert_eq!(ranges, [vec![(1, 0..1), (3, 1..3)]]);
        assert_eq!(bytes.bytes(), [plants[1], plants[0], plants[2]].as_flattened());
        let (sorted, _) = placement_ranges(InstanceEncoding::Halo3, &set);
        assert_eq!(sorted.bytes().as_ptr(), set.instances.as_ptr());
        for encoding in [InstanceEncoding::Halo3, InstanceEncoding::Odst, InstanceEncoding::Reach, InstanceEncoding::Halo4] {
            assert_eq!(instance_layout(encoding).stride, 16);
        }
    }
}
