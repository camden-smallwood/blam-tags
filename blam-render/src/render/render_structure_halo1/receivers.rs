//! Draw slots for CE's receiver passes. The scene supplies stable instance
//! and material handles, while each rendered view supplies their indices.

use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PickId};
use crate::render::render_mesh::{MeshEntry, MeshId, MeshPart, PartKind};
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::MaterialId;

use super::STRUCTURE_STRIDE;
use super::surfaces::SurfaceGeometry;

#[derive(Debug, Clone)]
pub(crate) struct ReceiverMesh {
    pub(crate) instance: u32,
    /// BSP/lightmap/material order, with omissions for materials which do
    /// not issue this pass. Indices are supplied after the native gather.
    materials: Vec<MaterialId>,
}

impl ReceiverMesh {
    pub(crate) fn part(&self, source: MaterialId) -> Option<u32> {
        self.materials.binary_search_by_key(&source.0, |id| id.0).ok().map(|part| part as u32)
    }
}

/// One slot for each applicable opaque material, in structure tag order.
pub(crate) fn place(
    scene: &mut Scene,
    geometry: &SurfaceGeometry,
    materials: impl IntoIterator<Item = (MaterialId, MaterialId)>,
    tags: DrawableTags,
    pick_kind: u8,
) -> Option<ReceiverMesh> {
    let mut desc = geometry.opaque_vertices()?.clone();
    let (sources, parts): (Vec<_>, Vec<_>) = materials.into_iter().map(|(source, material)| {
        (source, MeshPart { index_start: 0, index_count: 0, material, kind: PartKind::Opaque, sort: None })
    }).unzip();
    if parts.is_empty() {
        return None;
    }
    debug_assert!(sources.is_sorted_by_key(|source| source.0));
    desc.parts = parts;
    let mesh = MeshId(scene.meshes.len() as u32);
    scene.meshes.push(MeshEntry { desc });
    let instance = scene.instances.len() as u32;
    scene.instances.push(Instance {
        mesh,
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags,
        pick: PickId::new(pick_kind, instance),
    });
    Some(ReceiverMesh { instance, materials: sources })
}

/// A structure record's position (the first three floats of a vertex).
pub fn record_position(vertices: &[u8], index: u32) -> Option<[f32; 3]> {
    let at = index as usize * STRUCTURE_STRIDE as usize;
    let bytes = vertices.get(at..at + 12)?;
    let f = |k: usize| f32::from_le_bytes([bytes[k], bytes[k + 1], bytes[k + 2], bytes[k + 3]]);
    Some([f(0), f(4), f(8)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_give_their_position() {
        let mut bytes = vec![0u8; STRUCTURE_STRIDE as usize * 2];
        for (k, v) in [1.0f32, 2.0, 3.0].iter().enumerate() {
            let at = STRUCTURE_STRIDE as usize + 4 * k;
            bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(record_position(&bytes, 1), Some([1.0, 2.0, 3.0]));
        assert_eq!(record_position(&bytes, 2), None);
    }
}
