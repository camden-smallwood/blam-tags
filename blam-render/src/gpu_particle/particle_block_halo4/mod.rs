//! Halo 4 and H2A particle rendering: native particle/model buffers and the
//! feature that draws the same simulation in levels and object previews.

mod level;
pub use level::H4Particles;

use blam_sim::effects::particles::LiveParticle;
use blam_tags::math::unit_vector_quantization::pack_dec3n;

use crate::gpu_particle::common_gpu::{pack_argb8, pack_half2, pack_ushort2n};

/// The most variants `vsMeshVariantList` holds (`k_maxMeshVariants`).
const MOST_MESH_VARIANTS: usize = 15;

/// A particle model as `default_particle_model_vs` reads it: the strip in
/// `mesh_vertices`, `vsMeshVariantList`, and the compression that turns
/// its unsigned-normalized words back into tag space.
#[derive(Debug)]
pub(crate) struct H4ParticleModel {
    /// Five words a vertex: position as ushort4n (w unused), texcoord as
    /// ushort2n, normal as half4 (w 0).
    pub vertices: Vec<[u32; 5]>,
    /// `m_meshVariantList_count_maxSize` and each variant's `(start, end)`,
    /// as `m_variants` holds them.
    pub variants: [[f32; 4]; MOST_MESH_VARIANTS + 1],
    /// `vsRenderState.vertexCount`: the longest variant, each particle's strip.
    pub vertex_count: u32,
    /// `vs_mesh_position_compression_scale` and `_offset`.
    pub position: [[f32; 4]; 2],
    /// `vs_mesh_uv_compression_scale_offset`.
    pub texcoord: [f32; 4],
}

impl H4ParticleModel {
    /// Pack `strip` against its own bounds. The game encodes the tag's
    /// vertices by their vertex type (MCC `halo4_tag_test` 0x1404E0C00) and
    /// submits the tag's compression bounds with the stream (0x1403B2910);
    /// packing the decompressed vertices over their own bounds gives the
    /// vertex shader the same positions to 1/65535 of the extent.
    pub fn of(strip: &blam_tags::ParticleModelStrip) -> Option<Self> {
        if strip.variants.is_empty() || strip.max_size == 0 {
            return None;
        }
        let positions: Vec<[f32; 3]> = strip
            .vertices
            .iter()
            .map(|vertex| [vertex.position.x, vertex.position.y, vertex.position.z])
            .collect();
        let texcoords: Vec<[f32; 2]> = strip
            .vertices
            .iter()
            .map(|vertex| [vertex.texcoord.x, vertex.texcoord.y])
            .collect();
        let bounds = |values: &mut dyn Iterator<Item = f32>| {
            values.fold([f32::INFINITY, f32::NEG_INFINITY], |[low, high], value| {
                [low.min(value), high.max(value)]
            })
        };
        let position_bounds: [[f32; 2]; 3] = std::array::from_fn(|axis| {
            bounds(&mut positions.iter().map(|position| position[axis]))
        });
        let texcoord_bounds: [[f32; 2]; 2] = std::array::from_fn(|axis| {
            bounds(&mut texcoords.iter().map(|texcoord| texcoord[axis]))
        });
        let unit = |value: f32, [low, high]: [f32; 2]| {
            let extent = high - low;
            let along = if extent > 0.0 {
                (value - low) / extent
            } else {
                0.0
            };
            (along.clamp(0.0, 1.0) * 65535.0).round() as u32
        };
        let vertices = strip
            .vertices
            .iter()
            .zip(&positions)
            .zip(&texcoords)
            .map(|((vertex, position), texcoord)| {
                let [x, y, z] =
                    std::array::from_fn(|axis| unit(position[axis], position_bounds[axis]));
                let [u, v] =
                    std::array::from_fn(|axis| unit(texcoord[axis], texcoord_bounds[axis]));
                [
                    x | (y << 16),
                    z,
                    u | (v << 16),
                    pack_half2(vertex.normal.i, vertex.normal.j),
                    pack_half2(vertex.normal.k, 0.0),
                ]
            })
            .collect();
        let mut variants = [[0.0; 4]; MOST_MESH_VARIANTS + 1];
        let listed = strip.variants.len().min(MOST_MESH_VARIANTS);
        variants[0] = [listed as f32, strip.max_size as f32, 0.0, 0.0];
        for (slot, &(start, end)) in variants[1..].iter_mut().zip(&strip.variants) {
            *slot = [start as f32, end as f32, 0.0, 0.0];
        }
        let extent = |[low, high]: [f32; 2]| high - low;
        Some(Self {
            vertices,
            variants,
            vertex_count: strip.max_size as u32,
            position: [
                [
                    extent(position_bounds[0]),
                    extent(position_bounds[1]),
                    extent(position_bounds[2]),
                    0.0,
                ],
                [
                    position_bounds[0][0],
                    position_bounds[1][0],
                    position_bounds[2][0],
                    0.0,
                ],
            ],
            texcoord: [
                extent(texcoord_bounds[0]),
                extent(texcoord_bounds[1]),
                texcoord_bounds[0][0],
                texcoord_bounds[1][0],
            ],
        })
    }
}

/// `pack_particle_state`: the twenty words of `s_raw_particle_state`.
pub(super) fn pack_particle_state(state: &LiveParticle) -> [u32; 20] {
    let [x, y, z] = state.position.map(f32::to_bits);
    let [vx, vy, vz] = state.velocity;
    [
        x,
        y,
        z,
        state.size.to_bits(),
        pack_half2(vx, vy),
        pack_half2(vz, state.aspect),
        pack_ushort2n(state.random[0], state.random[1]),
        pack_ushort2n(state.random[2], state.random[3]),
        pack_ushort2n(state.random2[0], state.random2[1]),
        pack_ushort2n(state.random2[2], state.random2[3]),
        pack_ushort2n(state.physical_rotation, state.manual_rotation),
        pack_ushort2n(state.animated_frame, state.manual_frame),
        pack_half2(state.birth_time, state.inverse_lifespan),
        pack_half2(state.age, state.intensity),
        pack_half2(state.rotation_rate, state.frame_rate),
        pack_half2(state.simulation[0], state.simulation[1]),
        pack_dec3n(state.black_point, state.white_point, state.palette),
        pack_dec3n(state.axis[0], state.axis[1], state.axis[2]),
        pack_argb8(state.color),
        pack_argb8(state.initial_color),
    ]
}

/// The `customVerts` registers: two corners to a `float4`, ten of them.
pub(super) fn custom_vert_registers(sets: &[[[f32; 2]; 4]; 5]) -> [[f32; 4]; 10] {
    std::array::from_fn(|register| {
        let set = &sets[register / 2];
        let [a, b] = if register % 2 == 0 {
            [set[0], set[1]]
        } else {
            [set[2], set[3]]
        };
        [a[0], a[1], b[0], b[1]]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::effects::particles::particle_definitions_halo4::UNIT_QUAD;

    /// The equipment icon's words at rest (`particles.md` §5): black and
    /// white points (0, 1, 0) → 0x0007FC00, white with alpha → 0xFFFFFFFF,
    /// the spawn colour white with exponent 0 → 0x00FFFFFF.
    #[test]
    fn the_equipment_icon_packs_as_the_report_has_it() {
        let state = LiveParticle {
            size: 0.115,
            aspect: 1.0,
            inverse_lifespan: 0.5,
            age: 0.25,
            intensity: 1.0,
            white_point: 1.0,
            color: [1.0; 4],
            initial_color: [1.0, 1.0, 1.0, 0.0],
            ..Default::default()
        };
        let words = pack_particle_state(&state);
        assert_eq!(words[3], 0.115f32.to_bits());
        assert_eq!(words[5] >> 16, 0x3C00, "aspect 1 in the high half");
        assert_eq!(
            words[13],
            0x3400 | (0x3C00 << 16),
            "age a quarter, intensity 1"
        );
        assert_eq!(words[16], 0x0007_FC00);
        assert_eq!(words[18], 0xFFFF_FFFF);
        assert_eq!(words[19], 0x00FF_FFFF);
    }

    /// With `BLAM_TEST_H4EK`: the rifle's casing packs into `mesh_vertices`
    /// so that the shader's unpack (`UnpackUShort4N`, `UnpackUShort2N`,
    /// `UnpackHalf4`, then the compression constants) gives back each strip
    /// vertex to a step of its extent.
    #[test]
    fn the_rifle_casing_unpacks_to_its_strip() {
        let Some(kit) = blam_sim::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let path = r"fx\reach\particles\models\weapons\bullet_casings\sniper_rifle\sniper_rifle";
        let casing = kit.tags().raw((b"pmdf", path)).expect("the casing reads");
        let strip = blam_tags::particle_model_strip(&casing).expect("a strip");
        let model = H4ParticleModel::of(&strip).expect("a packed model");
        assert_eq!(model.vertex_count, 78);
        assert_eq!(model.variants[0], [1.0, 78.0, 0.0, 0.0]);
        assert_eq!(model.variants[1], [0.0, 77.0, 0.0, 0.0]);
        assert_eq!(model.vertices.len(), strip.vertices.len());
        let ushort = |word: u32| [(word & 0xFFFF) as f32 / 65535.0, (word >> 16) as f32 / 65535.0];
        // Normals are well inside half's normal range: no subnormals here.
        let half = |word: u32| {
            let one = |bits: u32| {
                let (sign, exponent, mantissa) = ((bits >> 15) & 1, (bits >> 10) & 0x1F, bits & 0x3FF);
                let magnitude = if exponent == 0 && mantissa == 0 { 0.0 } else { (1.0 + mantissa as f32 / 1024.0) * 2f32.powi(exponent as i32 - 15) };
                if sign == 1 { -magnitude } else { magnitude }
            };
            [one(word & 0xFFFF), one(word >> 16)]
        };
        let [scale, offset] = model.position;
        for (words, vertex) in model.vertices.iter().zip(&strip.vertices) {
            let [x, y] = ushort(words[0]);
            let [z, _] = ushort(words[1]);
            let unpacked = [x * scale[0] + offset[0], y * scale[1] + offset[1], z * scale[2] + offset[2]];
            let wanted = [vertex.position.x, vertex.position.y, vertex.position.z];
            for axis in 0..3 {
                assert!((unpacked[axis] - wanted[axis]).abs() <= scale[axis] / 65535.0, "{unpacked:?} {wanted:?}");
            }
            let [u, v] = ushort(words[2]);
            let texcoord = [u * model.texcoord[0] + model.texcoord[2], v * model.texcoord[1] + model.texcoord[3]];
            assert!((texcoord[0] - vertex.texcoord.x).abs() <= model.texcoord[0] / 65535.0);
            assert!((texcoord[1] - vertex.texcoord.y).abs() <= model.texcoord[1] / 65535.0);
            let [i, j] = half(words[3]);
            let [k, w] = half(words[4]);
            let normal = [vertex.normal.i, vertex.normal.j, vertex.normal.k];
            for (got, want) in [i, j, k].iter().zip(normal) {
                assert!((got - want).abs() < 1e-3, "{:?} {normal:?}", [i, j, k]);
            }
            assert_eq!(w, 0.0);
        }
    }

    #[test]
    fn custom_vert_registers_hold_two_corners_each() {
        let registers = custom_vert_registers(&[UNIT_QUAD; 5]);
        assert_eq!(registers[0], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(registers[1], [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(registers[9], [1.0, 1.0, 0.0, 1.0]);
    }
}
