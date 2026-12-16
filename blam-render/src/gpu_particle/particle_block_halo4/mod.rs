//! Ares `gpu_particle/particle_block` for Halo 4: a particle tag drawn
//! through its material (`H4ParticleRender`: what the `actual material` and
//! its bitmap give the draw), each live particle packed as
//! `pack_particle_state` packs it for the vertex shader to unpack, and an
//! emitter's packed draw. The level's particle layer is [`level`], the object
//! view's feed [`object`]. What the postprocess derives without the material
//! is blam-sim's (`effects::particles::particle_definitions_halo4`). See
//! `docs/h4-preview-research/particles.md`.

use blam_sim::effects::particles::LiveEmitter;
use blam_sim::effects::particles::LiveParticle;
use blam_sim::effects::particles::ParticleMaterial;
use blam_sim::effects::particles::particle_definitions_halo4::{
    DEPTH_FADE, DISTORTION, LIGHTMAP_LIT, NEW_SCHOOL_FRAMES, NO_ATTACHMENTS, OPAQUE, PARTICLE_MODEL, SPHERE_WARP,
    STATIC_FRAME, UNIT_QUAD, custom_verts, sprite_placement,
};
use blam_sim::math::function_definitions::tag_function_at;
use blam_sim::tag_files::tag_fields::elements;
use blam_sim::tag_files::tag_fields::has_flag;
use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapDefinition;
use blam_tags::material::MaterialAlphaBlendMode;

use crate::gpu_particle::common_gpu::{pack_argb8, pack_half2, pack_ushort2n};
use blam_tags::math::unit_vector_quantization::pack_dec3n;
use crate::render_methods::render_method_submit_halo4::H4EffectMaterial;
use crate::render_methods::render_method_submit_halo4::resolve_h4_effect_material;

pub mod level;
pub mod object;
// The level's and the object view's feeds are this module's (names_final's
// `particle_block_halo4`), kept in their own files for size.
pub use level::*;
pub use object::*;

/// A particle tag's draw: its material and what the game derives from the
/// tag and its first bitmap at load.
#[derive(Debug)]
pub struct H4ParticleRender {
    pub material: H4EffectMaterial,
    /// `vsRenderState.flags_main_appearance_animation`.
    pub flags: [u32; 3],
    pub billboard: u32,
    /// The postprocessed curvature.
    pub curvature: f32,
    /// `1 / angle fade range`, and its cutoff, in radians.
    pub edge_fade: [f32; 2],
    /// `vs_sprite_offset_and_scale`.
    pub sprite: [f32; 4],
    /// `vs_sprite_list_count_and_max.x`, and `vs_sprite_list_sprites`.
    pub sprite_count: f32,
    pub sprites: Vec<[f32; 4]>,
    /// `customVerts`: five sets of four corners.
    pub custom_verts: [[[f32; 2]; 4]; 5],
    /// `psTintFactor.x`.
    pub tint_factor: f32,
    /// What a particle model draws: its strip, variants and compression.
    pub model: Option<H4ParticleModel>,
}

/// The most variants `vsMeshVariantList` holds (`k_maxMeshVariants`).
const MOST_MESH_VARIANTS: usize = 15;

/// A particle model as `default_particle_model_vs` reads it: the strip in
/// `mesh_vertices`, `vsMeshVariantList`, and the compression that turns
/// its unsigned-normalized words back into tag space.
#[derive(Debug)]
pub struct H4ParticleModel {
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

impl H4ParticleRender {
    pub fn appearance(&self) -> u32 {
        self.flags[1]
    }

    /// `psDepthFadeEnabled`, `psSphereWarpEnabled`, `psNewSchoolFrameIndex`.
    pub fn pixel_bools(&self) -> [bool; 3] {
        let appearance = self.appearance();
        [
            appearance & DEPTH_FADE != 0,
            appearance & SPHERE_WARP != 0,
            appearance & NEW_SCHOOL_FRAMES != 0,
        ]
    }
}

/// `c_particle_definition::postprocess` and `postprocess_frame_animation`
/// (X360 0x831F1FE0) for the particle at `root`.
/// [`read_h4_particle_render`], as the particle reader's table holds it.
pub fn read_h4_particle_material(
    loader: &blam_sim::tag_files::tag_loader::TagLoader,
    root: TagStruct<'_>,
    model: Option<&blam_tags::ParticleModelStrip>,
) -> Result<std::sync::Arc<dyn ParticleMaterial>, String> {
    // The material resolves through the preview's resolve caches, which
    // the loader the simulation hands back keeps as its host state.
    let reader = loader;
    Ok(std::sync::Arc::new(read_h4_particle_render(
        reader, root, model,
    )?))
}

impl ParticleMaterial for H4ParticleRender {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Halo 4 starts a vertical particle a quarter turn round.
    fn turns_vertical_a_quarter(&self) -> bool {
        true
    }
}

pub fn read_h4_particle_render(
    reader: &blam_sim::tag_files::tag_loader::TagLoader,
    root: TagStruct<'_>,
    model: Option<&blam_tags::ParticleModelStrip>,
) -> Result<H4ParticleRender, String> {
    let has_model = model.is_some();
    let material = root
        .descend("actual material?")
        .ok_or("no actual material")?;
    let material = blam_tags::material::Material::from_struct(&material);
    let pass = if has_model {
        "particle_model"
    } else {
        "particle"
    };
    let material = resolve_h4_effect_material(reader, &material, pass)?;
    let int = |name: &str| root.read_int_any(name).unwrap_or(0) as u32;
    let mut main = int("main flags");
    if elements(root, "attachments").is_empty() {
        main |= NO_ATTACHMENTS;
    }
    let mut appearance = int("appearance flags") & 0x3FFF;
    if material.flag("LightingPerParticle") || material.flag("LightingSmooth") {
        appearance |= LIGHTMAP_LIT;
    }
    if material.real("DepthFadeRange").unwrap_or(0.5) >= 0.025 {
        appearance |= DEPTH_FADE;
    }
    if material.pass.pixel.contains("psDistortionScreenConstants") {
        appearance |= DISTORTION;
    }
    if has_model {
        appearance |= PARTICLE_MODEL;
    }
    if material.blend_mode == MaterialAlphaBlendMode::Opaque {
        appearance |= OPAQUE;
    }
    if material.real("SphereWarpStrength").unwrap_or(0.0) > 0.01 {
        appearance |= SPHERE_WARP;
    }
    if material.flag("NewSchoolFrameIndex") {
        appearance |= NEW_SCHOOL_FRAMES;
    }
    let mut animation = int("animation flags");
    let one_shot = has_flag(root, "animation flags", "frame animation one shot");
    let function = |name: &str| {
        root.descend(name)
            .and_then(|holder| tag_function_at(&holder, "Mapping"))
    };
    let frame_index = function("frame index");
    let rate = function("animation rate");
    let start = frame_index
        .as_ref()
        .map_or(0.0, |function| function.evaluate(0.0, 0.0));
    let changes = frame_index
        .as_ref()
        .is_some_and(|function| function.as_constant().is_none())
        || rate
            .as_ref()
            .is_some_and(|function| function.as_constant().is_none_or(|value| value != 0.0));
    let first = root
        .read_int_any("first sequence index")
        .unwrap_or(0)
        .max(0) as usize;
    let offset = root.read_point2d("center offset");
    let bitmap = material
        .first_bitmap
        .as_deref()
        .and_then(|path| reader.load(path, "bitmap", *b"bitm").ok());
    let plate = bitmap.as_deref().map(BitmapDefinition::from_tag);
    let placement = sprite_placement(
        plate.as_ref(),
        first,
        start,
        one_shot,
        changes,
        [offset.x, offset.y],
    );
    if !placement.animated {
        animation |= STATIC_FRAME;
    }
    let tags_mirror = has_flag(root, "appearance flags", "random u mirror")
        || has_flag(root, "appearance flags", "random v mirror");
    let bounded = matches!(
        material.blend_mode,
        MaterialAlphaBlendMode::Additive
            | MaterialAlphaBlendMode::AlphaBlend
            | MaterialAlphaBlendMode::AddSrcTimesSrcAlpha
    ) && !tags_mirror;
    let custom_verts = if bounded {
        bitmap
            .as_ref()
            .map_or([UNIT_QUAD; 5], |tag| custom_verts(tag.root()))
    } else {
        [UNIT_QUAD; 5]
    };
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let range = real("angle fade range");
    let range = if range < 1e-4 { 30.0 } else { range };
    Ok(H4ParticleRender {
        flags: [main, appearance, animation],
        billboard: root
            .read_int_any("particle billboard style")
            .unwrap_or(0)
            .max(0) as u32,
        curvature: (1.0 - 1e-4) * real("curvature").clamp(0.0, 1.0),
        edge_fade: [
            1.0 / range.to_radians(),
            real("angle fade cutoff").to_radians(),
        ],
        sprite: placement.offset_and_scale,
        sprite_count: placement.sprites.len().max(1) as f32,
        sprites: placement.sprites,
        custom_verts,
        // Tags whose layout predates it read 0: modulate.
        tint_factor: root.read_int_any("tint factor").unwrap_or(0) as f32,
        material,
        model: match model {
            Some(strip) => Some(H4ParticleModel::of(strip).ok_or("an empty particle model")?),
            None => None,
        },
    })
}

/// `pack_particle_state`: the twenty words of `s_raw_particle_state`.
pub fn pack_particle_state(state: &LiveParticle) -> [u32; 20] {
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
pub fn custom_vert_registers(sets: &[[[f32; 2]; 4]; 5]) -> [[f32; 4]; 10] {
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

/// One Halo 4 emitter's draw: its particles packed as the card holds them,
/// and the matrix from their space to the world.
#[derive(Debug, Clone)]
pub struct H4EmitterDraw {
    /// `vs_emitter_to_world_matrix`: forward, left, up and position.
    pub to_world: [[f32; 3]; 4],
    pub states: Vec<[u32; 20]>,
    /// `near fade range` and its cutoff.
    pub near: [f32; 2],
    /// `psBlackOrWhitePointEnabled`.
    pub black_or_white: bool,
}

impl H4EmitterDraw {
    /// An emitter's live particles, each packed as `pack_particle_state`
    /// writes it.
    pub fn packed(live: &LiveEmitter) -> Self {
        Self {
            to_world: live.to_world,
            states: live.particles.iter().map(pack_particle_state).collect(),
            near: live.near,
            black_or_white: live.black_or_white,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn custom_vert_registers_hold_two_corners_each() {
        let registers = custom_vert_registers(&[UNIT_QUAD; 5]);
        assert_eq!(registers[0], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(registers[1], [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(registers[9], [1.0, 1.0, 0.0, 1.0]);
    }
}
