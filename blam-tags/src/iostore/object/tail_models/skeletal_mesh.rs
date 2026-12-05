//! The `USkeletalMesh` tail and `UMorphTarget`.

use super::*;

/// One LOD of a `UMorphTarget`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FMorphTargetLODModel` (MorphTarget.h).
pub struct MorphLodModel {
    /// `true` when the vertex array was stripped and only its count is written.
    pub stripped: bool,
    /// The count when stripped, or the deltas themselves when not.
    pub vertices: Result2<i32, Vec<MorphTargetDelta>>,
    pub num_base_mesh_verts: i32,
    pub section_indices: Vec<i32>,
    pub generated_by_engine: u32,
    /// Empty in a cook, but written.
    pub source_filename: FStr,
}

/// A two-way choice that is not an error — named to avoid reading as `Result`.
#[derive(Debug, Clone, PartialEq)]
pub enum Result2<A, B> {
    A(A),
    B(B),
}

/// `UMorphTarget::Serialize`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UMorphTarget::Serialize` (MorphTarget.cpp).
pub struct MorphTargetTail {
    pub strip_flags: u16,
    /// Absent when audio-visual data was stripped — the tail ends at the flags.
    pub lods: Option<Vec<MorphLodModel>>,
}

impl MorphTargetTail {
    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        let strip_flags = r.u16()?;
        if strip_flags & 0x02 != 0 {
            return Ok(MorphTargetTail {
                strip_flags,
                lods: None,
            });
        }
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "MorphLODModels", r.o - 4)?
        };
        let mut lods = Vec::with_capacity(n.min(16));
        for _ in 0..n {
            let stripped = r.u32()? != 0;
            let vertices = if stripped {
                Result2::A(r.i32()?)
            } else {
                Result2::B({
                    let n = bounded_count(r.i32()?, "morph vertices", r.o - 4)?;
                    read_vec(r, "morph vertices", n)?
                })
            };
            lods.push(MorphLodModel {
                stripped,
                vertices,
                num_base_mesh_verts: r.i32()?,
                section_indices: read_i32_array(r, "SectionIndices")?,
                generated_by_engine: r.u32()?,
                source_filename: r.fstring()?,
            });
        }
        Ok(MorphTargetTail {
            strip_flags,
            lods: Some(lods),
        })
    }

    pub(super) fn write(&self, ar: &mut impl Put) -> Result<()> {
        ar.put_u16(self.strip_flags)?;
        match (&self.lods, self.strip_flags & 0x02 != 0) {
            (None, true) => return Ok(()),
            (Some(_), false) => {}
            _ => bail!("LOD presence disagrees with the strip flags"),
        }
        let lods = self.lods.as_ref().expect("checked above");
        ar.put_i32(lods.len() as i32)?;
        for l in lods {
            ar.put_u32(u32::from(l.stripped))?;
            match (&l.vertices, l.stripped) {
                (Result2::A(n), true) => ar.put_i32(*n)?,
                (Result2::B(a), false) => write_vec(ar, a)?,
                _ => bail!("morph vertex form disagrees with the stripped flag"),
            }
            ar.put_i32(l.num_base_mesh_verts)?;
            write_i32_array(ar, &l.section_indices)?;
            ar.put_u32(l.generated_by_engine)?;
            ar.put_fstring(&l.source_filename)?;
        }
        Ok(())
    }
}

/// `FReferenceSkeleton` — the rig the renderer skins against.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FReferenceSkeleton` (ReferenceSkeleton.h).
pub struct ReferenceSkeleton {
    pub bone_info: Vec<MeshBoneInfo>,
    /// How wide an `FTransform` is in this cook, 80 or 40 bytes.
    ///
    /// It is not written anywhere, so the reader finds it by checking which
    /// width leaves the following bone-count where it belongs. Keeping the
    /// answer is what lets the writer reproduce the pose without probing again.
    pub transform_size: usize,
    pub bone_pose: Vec<Transform>,
    pub name_to_index: Vec<NameToIndex>,
}

impl ReferenceSkeleton {
    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        let n = bounded_count(r.i32()?, "RawRefBoneInfo", r.o - 4)?;
        let bone_info: Vec<MeshBoneInfo> = read_vec(r, "RawRefBoneInfo", n)?;
        let nbones = bone_info.len();
        let npose = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "RawRefBonePose", r.o - 4)?
        };
        let transform_size = if npose == 0 {
            80
        } else {
            [80usize, 40]
                .into_iter()
                .find(|&ts| {
                    r.b.get(r.o + npose * ts..r.o + npose * ts + 4)
                        .and_then(|s| s.try_into().ok())
                        .map(|s| i32::from_le_bytes(s) == nbones as i32)
                        .unwrap_or(false)
                })
                .context("could not size FTransform in FReferenceSkeleton")?
        };
        let mut bone_pose = Vec::with_capacity(crate::io::limits::prealloc(npose));
        for _ in 0..npose {
            let mut t = Transform::default();
            t.serialize(r, transform_size)?;
            bone_pose.push(t);
        }
        Ok(ReferenceSkeleton {
            bone_info,
            transform_size,
            bone_pose,
            name_to_index: {
                let n = bounded_count(r.i32()?, "RawRefBoneNameToIndexMap", r.o - 4)?;
                read_vec(r, "RawRefBoneNameToIndexMap", n)?
            },
        })
    }

    pub(super) fn write(&self, ar: &mut impl Put) -> Result<()> {
        write_vec(ar, &self.bone_info)?;
        ar.put_i32(self.bone_pose.len() as i32)?;
        for t in &self.bone_pose {
            t.clone().serialize(ar, self.transform_size)?;
        }
        write_vec(ar, &self.name_to_index)
    }
}

/// One `FSkelMeshRenderSection`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkelMeshRenderSection` `operator<<` (SkeletalMeshLODRenderData.cpp:149).
pub struct SkelRenderSection {
    pub strip: StripDataFlags,
    /// In the order `operator<<` writes them (SkeletalMeshLODRenderData.cpp:169).
    /// `RecomputeTangentsVertexMaskChannel` is an `ESkinVertexColorChannel`, a
    /// single unpadded byte between `bRecomputeTangent` and `bCastShadow` —
    /// which is *not* where it is declared.
    pub material_index: u16,
    pub base_index: u32,
    pub num_triangles: u32,
    pub recompute_tangent: u32,
    pub recompute_tangents_vertex_mask_channel: u8,
    pub cast_shadow: u32,
    pub visible_in_ray_tracing: u32,
    pub base_vertex_index: u32,
    pub cloth_mapping_lods: Vec<Vec<MeshToMeshVertData>>,
    pub bone_map: Vec<u16>,
    pub num_vertices: u32,
    pub max_bone_influences: i32,
    pub correspond_cloth_asset_index: i16,
    pub clothing_section_data: ClothingSectionData,
    /// The duplicated-vertex buffers, stripped from cooks that do not need them.
    pub dup_verts: Option<(Vec<u32>, Vec<DuplicatedVertexIndex>)>,
    pub disabled: u32,
}

impl SkelRenderSection {
    /// Whether this section carries cloth, which decides what the LOD's buffers
    /// contain further down.
    /// `FSkelMeshRenderSection::HasClothingData`: only the first mapping LOD
    /// counts (its `ClothLODBias` is 0), so a section whose later LODs carry
    /// mapping data but whose first does not has no cloth buffer.
    fn has_cloth(&self) -> bool {
        self.cloth_mapping_lods.first().is_some_and(|a| !a.is_empty())
    }

    fn read(r: &mut Reader) -> Result<Self> {
        let strip = StripDataFlags::read(r)?;
        let material_index = r.u16()?;
        let base_index = r.u32()?;
        let num_triangles = r.u32()?;
        let recompute_tangent = r.u32()?;
        let recompute_tangents_vertex_mask_channel = r.u8()?;
        let cast_shadow = r.u32()?;
        let visible_in_ray_tracing = r.u32()?;
        let base_vertex_index = r.u32()?;
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "ClothMappingDataLODs", r.o - 4)?
        };
        let mut cloth_mapping_lods = Vec::with_capacity(n.min(16));
        for _ in 0..n {
            let m = bounded_count(r.i32()?, "cloth mapping data", r.o - 4)?;
            cloth_mapping_lods.push(read_vec(r, "cloth mapping data", m)?);
        }
        let bone_map = read_u16_array(r, "BoneMap")?;
        let num_vertices = r.u32()?;
        let max_bone_influences = r.i32()?;
        let correspond_cloth_asset_index = r.u16()? as i16;
        let clothing_section_data = {
            let mut c = ClothingSectionData::default();
            c.serialize(r)?;
            c
        };
        let dup_verts = (!strip.class_data_stripped(1))
            .then(|| -> Result<(Vec<u32>, Vec<DuplicatedVertexIndex>)> {
                let a = read_u32_array(r, "DupVertData")?;
                let n = bounded_count(r.i32()?, "DupVertIndexData", r.o - 4)?;
                Ok((a, read_vec(r, "DupVertIndexData", n)?))
            })
            .transpose()?;
        Ok(SkelRenderSection {
            strip,
            material_index,
            base_index,
            num_triangles,
            recompute_tangent,
            recompute_tangents_vertex_mask_channel,
            cast_shadow,
            visible_in_ray_tracing,
            base_vertex_index,
            cloth_mapping_lods,
            bone_map,
            num_vertices,
            max_bone_influences,
            correspond_cloth_asset_index,
            clothing_section_data,
            dup_verts,
            disabled: r.u32()?,
        })
    }

    fn write(&self, ar: &mut impl Put) -> Result<()> {
        self.strip.write(ar)?;
        ar.put_u16(self.material_index)?;
        ar.put_u32(self.base_index)?;
        ar.put_u32(self.num_triangles)?;
        ar.put_u32(self.recompute_tangent)?;
        ar.put_u8(self.recompute_tangents_vertex_mask_channel)?;
        ar.put_u32(self.cast_shadow)?;
        ar.put_u32(self.visible_in_ray_tracing)?;
        ar.put_u32(self.base_vertex_index)?;
        ar.put_i32(self.cloth_mapping_lods.len() as i32)?;
        for a in &self.cloth_mapping_lods {
            write_vec(ar, a)?;
        }
        write_u16_array(ar, &self.bone_map)?;
        ar.put_u32(self.num_vertices)?;
        ar.put_i32(self.max_bone_influences)?;
        ar.put_u16(self.correspond_cloth_asset_index as u16)?;
        self.clothing_section_data.clone().serialize(ar)?;
        match (&self.dup_verts, !self.strip.class_data_stripped(1)) {
            (Some((a, b)), true) => {
                write_u32_array(ar, a)?;
                write_vec(ar, b)?;
            }
            (None, false) => {}
            _ => bail!("duplicated vertex data disagrees with the strip flags"),
        }
        ar.put_u32(self.disabled)
    }
}

/// One skin-weight profile's override data.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkinWeightProfilesData` (SkinWeightProfile.h).
pub struct SkinWeightProfile {
    pub name: FName,
    pub bone_ids: Vec<u8>,
    pub bone_weights: Vec<u8>,
    pub num_weights_per_vertex: u8,
    pub vertex_index_to_influence_offset: Vec<VertexInfluenceOffset>,
}

/// One named per-vertex attribute buffer.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMeshAttributeVertexBuffer` (SkeletalMeshAttributeVertexBuffer.h).
pub struct VertexAttributeBuffer {
    pub name: FName,
    pub component_count: i32,
    pub pixel_format: i32,
    pub component_stride: i32,
    pub values: BulkArray,
}

/// Compressed morph-target render data, present only when the cook wrote it.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FMorphTargetVertexInfoBuffers` (MorphTargetVertexInfoBuffers.h).
pub struct MorphTargetData {
    pub morph_data: Vec<u32>,
    pub minimum_value_per_morph: Vec<Vector4f>,
    pub maximum_value_per_morph: Vec<Vector4f>,
    pub batch_start_offset_per_morph: Vec<u32>,
    pub batches_per_morph: Vec<u32>,
    pub num_total_batches: u32,
    pub position_precision: i32,
    pub tangent_z_precision: i32,
}

/// `FSkeletalMeshLODRenderData::SerializeStreamedData` — everything a LOD keeps
/// inline.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMeshLODRenderData::SerializeStreamedData` (SkeletalMeshLODRenderData.cpp).
pub struct SkelStreamedData {
    pub strip_flags: StripDataFlags,
    pub index_data_type_size: u8,
    pub index_buffer: BulkArray,
    pub position_stride: i32,
    pub position_num_vertices: i32,
    pub positions: BulkArray,
    pub vertex_strip: StripDataFlags,
    pub num_tex_coords: i32,
    pub vertex_num_vertices: i32,
    pub use_full_precision_uvs: u32,
    pub use_high_precision_tangent_basis: u32,
    /// `FStaticMeshVertexBuffer` writes its tangents and UVs only while its
    /// own strip flags (`vertex_strip`) keep audio-visual data
    /// (StaticMeshVertexBuffer.cpp:219); `None` when they drop it. The same
    /// rule holds for each buffer's payload below, against its own flags.
    pub tangents: Option<BulkArray>,
    pub uvs: Option<BulkArray>,
    pub skin_strip: StripDataFlags,
    pub variable_bones_per_vertex: u32,
    pub max_bone_influences: u32,
    pub num_bone_weights: u32,
    pub skin_num_vertices: u32,
    pub use_16_bit_bone_index: u32,
    pub use_16_bit_bone_weight: u32,
    /// Against `skin_strip` (SkinWeightVertexBuffer.cpp:265-279).
    pub skin_weights: Option<BulkArray>,
    pub lookup_strip: StripDataFlags,
    pub lookup_num_vertices: u32,
    /// Against `lookup_strip` (SkinWeightVertexBuffer.cpp:73-87).
    pub skin_weight_lookup: Option<BulkArray>,
    /// Present only when the mesh declares vertex colours; the inner option is
    /// the buffer, which serializes only when it has vertices and its strip
    /// flags keep audio-visual data (ColorVertexBuffer.cpp:212).
    pub colors: Option<((StripDataFlags, i32, u32), Option<BulkArray>)>,
    /// Present only when a section carries cloth; the payload (the cloth
    /// vertices and `ClothIndexMapping`) only while the strip flags keep
    /// audio-visual data (SkeletalMeshVertexClothBuffer.cpp:128-150).
    pub cloth: Option<(StripDataFlags, Option<(BulkArray, Vec<ClothBufferIndexMapping>)>)>,
    pub skin_weight_profiles: Vec<SkinWeightProfile>,
    /// `FRayTracingGeometry::RawData`.
    pub source_ray_tracing_geometry: Vec<u8>,
    pub morph: Option<MorphTargetData>,
    pub vertex_attributes: Vec<VertexAttributeBuffer>,
    pub half_edge_strip: StripDataFlags,
    pub half_edge: Option<(Vec<i32>, Vec<i32>)>,
}

impl SkelStreamedData {
    fn read(r: &mut Reader, has_vertex_colors: bool, has_cloth: bool) -> Result<Self> {
        let strip_flags = StripDataFlags::read(r)?;
        let index_data_type_size = r.u8()?;
        let index_buffer = BulkArray::read(r, "index buffer")?;
        let position_stride = r.i32()?;
        let position_num_vertices = r.i32()?;
        let positions = BulkArray::read(r, "positions")?;
        let vertex_strip = StripDataFlags::read(r)?;
        let num_tex_coords = r.i32()?;
        let vertex_num_vertices = r.i32()?;
        let use_full_precision_uvs = r.u32()?;
        let use_high_precision_tangent_basis = r.u32()?;
        let vertex_data = !vertex_strip.audio_visual_stripped();
        let tangents = vertex_data.then(|| BulkArray::read(r, "tangents")).transpose()?;
        let uvs = vertex_data.then(|| BulkArray::read(r, "UVs")).transpose()?;
        let skin_strip = StripDataFlags::read(r)?;
        let variable_bones_per_vertex = r.u32()?;
        let max_bone_influences = r.u32()?;
        let num_bone_weights = r.u32()?;
        let skin_num_vertices = r.u32()?;
        let use_16_bit_bone_index = r.u32()?;
        let use_16_bit_bone_weight = r.u32()?;
        let skin_weights = (!skin_strip.audio_visual_stripped())
            .then(|| BulkArray::read(r, "skin weights"))
            .transpose()?;
        let lookup_strip = StripDataFlags::read(r)?;
        let lookup_num_vertices = r.u32()?;
        let skin_weight_lookup = (!lookup_strip.audio_visual_stripped())
            .then(|| BulkArray::read(r, "skin weight lookup"))
            .transpose()?;
        let colors = has_vertex_colors
            .then(|| -> Result<_> {
                let strip = StripDataFlags::read(r)?;
                let stride = r.i32()?;
                let n = r.u32()?;
                let buf = (!strip.audio_visual_stripped() && n > 0)
                    .then(|| BulkArray::read(r, "vertex colors"))
                    .transpose()?;
                Ok(((strip, stride, n), buf))
            })
            .transpose()?;
        let cloth = has_cloth
            .then(|| -> Result<_> {
                let strip = StripDataFlags::read(r)?;
                let payload = (!strip.audio_visual_stripped())
                    .then(|| -> Result<_> {
                        let vertices = BulkArray::read(r, "cloth vertices")?;
                        let n = bounded_count(r.i32()?, "ClothIndexMapping", r.o - 4)?;
                        Ok((vertices, read_vec(r, "ClothIndexMapping", n)?))
                    })
                    .transpose()?;
                Ok((strip, payload))
            })
            .transpose()?;
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "SkinWeightProfiles", r.o - 4)?
        };
        let mut skin_weight_profiles = Vec::with_capacity(n.min(16));
        for _ in 0..n {
            skin_weight_profiles.push(SkinWeightProfile {
                name: r.fname()?,
                bone_ids: read_byte_array(r, "profile BoneIDs")?,
                bone_weights: read_byte_array(r, "profile BoneWeights")?,
                num_weights_per_vertex: r.u8()?,
                vertex_index_to_influence_offset: {
                    let n =
                        bounded_count(r.i32()?, "profile VertexIndexToInfluenceOffset", r.o - 4)?;
                    read_vec(r, "profile VertexIndexToInfluenceOffset", n)?
                },
            });
        }
        let source_ray_tracing_geometry = read_byte_array(r, "SourceRayTracingGeometry")?;
        let morph = (r.u32()? != 0)
            .then(|| -> Result<MorphTargetData> {
                Ok(MorphTargetData {
                    morph_data: read_u32_array(r, "MorphData")?,
                    minimum_value_per_morph: {
                        let n = bounded_count(r.i32()?, "MinimumValuePerMorph", r.o - 4)?;
                        read_vec(r, "MinimumValuePerMorph", n)?
                    },
                    maximum_value_per_morph: {
                        let n = bounded_count(r.i32()?, "MaximumValuePerMorph", r.o - 4)?;
                        read_vec(r, "MaximumValuePerMorph", n)?
                    },
                    batch_start_offset_per_morph: read_u32_array(r, "BatchStartOffsetPerMorph")?,
                    batches_per_morph: read_u32_array(r, "BatchesPerMorph")?,
                    num_total_batches: r.u32()?,
                    position_precision: r.i32()?,
                    tangent_z_precision: r.i32()?,
                })
            })
            .transpose()?;
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "VertexAttributeBuffers", r.o - 4)?
        };
        let mut vertex_attributes = Vec::with_capacity(n.min(16));
        for _ in 0..n {
            vertex_attributes.push(VertexAttributeBuffer {
                name: r.fname()?,
                component_count: r.i32()?,
                pixel_format: r.i32()?,
                component_stride: r.i32()?,
                values: BulkArray::read(r, "attribute values")?,
            });
        }
        let half_edge_strip = StripDataFlags::read(r)?;
        let half_edge = (!half_edge_strip.class_data_stripped(1))
            .then(|| -> Result<(Vec<i32>, Vec<i32>)> {
                Ok((
                    read_i32_array(r, "VertexToEdgeData")?,
                    read_i32_array(r, "EdgeToTwinEdgeData")?,
                ))
            })
            .transpose()?;
        Ok(SkelStreamedData {
            strip_flags,
            index_data_type_size,
            index_buffer,
            position_stride,
            position_num_vertices,
            positions,
            vertex_strip,
            num_tex_coords,
            vertex_num_vertices,
            use_full_precision_uvs,
            use_high_precision_tangent_basis,
            tangents,
            uvs,
            skin_strip,
            variable_bones_per_vertex,
            max_bone_influences,
            num_bone_weights,
            skin_num_vertices,
            use_16_bit_bone_index,
            use_16_bit_bone_weight,
            skin_weights,
            lookup_strip,
            lookup_num_vertices,
            skin_weight_lookup,
            colors,
            cloth,
            skin_weight_profiles,
            source_ray_tracing_geometry,
            morph,
            vertex_attributes,
            half_edge_strip,
            half_edge,
        })
    }

    fn write(&self, ar: &mut impl Put, has_vertex_colors: bool, has_cloth: bool) -> Result<()> {
        self.strip_flags.write(ar)?;
        ar.put_u8(self.index_data_type_size)?;
        self.index_buffer.write(ar)?;
        ar.put_i32(self.position_stride)?;
        ar.put_i32(self.position_num_vertices)?;
        self.positions.write(ar)?;
        self.vertex_strip.write(ar)?;
        ar.put_i32(self.num_tex_coords)?;
        ar.put_i32(self.vertex_num_vertices)?;
        ar.put_u32(self.use_full_precision_uvs)?;
        ar.put_u32(self.use_high_precision_tangent_basis)?;
        match (&self.tangents, &self.uvs, !self.vertex_strip.audio_visual_stripped()) {
            (Some(tangents), Some(uvs), true) => {
                tangents.write(ar)?;
                uvs.write(ar)?;
            }
            (None, None, false) => {}
            _ => bail!("tangent/UV presence disagrees with the vertex strip flags"),
        }
        self.skin_strip.write(ar)?;
        ar.put_u32(self.variable_bones_per_vertex)?;
        ar.put_u32(self.max_bone_influences)?;
        ar.put_u32(self.num_bone_weights)?;
        ar.put_u32(self.skin_num_vertices)?;
        ar.put_u32(self.use_16_bit_bone_index)?;
        ar.put_u32(self.use_16_bit_bone_weight)?;
        match (&self.skin_weights, !self.skin_strip.audio_visual_stripped()) {
            (Some(weights), true) => weights.write(ar)?,
            (None, false) => {}
            _ => bail!("skin weight presence disagrees with its strip flags"),
        }
        self.lookup_strip.write(ar)?;
        ar.put_u32(self.lookup_num_vertices)?;
        match (&self.skin_weight_lookup, !self.lookup_strip.audio_visual_stripped()) {
            (Some(lookup), true) => lookup.write(ar)?,
            (None, false) => {}
            _ => bail!("skin weight lookup presence disagrees with its strip flags"),
        }
        match (&self.colors, has_vertex_colors) {
            (Some(((strip, stride, n), buf)), true) => {
                strip.write(ar)?;
                ar.put_i32(*stride)?;
                ar.put_u32(*n)?;
                match (buf, !strip.audio_visual_stripped() && *n > 0) {
                    (Some(b), true) => b.write(ar)?,
                    (None, false) => {}
                    _ => bail!("colour buffer presence disagrees with its vertex count and strip flags"),
                }
            }
            (None, false) => {}
            _ => bail!("vertex colour presence disagrees with the property block"),
        }
        match (&self.cloth, has_cloth) {
            (Some((strip, payload)), true) => {
                strip.write(ar)?;
                match (payload, !strip.audio_visual_stripped()) {
                    (Some((verts, mapping)), true) => {
                        verts.write(ar)?;
                        write_vec(ar, mapping)?;
                    }
                    (None, false) => {}
                    _ => bail!("cloth payload presence disagrees with its strip flags"),
                }
            }
            (None, false) => {}
            _ => bail!("cloth presence disagrees with the render sections"),
        }
        ar.put_i32(self.skin_weight_profiles.len() as i32)?;
        for p in &self.skin_weight_profiles {
            ar.put_fname(&p.name)?;
            write_byte_array(ar, &p.bone_ids)?;
            write_byte_array(ar, &p.bone_weights)?;
            ar.put_u8(p.num_weights_per_vertex)?;
            write_vec(ar, &p.vertex_index_to_influence_offset)?;
        }
        write_byte_array(ar, &self.source_ray_tracing_geometry)?;
        match &self.morph {
            Some(m) => {
                ar.put_u32(1)?;
                write_u32_array(ar, &m.morph_data)?;
                write_vec(ar, &m.minimum_value_per_morph)?;
                write_vec(ar, &m.maximum_value_per_morph)?;
                write_u32_array(ar, &m.batch_start_offset_per_morph)?;
                write_u32_array(ar, &m.batches_per_morph)?;
                ar.put_u32(m.num_total_batches)?;
                ar.put_i32(m.position_precision)?;
                ar.put_i32(m.tangent_z_precision)?;
            }
            None => ar.put_u32(0)?,
        }
        ar.put_i32(self.vertex_attributes.len() as i32)?;
        for a in &self.vertex_attributes {
            ar.put_fname(&a.name)?;
            ar.put_i32(a.component_count)?;
            ar.put_i32(a.pixel_format)?;
            ar.put_i32(a.component_stride)?;
            a.values.write(ar)?;
        }
        self.half_edge_strip.write(ar)?;
        match (&self.half_edge, !self.half_edge_strip.class_data_stripped(1)) {
            (Some((a, b)), true) => {
                write_i32_array(ar, a)?;
                write_i32_array(ar, b)?;
            }
            (None, false) => {}
            _ => bail!("half-edge data disagrees with the strip flags"),
        }
        Ok(())
    }
}

/// The metadata a streamed-out LOD leaves behind in the export.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMeshLODRenderData::SerializeAvailabilityInfo` (SkeletalMeshLODRenderData.cpp).
pub struct SkelAvailabilityInfo {
    /// The metadata a streamed-out LOD leaves behind, in the order
    /// `SerializeAvailabilityInfo` writes it. Note the static-mesh vertex-buffer
    /// counts come *before* the position buffer's here, the opposite of
    /// `SerializeStreamedData`.
    pub index_data_type_size: u8,
    pub num_indices: i32,
    pub num_tex_coords: i32,
    pub vertex_num_vertices: i32,
    pub use_full_precision_uvs: u32,
    pub use_high_precision_tangent_basis: u32,
    pub position_stride: i32,
    pub position_num_vertices: i32,
    pub color_stride: i32,
    pub color_num_vertices: u32,
    pub variable_bones_per_vertex: u32,
    pub max_bone_influences: u32,
    pub num_bone_weights: u32,
    pub skin_num_vertices: u32,
    pub use_16_bit_bone_index: u32,
    pub use_16_bit_bone_weight: u32,
    pub lookup_num_vertices: u32,
    pub cloth: Option<(Vec<ClothBufferIndexMapping>, i32, u32)>,
    pub skin_weight_profile_names: Vec<FName>,
}

impl SkelAvailabilityInfo {
    fn read(r: &mut Reader, has_cloth: bool) -> Result<Self> {
        let index_data_type_size = r.u8()?;
        let num_indices = r.i32()?;
        let num_tex_coords = r.i32()?;
        let vertex_num_vertices = r.i32()?;
        let use_full_precision_uvs = r.u32()?;
        let use_high_precision_tangent_basis = r.u32()?;
        let position_stride = r.i32()?;
        let position_num_vertices = r.i32()?;
        let color_stride = r.i32()?;
        let color_num_vertices = r.u32()?;
        let variable_bones_per_vertex = r.u32()?;
        let max_bone_influences = r.u32()?;
        let num_bone_weights = r.u32()?;
        let skin_num_vertices = r.u32()?;
        let use_16_bit_bone_index = r.u32()?;
        let use_16_bit_bone_weight = r.u32()?;
        let lookup_num_vertices = r.u32()?;
        let cloth = has_cloth
            .then(|| -> Result<_> {
                let n = bounded_count(r.i32()?, "ClothIndexMapping", r.o - 4)?;
                Ok((read_vec(r, "ClothIndexMapping", n)?, r.i32()?, r.u32()?))
            })
            .transpose()?;
        Ok(SkelAvailabilityInfo {
            index_data_type_size,
            num_indices,
            num_tex_coords,
            vertex_num_vertices,
            use_full_precision_uvs,
            use_high_precision_tangent_basis,
            position_stride,
            position_num_vertices,
            color_stride,
            color_num_vertices,
            variable_bones_per_vertex,
            max_bone_influences,
            num_bone_weights,
            skin_num_vertices,
            use_16_bit_bone_index,
            use_16_bit_bone_weight,
            lookup_num_vertices,
            cloth,
            skin_weight_profile_names: read_name_array(r, "SkinWeightProfileNames")?,
        })
    }

    fn write(&self, ar: &mut impl Put, has_cloth: bool) -> Result<()> {
        ar.put_u8(self.index_data_type_size)?;
        ar.put_i32(self.num_indices)?;
        ar.put_i32(self.num_tex_coords)?;
        ar.put_i32(self.vertex_num_vertices)?;
        ar.put_u32(self.use_full_precision_uvs)?;
        ar.put_u32(self.use_high_precision_tangent_basis)?;
        ar.put_i32(self.position_stride)?;
        ar.put_i32(self.position_num_vertices)?;
        ar.put_i32(self.color_stride)?;
        ar.put_u32(self.color_num_vertices)?;
        ar.put_u32(self.variable_bones_per_vertex)?;
        ar.put_u32(self.max_bone_influences)?;
        ar.put_u32(self.num_bone_weights)?;
        ar.put_u32(self.skin_num_vertices)?;
        ar.put_u32(self.use_16_bit_bone_index)?;
        ar.put_u32(self.use_16_bit_bone_weight)?;
        ar.put_u32(self.lookup_num_vertices)?;
        match (&self.cloth, has_cloth) {
            (Some((m, stride, n)), true) => {
                write_vec(ar, m)?;
                ar.put_i32(*stride)?;
                ar.put_u32(*n)?;
            }
            (None, false) => {}
            _ => bail!("cloth mapping disagrees with the render sections"),
        }
        write_name_array(ar, &self.skin_weight_profile_names)
    }
}

/// One `FSkeletalMeshLODRenderData`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMeshLODRenderData::Serialize` (SkeletalMeshLODRenderData.cpp).
pub struct SkeletalMeshLod {
    pub strip: StripDataFlags,
    pub is_lod_cooked_out: bool,
    pub is_inlined: bool,
    pub required_bones: Vec<u16>,
    /// Absent for a server cook or a LOD below the minimum — the LOD ends at
    /// `RequiredBones`.
    pub render: Option<SkeletalMeshLodRender>,
}

#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMeshLODRenderData::Serialize` (SkeletalMeshLODRenderData.cpp).
pub struct SkeletalMeshLodRender {
    pub sections: Vec<SkelRenderSection>,
    pub active_bone_indices: Vec<u16>,
    pub buffers_size: u32,
    pub buffers: SkeletalMeshLodBuffers,
}

#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMeshLODRenderData::Serialize` (SkeletalMeshLODRenderData.cpp).
pub enum SkeletalMeshLodBuffers {
    Inline(Box<SkelStreamedData>),
    /// Streamed to `.ubulk`. A zero-size payload means the LOD was discarded
    /// outright and not even the metadata follows.
    Streamed {
        bulk_index: i32,
        availability: Option<SkelAvailabilityInfo>,
    },
}

impl SkeletalMeshLod {
    fn read(r: &mut Reader, ctx: TailContext, has_vertex_colors: bool) -> Result<Self> {
        let strip = StripDataFlags::read(r)?;
        let is_lod_cooked_out = r.u32()? != 0;
        let is_inlined = r.u32()? != 0;
        let required_bones = read_u16_array(r, "RequiredBones")?;
        // `EStrippedData::AudioVisual` is bit 1 — bit 0 is `EditorOnly`, which
        // every client cook sets and which must NOT suppress the buffers.
        if strip.audio_visual_stripped() || is_lod_cooked_out {
            return Ok(SkeletalMeshLod {
                strip,
                is_lod_cooked_out,
                is_inlined,
                required_bones,
                render: None,
            });
        }
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "RenderSections", r.o - 4)?
        };
        let mut sections = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            sections.push(SkelRenderSection::read(r)?);
        }
        let has_cloth = sections.iter().any(SkelRenderSection::has_cloth);
        let active_bone_indices = read_u16_array(r, "ActiveBoneIndices")?;
        let buffers_size = r.u32()?;
        let buffers = if is_inlined {
            SkeletalMeshLodBuffers::Inline(Box::new(SkelStreamedData::read(
                r,
                has_vertex_colors,
                has_cloth,
            )?))
        } else {
            let bulk_index = r.i32()?;
            let (_, size) = bulk_entry(ctx.bulk_data, bulk_index, "skeletal mesh LOD")?;
            SkeletalMeshLodBuffers::Streamed {
                bulk_index,
                availability: (size != 0)
                    .then(|| SkelAvailabilityInfo::read(r, has_cloth))
                    .transpose()?,
            }
        };
        Ok(SkeletalMeshLod {
            strip,
            is_lod_cooked_out,
            is_inlined,
            required_bones,
            render: Some(SkeletalMeshLodRender {
                sections,
                active_bone_indices,
                buffers_size,
                buffers,
            }),
        })
    }

    fn write(&self, ar: &mut impl Put, has_vertex_colors: bool) -> Result<()> {
        self.strip.write(ar)?;
        ar.put_u32(u32::from(self.is_lod_cooked_out))?;
        ar.put_u32(u32::from(self.is_inlined))?;
        write_u16_array(ar, &self.required_bones)?;
        let expected = !self.strip.audio_visual_stripped() && !self.is_lod_cooked_out;
        let rd = match (&self.render, expected) {
            (Some(rd), true) => rd,
            (None, false) => return Ok(()),
            _ => bail!("LOD render data presence disagrees with its flags"),
        };
        ar.put_i32(rd.sections.len() as i32)?;
        for s in &rd.sections {
            s.write(ar)?;
        }
        let has_cloth = rd.sections.iter().any(SkelRenderSection::has_cloth);
        write_u16_array(ar, &rd.active_bone_indices)?;
        ar.put_u32(rd.buffers_size)?;
        match (&rd.buffers, self.is_inlined) {
            (SkeletalMeshLodBuffers::Inline(d), true) => d.write(ar, has_vertex_colors, has_cloth),
            (
                SkeletalMeshLodBuffers::Streamed {
                    bulk_index,
                    availability,
                },
                false,
            ) => {
                ar.put_i32(*bulk_index)?;
                match availability {
                    Some(a) => a.write(ar, has_cloth),
                    None => Ok(()),
                }
            }
            _ => bail!("buffer form disagrees with the inlined flag"),
        }
    }
}

/// The whole tail of a `USkeletalMesh` export: 415 exports, 470 MiB.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `USkeletalMesh::Serialize` (SkeletalMesh.cpp).
pub struct SkeletalMeshTail {
    pub strip_flags: StripDataFlags,
    /// `ImportedBounds`, an `FBoxSphereBounds` at LWC precision.
    pub imported_bounds: BoxSphereBounds,
    pub materials: Vec<SkeletalMeshMaterial>,
    pub reference_skeleton: ReferenceSkeleton,
    pub cooked: u32,
    /// The render data, written only when cooked.
    pub render: Option<SkeletalMeshRenderData>,
    pub dummy_objs: Vec<i32>,
    /// `BodySetup`, written only when the mesh enables per-poly collision — a
    /// condition that lives in the property block.
    pub body_setup: Option<i32>,
}

#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMaterial` (SkeletalMaterial.h).
pub struct SkeletalMeshMaterial {
    pub material_interface: i32,
    pub slot_name: FName,
    /// The imported slot name only survives a cook that keeps editor data.
    pub imported_slot_name: Option<FName>,
    pub uv_channel_info: MeshUvChannelInfo,
}

#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FSkeletalMeshRenderData::Serialize` (SkeletalMeshRenderData.cpp).
pub struct SkeletalMeshRenderData {
    pub lods: Vec<SkeletalMeshLod>,
    pub nanite: NaniteResources,
    pub num_inlined_lods: u8,
    pub num_non_optional_lods: u8,
}

impl SkeletalMeshTail {
    pub fn read(r: &mut Reader, block: &PropertyBlock, ctx: TailContext) -> Result<Self> {
        let flag = |name: &str| matches!(block.get(name), Some(PropValue::Bool(true)));
        let strip_flags = StripDataFlags::read(r)?;
        let imported_bounds = {
            let mut b = BoxSphereBounds::default();
            b.serialize(r)?;
            b
        };
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "Materials", r.o - 4)?
        };
        let mut materials = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            let material_interface = r.i32()?;
            let slot_name = r.fname()?;
            let imported_slot_name = (r.u32()? != 0).then(|| r.fname()).transpose()?;
            materials.push(SkeletalMeshMaterial {
                material_interface,
                slot_name,
                imported_slot_name,
                uv_channel_info: {
                    let mut u = MeshUvChannelInfo::default();
                    u.serialize(r)?;
                    u
                },
            });
        }
        let reference_skeleton = ReferenceSkeleton::read(r)?;
        let cooked = r.u32()?;
        let render = (cooked != 0)
            .then(|| -> Result<SkeletalMeshRenderData> {
                let n = {
                    let n = r.i32()?;
                    super::super::limits::bounded(n, MAX_NATIVE_COUNT, "LODRenderData", r.o - 4)?
                };
                let mut lods = Vec::with_capacity(n.min(16));
                for _ in 0..n {
                    lods.push(SkeletalMeshLod::read(r, ctx, flag("bHasVertexColors"))?);
                }
                Ok(SkeletalMeshRenderData {
                    lods,
                    nanite: NaniteResources::read(r)?,
                    num_inlined_lods: r.u8()?,
                    num_non_optional_lods: r.u8()?,
                })
            })
            .transpose()?;
        let dummy_objs = read_i32_array(r, "legacy DummyObjs")?;
        let body_setup = flag("bEnablePerPolyCollision")
            .then(|| r.i32())
            .transpose()?;
        Ok(SkeletalMeshTail {
            strip_flags,
            imported_bounds,
            materials,
            reference_skeleton,
            cooked,
            render,
            dummy_objs,
            body_setup,
        })
    }

    pub fn write(&self, ar: &mut impl Put, block: &PropertyBlock) -> Result<()> {
        let flag = |name: &str| matches!(block.get(name), Some(PropValue::Bool(true)));
        self.strip_flags.write(ar)?;
        self.imported_bounds.clone().serialize(ar)?;
        ar.put_i32(self.materials.len() as i32)?;
        for m in &self.materials {
            ar.put_i32(m.material_interface)?;
            ar.put_fname(&m.slot_name)?;
            match &m.imported_slot_name {
                Some(n) => {
                    ar.put_u32(1)?;
                    ar.put_fname(n)?;
                }
                None => ar.put_u32(0)?,
            }
            m.uv_channel_info.clone().serialize(ar)?;
        }
        self.reference_skeleton.write(ar)?;
        ar.put_u32(self.cooked)?;
        match (&self.render, self.cooked != 0) {
            (Some(rd), true) => {
                ar.put_i32(rd.lods.len() as i32)?;
                for l in &rd.lods {
                    l.write(ar, flag("bHasVertexColors"))?;
                }
                rd.nanite.write(ar)?;
                ar.put_u8(rd.num_inlined_lods)?;
                ar.put_u8(rd.num_non_optional_lods)?;
            }
            (None, false) => {}
            _ => bail!("render data presence disagrees with the cooked flag"),
        }
        write_i32_array(ar, &self.dummy_objs)?;
        match (self.body_setup, flag("bEnablePerPolyCollision")) {
            (Some(v), true) => ar.put_i32(v)?,
            (None, false) => {}
            _ => bail!("body setup presence disagrees with the property block"),
        }
        Ok(())
    }
}
