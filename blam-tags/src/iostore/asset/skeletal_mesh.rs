//! Reader for cooked UE5 `USkeletalMesh` render geometry inside IoStore
//! packages — positions, indices, UVs, normals, and skin weights — for the
//! highest LOD. Campaign Evolved (UE 5.5.4) layout, validated byte-exact
//! against real meshes.
//!
//! The native `FSkeletalMeshRenderData` is reached by decoding the
//! `USkeletalMesh` export's property block against the bundled `.usmap` and
//! reading the fixed fields of its native tail up to the `FReferenceSkeleton`
//! (see `skeletal_mesh_tail`). An earlier version scanned for a plausible bone
//! run instead, which could not find a skeleton of fewer than eight bones.

use anyhow::{bail, Result};

use crate::io::slice;
use crate::io::Endian;
use crate::iostore::object::ue_struct::MeshToMeshVertData;

use super::vertex_buffers::{read_position_buffer, MeshReader, TangentUvBuffer};

/// One bone of the mesh's reference skeleton.
#[derive(Debug, Clone)]
pub struct SkelBone {
    pub name: String,
    /// Parent bone index, or `-1` for the root.
    pub parent: i32,
    /// Reference (bind) pose, parent-local: `FQuat` (x,y,z,w) + `FVector`.
    /// This is the UE skeleton's bind pose the static components attach to,
    /// which can differ from the classic skeleton_model tag's bind pose.
    pub rest_rotation: [f32; 4],
    pub rest_translation: [f32; 3],
}

/// A render section: a contiguous vertex/triangle range bound to one
/// material and a section-local bone map.
#[derive(Debug, Clone)]
pub struct SkelSection {
    pub material_index: u16,
    pub base_index: u32,
    pub num_triangles: u32,
    pub base_vertex: u32,
    pub num_vertices: u32,
    /// Section-local slot → global reference-skeleton bone index.
    pub bone_map: Vec<u16>,
}

/// A skin influence: a global bone index and its normalized weight.
#[derive(Debug, Clone, Copy)]
pub struct Influence {
    pub bone: u16,
    pub weight: f32,
}

/// One vertex of the render mesh.
#[derive(Debug, Clone)]
pub struct SkelVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// First UV set, in Unreal's convention (V runs down from a top-left
    /// origin). Not flipped here: the JMS writers flip V themselves and ActorX
    /// keeps it as it is.
    pub uv: [f32; 2],
    /// Non-zero influences, bones as global reference-skeleton indices.
    pub influences: Vec<Influence>,
}

/// The parsed highest-LOD render mesh.
#[derive(Debug)]
pub struct SkeletalMesh {
    pub bones: Vec<SkelBone>,
    pub sections: Vec<SkelSection>,
    /// Triangle indices into `vertices`.
    pub indices: Vec<u32>,
    pub vertices: Vec<SkelVertex>,
}

/// The name the reader's errors carry.
const WHAT: &str = "skeletal mesh";

/// The `USkeletalMesh` export's native tail, and where its `FReferenceSkeleton`
/// starts inside it.
///
/// Read, not scanned. The tail begins with `USkeletalMesh::Serialize`'s own
/// fields — `FStripDataFlags` (2 bytes), `ImportedBounds` as an LWC
/// `FBoxSphereBounds` (56 bytes), then the `Materials` array — exactly as the
/// corpus-verified tail walker reads them (`tails.rs`, the `SkeletalMesh` arm),
/// and the reference skeleton follows. Scanning for a plausible bone run
/// instead needed a floor of eight bones not to match by chance, which left
/// every smaller rig (several shipped translucent weapon meshes among them)
/// with no anchor at all.
fn skeletal_mesh_tail(package_bytes: &[u8], names: &[String], header_size: usize) -> Result<(Vec<u8>, usize)> {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
    use crate::iostore::object::export::read_export;
    use crate::iostore::object::usmap::Usmap;
    use crate::iostore::package::ue_types::FPackageObjectIndex;
    use crate::iostore::package::zen::FZenPackageHeader;

    let header = FZenPackageHeader::deserialize(
        &mut std::io::Cursor::new(package_bytes),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )?;
    let class = FPackageObjectIndex::create_script_import("/Script/Engine.SkeletalMesh").raw_index();
    let export = header
        .export_map
        .iter()
        .find(|ex| ex.class_index.raw_index() == class)
        .ok_or_else(|| anyhow::anyhow!("the package has no SkeletalMesh export"))?;
    let start = usize::try_from(export.cooked_serial_offset)
        .ok()
        .and_then(|offset| header_size.checked_add(offset));
    let payload = start
        .zip(usize::try_from(export.cooked_serial_size).ok())
        .and_then(|(start, size)| package_bytes.get(start..start.checked_add(size)?))
        .ok_or_else(|| anyhow::anyhow!("the SkeletalMesh export runs past the package"))?;
    let usmap = Usmap::meteorite_shared().ok_or_else(|| anyhow::anyhow!("bundled usmap"))?;
    let tail = read_export(payload, names, usmap, "SkeletalMesh", export.object_flags)?.tail;

    let mut r = MeshReader::new(&tail, 0, WHAT);
    r.skip(2)?; // FStripDataFlags
    r.skip(56)?; // ImportedBounds: FBoxSphereBounds, LWC doubles
    let materials = r.count("material count")?;
    for _ in 0..materials {
        r.skip(4)?; // MaterialInterface
        r.skip(8)?; // MaterialSlotName
        // The imported slot name survives only a cook that keeps editor data,
        // and the flag saying so is itself serialized.
        if r.u32()? != 0 {
            r.skip(8)?; // ImportedMaterialSlotName
        }
        r.skip(24)?; // FMeshUVChannelInfo: two 32-bit bools and four floats
    }
    let anchor = r.position();
    Ok((tail, anchor))
}

impl SkeletalMesh {
    /// Parse the highest LOD from a `USkeletalMesh` export body. `names` is
    /// the package name map (`FZenPackageHeader::name_map.copy_raw_names()`);
    /// `header_size` is `FZenPackageSummary::header_size` (export data start).
    pub fn from_package(package_bytes: &[u8], names: &[String], header_size: usize) -> Result<Self> {
        let (tail, anchor) = skeletal_mesh_tail(package_bytes, names, header_size)?;
        Self::read_render_data(&tail, anchor, names)
    }

    /// Read the `FReferenceSkeleton` at `anchor` in the export's native tail
    /// and the highest LOD's render data after it.
    fn read_render_data(tail: &[u8], anchor: usize, names: &[String]) -> Result<Self> {
        let mut r = MeshReader::new(tail, anchor, WHAT);

        // FReferenceSkeleton: FMeshBoneInfo[], FTransform[] refpose, TMap.
        let nbones = r.count("bone count")?;
        r.fits(nbones, 12)?;
        let mut bones = Vec::with_capacity(nbones);
        for _ in 0..nbones {
            let name_idx = r.i32()? as usize;
            let number = r.i32()?;
            let parent = r.i32()?;
            // An `FName`'s number is its `_N` suffix plus one, so `b_finger_1`
            // and `b_finger_2` share a base entry and differ only here.
            let base = names.get(name_idx).map(String::as_str).unwrap_or_default();
            let name = if number > 0 { format!("{base}_{}", number - 1) } else { base.to_owned() };
            bones.push(SkelBone {
                name,
                parent,
                rest_rotation: [0.0, 0.0, 0.0, 1.0],
                rest_translation: [0.0; 3],
            });
        }
        let refpose_n = r.count("reference pose count")?;
        // FTransform size: LWC double (80) vs float (40), by which makes the
        // following map count read back nbones.
        let tsize = [80usize, 40]
            .into_iter()
            .find(|&ts| refpose_n.checked_mul(ts).and_then(|at| r.peek_i32(at)) == Some(nbones as i32))
            .ok_or_else(|| anyhow::anyhow!("could not determine FTransform size"))?;
        // FTransform = FQuat rotation + FVector translation + FVector scale.
        for i in 0..refpose_n {
            let (rot, trans) = if tsize == 80 {
                let rot = [r.f64()? as f32, r.f64()? as f32, r.f64()? as f32, r.f64()? as f32];
                let trans = [r.f64()? as f32, r.f64()? as f32, r.f64()? as f32];
                let _scale = (r.f64()?, r.f64()?, r.f64()?);
                (rot, trans)
            } else {
                let rot = [r.f32()?, r.f32()?, r.f32()?, r.f32()?];
                let trans = [r.f32()?, r.f32()?, r.f32()?];
                let _scale = (r.f32()?, r.f32()?, r.f32()?);
                (rot, trans)
            };
            if let Some(b) = bones.get_mut(i) {
                b.rest_rotation = rot;
                b.rest_translation = trans;
            }
        }
        let map_n = r.count("bone name map count")?;
        r.take_n(map_n, 12)?; // FName(8) + i32(4)

        let _b_cooked = r.boolean()?;
        let num_lods = r.i32()?;
        if !(1..=16).contains(&num_lods) {
            bail!("implausible NumLODs {num_lods} — layout drift");
        }

        // LOD 0 (highest detail).
        r.skip(2)?; // FStripDataFlags
        let lod_cooked_out = r.boolean()?;
        let inlined = r.boolean()?;
        if lod_cooked_out {
            bail!("LOD0 is cooked out");
        }
        let req = r.count("required bone count")?;
        r.take_n(req, 2)?; // RequiredBones (u16[])

        let nsec = r.i32()?;
        if !(0..=256).contains(&nsec) {
            bail!("implausible section count {nsec}");
        }
        let mut sections = Vec::with_capacity(nsec as usize);
        for _ in 0..nsec {
            let _sg = r.u8()?;
            let sclass = r.u8()?;
            let material_index = r.i16()? as u16;
            let base_index = r.u32()?;
            let num_triangles = r.u32()?;
            let _brecompute = r.boolean()?;
            let _recompute_mask = r.u8()?; // RecomputeTangentsVertexMaskChannel
            let _bcast = r.boolean()?;
            let _bvisrt = r.boolean()?;
            let base_vertex = r.u32()?;
            let cloth_outer = r.i32()?;
            for _ in 0..cloth_outer {
                let inner = r.count("cloth mapping count")?;
                r.take_n(inner, MeshToMeshVertData::SIZE)?;
            }
            let bonemap_n = r.count("bone map count")?;
            let bone_map: Vec<u16> = r
                .take_n(bonemap_n, 2)?
                .as_chunks::<2>().0.iter()
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            let num_vertices = r.u32()?;
            let _max_influences = r.i32()?;
            let _corr_cloth = r.i16()?;
            r.skip(20)?; // FClothingSectionData: FGuid(16) + i32
            if sclass & 1 == 0 {
                let dv = r.count("duplicated vertex count")?;
                r.take_n(dv, 4)?; // DupVertData
                let dvi = r.count("duplicated vertex index count")?;
                r.take_n(dvi, 8)?; // DupVertIndexData
            }
            let _b_disabled = r.boolean()?;
            sections.push(SkelSection {
                material_index,
                base_index,
                num_triangles,
                base_vertex,
                num_vertices,
                bone_map,
            });
        }

        let active_n = r.count("active bone count")?;
        r.take_n(active_n, 2)?; // ActiveBoneIndices
        let _buffers_size = r.u32()?;
        if !inlined {
            bail!("LOD0 is not inlined (streamed to .ubulk) — not yet supported");
        }

        // SerializeStreamedData
        r.skip(2)?; // FStripDataFlags
        // FMultisizeIndexContainer
        let data_size = r.u8()?;
        // The bulk array's element size; read past, not checked against
        // `data_size` (which picks the index width below).
        let _element_size = r.i32()?;
        let idx_count = r.count("index count")?;
        r.fits(idx_count, 2)?;
        let mut indices = Vec::with_capacity(idx_count);
        for _ in 0..idx_count {
            match data_size {
                2 => indices.push(r.u16()? as u32),
                4 => indices.push(r.u32()?),
                n => bail!("unexpected index DataSize {n}"),
            }
        }

        // FPositionVertexBuffer, then FStaticMeshVertexBuffer (tangents + UVs).
        let positions = read_position_buffer(&mut r)?;
        let tangents_uvs = TangentUvBuffer::read(&mut r)?;

        // FSkinWeightVertexBuffer
        r.skip(2)?; // FStripDataFlags
        let var_bones = r.boolean()?;
        // A variable-influence mesh keeps each vertex's weight offset and count
        // in a lookup buffer after the data; read at a fixed stride it would
        // decode wrong bones and weights without an error.
        if var_bones {
            bail!("skin weights with variable bones per vertex are not supported");
        }
        let sw_maxinfl = r.u32()? as usize;
        let _sw_numbones = r.u32()?;
        let _sw_numverts = r.u32()?;
        let use16_idx = r.boolean()?;
        let use16_wt = r.boolean()?;
        let sw_elem = r.count("skin weight element size")?;
        let sw_count = r.count("skin weight count")?;
        let sw_data = r.take_n(sw_count, sw_elem)?;

        // Assemble vertices.
        let nverts = positions.len();
        let idx_bytes = if use16_idx { 2 } else { 1 };
        let wt_bytes = if use16_wt { 2 } else { 1 };
        let stride = sw_maxinfl.saturating_mul(idx_bytes + wt_bytes);
        let mut vertices = Vec::with_capacity(nverts);
        // `v` addresses three vertex buffers in step.
        for (v, &position) in positions.iter().enumerate() {
            // Normal from tangent Z (second FPackedNormal / FPackedRGBA16N),
            // and UV from the first set: both bounds-checked by the shared
            // decoders, so a short buffer is an error rather than a panic.
            let normal = tangents_uvs
                .normal(v)
                .ok_or_else(|| anyhow::anyhow!("{WHAT}: vertex {v} past the tangent buffer"))?;
            let uv = v
                .checked_mul(tangents_uvs.num_uv)
                .and_then(|item| tangents_uvs.uv(item))
                .ok_or_else(|| anyhow::anyhow!("{WHAT}: vertex {v} past the UV buffer"))?;
            // Skin influences via the owning section's bone map.
            let sec = section_of(&sections, v as u32);
            let influences = decode_influences(
                sw_data, v, stride, sw_maxinfl, idx_bytes, wt_bytes, sec.map(|s| s.bone_map.as_slice()),
            );
            vertices.push(SkelVertex { position, normal, uv, influences });
        }

        Ok(SkeletalMesh { bones, sections, indices, vertices })
    }
}

fn section_of(sections: &[SkelSection], v: u32) -> Option<&SkelSection> {
    sections
        .iter()
        .find(|s| v >= s.base_vertex && u64::from(v) < u64::from(s.base_vertex) + u64::from(s.num_vertices))
        .or_else(|| sections.first())
}

fn decode_influences(
    sw: &[u8],
    v: usize,
    stride: usize,
    maxinfl: usize,
    idx_bytes: usize,
    wt_bytes: usize,
    bone_map: Option<&[u16]>,
) -> Vec<Influence> {
    // Saturating throughout: `maxinfl` and the stride come from the file, and
    // an offset that saturates fails the bounds check below like any other.
    let base = v.saturating_mul(stride);
    let mut out = Vec::new();
    for i in 0..maxinfl {
        let idx_off = base.saturating_add(i.saturating_mul(idx_bytes));
        let wt_off = base.saturating_add(maxinfl.saturating_mul(idx_bytes)).saturating_add(i.saturating_mul(wt_bytes));
        let local = if idx_bytes == 2 { slice::u16_at(sw, idx_off, Endian::Le) } else { slice::u8_at(sw, idx_off).map(u16::from) };
        let raw_w = if wt_bytes == 2 {
            slice::u16_at(sw, wt_off, Endian::Le).map(|w| w as f32 / 65535.0)
        } else {
            slice::u8_at(sw, wt_off).map(|w| w as f32 / 255.0)
        };
        let (Ok(local), Ok(raw_w)) = (local, raw_w) else {
            break;
        };
        if raw_w <= 0.0 {
            continue;
        }
        let bone = bone_map.and_then(|m| m.get(local as usize).copied()).unwrap_or(local);
        out.push(Influence { bone, weight: raw_w });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A section whose vertex range runs past `u32::MAX` is matched without
    /// overflowing, and negative counts are refused by the reader.
    #[test]
    fn sections_and_counts_from_a_misanchor_do_not_overflow() {
        let section = SkelSection {
            material_index: 0,
            base_index: 0,
            num_triangles: 0,
            base_vertex: u32::MAX - 1,
            num_vertices: 10,
            bone_map: Vec::new(),
        };
        assert!(section_of(std::slice::from_ref(&section), u32::MAX).is_some_and(|s| s.base_vertex == u32::MAX - 1));
        let bytes = (-5i32).to_le_bytes();
        let mut r = MeshReader::new(&bytes, 0, WHAT);
        assert!(r.count("bone count").is_err());
        let r = MeshReader::new(&[0u8; 8], 0, WHAT);
        assert!(r.fits(usize::MAX, 2).is_err());
        assert!(r.fits(4, 2).is_ok());
    }

    /// A one-bone, one-triangle LOD in the layout `read_render_data` reads,
    /// from the reference skeleton to the skin weights.
    fn one_triangle_render_data() -> Vec<u8> {
        let mut b = Vec::new();
        let i32s = |b: &mut Vec<u8>, words: &[i32]| words.iter().for_each(|w| b.extend(w.to_le_bytes()));
        let f32s = |b: &mut Vec<u8>, words: &[f32]| words.iter().for_each(|w| b.extend(w.to_le_bytes()));
        // FReferenceSkeleton: one bone, one float FTransform, a one-entry map.
        i32s(&mut b, &[1, 0, 0, -1, 1]);
        f32s(&mut b, &[0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 1.0]);
        i32s(&mut b, &[1, 0, 0, 0]);
        // bCooked, NumLODs, then LOD 0: strip flags, not cooked out, inlined,
        // no required bones. (One would put the section count, 1, eighty
        // bytes past the pose, where the reader would take the pose's
        // transforms for double-precision ones.)
        i32s(&mut b, &[0, 1]);
        b.extend([0, 0]);
        i32s(&mut b, &[0, 1, 0]);
        // One section: rigid class (no duplicated-vertex arrays), material 0,
        // one triangle over vertices 0..3, a one-slot bone map.
        i32s(&mut b, &[1]);
        b.extend([0, 1, 0, 0]);
        i32s(&mut b, &[0, 1, 0]);
        b.push(0);
        i32s(&mut b, &[0, 0, 0, 0, 1]);
        b.extend([0, 0]);
        i32s(&mut b, &[3, 1]);
        b.extend([0; 2 + 20]);
        i32s(&mut b, &[0]);
        // No active bones, buffer size, then the streamed data: 16-bit indices.
        i32s(&mut b, &[0, 0]);
        b.extend([0, 0, 2]);
        i32s(&mut b, &[2, 3]);
        [0u16, 1, 2].iter().for_each(|i| b.extend(i.to_le_bytes()));
        // Positions.
        i32s(&mut b, &[12, 3, 12, 3]);
        f32s(&mut b, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        // Tangents (two packed normals each) and half-float UVs.
        b.extend([0, 0]);
        i32s(&mut b, &[1, 3, 0, 0, 8, 3]);
        b.extend([0, 0, 0, 0, 0, 0, 0x7f, 0].repeat(3));
        i32s(&mut b, &[4, 3]);
        b.extend([0u8; 12]);
        // Skin weights: one 8-bit influence per vertex, fully weighted.
        b.extend([0, 0]);
        i32s(&mut b, &[0, 1, 1, 3, 0, 0, 2, 3]);
        b.extend([0, 255].repeat(3));
        b
    }

    #[test]
    fn a_skeletal_lod_cut_short_at_any_length_is_an_error_not_a_panic() {
        let names = ["root".to_owned()];
        let data = one_triangle_render_data();
        let mesh = SkeletalMesh::read_render_data(&data, 0, &names).expect("the whole LOD reads");
        assert_eq!(mesh.bones.len(), 1);
        assert_eq!(mesh.bones[0].name, "root");
        assert_eq!(mesh.bones[0].rest_translation, [1.0, 2.0, 3.0]);
        assert_eq!(mesh.indices, [0, 1, 2]);
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.vertices[1].position, [1.0, 0.0, 0.0]);
        assert!(mesh.vertices[0].normal[2] > 0.999, "{:?}", mesh.vertices[0].normal);
        assert_eq!(mesh.vertices[2].influences.len(), 1);
        assert_eq!(mesh.vertices[2].influences[0].weight, 1.0);
        for len in 0..data.len() {
            assert!(SkeletalMesh::read_render_data(&data[..len], 0, &names).is_err(), "cut at {len}");
        }
    }
}
