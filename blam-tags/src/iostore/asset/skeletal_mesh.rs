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

use crate::iostore::object::ue_struct::MeshToMeshVertData;

use super::vertex_buffers::{decode_normal, decode_uv};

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

struct R<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> R<'a> {
    fn new(b: &'a [u8], p: usize) -> Self {
        Self { b, p }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.p.checked_add(n).and_then(|end| self.b.get(self.p..end)).ok_or_else(|| {
            anyhow::anyhow!("skeletal mesh: read past end at {} (+{n})", self.p)
        })?;
        self.p += n;
        Ok(s)
    }
    /// A count word, refused when negative. The counts come from package
    /// data, so a misread one must be an error, not a cast to a huge `usize`
    /// that a reservation aborts on or a multiply wraps.
    fn count(&mut self, what: &str) -> Result<usize> {
        let n = self.i32()?;
        usize::try_from(n).map_err(|_| anyhow::anyhow!("skeletal mesh: {what} is negative ({n})"))
    }
    /// `count` elements of `elem` bytes each, with the product checked.
    fn take_n(&mut self, count: usize, elem: usize) -> Result<&'a [u8]> {
        let n = count
            .checked_mul(elem)
            .ok_or_else(|| anyhow::anyhow!("skeletal mesh: element run overflows ({count} x {elem})"))?;
        self.take(n)
    }
    /// Whether `count` elements of at least `elem` bytes could still follow:
    /// the bound a reservation is checked against before it is made.
    fn fits(&self, count: usize, elem: usize) -> Result<()> {
        let left = self.b.len().saturating_sub(self.p);
        if count.checked_mul(elem).is_none_or(|n| n > left) {
            bail!("skeletal mesh: {count} elements of {elem} bytes do not fit the {left} left");
        }
        Ok(())
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    /// `FArchive` serializes `bool` as `int32`.
    fn boolean(&mut self) -> Result<bool> {
        Ok(self.i32()? != 0)
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n)?;
        Ok(())
    }
    fn peek_i32(&self, off: usize) -> Option<i32> {
        self.b
            .get(self.p + off..self.p + off + 4)
            .map(|s| i32::from_le_bytes(s.try_into().unwrap()))
    }
}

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

    let mut r = R::new(&tail, 0);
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
    let anchor = r.p;
    Ok((tail, anchor))
}

/// Decode a modern UE `FPackedNormal` component to `[-1, 1]`.
///
/// RenderingObjectVersion::IncreaseNormalPrecision stores the signed-normal
/// bit pattern directly. Rebias the sign bit before treating it as UNORM;
/// without this, CE normals point into unrelated octants and look inverted.
impl SkeletalMesh {
    /// Parse the highest LOD from a `USkeletalMesh` export body. `names` is
    /// the package name map (`FZenPackageHeader::name_map.copy_raw_names()`);
    /// `header_size` is `FZenPackageSummary::header_size` (export data start).
    pub fn from_package(package_bytes: &[u8], names: &[String], header_size: usize) -> Result<Self> {
        let (tail, anchor) = skeletal_mesh_tail(package_bytes, names, header_size)?;
        let mut r = R::new(&tail, anchor);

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
        let idx_elem = r.i32()? as usize;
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
        let _ = idx_elem;

        // FPositionVertexBuffer
        let _pos_stride = r.i32()?;
        let _pos_numverts = r.i32()?;
        let pos_elem = r.count("position element size")?;
        let pos_count = r.count("position count")?;
        if pos_elem != 12 {
            bail!("unexpected position element size {pos_elem}");
        }
        let positions: Vec<[f32; 3]> = r
            .take_n(pos_count, 12)?
            .as_chunks::<12>().0.iter()
            .map(|p| [0, 4, 8].map(|o| f32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]])))
            .collect();

        // FStaticMeshVertexBuffer (tangents + UVs)
        r.skip(2)?; // FStripDataFlags
        let num_uv = r.count("UV channel count")?;
        let _vb_numverts = r.i32()?;
        let _full_uv = r.boolean()?;
        let high_tangent = r.boolean()?;
        let tan_elem = r.count("tangent element size")?;
        let tan_count = r.count("tangent count")?;
        let tan_data = r.take_n(tan_count, tan_elem)?;
        let uv_elem = r.count("UV element size")?;
        let uv_count = r.count("UV count")?;
        let uv_data = r.take_n(uv_count, uv_elem)?;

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
        let nverts = pos_count;
        let idx_bytes = if use16_idx { 2 } else { 1 };
        let wt_bytes = if use16_wt { 2 } else { 1 };
        let stride = sw_maxinfl.saturating_mul(idx_bytes + wt_bytes);
        let mut vertices = Vec::with_capacity(nverts);
        // `v` addresses three vertex buffers in step.
        #[allow(clippy::needless_range_loop)]
        for v in 0..nverts {
            // Normal from tangent Z (second FPackedNormal / FPackedRGBA16N),
            // and UV from the first set: both bounds-checked by the shared
            // decoders, so a short buffer is an error rather than a panic.
            let normal = decode_normal(tan_data, v, tan_elem, high_tangent)
                .ok_or_else(|| anyhow::anyhow!("skeletal mesh: vertex {v} past the tangent buffer"))?;
            let uv = decode_uv(uv_data, v * num_uv, uv_elem)
                .ok_or_else(|| anyhow::anyhow!("skeletal mesh: vertex {v} past the UV buffer"))?;
            // Skin influences via the owning section's bone map.
            let sec = section_of(&sections, v as u32);
            let influences = decode_influences(
                sw_data, v, stride, sw_maxinfl, idx_bytes, wt_bytes, sec.map(|s| &s.bone_map),
            );
            vertices.push(SkelVertex { position: positions[v], normal, uv, influences });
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

#[allow(clippy::too_many_arguments)]
fn decode_influences(
    sw: &[u8],
    v: usize,
    stride: usize,
    maxinfl: usize,
    idx_bytes: usize,
    wt_bytes: usize,
    bone_map: Option<&Vec<u16>>,
) -> Vec<Influence> {
    // Saturating throughout: `maxinfl` and the stride come from the file, and
    // an offset that saturates fails the bounds check below like any other.
    let base = v.saturating_mul(stride);
    let mut out = Vec::new();
    for i in 0..maxinfl {
        let idx_off = base.saturating_add(i.saturating_mul(idx_bytes));
        let wt_off = base.saturating_add(maxinfl.saturating_mul(idx_bytes)).saturating_add(i.saturating_mul(wt_bytes));
        if wt_off.saturating_add(wt_bytes) > sw.len() || idx_off.saturating_add(idx_bytes) > sw.len() {
            break;
        }
        let local = if idx_bytes == 2 {
            u16::from_le_bytes([sw[idx_off], sw[idx_off + 1]])
        } else {
            sw[idx_off] as u16
        };
        let raw_w = if wt_bytes == 2 {
            u16::from_le_bytes([sw[wt_off], sw[wt_off + 1]]) as f32 / 65535.0
        } else {
            sw[wt_off] as f32 / 255.0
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
        let mut r = R::new(&bytes, 0);
        assert!(r.count("bone count").is_err());
        let r = R::new(&[0u8; 8], 0);
        assert!(r.fits(usize::MAX, 2).is_err());
        assert!(r.fits(4, 2).is_ok());
    }

    #[test]
    fn modern_packed_normals_rebase_the_signed_bit_pattern() {
        let low_positive_x = [0, 0, 0, 0, 0x7f, 0, 0, 0];
        let normal = decode_normal(&low_positive_x, 0, 8, false).unwrap();
        assert!(normal[0] > 0.999);
        assert!(normal[1].abs() < 0.01 && normal[2].abs() < 0.01);

        let mut high_positive_x = [0u8; 16];
        high_positive_x[8..10].copy_from_slice(&0x7fffu16.to_le_bytes());
        let normal = decode_normal(&high_positive_x, 0, 16, true).unwrap();
        assert!(normal[0] > 0.999);
        assert!(normal[1].abs() < 0.001 && normal[2].abs() < 0.001);

        let low_negative_x = [0, 0, 0, 0, 0x80, 0, 0, 0];
        assert!(decode_normal(&low_negative_x, 0, 8, false).unwrap()[0] < -0.999);
    }
}
