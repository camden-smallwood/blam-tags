//! Chaos tails: implicit objects, managed arrays and the geometry collection.

use super::*;

/// A Chaos shared pointer as written by `FChaosArchive`.
///
/// The tag is an object-graph identity: the *first* time a tag appears its object
/// follows, and a repeat is a back-reference with nothing behind it. So the model
/// records whether the payload was there rather than re-deriving it, which is
/// what lets a single pointer be written without replaying the whole graph.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FChaosArchive` shared-pointer tagging (ChaosArchive.h).
pub struct ChaosPtr {
    pub present: bool,
    pub tag: Option<i32>,
    /// The object's own bytes — Chaos's recursive implicit-object or BVH
    /// encoding, kept whole. Its own serializer owns the interior.
    pub payload: Option<Vec<u8>>,
}

impl ChaosPtr {
    fn read(
        r: &mut Reader,
        seen: &mut std::collections::HashSet<i32>,
        read_body: impl FnOnce(&mut Reader) -> Result<()>,
    ) -> Result<Self> {
        if r.u32()? == 0 {
            return Ok(ChaosPtr {
                present: false,
                tag: None,
                payload: None,
            });
        }
        let tag = r.i32()?;
        if !seen.insert(tag) {
            return Ok(ChaosPtr {
                present: true,
                tag: Some(tag),
                payload: None,
            });
        }
        let at = r.o;
        read_body(r)?;
        Ok(ChaosPtr {
            present: true,
            tag: Some(tag),
            payload: Some(r.b[at..r.o].to_vec()),
        })
    }

    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        if !self.present {
            return ar.u32(&mut 0);
        }
        ar.u32(&mut 1)?;
        let Some(tag) = self.tag else {
            bail!("a present Chaos pointer has no tag")
        };
        ar.i32(&mut tag.to_owned())?;
        if let Some(p) = &self.payload {
            let n = p.len();
            ar.put_bytes(p, n)?;
        }
        Ok(())
    }
}

/// One attribute's values inside an `FManagedArrayCollection`.
///
/// `FManagedArrayCollection` is a tagged union: the attribute's `EManagedArrayType`
/// id picks the element type, exactly as it does in the engine. So this is an
/// enum over the element types the corpus actually contains
/// (`ce_managed_array_census`), and an id outside that set is an error rather
/// than an untyped span — a new type should announce itself, not decode to
/// bytes that look fine.
///
/// The bulk kinds keep the element size the stream declares. It is real data
/// there — `TryBulkSerializeManagedArray` writes it — and deriving it from the
/// Rust type would silently paper over a disagreement.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `EManagedArrayType` (ManagedArrayTypeValues.inl).
pub enum ManagedArrayValues {
    Vector {
        element_size: i32,
        items: Vec<Vector3f>,
    },
    IntVector {
        element_size: i32,
        items: Vec<Int32Vector>,
    },
    Vector2D {
        element_size: i32,
        items: Vec<Vector2f>,
    },
    Int32 {
        element_size: i32,
        items: Vec<i32>,
    },
    Bool {
        element_size: i32,
        items: Vec<u8>,
    },
    Float {
        element_size: i32,
        items: Vec<f32>,
    },
    LinearColor(Vec<LinearColor>),
    /// `Transform` is the LWC-double form, `Transform3f` the float one; both
    /// decode to the same type and remember which width to write.
    Transform {
        double: bool,
        items: Vec<Transform>,
    },
    MeshSection(Vec<GeometryCollectionSection>),
    Box(Vec<Box3d>),
    Strings(Vec<FStr>),
    /// `IntArray` — an array of arrays.
    IntArray(Vec<Vec<i32>>),
    /// Chaos implicit objects or BVH particles, one shared pointer each.
    ChaosPointers(Vec<ChaosPtr>),
}

/// One attribute of an `FManagedArrayCollection`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FManagedArrayCollection::Serialize` (ManagedArrayCollection.cpp).
pub struct ManagedArrayAttribute {
    pub name: FName,
    pub group: FName,
    pub value_type_version: i32,
    pub type_id: i32,
    pub group_index_dependency: FName,
    pub persistent: u32,
    pub array_version: i32,
    pub values: ManagedArrayValues,
}

/// `FManagedArrayCollection` — the attribute store a geometry collection is
/// built out of.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FManagedArrayCollection::Serialize` (ManagedArrayCollection.cpp).
pub struct ManagedArrayCollection {
    pub version: i32,
    /// An `FName` key and its `FGroupInfo` — a version and a size.
    pub groups: Vec<(FName, i32, i32)>,
    pub attributes: Vec<ManagedArrayAttribute>,
}

impl ManagedArrayCollection {
    fn read(r: &mut Reader) -> Result<Self> {
        use super::super::tails::{MANAGED_ARRAY_TYPES, read_bvh_particles, read_chaos_implicit_object};
        let version = r.i32()?;
        let n = bounded_count(r.i32()?, "collection groups", r.o - 4)?;
        let mut groups = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            groups.push((r.fname()?, r.i32()?, r.i32()?));
        }
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "collection attributes", r.o - 4)?
        };
        // One dedup set for the whole collection: a Chaos tag seen under one
        // attribute is a back-reference when it reappears under another.
        let mut seen = std::collections::HashSet::new();
        let mut attributes = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            let name = r.fname()?;
            let group = r.fname()?;
            let value_type_version = r.i32()?;
            let type_id = r.i32()?;
            let group_index_dependency = r.fname()?;
            let persistent = r.u32()?;
            let ty = MANAGED_ARRAY_TYPES
                .get(type_id as usize)
                .copied()
                .unwrap_or("?");
            let array_version = r.i32()?;
            // Bulk kinds are self-describing: the stream writes an element
            // size and a count, and the size is kept because it is data.
            let bulk = |r: &mut Reader, expect: usize| -> Result<(i32, usize)> {
                let element_size = r.i32()?;
                let n = r.i32()?;
                if element_size < 0 || n < 0 {
                    bail!(
                        "implausible bulk managed array {element_size}x{n} @ {}",
                        r.o - 8
                    );
                }
                // The declared width is the authority. Decoding `n` elements at
                // the Rust type's width when the file says otherwise desyncs the
                // whole collection, so a disagreement is an error that names
                // both numbers rather than a silent misread.
                if n > 0 && element_size as usize != expect {
                    bail!(
                        "managed array of {ty} declares {element_size}-byte elements, \
                         the model has {expect} @ {}",
                        r.o - 8
                    );
                }
                Ok((element_size, n as usize))
            };
            let values = match ty {
                "Vector" => {
                    let (element_size, n) = bulk(r, Vector3f::SIZE)?;
                    ManagedArrayValues::Vector {
                        element_size,
                        items: read_vec(r, ty, n)?,
                    }
                }
                "IntVector" => {
                    let (element_size, n) = bulk(r, Int32Vector::SIZE)?;
                    ManagedArrayValues::IntVector {
                        element_size,
                        items: read_vec(r, ty, n)?,
                    }
                }
                "Vector2D" => {
                    let (element_size, n) = bulk(r, Vector2f::SIZE)?;
                    ManagedArrayValues::Vector2D {
                        element_size,
                        items: read_vec(r, ty, n)?,
                    }
                }
                "Int32" => {
                    let (element_size, n) = bulk(r, 4)?;
                    let items = (0..n).map(|_| r.i32()).collect::<Result<_>>()?;
                    ManagedArrayValues::Int32 {
                        element_size,
                        items,
                    }
                }
                "Bool" => {
                    let (element_size, n) = bulk(r, 1)?;
                    ManagedArrayValues::Bool {
                        element_size,
                        items: r.take(n)?.to_vec(),
                    }
                }
                "Float" => {
                    let (element_size, n) = bulk(r, 4)?;
                    let items = (0..n).map(|_| r.f32()).collect::<Result<_>>()?;
                    ManagedArrayValues::Float {
                        element_size,
                        items,
                    }
                }
                "String" => {
                    let n = bounded_count(r.i32()?, "collection strings", r.o - 4)?;
                    ManagedArrayValues::Strings((0..n).map(|_| r.fstring()).collect::<Result<_>>()?)
                }
                "LinearColor" => {
                    let n = bounded_count(r.i32()?, ty, r.o - 4)?;
                    ManagedArrayValues::LinearColor(read_vec(r, ty, n)?)
                }
                "MeshSection" => {
                    let n = bounded_count(r.i32()?, ty, r.o - 4)?;
                    ManagedArrayValues::MeshSection(read_vec(r, ty, n)?)
                }
                "Box" => {
                    let n = bounded_count(r.i32()?, ty, r.o - 4)?;
                    ManagedArrayValues::Box(read_vec(r, ty, n)?)
                }
                "Transform" | "Transform3f" => {
                    let double = ty == "Transform";
                    let width = if double {
                        Transform::SIZE_DOUBLE
                    } else {
                        Transform::SIZE_FLOAT
                    };
                    let n = bounded_count(r.i32()?, ty, r.o - 4)?;
                    let mut items = Vec::with_capacity(crate::io::limits::prealloc(n));
                    for _ in 0..n {
                        let mut t = Transform::default();
                        t.serialize(r, width)?;
                        items.push(t);
                    }
                    ManagedArrayValues::Transform { double, items }
                }
                "IntArray" => {
                    let n = bounded_count(r.i32()?, "collection nested array", r.o - 4)?;
                    let mut arrays = Vec::with_capacity(n.min(256));
                    for _ in 0..n {
                        arrays.push(read_i32_array(r, "collection nested element")?);
                    }
                    ManagedArrayValues::IntArray(arrays)
                }
                "ImplicitObjectRefCountedPtr" | "ConvexRefCountedPtr" => {
                    let n = bounded_count(r.i32()?, "collection implicit objects", r.o - 4)?;
                    let mut ptrs = Vec::with_capacity(n.min(256));
                    for _ in 0..n {
                        ptrs.push(ChaosPtr::read(r, &mut seen, read_chaos_implicit_object)?);
                    }
                    ManagedArrayValues::ChaosPointers(ptrs)
                }
                "BVHParticlesFloat3UniquePointer" => {
                    let n = bounded_count(r.i32()?, "collection BVH particles", r.o - 4)?;
                    let mut ptrs = Vec::with_capacity(n.min(256));
                    for _ in 0..n {
                        ptrs.push(ChaosPtr::read(r, &mut seen, read_bvh_particles)?);
                    }
                    ManagedArrayValues::ChaosPointers(ptrs)
                }
                _ => bail!("unmodeled managed array type {ty} ({type_id}) @ {}", r.o),
            };
            attributes.push(ManagedArrayAttribute {
                name,
                group,
                value_type_version,
                type_id,
                group_index_dependency,
                persistent,
                array_version,
                values,
            });
        }
        Ok(ManagedArrayCollection {
            version,
            groups,
            attributes,
        })
    }

    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut self.version.to_owned())?;
        ar.i32(&mut (self.groups.len() as i32))?;
        for (name, version, size) in &self.groups {
            ar.fname(&mut name.clone())?;
            ar.i32(&mut version.to_owned())?;
            ar.i32(&mut size.to_owned())?;
        }
        ar.i32(&mut (self.attributes.len() as i32))?;
        for a in &self.attributes {
            ar.fname(&mut a.name.clone())?;
            ar.fname(&mut a.group.clone())?;
            ar.i32(&mut a.value_type_version.to_owned())?;
            ar.i32(&mut a.type_id.to_owned())?;
            ar.fname(&mut a.group_index_dependency.clone())?;
            ar.u32(&mut a.persistent.to_owned())?;
            ar.i32(&mut a.array_version.to_owned())?;
            match &a.values {
                ManagedArrayValues::Vector {
                    element_size,
                    items,
                } => {
                    check_managed_width(*element_size, items.len(), Vector3f::SIZE)?;
                    ar.i32(&mut element_size.to_owned())?;
                    write_run_counted(ar, items)?;
                }
                ManagedArrayValues::IntVector {
                    element_size,
                    items,
                } => {
                    check_managed_width(*element_size, items.len(), Int32Vector::SIZE)?;
                    ar.i32(&mut element_size.to_owned())?;
                    write_run_counted(ar, items)?;
                }
                ManagedArrayValues::Vector2D {
                    element_size,
                    items,
                } => {
                    check_managed_width(*element_size, items.len(), Vector2f::SIZE)?;
                    ar.i32(&mut element_size.to_owned())?;
                    write_run_counted(ar, items)?;
                }
                ManagedArrayValues::Int32 {
                    element_size,
                    items,
                } => {
                    check_managed_width(*element_size, items.len(), 4)?;
                    ar.i32(&mut element_size.to_owned())?;
                    write_i32_array(ar, items)?;
                }
                ManagedArrayValues::Bool {
                    element_size,
                    items,
                } => {
                    check_managed_width(*element_size, items.len(), 1)?;
                    ar.i32(&mut element_size.to_owned())?;
                    write_byte_array(ar, items)?;
                }
                ManagedArrayValues::Float {
                    element_size,
                    items,
                } => {
                    check_managed_width(*element_size, items.len(), 4)?;
                    ar.i32(&mut element_size.to_owned())?;
                    ar.i32(&mut (items.len() as i32))?;
                    for v in items {
                        ar.f32(&mut v.to_owned())?;
                    }
                }
                ManagedArrayValues::Strings(v) => {
                    ar.i32(&mut (v.len() as i32))?;
                    for x in v {
                        ar.fstring(&mut x.clone())?;
                    }
                }
                ManagedArrayValues::LinearColor(v) => write_vec(ar, v)?,
                ManagedArrayValues::MeshSection(v) => write_vec(ar, v)?,
                ManagedArrayValues::Box(v) => write_vec(ar, v)?,
                ManagedArrayValues::Transform { double, items } => {
                    let width = if *double {
                        Transform::SIZE_DOUBLE
                    } else {
                        Transform::SIZE_FLOAT
                    };
                    ar.i32(&mut (items.len() as i32))?;
                    for t in items {
                        t.clone().serialize(ar, width)?;
                    }
                }
                ManagedArrayValues::IntArray(arrays) => {
                    ar.i32(&mut (arrays.len() as i32))?;
                    for inner in arrays {
                        write_i32_array(ar, inner)?;
                    }
                }
                ManagedArrayValues::ChaosPointers(v) => {
                    ar.i32(&mut (v.len() as i32))?;
                    for p in v {
                        p.write(ar)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// `FGeometryCollectionMeshResources` plus its description.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FGeometryCollectionMeshResources::Serialize` (GeometryCollectionRenderData.h).
pub struct GeometryCollectionMesh {
    /// The index buffer comes **first** here, unlike `FStaticMeshLODResources`,
    /// and each buffer writes its own strip flags because they are serialized
    /// individually rather than under one shared set.
    pub index_buffer: RawStaticIndexBuffer,
    /// `FPositionVertexBuffer::Serialize` has **no** strip flags.
    pub position_stride: i32,
    pub position_num_vertices: i32,
    pub positions: BulkArray,
    pub vertex_strip: StripDataFlags,
    pub num_tex_coords: i32,
    pub vertex_num_vertices: i32,
    pub use_full_precision_uvs: u32,
    pub use_high_precision_tangent_basis: u32,
    pub tangents_and_uvs: Option<(BulkArray, BulkArray)>,
    pub color_strip: StripDataFlags,
    pub color_stride: i32,
    pub color_num_vertices: i32,
    pub colors: Option<BulkArray>,
    /// `FBoneMapVertexBuffer::Serialize` has no strip flags either.
    pub bone_map_num_vertices: i32,
    pub bone_map: BulkArray,
    pub description_num_vertices: i32,
    pub description_num_triangles: i32,
    pub pre_skinned_bounds: BoxSphereBounds,
    /// `Sections`, `SectionsNoInternal`, `SubSections` — 20-byte
    /// `FGeometryCollectionMeshElement` each.
    pub sections: [Vec<GeometryCollectionMeshElement>; 3],
}

/// `UGeometryCollection`'s tail: the managed array collection, then the cooked
/// render data.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UGeometryCollection::Serialize` (GeometryCollection.cpp).
pub struct GeometryCollectionTail {
    pub is_cooked_or_cooking: u32,
    pub collection: ManagedArrayCollection,
    pub cooked: bool,
    pub mesh: Option<GeometryCollectionMesh>,
    pub nanite: Option<NaniteResources>,
}

impl GeometryCollectionTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let is_cooked_or_cooking = r.u32()?;
        let collection = ManagedArrayCollection::read(r)?;
        let cooked = r.u32()? != 0;
        let (mut mesh, mut nanite) = (None, None);
        if cooked {
            let has_mesh = r.u32()? != 0;
            let has_nanite = r.u32()? != 0;
            if has_mesh {
                let index_buffer = RawStaticIndexBuffer::read(r)?;
                let position_stride = r.i32()?;
                let position_num_vertices = r.i32()?;
                let positions = BulkArray::read(r, "collection positions")?;
                let vertex_strip = {
                    let mut f = StripDataFlags::default();
                    f.serialize(r)?;
                    f
                };
                let num_tex_coords = r.i32()?;
                let vertex_num_vertices = r.i32()?;
                let use_full_precision_uvs = r.u32()?;
                let use_high_precision_tangent_basis = r.u32()?;
                let tangents_and_uvs = (vertex_strip.global & 2 == 0)
                    .then(|| -> Result<(BulkArray, BulkArray)> {
                        Ok((
                            BulkArray::read(r, "collection tangents")?,
                            BulkArray::read(r, "collection UVs")?,
                        ))
                    })
                    .transpose()?;
                let color_strip = {
                    let mut f = StripDataFlags::default();
                    f.serialize(r)?;
                    f
                };
                let color_stride = r.i32()?;
                let color_num_vertices = r.i32()?;
                let colors = (color_strip.global & 2 == 0 && color_num_vertices > 0)
                    .then(|| BulkArray::read(r, "collection vertex colours"))
                    .transpose()?;
                let bone_map_num_vertices = r.i32()?;
                let bone_map = BulkArray::read(r, "collection bone map")?;
                let description_num_vertices = r.i32()?;
                let description_num_triangles = r.i32()?;
                let pre_skinned_bounds = {
                    let mut b = BoxSphereBounds::default();
                    b.serialize(r)?;
                    b
                };
                let mut sections: [Vec<GeometryCollectionMeshElement>; 3] =
                    [Vec::new(), Vec::new(), Vec::new()];
                for (slot, what) in
                    sections
                        .iter_mut()
                        .zip(["Sections", "SectionsNoInternal", "SubSections"])
                {
                    let n = bounded_count(r.i32()?, what, r.o - 4)?;
                    *slot = read_vec(r, what, n)?;
                }
                mesh = Some(GeometryCollectionMesh {
                    index_buffer,
                    position_stride,
                    position_num_vertices,
                    positions,
                    vertex_strip,
                    num_tex_coords,
                    vertex_num_vertices,
                    use_full_precision_uvs,
                    use_high_precision_tangent_basis,
                    tangents_and_uvs,
                    color_strip,
                    color_stride,
                    color_num_vertices,
                    colors,
                    bone_map_num_vertices,
                    bone_map,
                    description_num_vertices,
                    description_num_triangles,
                    pre_skinned_bounds,
                    sections,
                });
            }
            if has_nanite {
                nanite = Some(NaniteResources::read(r)?);
            }
        }
        Ok(GeometryCollectionTail {
            is_cooked_or_cooking,
            collection,
            cooked,
            mesh,
            nanite,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.u32(&mut self.is_cooked_or_cooking.to_owned())?;
        self.collection.write(ar)?;
        ar.u32(&mut u32::from(self.cooked))?;
        if !self.cooked {
            if self.mesh.is_some() || self.nanite.is_some() {
                bail!("render data present on an uncooked geometry collection");
            }
            return Ok(());
        }
        ar.u32(&mut u32::from(self.mesh.is_some()))?;
        ar.u32(&mut u32::from(self.nanite.is_some()))?;
        if let Some(m) = &self.mesh {
            m.index_buffer.write(ar)?;
            ar.i32(&mut m.position_stride.to_owned())?;
            ar.i32(&mut m.position_num_vertices.to_owned())?;
            m.positions.write(ar)?;
            m.vertex_strip.clone().serialize(ar)?;
            ar.i32(&mut m.num_tex_coords.to_owned())?;
            ar.i32(&mut m.vertex_num_vertices.to_owned())?;
            ar.u32(&mut m.use_full_precision_uvs.to_owned())?;
            ar.u32(&mut m.use_high_precision_tangent_basis.to_owned())?;
            match (&m.tangents_and_uvs, m.vertex_strip.global & 2 == 0) {
                (Some((t, u)), true) => {
                    t.write(ar)?;
                    u.write(ar)?;
                }
                (None, false) => {}
                _ => bail!("tangent/UV presence disagrees with the vertex strip flags"),
            }
            m.color_strip.clone().serialize(ar)?;
            ar.i32(&mut m.color_stride.to_owned())?;
            ar.i32(&mut m.color_num_vertices.to_owned())?;
            match (
                &m.colors,
                m.color_strip.global & 2 == 0 && m.color_num_vertices > 0,
            ) {
                (Some(c), true) => c.write(ar)?,
                (None, false) => {}
                _ => bail!("colour presence disagrees with the colour buffer's flags"),
            }
            ar.i32(&mut m.bone_map_num_vertices.to_owned())?;
            m.bone_map.write(ar)?;
            ar.i32(&mut m.description_num_vertices.to_owned())?;
            ar.i32(&mut m.description_num_triangles.to_owned())?;
            m.pre_skinned_bounds.clone().serialize(ar)?;
            for s in &m.sections {
                write_vec(ar, s)?;
            }
        }
        if let Some(n) = &self.nanite {
            n.write(ar)?;
        }
        Ok(())
    }
}
