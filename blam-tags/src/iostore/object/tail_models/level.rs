//! Level, model, visibility and landscape tails.

use super::*;

/// `ULandscapeComponent`'s tail: the grass weight offsets and the packed
/// height/weight data.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `ULandscapeComponent::Serialize` (LandscapeComponent.cpp).
pub struct LandscapeComponentTail {
    pub num_elements: i32,
    /// An `FPackageIndex` and an `int32` per entry.
    pub grass_weight_offsets: Vec<GrassWeightOffset>,
    pub height_weight_data: Vec<u8>,
    pub cooked: u32,
}

/// `ULandscapeHeightfieldCollisionComponent`'s tail: the cooked Chaos
/// heightfield, behind its own present flag.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `ULandscapeHeightfieldCollisionComponent::Serialize` (LandscapeCollision.cpp).
pub struct LandscapeCollisionTail {
    pub cooked_collision_data: Option<BulkArray>,
}

/// `UModel`'s BSP data.
///
/// `UModel` uses the **float** math variants throughout in UE5, which the stream
/// confirms: its `Vectors`/`Points` element size is 12, not 24. An `FModelVertex`
/// is 56 bytes for the same reason — a double-width reading survived 16,722
/// models because every one of them has an empty vertex buffer, and blew up on
/// the two that do not.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UModel::Serialize` (Model.cpp).
pub struct ModelTail {
    pub global_strip: u8,
    pub class_strip: u8,
    pub bounds: BoxSphereBounds,
    pub vectors: BulkArray,
    pub points: BulkArray,
    pub nodes: BulkArray,
    pub surfs: Vec<BspSurf>,
    pub verts: BulkArray,
    pub num_shared_sides: i32,
    pub root_outside: u32,
    pub linked: u32,
    pub num_unique_vertices: u32,
    /// Absent when both editor data and the class's vertex-buffer flag are
    /// stripped.
    pub vertex_buffer: Option<Vec<ModelVertex>>,
    pub lighting_guid: Guid,
    pub lightmass_settings: Vec<LightmassPrimitiveSettings>,
}

impl ModelTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let global_strip = r.u8()?;
        let class_strip = r.u8()?;
        let bounds = {
            let mut b = BoxSphereBounds::default();
            b.serialize(r)?;
            b
        };
        let vectors = BulkArray::read(r, "Vectors")?;
        let points = BulkArray::read(r, "Points")?;
        let nodes = BulkArray::read(r, "Nodes")?;
        let n = bounded_count(r.i32()?, "Surfs", r.o - 4)?;
        let surfs: Vec<BspSurf> = read_vec(r, "Surfs", n)?;
        let verts = BulkArray::read(r, "Verts")?;
        let num_shared_sides = r.i32()?;
        let root_outside = r.u32()?;
        let linked = r.u32()?;
        let num_unique_vertices = r.u32()?;
        let vertex_buffer = (global_strip & 1 == 0 || class_strip & 1 == 0)
            .then(|| -> Result<Vec<ModelVertex>> {
                let n = bounded_count(r.i32()?, "model vertices", r.o - 4)?;
                read_vec(r, "model vertices", n)
            })
            .transpose()?;
        Ok(ModelTail {
            global_strip,
            class_strip,
            bounds,
            vectors,
            points,
            nodes,
            surfs,
            verts,
            num_shared_sides,
            root_outside,
            linked,
            num_unique_vertices,
            vertex_buffer,
            lighting_guid: {
                let mut g = Guid::default();
                g.serialize(r)?;
                g
            },
            lightmass_settings: {
                let n = bounded_count(r.i32()?, "LightmassSettings", r.o - 4)?;
                read_vec(r, "LightmassSettings", n)?
            },
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.u8(&mut self.global_strip.to_owned())?;
        ar.u8(&mut self.class_strip.to_owned())?;
        self.bounds.clone().serialize(ar)?;
        self.vectors.write(ar)?;
        self.points.write(ar)?;
        self.nodes.write(ar)?;
        write_vec(ar, &self.surfs)?;
        self.verts.write(ar)?;
        ar.i32(&mut self.num_shared_sides.to_owned())?;
        ar.u32(&mut self.root_outside.to_owned())?;
        ar.u32(&mut self.linked.to_owned())?;
        ar.u32(&mut self.num_unique_vertices.to_owned())?;
        match (
            &self.vertex_buffer,
            self.global_strip & 1 == 0 || self.class_strip & 1 == 0,
        ) {
            (Some(v), true) => write_vec(ar, v)?,
            (None, false) => {}
            _ => bail!("vertex buffer presence disagrees with the strip flags"),
        }
        self.lighting_guid.clone().serialize(ar)?;
        write_vec(ar, &self.lightmass_settings)
    }
}

/// One bucket of a level's precomputed visibility.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FPrecomputedVisibilityBucket` (Level.h).
pub struct VisibilityBucket {
    pub cell_data_size: i32,
    pub cells: Vec<PrecomputedVisibilityCell>,
    pub chunks: Vec<VisibilityChunk>,
}

#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FCompressedVisibilityChunk` (Level.h).
pub struct VisibilityChunk {
    pub compressed: u32,
    pub uncompressed_size: i32,
    pub data: Vec<u8>,
}

/// `ULevel`'s tail: the actor list, the level's `FURL`, the model and component
/// references, and the precomputed visibility and distance-field data.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `ULevel::Serialize` (Level.cpp).
pub struct LevelTail {
    pub actors: Vec<i32>,
    /// Protocol, host, map and portal.
    pub url_strings: [FStr; 4],
    pub url_options: Vec<FStr>,
    pub port: i32,
    pub url_valid: u32,
    pub model: i32,
    pub model_components: Vec<i32>,
    pub level_script_actor: i32,
    pub nav_list_start: i32,
    pub nav_list_end: i32,
    /// `FPrecomputedVisibilityHandler`'s placement grid.
    pub visibility_bucket_origin_xy: Vector2d,
    pub visibility_cell_size_xy: f32,
    pub visibility_cell_size_z: f32,
    pub visibility_cell_bucket_size_xy: i32,
    pub visibility_num_cell_buckets: i32,
    pub visibility_buckets: Vec<VisibilityBucket>,
    pub volume_distance_field_scale: f32,
    pub volume_distance_field_box: Box3d,
    pub volume_size_x: i32,
    pub volume_size_y: i32,
    pub volume_size_z: i32,
    pub volume_distance_field_data: Vec<u32>,
}

impl LevelTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let actors = read_i32_array(r, "Actors")?;
        let url_strings = [r.fstring()?, r.fstring()?, r.fstring()?, r.fstring()?];
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "URL options", r.o - 4)?
        };
        let url_options = (0..n).map(|_| r.fstring()).collect::<Result<Vec<_>>>()?;
        let port = r.i32()?;
        let url_valid = r.u32()?;
        let model = r.i32()?;
        let model_components = read_i32_array(r, "ModelComponents")?;
        let level_script_actor = r.i32()?;
        let nav_list_start = r.i32()?;
        let nav_list_end = r.i32()?;
        let mut visibility_bucket_origin_xy = Vector2d::default();
        visibility_bucket_origin_xy.serialize(r)?;
        let visibility_cell_size_xy = r.f32()?;
        let visibility_cell_size_z = r.f32()?;
        let visibility_cell_bucket_size_xy = r.i32()?;
        let visibility_num_cell_buckets = r.i32()?;
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "visibility buckets", r.o - 4)?
        };
        let mut visibility_buckets = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            let cell_data_size = r.i32()?;
            let n = bounded_count(r.i32()?, "visibility cells", r.o - 4)?;
            let cells: Vec<PrecomputedVisibilityCell> = read_vec(r, "visibility cells", n)?;
            let m = {
                let m = r.i32()?;
                super::super::limits::bounded(m, MAX_NATIVE_COUNT, "visibility chunks", r.o - 4)?
            };
            let mut chunks = Vec::with_capacity(m.min(64));
            for _ in 0..m {
                let compressed = r.u32()?;
                let uncompressed_size = r.i32()?;
                let bytes = {
                    let b = r.i32()?;
                    super::super::limits::bounded(b, MAX_NATIVE_COUNT, "visibility chunk data", r.o - 4)?
                };
                chunks.push(VisibilityChunk {
                    compressed,
                    uncompressed_size,
                    data: r.take(bytes)?.to_vec(),
                });
            }
            visibility_buckets.push(VisibilityBucket {
                cell_data_size,
                cells,
                chunks,
            });
        }
        Ok(LevelTail {
            actors,
            url_strings,
            url_options,
            port,
            url_valid,
            model,
            model_components,
            level_script_actor,
            nav_list_start,
            nav_list_end,
            visibility_bucket_origin_xy,
            visibility_cell_size_xy,
            visibility_cell_size_z,
            visibility_cell_bucket_size_xy,
            visibility_num_cell_buckets,
            visibility_buckets,
            volume_distance_field_scale: r.f32()?,
            volume_distance_field_box: {
                let mut b = Box3d::default();
                b.serialize(r)?;
                b
            },
            volume_size_x: r.i32()?,
            volume_size_y: r.i32()?,
            volume_size_z: r.i32()?,
            volume_distance_field_data: read_u32_array(r, "distance field data")?,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        write_i32_array(ar, &self.actors)?;
        for s in &self.url_strings {
            ar.fstring(&mut s.clone())?;
        }
        ar.i32(&mut (self.url_options.len() as i32))?;
        for s in &self.url_options {
            ar.fstring(&mut s.clone())?;
        }
        ar.i32(&mut self.port.to_owned())?;
        ar.u32(&mut self.url_valid.to_owned())?;
        ar.i32(&mut self.model.to_owned())?;
        write_i32_array(ar, &self.model_components)?;
        ar.i32(&mut self.level_script_actor.to_owned())?;
        ar.i32(&mut self.nav_list_start.to_owned())?;
        ar.i32(&mut self.nav_list_end.to_owned())?;
        self.visibility_bucket_origin_xy.clone().serialize(ar)?;
        ar.f32(&mut self.visibility_cell_size_xy.to_owned())?;
        ar.f32(&mut self.visibility_cell_size_z.to_owned())?;
        ar.i32(&mut self.visibility_cell_bucket_size_xy.to_owned())?;
        ar.i32(&mut self.visibility_num_cell_buckets.to_owned())?;
        ar.i32(&mut (self.visibility_buckets.len() as i32))?;
        for b in &self.visibility_buckets {
            ar.i32(&mut b.cell_data_size.to_owned())?;
            write_vec(ar, &b.cells)?;
            ar.i32(&mut (b.chunks.len() as i32))?;
            for c in &b.chunks {
                ar.u32(&mut c.compressed.to_owned())?;
                ar.i32(&mut c.uncompressed_size.to_owned())?;
                ar.i32(&mut (c.data.len() as i32))?;
                let n = c.data.len();
                ar.put_bytes(&c.data, n)?;
            }
        }
        ar.f32(&mut self.volume_distance_field_scale.to_owned())?;
        self.volume_distance_field_box.clone().serialize(ar)?;
        ar.i32(&mut self.volume_size_x.to_owned())?;
        ar.i32(&mut self.volume_size_y.to_owned())?;
        ar.i32(&mut self.volume_size_z.to_owned())?;
        write_u32_array(ar, &self.volume_distance_field_data)
    }
}
