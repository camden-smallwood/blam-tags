//! Halo 2 structure BSPs and their lightmaps (`ltmp`) read natively. Their
//! drawn meshes are [`geometry_definitions_halo2`]'s. No Ares counterpart.
//!
//! Rules (MCC `halo2.dll`, from 1-h2 §2–§3 and 5-h2 §C1):
//! - The geometry drawn is the lightmap tag's: when a BSP becomes active and
//!   `ltmp.lightmap groups[0]` has flag bit 1 clear and its `structure
//!   checksum` equals the structure's, every cluster's and instance
//!   definition's section is replaced by `groups[0].clusters[i]` /
//!   `poop definitions[i]` `cache data` (`scenario_structure_bsp_merge_lightmap_geometry`
//!   M `0x410320`).
//! - Lightmaps are available when, besides, `groups[0].bitmap group` is set
//!   (`render_lightmaps_available` M `0x91F550`); then every cluster draws
//!   lightmap mode 0 (per pixel), an instance mode 0 for `per-pixel` and 1
//!   for `per-vertex` (`render_visible_section_get_lightmap_mode` M
//!   `0x6C2830`); everything else, and everything when unavailable, mode 3
//!   (default lighting).
//! - Image per draw: `cluster render info[c].bitmap index` /
//!   `instance render info[i].bitmap index`; −1 binds `default_2d`.
//! - Clusters and instance definitions are one section each, so their meshes
//!   are clusters first, then definitions: cluster `c` is mesh `c`,
//!   definition `d` mesh `clusters + d`.
//!
//! [`geometry_definitions_halo2`]: crate::geometry::geometry_definitions_halo2

use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::{dot, length, minus, scaled};
use blam_tags::math::{RealMatrix4x3, RealPoint3d};
use blam_tags::render_geometry::GeometryBuffer;
use blam_tags::render_model::MeshVertexType;
use blam_tags::{Reads, TagStruct, Want};

use crate::geometry::geometry_definitions_halo2::{H2PrtLight, sh_evaluate, sh_project, structure_sections_halo2};
use crate::geometry::geometry_sampling_halo2::RenderLeaves;
use crate::geometry::lightprobe_definitions::Sh9Rgb;
use crate::geometry::render_geometry::Rows;
use crate::render::render_primitive_halo2::read_transparent_planes;
use crate::scenario::scenario_lightmap::{
    LightmapBsp, LightmapKind, LightmapPagesAt, LightmapRecord, LightmapRecordKind, ObjectProbe, PerVertexBlock, PerVertexEncoding,
};
use crate::structures::structures::{
    Halo2Structure, InstanceBucket, InstanceDefinitionInfo, InstanceFlagBits, InstanceInfo, LightmappingPolicy, MeshInfo, StructureBspModel,
    StructureClusterInfo, StructureError, StructureMarker, StructureOwn, WaterDefinition, WaterPartRef, block_len, field_index, index_rows,
    int_rows, owned, read_environment_objects, read_leaves,
};

const GAME: GameId = GameId::Halo2;

/// The structure checksum at sbsp +12, where the game keeps it (the pad after
/// `import info`; 1-h2 §3.1), read little-endian. A tag whose pad is empty has
/// the checksum on its clusters alone.
fn import_checksum(root: &TagStruct<'_>) -> u32 {
    let stored = root.raw().get(12..16).and_then(|bytes| bytes.first_chunk()).map_or(0, |bytes| u32::from_le_bytes(*bytes));
    if stored != 0 {
        return stored;
    }
    root.descend("clusters[0]").map_or(0, |cluster| cluster.int("checksum from structure") as u32)
}

/// A Halo 2 structure BSP.
pub(super) fn structure_bsp_read_halo2(root: &TagStruct<'_>) -> Result<StructureBspModel, StructureError> {
    if root.field("clusters").is_none() {
        return Err(StructureError::Missing("clusters".into()));
    }
    let cluster_rows = root.elements("clusters");
    let definition_rows = root.elements("instanced geometries definitions");
    let first_definition = cluster_rows.len();
    let first_water = first_definition + definition_rows.len();

    let meshes: Vec<MeshInfo> = structure_sections_halo2(root)
        .iter()
        .enumerate()
        .map(|(mesh, section)| MeshInfo {
            vertex_type: if (first_definition..first_water).contains(&mesh) { MeshVertexType::Rigid } else { MeshVertexType::World },
            part_count: block_len(section, "parts") as u32,
            ..MeshInfo::default()
        })
        .collect();

    // Water: the definitions' own sections, after the clusters' and
    // definitions' meshes. Kit tags leave them empty (the game builds the
    // surface around the camera), so usually nothing is added.
    let mut water_meshes = first_water..;
    let water_definitions: Vec<WaterDefinition> = root
        .elements("water definitions")
        .iter()
        .map(|w| WaterDefinition {
            shader: w.reference("shader").map(owned),
            mesh: if block_len(w, "section") > 0 { water_meshes.next().and_then(|mesh| u16::try_from(mesh).ok()) } else { None },
            fov: w.real("fov"),
            height: w.real("height"),
            horizon_color: w.read_rgb("horizon color"),
            sun_spot_color: w.read_rgb("sun spot color"),
            reflection_tint: w.read_rgb("reflection tint"),
            refraction_tint: w.read_rgb("refraction tint"),
            sun_specular_power: w.real("sun specular power"),
            reflection_bump_scale: w.real("reflection bump scale"),
            refraction_bump_scale: w.real("refraction bump scale"),
            fresnel_scale: w.real("fresnel scale"),
            fog_near: w.real("fog near"),
            fog_far: w.real("fog far"),
        })
        .collect();
    let water = water_definitions
        .iter()
        .filter_map(|definition| Some((definition.mesh?, meshes.get(usize::from(definition.mesh?))?.part_count)))
        .flat_map(|(mesh, parts)| (0..parts).map(move |part| WaterPartRef { mesh, part: part as u16 }))
        .collect();

    let clusters = cluster_rows
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            let index = |name: &str| Some(c.int_or(name, -1)).filter(|&index| index >= 0).map(|index| index as i16);
            StructureClusterInfo {
                mesh: Some(ci as u16),
                portals: portal_indices(c),
                sky: index("scenario sky index"),
                visible_sky: index("scenario visible sky index"),
                atmosphere: index("scenario atmospheric fog index"),
                weather: index("weather"),
                bounds: [c.read_real_bounds("bounds x"), c.read_real_bounds("bounds y"), c.read_real_bounds("bounds z")],
                instance_buckets: instance_indices(c),
                ..StructureClusterInfo::default()
            }
        })
        .collect();
    let definitions: Vec<InstanceDefinitionInfo> = definition_rows
        .iter()
        .enumerate()
        .map(|(di, d)| InstanceDefinitionInfo {
            mesh: Some((first_definition + di) as u16),
            bounding_sphere_center: d.read_point3d("bounding sphere center"),
            bounding_sphere_radius: d.real("bounding sphere radius"),
            checksum: d.int("checksum") as i32,
            ..InstanceDefinitionInfo::default()
        })
        .collect();
    let instance_rows = root.elements("instanced geometry instances");
    let flag_bits = InstanceFlagBits::of(instance_rows.first().and_then(|row| row.field("flags")));
    let instances = instance_rows
        .iter()
        .map(|row| {
            let mut instance = InstanceInfo {
                definition: field_index(row, "instance definition"),
                transform: RealMatrix4x3 {
                    scale: row.real("scale"),
                    forward: row.read_vec3("forward"),
                    left: row.read_vec3("left"),
                    up: row.read_vec3("up"),
                    position: row.read_point3d("position"),
                },
                flags: flag_bits.named(row.int("flags") as u64),
                lightmapping_policy: LightmappingPolicy::from_name(&row.option("lightmapping policy")),
                light_channels: u32::MAX,
                checksum: row.int("checksum") as i32,
                name: row.string_id("name").to_owned(),
                ..InstanceInfo::default()
            };
            if let Some(definition) = instance.definition.and_then(|d| definitions.get(usize::from(d))) {
                (instance.world_sphere_center, instance.world_sphere_radius) = world_sphere(&instance.transform, definition);
            }
            instance
        })
        .collect();
    let markers = root
        .elements("markers")
        .iter()
        .map(|m| StructureMarker {
            name: m.read_string("name").unwrap_or_default(),
            rotation: m.read_quat("rotation"),
            position: m.read_point3d("position"),
            ..StructureMarker::default()
        })
        .collect();

    Ok(StructureBspModel {
        clusters,
        instances,
        materials: root.elements("materials").iter().map(|m| m.reference("shader").map(owned).unwrap_or_default()).collect(),
        leaves: read_leaves(root),
        markers,
        environment_objects: read_environment_objects(root, GAME),
        water,
        has_render_geometry: meshes.iter().any(|mesh| mesh.part_count > 0),
        meshes,
        water_definitions,
        own: StructureOwn::Halo2(Halo2Structure {
            leaves: Arc::new(RenderLeaves::read(root, "leaves")),
            definition_leaves: definition_rows.iter().map(|d| RenderLeaves::read(d, "render leaves")).collect(),
            transparent_planes: read_transparent_planes(root),
        }),
        definitions,
        ..StructureBspModel::empty(GAME, import_checksum(root))
    })
}

/// The runtime world sphere (the skipped `sizeof(real_point3d)` and
/// `sizeof(real)` at +60 and +72 that the cluster walk tests, `0x671BE0`): the
/// definition's sphere through the instance's transform, as the tag's
/// postprocess fills it in (MCC Sapien `0x5D2570`).
fn world_sphere(t: &RealMatrix4x3, definition: &InstanceDefinitionInfo) -> (RealPoint3d, f32) {
    let c = definition.bounding_sphere_center;
    let center = RealPoint3d {
        x: t.position.x + t.scale * (c.x * t.forward.i + c.y * t.left.i + c.z * t.up.i),
        y: t.position.y + t.scale * (c.x * t.forward.j + c.y * t.left.j + c.z * t.up.j),
        z: t.position.z + t.scale * (c.x * t.forward.k + c.y * t.left.k + c.z * t.up.k),
    };
    (center, definition.bounding_sphere_radius * t.scale)
}

/// The rows of an index block without the ones that name nothing.
fn indices(cluster: &TagStruct<'_>, block: &str) -> Vec<u16> {
    index_rows(cluster, block).into_iter().filter_map(|index| u16::try_from(index).ok()).filter(|&index| index != u16::MAX).collect()
}

/// A cluster's `instanced geometry indices`, as one bucket: the instances
/// the cluster lists. Halo 2 draws an instance when a visible cluster lists
/// it (`visibility_collection.cpp`, Sapien `0x671BE0`: per region cluster,
/// each of `cluster+172`'s indices not yet marked is tested against the
/// cluster's volumes, then marked); an instance no cluster lists is never
/// drawn.
fn instance_indices(cluster: &TagStruct<'_>) -> Vec<InstanceBucket> {
    let instances = indices(cluster, "instanced geometry indices");
    if instances.is_empty() {
        return Vec::new();
    }
    vec![InstanceBucket { mesh: None, definition: None, instances }]
}

/// A cluster's `portals` block, each element's index.
pub(super) fn portal_indices(cluster: &TagStruct<'_>) -> Vec<u16> {
    indices(cluster, "portals")
}

// ------------------------------------------------------------------ lightmap

struct BitmapIndexField;

impl Reads for BitmapIndexField {
    const FIELDS: &'static [Want] = &[Want::new("bitmap index")];
}

struct SectionOffsetField;

impl Reads for SectionOffsetField {
    const FIELDS: &'static [Want] = &[Want::new("section offset")];
}

struct BucketVertexFields;

impl BucketVertexFields {
    const COLOR: usize = 0;
    const INCIDENT: usize = 1;
}

impl Reads for BucketVertexFields {
    const FIELDS: &'static [Want] = &[Want::new("primary lightmap color"), Want::new("primary lightmap incident direction")];
}

/// One of `geometry buckets`: six reals a vertex, its color and then its
/// incident direction. The game keeps the color as bytes, `value * 255` cut
/// off (0x61A900).
fn read_bucket(bucket: &TagStruct<'_>) -> PerVertexBlock {
    const REALS: usize = 6;
    let rows = Rows::<2>::of::<BucketVertexFields>(bucket, "raw vertices");
    let mut bytes = Vec::with_capacity(rows.len() * REALS * size_of::<f32>());
    for row in 0..rows.len() {
        let color = rows.reals::<3>(BucketVertexFields::COLOR, row).map(|value| (value * 255.0).floor().clamp(0.0, 255.0) / 255.0);
        for value in color.into_iter().chain(rows.reals::<3>(BucketVertexFields::INCIDENT, row)) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    PerVertexBlock {
        halves: GeometryBuffer::new(bytes),
        stride: 2 * REALS as u16,
        encoding: PerVertexEncoding::Halo2Bucket,
        vertex_buffer_index: -1,
        hdr_scale: 0.0,
        has_incident_direction: bucket.has_flag("flags", "incident direction"),
        has_color: bucket.has_flag("flags", "color"),
    }
}

/// The lightmap at `root`. A lightmap that the game does not merge into its
/// structure (no group, or the group's mark that it was) gets neither the
/// checksum nor the pages, so that it fits no structure.
///
/// How an instance is lit is the choice of the structure's `lightmapping
/// policy`, which this tag does not know. It follows from what the lightmapper
/// left for it: a page when it is lit by pixel, a bucket with colors when by
/// vertex. Of the kit's 13,083 instances, 33 that ask for `per-pixel` have no
/// page and a bucket with colors.
pub(crate) fn lightmap_bsp_read_halo2(root: &TagStruct<'_>) -> LightmapBsp {
    /// `flags` bit 1, set at run time and without a name in the tag.
    const MERGED: i64 = 0x2;
    let group = root.descend("lightmap groups[0]");
    let fitting = group.as_ref().filter(|group| group.int("flags") & MERGED == 0);
    let bitmaps = fitting.and_then(|group| group.reference("bitmap group")).map(owned);
    let kind_of = |kind: LightmapRecordKind| if bitmaps.is_some() { kind } else { LightmapRecordKind::DefaultSky };
    let rows = |block: &str| group.as_ref().map(|group| group.elements(block)).unwrap_or_default();
    let pages = |block: &str| group.as_ref().map(|group| int_rows::<BitmapIndexField>(group, block)).unwrap_or_default();
    let page_at = |pages: &[i64], at: usize| pages.get(at).map(|&page| page as i16);

    let per_vertex: Vec<PerVertexBlock> = rows("geometry buckets").iter().map(read_bucket).collect();
    let cluster_count = rows("clusters").len();
    let cluster_pages = pages("cluster render info");
    let clusters = (0..cluster_count.max(cluster_pages.len()))
        .map(|at| LightmapRecord {
            kind: kind_of(LightmapRecordKind::PerPixel),
            bitmap_index: page_at(&cluster_pages, at),
            ..LightmapRecord::default()
        })
        .collect();
    let instance_pages = pages("instance render info");
    let instance_buckets: Vec<Option<(u16, u16)>> = rows("instance bucket refs")
        .iter()
        .map(|entry| {
            let first = int_rows::<SectionOffsetField>(entry, "section offsets").first().map_or(0, |&offset| offset as u16);
            Some((field_index(entry, "bucket index")?, first))
        })
        .collect();
    let instances = (0..instance_pages.len().max(instance_buckets.len()))
        .map(|at| {
            let bitmap_index = page_at(&instance_pages, at);
            let bucket = instance_buckets.get(at).copied().flatten();
            let has_color = bucket.and_then(|(bucket, _)| per_vertex.get(usize::from(bucket))).is_some_and(|bucket| bucket.has_color);
            let kind = match bitmap_index {
                Some(page) if page >= 0 => LightmapRecordKind::PerPixel,
                _ if has_color => LightmapRecordKind::PerVertex,
                _ => LightmapRecordKind::PerPixel,
            };
            LightmapRecord { kind: kind_of(kind), bitmap_index, bucket, ..LightmapRecord::default() }
        })
        .collect();
    // `scenery object bucket refs`, parallel to `scenery object info`: each
    // entry's bucket and its per-section first vertices.
    let scenery_buckets: Vec<Option<(u16, Vec<u16>)>> = rows("scenery object bucket refs")
        .iter()
        .map(|entry| {
            let offsets = int_rows::<SectionOffsetField>(entry, "section offsets").into_iter().map(|offset| offset as u16).collect();
            Some((field_index(entry, "bucket index")?, offsets))
        })
        .collect();
    let scenery_probes = rows("scenery object info")
        .iter()
        .enumerate()
        .map(|(at, object)| ObjectProbe {
            unique_id: object.int("unique ID") as i32,
            origin_bsp: field_index(object, "origin BSP index"),
            object_type: Some(object.int("type").to_string()),
            bucket: scenery_buckets.get(at).cloned().flatten(),
            ..ObjectProbe::default()
        })
        .collect();
    let halo2_probes = lightmap_postprocess_halo2(root, &rows("lighting environments"));
    LightmapBsp {
        import_checksum: fitting.map_or(0, |group| group.int("structure checksum") as u32),
        kind: LightmapKind::Halo2 { bitmaps: bitmaps.unwrap_or_default(), truecolor: None },
        clusters,
        instances,
        per_vertex,
        probes: halo2_probes.probes.iter().map(|probe| Sh9Rgb(probe.sh)).collect(),
        airprobes: Vec::new(),
        scenery_probes,
        machine_probes: Vec::new(),
        per_instance_uvs: Vec::new(),
        bsp_reference_index: -1,
        mesh_count: (cluster_count + rows("poop definitions").len()) as u32,
        stored_probes: Vec::new(),
        flags: Vec::new(),
        compression_scalars: Vec::new(),
        floating_shadow: None,
        halo4_counts: None,
        compression_info_count: 0,
        material_bitmaps: Vec::new(),
        triangle_mapping: Vec::new(),
        halo2_probes: Arc::new(halo2_probes),
        floating_shadows_enabled: false,
        shadow_mesh: None,
        headers: LightmapPagesAt { bitmaps: Vec::new(), sizes: Vec::new() },
    }
}

// -------------------------------------------------------------- light probes

/// Order-3 SH lighting: red, green, blue.
type Sh = [[f32; 9]; 3];

/// One of a Halo 2 lightmap's `lighting environments`: what
/// `prt_sample_lightprobes` (M `0x6CA4C0`) reads of the 220-byte element (+0,
/// +12/+48/+84, +164) after the load step has worked on it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H2Probe {
    pub point: [f32; 3],
    pub sh: Sh,
    pub bump: [f32; 3],
}

/// The probes of one lightmap (`global_structure_lightmap_get` + 128, element
/// 0, + 84).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H2Probes {
    pub probes: Vec<H2Probe>,
    /// `lightprobe interpolation override`: the seconds in which the light of
    /// every object runs once through all probes, wherever it stands. 0: by
    /// position. One kit tag has it (03a's cinematic intro BSP, 1.0).
    pub cycle: f32,
}

/// What replaces a probe's stored light (`procedural override`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProceduralLight {
    None,
    ClearSky,
    CloudySky,
    Directional,
    Cone,
    Sphere,
    Hemisphere,
}

impl ProceduralLight {
    /// The game has one brightness for `partly cloudy` and `cloudy`.
    fn from_name(name: &str) -> Self {
        match name {
            "CIE clear sky" => Self::ClearSky,
            "CIE partly cloudy" | "CIE cloudy" => Self::CloudySky,
            "directional light" => Self::Directional,
            "cone light" => Self::Cone,
            "sphere light" => Self::Sphere,
            "hemisphere light" => Self::Hemisphere,
            _ => Self::None,
        }
    }
}

/// One of `lighting environments` as the tag stores it.
struct StoredEnvironment {
    probe: H2Probe,
    /// `mean incoming light direction`.
    mean: [f32; 3],
    tint: [f32; 3],
    light: ProceduralLight,
    /// `procedural param0`: a color.
    color: [f32; 3],
    /// `procedural param1.xyz`: a direction, a place or a second color.
    toward: [f32; 3],
    /// `procedural param1.w`: a brightness, an angle or a radius.
    amount: f32,
}

impl StoredEnvironment {
    fn read(environment: &TagStruct<'_>) -> Self {
        let coefficients = |name: &str| {
            let mut out = [0.0; 9];
            for (value, element) in out.iter_mut().zip(environment.elements(name)) {
                *value = element.fields().next().map_or(0.0, |field| element.real(field.name()));
            }
            out
        };
        let vector = |name: &str| environment.read_vec3(name).to_array();
        Self {
            probe: H2Probe {
                point: environment.read_point3d("sample_point").to_array(),
                sh: [coefficients("red coefficients"), coefficients("green coefficients"), coefficients("blue coefficients")],
                bump: vector("bump direction"),
            },
            mean: vector("mean incoming light direction"),
            tint: environment.rgb("color tint"),
            light: ProceduralLight::from_name(&environment.option("procedural override")),
            color: vector("procedural param0"),
            toward: vector("procedural param1.xyz"),
            amount: environment.real("procedural param1.w"),
        }
    }
}

/// `lighting environments` after the game's load step (Sapien `0x6CACD0`).
/// `rotation speed` is 0 in all 162 probes of the kit and is not read.
fn lightmap_postprocess_halo2(root: &TagStruct<'_>, environments: &[TagStruct<'_>]) -> H2Probes {
    let scale = root.real("prt scale");
    let mut skies = Skies::default();
    H2Probes {
        probes: environments.iter().map(|environment| StoredEnvironment::read(environment).finished(scale, &mut skies)).collect(),
        cycle: root.real("lightprobe interpolation override"),
    }
}

impl StoredEnvironment {
    /// `scale`: the lightmap's `prt scale`. 0 leaves no light at all.
    fn finished(self, scale: f32, skies: &mut Skies) -> H2Probe {
        let Self { mut probe, mut mean, tint, light, color, toward, amount } = self;
        let of_color = |shape: [f32; 9]| color.map(|color| shape.map(|value| value * color));
        let directional = || sh_project(&[H2PrtLight { direction: toward, color }]);
        match light {
            ProceduralLight::None => {}
            ProceduralLight::ClearSky | ProceduralLight::CloudySky => {
                probe.sh = of_color(skies.shape(Sky { is_clear: light == ProceduralLight::ClearSky, sun: toward, brightness: amount }));
                mean = toward;
            }
            ProceduralLight::Directional => {
                probe.sh = directional();
                mean = toward;
            }
            ProceduralLight::Cone => {
                probe.sh = if amount < 0.0001 {
                    directional()
                } else {
                    let spread = amount.min(FRAC_PI_2).sin().powi(2);
                    of_color(cap(amount, toward).map(|value| value / spread))
                };
                mean = toward;
            }
            ProceduralLight::Sphere => {
                let away = length(toward);
                // From inside the sphere the stored light stays.
                if away > amount {
                    probe.sh = of_color(cap((amount / away).asin(), scaled(toward, 1.0 / away)));
                }
                mean = [0.0, 0.0, 1.0];
            }
            ProceduralLight::Hemisphere => {
                probe.sh = std::array::from_fn(|channel| {
                    let (above, below) = (color[channel], toward[channel]);
                    let mut out = [0.0; 9];
                    out[0] = 1.5 * PI.sqrt() * (above + below);
                    out[2] = 1.5 * (PI / 3.0).sqrt() * (above - below);
                    out
                });
                mean = [0.0, 0.0, 1.0];
            }
        }
        // Whatever the light, replaced or not.
        let tint = if tint == [0.0; 3] { [1.0; 3] } else { tint };
        for (channel, tint) in probe.sh.iter_mut().zip(tint) {
            *channel = channel.map(|value| value * scale * tint);
        }
        // As it stands, not normalized.
        if probe.bump == [0.0; 3] {
            probe.bump = mean;
        }
        probe
    }
}

/// A light of brightness 1 from every direction within `angle` of `toward`: a
/// zonal light, turned. The bands are written with sines, which stay exact for
/// a narrow angle: `1 - cos a` is `2 sin² (a / 2)`.
fn cap(angle: f32, [x, y, z]: [f32; 3]) -> [f32; 9] {
    let (sine, cosine) = angle.sin_cos();
    let root_3 = 3f32.sqrt();
    let bands = [
        PI.sqrt() * 2.0 * (angle / 2.0).sin().powi(2),
        (3.0 * PI).sqrt() / 2.0 * sine * sine,
        (5.0 * PI).sqrt() / 2.0 * cosine * sine * sine,
    ];
    let turned = [
        1.0,
        -y,
        z,
        -x,
        root_3 * x * y,
        -root_3 * y * z,
        z * z - (x * x + y * y) / 2.0,
        -root_3 * x * z,
        root_3 / 2.0 * (x * x - y * y),
    ];
    std::array::from_fn(|at| turned[at] * bands[[0, 1, 1, 1, 2, 2, 2, 2, 2][at]])
}

/// A sky by the formulas of the CIE.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Sky {
    is_clear: bool,
    /// Where the sun stands; without meaning under clouds.
    sun: [f32; 3],
    /// At the zenith.
    brightness: f32,
}

/// The skies of one lightmap: 98,304 directions each, and its probes mostly
/// name the same one.
#[derive(Default)]
struct Skies(Vec<(Sky, [f32; 9])>);

impl Skies {
    fn shape(&mut self, sky: Sky) -> [f32; 9] {
        if let Some((_, shape)) = self.0.iter().find(|(known, _)| *known == sky) {
            return *shape;
        }
        let shape = sky.shape();
        self.0.push((sky, shape));
        shape
    }
}

impl Sky {
    /// Its light in white, summed over the texels of a cube map of 128 by 128
    /// (Sapien `0x6CB0F0`).
    fn shape(&self) -> [f32; 9] {
        const SIDE: usize = 128;
        const GAIN: f64 = 10.0;
        let clear = self.is_clear.then(|| ClearSky::new(self.sun));
        let at = |step: usize| 2.0 * step as f64 / (SIDE - 1) as f64 - 1.0;
        let (mut sums, mut weights) = ([0.0f64; 9], 0.0f64);
        for (a, b) in (0..SIDE * SIDE).map(|texel| (at(texel / SIDE), at(texel % SIDE))) {
            let squared = 1.0 + a * a + b * b;
            let away = squared.sqrt();
            let weight = 4.0 / (squared * away);
            for face in [[a, b, 1.0], [-1.0, a, -b], [a, 1.0, -b], [1.0, -a, -b], [a, -b, -1.0], [a, -1.0, b]] {
                let toward = face.map(|part| part / away);
                let brightness = match &clear {
                    Some(clear) => clear.brightness(toward),
                    None => (1.0 + 2.0 * toward[2]) / 3.0,
                };
                let light = (brightness * f64::from(self.brightness)).max(0.0);
                weights += weight;
                for (sum, value) in sums.iter_mut().zip(sh_evaluate(toward.map(|part| part as f32))) {
                    *sum += weight * light * f64::from(value);
                }
            }
        }
        sums.map(|sum| (GAIN * sum / weights) as f32)
    }
}

/// The clear sky's brightness against that of its zenith (Sapien `0x6CBB00`).
struct ClearSky {
    sun: [f64; 3],
    /// What the formula gives for the zenith.
    zenith: f64,
}

impl ClearSky {
    fn new(sun: [f32; 3]) -> Self {
        let sun = sun.map(f64::from);
        let away = sun.iter().map(|part| part * part).sum::<f64>().sqrt();
        let sun = if away > 0.0 { sun.map(|part| part / away) } else { sun };
        Self { sun, zenith: 0.274 * Self::around_the_sun(sun[2]) }
    }

    /// `cosine`: of the angle to the sun.
    fn around_the_sun(cosine: f64) -> f64 {
        let cosine = cosine.clamp(-1.0, 1.0);
        0.91 + 10.0 * (-3.0 * cosine.acos()).exp() + 0.45 * cosine * cosine
    }

    fn brightness(&self, toward: [f64; 3]) -> f64 {
        if toward[2] <= 0.0 {
            return 0.0;
        }
        let cosine = toward.iter().zip(self.sun).map(|(a, b)| a * b).sum();
        Self::around_the_sun(cosine) * (1.0 - (-0.32 / toward[2]).exp()) / self.zenith
    }
}

fn mixed(from: &Sh, to: &Sh, t: f32) -> Sh {
    std::array::from_fn(|c| std::array::from_fn(|k| (to[c][k] - from[c][k]) * t + from[c][k]))
}

/// The light at `at` and its bump direction. `None` with no probes (the game's
/// green stand-in from below is not taken).
///
/// `prt_sample_lightprobes` (M `0x6CA4C0`): one probe as it is; else the
/// nearest, and the nearest of those on the far side of `at` from it
/// (`(at − p)·(at − p0) ≤ 0`); `at` projected on the segment between them,
/// clamped, lerps the coefficients and the bump direction.
///
/// Where [`H2Probes::cycle`] is set, `time` (the game's clock in seconds)
/// chooses the two probes and not the place, and there is no bump direction
/// (Sapien `0xA6A220`).
pub fn h2_probe_sample(probes: &H2Probes, at: [f32; 3], time: f64) -> Option<([[f32; 9]; 3], [f32; 3])> {
    let H2Probes { probes, cycle } = probes;
    if *cycle > 0.0 {
        if let [probe] = &probes[..] {
            return Some((probe.sh, [0.0; 3]));
        }
        let place = (time / f64::from(*cycle)).rem_euclid(1.0) * probes.len().checked_sub(1)? as f64;
        let from = probes.get(place as usize)?;
        let to = probes.get(place as usize + 1).unwrap_or(from);
        return Some((mixed(&from.sh, &to.sh, place.fract() as f32), [0.0; 3]));
    }
    if let [probe] = &probes[..] {
        return Some((probe.sh, probe.bump));
    }
    let distance = |p: &H2Probe| dot(minus(p.point, at), minus(p.point, at));
    let (first, p0) = probes.iter().enumerate().fold(None, |best: Option<(usize, &H2Probe)>, (i, p)| match best {
        Some((_, b)) if distance(b) <= distance(p) => best,
        _ => Some((i, p)),
    })?;
    let away = minus(at, p0.point);
    let p1 = probes
        .iter()
        .enumerate()
        .filter(|(i, p)| *i != first && dot(minus(at, p.point), away) <= 0.0)
        .fold(None, |best: Option<&H2Probe>, (_, p)| match best {
            Some(b) if distance(b) <= distance(p) => best,
            _ => Some(p),
        });
    let Some(p1) = p1 else { return Some((p0.sh, p0.bump)) };
    let span = minus(p0.point, p1.point);
    let length = dot(span, span);
    let t = if length.sqrt() > 1e-4 { dot(span, minus(p0.point, at)) / length } else { 0.0 };
    if t <= 0.0 {
        return Some((p0.sh, p0.bump));
    }
    if t >= 1.0 {
        return Some((p1.sh, p1.bump));
    }
    let bump = std::array::from_fn(|k| (p1.bump[k] - p0.bump[k]) * t + p0.bump[k]);
    Some((mixed(&p0.sh, &p1.sh, t), bump))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(x: f32, red: f32, bump: [f32; 3]) -> H2Probe {
        let mut sh = [[0.0; 9]; 3];
        sh[0][0] = red;
        H2Probe { point: [x, 0.0, 0.0], sh, bump }
    }

    fn red(probes: &H2Probes, x: f32, time: f64) -> Option<f32> {
        h2_probe_sample(probes, [x, 0.0, 0.0], time).map(|(sh, _)| sh[0][0])
    }

    /// `prt_sample_lightprobes`' choice: one probe as it is; between the
    /// nearest and the nearest across from it, a lerp by the projection; past
    /// either end, that probe alone; the control, no probes, samples nothing.
    #[test]
    fn prt_probe_sampling_follows_the_game() {
        let still = |probes: &[H2Probe]| H2Probes { probes: probes.to_vec(), cycle: 0.0 };
        let a = probe(0.0, 1.0, [0.0, 0.0, 1.0]);
        let b = probe(10.0, 3.0, [1.0, 0.0, 0.0]);
        assert_eq!(red(&still(&[]), 0.0, 0.0), None);
        assert_eq!(red(&still(&[b]), -50.0, 0.0), Some(3.0));
        // 4 from a, 6 from b: a is nearest, b across; t = 0.4.
        let (sh, bump) = h2_probe_sample(&still(&[a, b]), [4.0, 0.0, 0.0], 9.0).unwrap();
        assert!((sh[0][0] - 1.8).abs() < 1e-5 && (bump[0] - 0.4).abs() < 1e-5 && (bump[2] - 0.6).abs() < 1e-5);
        // Outside the pair on a's side: no probe across, a alone.
        assert_eq!(red(&still(&[a, b]), -3.0, 0.0), Some(1.0));
        // A third probe on the same side as b but farther is not chosen.
        let c = probe(30.0, 9.0, [0.0; 3]);
        assert!((red(&still(&[c, a, b]), 4.0, 0.0).unwrap() - 1.8).abs() < 1e-5);
    }

    #[test]
    fn a_cycle_runs_through_the_probes_wherever_the_object_stands() {
        let bump = [0.0, 0.0, 1.0];
        let cycling = |probes: &[H2Probe]| H2Probes { probes: probes.to_vec(), cycle: 2.0 };
        let three = cycling(&[probe(0.0, 1.0, bump), probe(10.0, 3.0, bump), probe(20.0, 7.0, bump)]);
        for (time, light) in [(0.0, 1.0), (0.5, 2.0), (1.0, 3.0), (1.5, 5.0), (2.0, 1.0), (4.5, 2.0)] {
            for x in [0.0, 19.0] {
                assert!((red(&three, x, time).unwrap() - light).abs() < 1e-5, "{time} s");
            }
        }
        assert_eq!(h2_probe_sample(&three, [0.0; 3], 0.5).unwrap().1, [0.0; 3]);
        // A one-probe cycle keeps its coefficients and still suppresses bump.
        assert_eq!(h2_probe_sample(&cycling(&[probe(0.0, 1.0, bump)]), [0.0; 3], 0.5), Some((probe(0.0, 1.0, bump).sh, [0.0; 3])));
        assert_eq!(h2_probe_sample(&cycling(&[]), [0.0; 3], 0.5), None);
    }

    fn environment(light: ProceduralLight, color: f32, toward: [f32; 3], amount: f32) -> StoredEnvironment {
        StoredEnvironment {
            probe: probe(0.0, 2.0, [0.0; 3]),
            mean: [0.1, 0.2, 0.3],
            tint: [0.0; 3],
            light,
            color: [color; 3],
            toward,
            amount,
        }
    }

    fn assert_near(found: [f32; 9], wanted: [f32; 9], within: f32, what: &str) {
        for (at, (found, wanted)) in found.into_iter().zip(wanted).enumerate() {
            assert!((found - wanted).abs() <= within, "{what}, coefficient {at}: {found} and not {wanted}");
        }
    }

    /// Numbers of the formulas worked out apart from this code.
    #[test]
    fn a_procedural_light_replaces_the_stored_one() {
        let finished = |environment: StoredEnvironment| environment.finished(1.0, &mut Skies::default());
        let clear = finished(environment(ProceduralLight::ClearSky, 1.0, [0.7, 0.7, 1.0], 0.3));
        let wanted = [0.72415, -0.24195, 0.56239, -0.24195, 0.19493, -0.24841, -0.12601, -0.24841, 0.0];
        assert_near(clear.sh[0], wanted, 1e-4, "clear sky");
        assert_eq!(clear.bump, [0.7, 0.7, 1.0], "the mean direction as it stands");
        let cloudy = finished(environment(ProceduralLight::CloudySky, 1.0, [0.0, 0.0, 1.0], 1.0));
        assert_near(cloudy.sh[2], [1.05775, 0.0, 0.91653, 0.0, 0.0, 0.0, 0.14693, 0.0, 0.0], 1e-4, "cloudy sky");
        let hemisphere = finished(environment(ProceduralLight::Hemisphere, 0.09, [0.22, 0.0, 0.0], 0.0));
        assert_near(hemisphere.sh[0], [0.82419, 0.0, -0.19955, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1e-4, "hemisphere");
        assert_eq!(hemisphere.bump, [0.0, 0.0, 1.0]);

        let toward = [0.6, 0.0, 0.8];
        let directional = finished(environment(ProceduralLight::Directional, 0.5, toward, 0.0));
        assert_eq!(directional.sh, sh_project(&[H2PrtLight { direction: toward, color: [0.5; 3] }]));
        assert_eq!(finished(environment(ProceduralLight::Cone, 0.5, toward, 0.0)).sh, directional.sh);
        // A narrow cone is the light from its one direction.
        let cone = finished(environment(ProceduralLight::Cone, 0.5, toward, 0.001));
        assert_near(cone.sh[1], sh_evaluate(toward).map(|value| value * PI * 0.5), 0.02, "narrow cone");
        // A sphere seen from outside is a cone without the division; from
        // inside, the stored light stays.
        let sphere = finished(environment(ProceduralLight::Sphere, 1.0, [0.0, 0.0, 2.0], 1.0));
        assert!((sphere.sh[0][0] - PI.sqrt() * (1.0 - 0.75f32.sqrt())).abs() < 1e-5);
        assert_eq!(finished(environment(ProceduralLight::Sphere, 1.0, [0.0, 0.0, 0.5], 1.0)).sh[0][0], 2.0);
    }

    #[test]
    fn scale_and_tint_apply_to_every_probe_and_the_bump_direction_comes_last() {
        let stored = || environment(ProceduralLight::None, 0.0, [0.0; 3], 0.0);
        let plain = stored().finished(3.0, &mut Skies::default());
        assert_eq!((plain.sh[0][0], plain.bump), (6.0, [0.1, 0.2, 0.3]));
        let tinted = StoredEnvironment { tint: [0.5, 1.0, 1.0], ..stored() }.finished(3.0, &mut Skies::default());
        assert_eq!(tinted.sh[0][0], 3.0);
        assert_eq!(stored().finished(0.0, &mut Skies::default()).sh, [[0.0; 9]; 3], "no scale is no light");
        let mut own = stored();
        own.probe.bump = [0.0, 1.0, 0.0];
        assert_eq!(own.finished(1.0, &mut Skies::default()).bump, [0.0, 1.0, 0.0]);
    }
}
