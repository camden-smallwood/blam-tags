//! Halo 2 loose BSP render sections into Halo 3 author geometry.
//!
//! Cluster and placement ordinals belong to the original partition. Only the
//! render representation changes: definition meshes and their compression rows
//! come first, followed by world-space cluster meshes. Collision and lightmap
//! compilation are separate from this move.

use super::*;
use crate::geometry::{index_start, read_compression_bounds_at};
use crate::math::{RealPoint3d, RealVector3d};
use crate::render_geometry::MeshVertexType;
use crate::render_import::QuantizeBounds;
use crate::render_model::{
    GeometryPartType, MeshFlags, MeshIndexBufferType, PartFlags, PerMeshRawDataFlags, PrtVertexType,
    RenderGeometryFlags, RenderVertex, read_h2_render_vertex,
};
use crate::tag_files::tag_groups::TagBlockMut;
use crate::tag_writer::{MissingField, set_required, try_set_flags, try_set_option, with_block};

const DEFINITIONS: &str = "instanced geometries definitions";
const INSTANCES: &str = "instanced geometry instances";
const RAW_RESOURCES: &str = "resource interface/raw_resources";
const RAW_DEFINITIONS: &str = "resource interface/raw_resources[0]/raw_items/instanced geometries definitions";
const MESHES: &str = "render geometry/meshes";
const TEMPORARY: &str = "render geometry/per mesh temporary";
const COMPRESSION: &str = "render geometry/compression info";
const SORTING_POSITIONS: &str = "render geometry/part sorting position";

struct GeometryError(String);

impl From<MissingField> for GeometryError {
    fn from(error: MissingField) -> Self {
        Self(format!("missing or incompatible field {}", error.0))
    }
}

type Result<T> = std::result::Result<T, GeometryError>;

fn applies(context: &ConversionContext<'_>) -> bool {
    context.source_game == GameId::Halo2
        && context.target_game == GameId::Halo3
        && context.group_name == "scenario_structure_bsp"
}

/// The ordinary block walk truncates at the target limit. These tables own
/// ordinals used by the existing partition and render data, so reject an
/// unrepresentable table before that walk.
pub(super) fn check_capacity(
    source: &TagFile,
    target: &TagFile,
    context: &ConversionContext<'_>,
) -> std::result::Result<(), String> {
    if !applies(context) {
        return Ok(());
    }
    let (source, target) = (source.root(), target.root());
    for name in ["clusters", INSTANCES, "materials"] {
        let count = block(&source, name).map_err(|error| error.0)?.len();
        let limit = block(&target, name).map_err(|error| error.0)?.definition().max_count() as usize;
        if count > limit {
            return Err(format!(
                "Halo 2 structure render geometry: {name} count {count} exceeds the Halo 3 limit of {limit}. \
                 The original ordinals cannot be preserved in one Halo 3 BSP."
            ));
        }
    }
    Ok(())
}

/// H2 names only the lighting mode. H3 also names the bake's bitmap policy;
/// Ares' geometry sampler consuming both modes alike does not establish
/// which H3 bake to author from an H2 placement alone.
pub(super) fn unsupported_lightmapping_policy(
    context: &ConversionContext<'_>,
    path: &str,
    option: &str,
) -> Option<&'static str> {
    (applies(context) && path.starts_with("instanced geometry instances[")
        && path.ends_with("]/lightmapping policy") && option == "per-pixel")
        .then_some("Halo 2's per-pixel policy does not specify Halo 3's separate/shared bitmap choice. \
                    The source policy was not translated; the target field was left at its default for lightmap authoring.")
}

fn material_shader(source: &TagStruct<'_>) -> Option<(&'static str, String)> {
    // The H2 structure ASS reader uses the active shader, or its legacy
    // predecessor if there is no active one.
    ["shader", "old shader"].into_iter().find_map(|name| {
        source.read_tag_ref_path(name).filter(|path| !path.is_empty()).map(|path| (name, path))
    })
}

pub(super) fn convert_material_shader(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> Option<&'static str> {
    if !applies(context) || !path.starts_with("materials[") || path.contains('/') {
        return None;
    }
    let (name, _) = material_shader(&source)?;
    convert_reference(source.field(name)?, target.field_mut("render method")?, &join_path(path, name), context);
    Some(name)
}

/// The geometry pass reads these directly from the original tag. Other
/// unmatched fields (including the collision in each definition) still go
/// through the ordinary loss report.
pub(super) fn owns_unmatched_field(context: &ConversionContext<'_>, path: &str) -> bool {
    if !applies(context) {
        return false;
    }
    let Some((owner, field)) = path.split_once("]/") else { return false };
    let section_field = if owner.starts_with("clusters[") {
        if matches!(field, "instanced geometry indices" | "index reorder table") {
            return true;
        }
        field.strip_prefix("cluster data[0]/section/")
    } else if owner.starts_with("instanced geometries definitions[") {
        if matches!(field, "checksum" | "bounding sphere center" | "bounding sphere radius" | "render info/index reorder table") {
            return true;
        }
        field.strip_prefix("render info/render data[0]/section/")
    } else {
        None
    };
    // Keep walking other fields in the containing structs. The listed legacy
    // streams are accounted for by Section::read.
    matches!(section_field, Some(
        "parts" | "subparts" | "raw vertices" | "strip indices"
        | "visibility bounds" | "visibility mopp code" | "mopp reorder table" | "vertex buffers"
    ))
}

pub(super) fn convert(cx: &mut PassCx<'_, '_>) -> std::result::Result<(), String> {
    if !applies(cx.context) {
        return Ok(());
    }
    move_geometry(cx).map_err(|error| format!("Halo 2 structure render geometry: {}", error.0))
}

fn move_geometry(cx: &mut PassCx<'_, '_>) -> Result<()> {
    let source = cx.source.root();
    let clusters = block(&source, "clusters")?;
    let definitions = block(&source, DEFINITIONS)?;
    let instances = block(&source, INSTANCES)?;
    let materials = block(&source, "materials")?.len();
    let target = cx.target.root();
    for (name, count) in [("clusters", clusters.len()), (INSTANCES, instances.len()), ("materials", materials)] {
        let actual = block(&target, name)?.len();
        if actual != count {
            return Err(GeometryError(format!("{name} did not retain its source ordinals: {count} source rows, {actual} target rows")));
        }
    }
    let source_materials = block(&source, "materials")?;
    let target_materials = block(&target, "materials")?;
    for (index, (from, to)) in source_materials.iter().zip(target_materials.iter()).enumerate() {
        if let Some((_, path)) = material_shader(&from)
            && to.read_tag_ref_path("render method").as_deref() != Some(path.as_str())
        {
            return Err(GeometryError(format!("material {index} lost its shader path {path}")));
        }
    }

    let placements = instances.iter().map(|instance| {
        let definition = integer(&instance, "instance definition")?;
        if definition < 0 || definition as usize >= definitions.len() {
            return Err(GeometryError(format!("placement has invalid definition index {definition}")));
        }
        Ok(definition as usize)
    }).collect::<Result<Vec<_>>>()?;

    let mut out = cx.target.root_mut();
    {
        let mut geometry = out.field_mut("render geometry").ok_or_else(|| MissingField("render geometry".into()))?;
        let mut geometry = geometry.as_struct_mut().ok_or_else(|| MissingField("render geometry".into()))?;
        set_flags(&mut geometry, "runtime flags", &[RenderGeometryFlags::Version2.into()])?;
    }
    if !definitions.is_empty() {
        with_block::<_, GeometryError>(&mut out, RAW_RESOURCES, |raw| {
            if raw.is_empty() {
                add_row(raw, RAW_RESOURCES)?;
            }
            Ok(())
        })?;
        with_block::<_, GeometryError>(&mut out, RAW_DEFINITIONS, |target| {
            if !target.is_empty() {
                return Err(GeometryError("instance definition table already populated".into()));
            }
            for (index, definition) in definitions.iter().enumerate() {
                let mut row = add_row(target, RAW_DEFINITIONS)?;
                let center = definition.read_point3d("bounding sphere center");
                let radius = definition.read_real("bounding sphere radius")
                    .ok_or_else(|| MissingField("bounding sphere radius".into()))?;
                if !all_finite(&center.to_array()) || !radius.is_finite() {
                    return Err(GeometryError(format!("{DEFINITIONS}[{index}]: non-finite bounding sphere")));
                }
                for name in ["checksum", "bounding sphere center", "bounding sphere radius"] {
                    set_required(&mut row, name, value(&definition, name)?)?;
                }
                set_required(&mut row, "mesh index", TagFieldData::ShortInteger(short(index)?))?;
                // Tool requires the compression index to equal the definition index.
                set_required(&mut row, "compression index", TagFieldData::ShortInteger(short(index)?))?;
            }
            Ok(())
        })?;
        let mut use_resource = out.field_path_mut("resource interface/use resource items")
            .ok_or_else(|| MissingField("resource interface/use resource items".into()))?;
        use_resource.set(TagFieldData::LongInteger(0))
            .map_err(|_| MissingField("resource interface/use resource items".into()))?;
        write_placement_bounds(&mut out, &instances, &definitions, &placements)?;
    }

    for (index, definition) in definitions.iter().enumerate() {
        let path = format!("{DEFINITIONS}[{index}]/render info");
        let info = definition.descend("render info").ok_or_else(|| MissingField(path.clone()))?;
        let section = Section::read(&info, "render data", materials, &path, cx.context)?;
        section.write(&mut out, index, MeshVertexType::Rigid, &[])?;
        report_index_reorder_table(&info, &path, cx.context);
    }
    for (index, cluster) in clusters.iter().enumerate() {
        let path = format!("clusters[{index}]");
        for name in ["bounds x", "bounds y", "bounds z"] {
            let bounds = cluster.read_real_bounds(name);
            if !all_finite(&[bounds.lower, bounds.upper]) {
                return Err(GeometryError(format!("{path}/{name} contains a non-finite value")));
            }
        }
        let section = Section::read(&cluster, "cluster data", materials, &path, cx.context)?;
        let instance_buckets = buckets(&cluster, &placements)?;
        let mesh = definitions.len() + index;
        section.write(&mut out, mesh, MeshVertexType::World, &instance_buckets)?;
        with_block::<_, GeometryError>(&mut out, "clusters", |target| {
            let mut row = target.element_mut(index).ok_or_else(|| MissingField(path.clone()))?;
            set_required(&mut row, "mesh index", TagFieldData::ShortInteger(short(mesh)?))?;
            Ok(())
        })?;
        report_index_reorder_table(&cluster, &path, cx.context);
    }

    if materials != 0 {
        note(cx.context, "materials", "Material slots and shader paths were carried; Halo 2 shaders referenced by those paths require Halo 3 render methods.");
    }
    cx.context.report.tally_n(Tally::ConvertedSemantic, definitions.len() + clusters.len());
    note(cx.context, "render geometry", "Only BSP render geometry was translated. Halo 2 collision, partition data and compiled lightmaps were not rebuilt.");
    Ok(())
}

fn block<'a>(parent: &TagStruct<'a>, path: &str) -> Result<TagBlock<'a>> {
    parent.field_path(path).and_then(|field| field.as_block())
        .ok_or_else(|| MissingField(path.into()).into())
}

fn value(parent: &TagStruct<'_>, name: &str) -> Result<TagFieldData> {
    parent.field(name).and_then(|field| field.value())
        .ok_or_else(|| MissingField(name.into()).into())
}

fn integer(parent: &TagStruct<'_>, name: &str) -> Result<i128> {
    parent.read_int_any(name).ok_or_else(|| MissingField(name.into()).into())
}

fn word(parent: &TagStruct<'_>, name: &str) -> Result<usize> {
    Ok(index_start(integer(parent, name)?))
}

fn short(index: usize) -> Result<i16> {
    i16::try_from(index).map_err(|_| GeometryError(format!("block index {index} exceeds a signed short")))
}

fn unsigned_short(index: usize) -> Result<i16> {
    u16::try_from(index).map(|word| word as i16)
        .map_err(|_| GeometryError(format!("index or count {index} exceeds an unsigned short")))
}

fn add_row<'a>(output: &'a mut TagBlockMut<'_>, name: &str) -> Result<TagStructMut<'a>> {
    let limit = output.definition().max_count() as usize;
    if output.len() >= limit {
        return Err(GeometryError(format!("{name} exceeds the target limit of {limit}")));
    }
    let index = output.add_element();
    Ok(output.element_mut(index).expect("just added"))
}

fn set_enum(output: &mut TagStructMut<'_>, name: &str, option: &str) -> Result<()> {
    if !try_set_option(output, name, option) {
        return Err(GeometryError(format!("target {name} has no option {option}")));
    }
    Ok(())
}

fn set_flags(output: &mut TagStructMut<'_>, name: &str, flags: &[&str]) -> Result<()> {
    if !flags.is_empty() && !try_set_flags(output, name, flags) {
        return Err(GeometryError(format!("target {name} does not support {flags:?}")));
    }
    Ok(())
}

fn note(context: &mut ConversionContext<'_>, path: &str, message: &str) {
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning, path: path.into(), message: message.into(),
    });
}

fn report_index_reorder_table(owner: &TagStruct<'_>, path: &str, context: &mut ConversionContext<'_>) {
    if let Some(table) = owner.field("index reorder table").and_then(|field| field.as_block())
        && !table.is_empty()
    {
        record_unsupported(
            context,
            format!("{path}/index reorder table"),
            format!("Halo 2's index reorder table (entry count: {}) has no Halo 3 counterpart; the authored triangle-list order was retained", table.len()),
        );
    }
}

fn write_placement_bounds(
    target: &mut TagStructMut<'_>,
    instances: &TagBlock<'_>,
    definitions: &TagBlock<'_>,
    placements: &[usize],
) -> Result<()> {
    with_block(target, INSTANCES, |rows| {
        for (index, (instance, &definition)) in instances.iter().zip(placements).enumerate() {
            let mut row = rows.element_mut(index).expect("placement counts verified");
            set_required(&mut row, "instance definition", TagFieldData::ShortBlockIndex(short(definition)?))?;
            let def = definitions.element(definition).expect("definition indices verified");
            let center = def.read_point3d("bounding sphere center");
            let radius = def.read_real("bounding sphere radius").ok_or_else(|| MissingField("bounding sphere radius".into()))?;
            let scale = instance.read_real("scale").ok_or_else(|| MissingField("scale".into()))?;
            let position = instance.read_point3d("position");
            let f = instance.read_vec3("forward");
            let l = instance.read_vec3("left");
            let u = instance.read_vec3("up");
            let world = RealPoint3d {
                x: position.x + scale * (f.i * center.x + l.i * center.y + u.i * center.z),
                y: position.y + scale * (f.j * center.x + l.j * center.y + u.j * center.z),
                z: position.z + scale * (f.k * center.x + l.k * center.y + u.k * center.z),
            };
            // Even finite source transforms can overflow when applied to
            // the local sphere. A non-finite result cannot be culled.
            let world_radius = radius * scale.abs();
            if !all_finite(&world.to_array()) || !world_radius.is_finite() {
                return Err(GeometryError(format!("{INSTANCES}[{index}]: non-finite world bounding sphere")));
            }
            set_required(&mut row, "world bounding sphere center", TagFieldData::RealPoint3d(world))?;
            set_required(&mut row, "world bounding sphere radius", TagFieldData::Real(world_radius))?;
            // Placements are retained by the walk, including their policies and
            // transforms. H2's baked lighting is not a Halo 3 texcoord block.
            set_required(&mut row, "lightmap texcoord block index", TagFieldData::ShortInteger(-1))?;
        }
        Ok(())
    })
}

type Buckets = Vec<(usize, Vec<usize>)>;

fn buckets(cluster: &TagStruct<'_>, placements: &[usize]) -> Result<Buckets> {
    let mut buckets = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for entry in block(cluster, "instanced geometry indices")?.iter() {
        let index = word(&entry, "instanced geometry index")?;
        let &definition = placements.get(index)
            .ok_or_else(|| GeometryError(format!("cluster references absent placement {index}")))?;
        buckets.entry(definition).or_default().push(index);
    }
    Ok(buckets.into_iter().collect())
}

struct Part {
    kind: GeometryPartType,
    flags: Vec<PartFlags>,
    material: i16,
    sort_point: Option<RealPoint3d>,
    indices: std::ops::Range<usize>,
    subparts: std::ops::Range<usize>,
}

struct Subpart {
    part: usize,
    indices: std::ops::Range<usize>,
}

struct Section {
    path: String,
    vertices: Vec<RenderVertex>,
    indices: Vec<usize>,
    parts: Vec<Part>,
    subparts: Vec<Subpart>,
}

impl Section {
    fn read(owner: &TagStruct<'_>, name: &str, materials: usize, path: &str, context: &mut ConversionContext<'_>) -> Result<Self> {
        let error = |why| GeometryError(format!("{path}/{name}: {why}"));
        let data = block(owner, name)?;
        let section_path = format!("{name}[0]/section");
        let info = owner.descend("section info").ok_or_else(|| MissingField(format!("{path}/section info")))?;
        let declared_triangles = word(&info, "total triangle count")?;
        let declared_vertices = word(&info, "total vertex count")?;
        let resource_bytes = owner.descend("geometry block info")
            .and_then(|info| info.read_int_any("block size")).unwrap_or(0);
        if data.len() > 1 {
            return Err(error("more than one section in a single render owner"));
        }
        let Some(section) = owner.descend(&section_path) else {
            if !data.is_empty() || declared_triangles != 0 || declared_vertices != 0 || resource_bytes != 0 {
                return Err(GeometryError(format!(
                    "{path}/{name}: declared geometry has no inline section \
                     ({declared_vertices} vertices, {declared_triangles} triangles, {resource_bytes} resource bytes)",
                )));
            }
            return Ok(Self {
                path: format!("{path}/{section_path}"),
                vertices: Vec::new(),
                indices: Vec::new(),
                parts: Vec::new(),
                subparts: Vec::new(),
            });
        };

        let raw_vertices = block(&section, "raw vertices")?;
        // Zero totals can be unset in author data. Nonzero totals establish
        // a minimum without discarding any extra author vertices or indices.
        if declared_vertices > raw_vertices.len() {
            return Err(GeometryError(format!(
                "{path}/{name}: declared {declared_vertices} vertices but only {} inline vertices are present",
                raw_vertices.len(),
            )));
        }
        if resource_bytes != 0 && raw_vertices.is_empty() {
            return Err(error("declared geometry resource has no inline vertex data"));
        }
        let indices = block(&section, "strip indices")?.iter()
            .map(|index| word(&index, "index")).collect::<Result<Vec<_>>>()?;
        let source_parts = block(&section, "parts")?;
        let source_subparts = block(&section, "subparts")?;
        let visibility_bounds = block(&section, "visibility bounds")?;
        let mut parts = Vec::with_capacity(source_parts.len());
        let mut subparts = Vec::with_capacity(source_subparts.len());
        for (part_index, part) in source_parts.iter().enumerate() {
            let part_path = format!("{path}/{section_path}/parts[{part_index}]");
            let material = integer(&part, "material")?;
            if material != -1 && (material < 0 || material as usize >= materials) {
                return Err(error("part material is outside the source material table"));
            }
            let name = part.read_enum_name("type").ok_or_else(|| error("unnamed part type"))?;
            // The H2 enum calls Ares' opaque-not-drawn case simply "not drawn".
            let name = if name == "not drawn" { "opaque not drawn".into() } else { name.replace('-', " ") };
            let kind = name.parse().map_err(|_| error("no Halo 3 counterpart for the part type"))?;
            let mut flags = Vec::new();
            let field = part.field("flags").ok_or_else(|| MissingField("part flags".into()))?;
            let bits = field.flag_bits().ok_or_else(|| MissingField("part flags".into()))?;
            let names: Vec<_> = field.flag_names().map(|(bit, name)| (bit, name.to_owned())).collect();
            let flags_path = format!("{part_path}/flags");
            record_unnamed_flag_bits(bits, &names, &flags_path, context);
            for (_, name) in names {
                if let Ok(flag) = name.parse::<PartFlags>() {
                    flags.push(flag);
                } else if !matches!(name.as_str(), "new part types" | "override triangle list") {
                    record_unsupported(context, flags_path.clone(), format!("Halo 3 has no part flag named {name}"));
                }
            }
            let triangles = run(&part, "strip start index", "strip length")?;
            if triangles.end > indices.len() || !triangles.len().is_multiple_of(3)
                || indices[triangles.clone()].iter().any(|&vertex| vertex >= raw_vertices.len())
            {
                return Err(error("part is not a valid triangle-list range"));
            }
            let mut subparts = run(&part, "first subpart index", "subpart count")?;
            if subparts.is_empty() && subparts.start > source_subparts.len() {
                subparts = 0..0;
            }
            if subparts.end > source_subparts.len() {
                return Err(error("part subpart range is outside the section"));
            }
            let sort_point = if kind == GeometryPartType::Transparent {
                let position_path = || format!("{part_path}/position");
                let Some(TagFieldData::RealPoint3d(point)) = part.field("position").and_then(|field| field.value()) else {
                    return Err(MissingField(position_path()).into());
                };
                if !all_finite(&[point.x, point.y, point.z]) {
                    return Err(GeometryError(format!("{} contains a non-finite value", position_path())));
                }
                Some(point)
            } else {
                None
            };
            for field in ["lod mipmap magic number", "max nodes/vertex", "contributing compound node count", "node weights"] {
                if part.field(field).is_some_and(field_has_meaningful_value) {
                    record_unsupported(context, format!("{part_path}/{field}"),
                        "This Halo 2 part field is not carried into the Halo 3 author mesh".into());
                }
            }
            if part.field("node indices").is_some_and(has_nondefault_node_indices) {
                record_unsupported(context, format!("{part_path}/node indices"),
                    "The static Halo 3 BSP mesh does not carry Halo 2 part centroid node bindings".into());
            }
            if sort_point.is_none() && part.field("position").is_some_and(field_has_meaningful_value) {
                record_unsupported(context, format!("{part_path}/position"),
                    "Halo 3's sorting position is only used for transparent parts; this centroid was not carried".into());
            }
            parts.push(Part { kind, flags, material: material as i16, sort_point, indices: triangles, subparts });
        }
        for (index, subpart) in source_subparts.iter().enumerate() {
            let part = word(&subpart, "part index")?;
            let Some(owner) = parts.get(part).filter(|owner| owner.subparts.contains(&index)) else {
                return Err(error("subpart does not address complete triangles of its parent part"));
            };
            let mut range = run(&subpart, "indices_start_index", "indices_length")?;
            if range.is_empty() {
                // Empty children still have an owner and ordinal, but their
                // first index can be NONE or lie outside the parent's span.
                if range.start < owner.indices.start || range.start > owner.indices.end {
                    range = owner.indices.start..owner.indices.start;
                }
            } else if range.start < owner.indices.start || range.end > owner.indices.end
                || !range.len().is_multiple_of(3) || !(range.start - owner.indices.start).is_multiple_of(3)
            {
                return Err(error("subpart does not address complete triangles of its parent part"));
            }
            subparts.push(Subpart { part, indices: range });
        }
        for (index, part) in parts.iter().enumerate() {
            let children = &subparts[part.subparts.clone()];
            if children.iter().any(|subpart| subpart.part != index) {
                return Err(error("part names a subpart owned by another part"));
            }
            // H3 draws the subpart ranges when they exist. Keep the spans in
            // source order, but refuse a list that would omit or repeat some
            // of the original part's triangles at that boundary.
            let mut spans: Vec<_> = children.iter().map(|subpart| &subpart.indices)
                .filter(|span| !span.is_empty()).collect();
            if !spans.is_empty() {
                spans.sort_unstable_by_key(|span| span.start);
                let contiguous = spans.iter().try_fold(part.indices.start, |end, span| {
                    (end == span.start).then_some(span.end)
                });
                if contiguous != Some(part.indices.end) {
                    return Err(error("subparts do not cover their parent's triangle range exactly"));
                }
            }
        }
        if declared_triangles != 0 {
            let inline_triangles = covered_triangles(&parts);
            if declared_triangles > inline_triangles {
                return Err(GeometryError(format!(
                    "{path}/{name}: declared {declared_triangles} triangles but the inline parts cover only {inline_triangles}",
                )));
            }
        }
        let path = format!("{path}/{section_path}");
        // A zero index is meaningful when it names a real visibility row.
        if let Some(index) = source_subparts.iter().position(|subpart| {
            subpart.read_int_any("visibility_bounds_index")
                .and_then(|index| usize::try_from(index).ok())
                .is_some_and(|index| index < visibility_bounds.len())
        }) {
            record_unsupported(context, format!("{path}/subparts[{index}]/visibility_bounds_index"),
                "Halo 2's link to compiled visibility bounds is not used in Halo 3 author geometry".into());
        }
        for (name, rows) in [
            ("vertex buffers", block(&section, "vertex buffers")?),
            ("visibility bounds", visibility_bounds),
            ("mopp reorder table", block(&section, "mopp reorder table")?),
        ] {
            if !rows.is_empty() {
                record_unsupported(context, format!("{path}/{name}"),
                    "This Halo 2 compiled render stream is not used in Halo 3 author geometry".into());
            }
        }
        if section.field("visibility mopp code").and_then(|f| f.as_data()).is_some_and(|b| !b.is_empty())
        {
            record_unsupported(context, format!("{path}/visibility mopp code"),
                "This Halo 2 compiled render stream is not used in Halo 3 author geometry".into());
        }
        // The Port Tags review groups losses by path. Report the first
        // populated row of each stream, separately from runtime buffers.
        for field in [
            "secondary texcoord", "anisotropic binormal", "primary lightmap incident direction", "primary lightmap color",
            "node indices (OLD)", "node indices (NEW)", "node weights", "adjusted compound node index",
        ] {
            if let Some(index) = raw_vertices.iter().position(|vertex| match field {
                "node indices (OLD)" | "node indices (NEW)" => vertex.field(field).is_some_and(has_nondefault_node_indices),
                "adjusted compound node index" => vertex.read_int_any(field).is_some_and(|index| index > 0),
                _ => vertex.field(field).is_some_and(field_has_meaningful_value),
            }) {
                record_unsupported(
                    context,
                    format!("{path}/raw vertices[{index}]/{field}"),
                    "This Halo 2 vertex stream is not carried into the converted Halo 3 author mesh".into(),
                );
            }
        }
        let vertices = raw_vertices.iter().enumerate()
            .map(|(index, vertex)| checked_vertex(&vertex, &path, index))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { path, vertices, indices, parts, subparts })
    }

    fn write(
        &self,
        target: &mut TagStructMut<'_>,
        mesh_index: usize,
        vertex_type: MeshVertexType,
        buckets: &[(usize, Vec<usize>)],
    ) -> Result<()> {
        let bounds = if vertex_type == MeshVertexType::Rigid {
            let (positions, texcoords): (Vec<_>, Vec<_>) = self.vertices.iter()
                .map(|v| (v.position, v.texcoord)).unzip();
            let bounds = (!positions.is_empty()).then(|| QuantizeBounds::of(&positions, &texcoords));
            with_block::<_, GeometryError>(target, COMPRESSION, |rows| {
                if rows.len() != mesh_index {
                    return Err(GeometryError("could not write the definition's compression row".into()));
                }
                let mut row = add_row(rows, COMPRESSION)?;
                // Empty rigid definitions still own a row, but Guardian's
                // empty definitions (including 97) leave it zero and unflagged.
                if let Some(bounds) = &bounds
                    && !bounds.try_write_into(&mut row)
                {
                    return Err(GeometryError("could not write the definition's compression bounds".into()));
                }
                Ok(())
            })?;
            bounds
        } else {
            None
        };
        let first_sort_point = self.write_sort_points(target)?;
        with_block(target, MESHES, |meshes| {
            if meshes.len() != mesh_index {
                return Err(GeometryError("mesh table already populated".into()));
            }
            let mut mesh = add_row(meshes, MESHES)?;
            set_enum(&mut mesh, "vertex type", vertex_type.into())?;
            if vertex_type == MeshVertexType::Rigid {
                set_flags(&mut mesh, "mesh flags", &[MeshFlags::MeshHasPerInstanceLighting.into()])?;
            }
            set_enum(&mut mesh, "PRT vertex type", PrtVertexType::None.into())?;
            set_enum(&mut mesh, "index buffer type", MeshIndexBufferType::TriangleList.into())?;
            set_required(&mut mesh, "rigid node index", TagFieldData::CharInteger(-1))?;
            set_required(&mut mesh, "index buffer index", TagFieldData::ShortInteger(-1))?;
            set_required(&mut mesh, "index buffer tessellation", TagFieldData::ShortInteger(-1))?;
            self.write_parts(&mut mesh, first_sort_point)?;
            write_buckets(&mut mesh, buckets)
        })?;
        with_block::<_, GeometryError>(target, TEMPORARY, |rows| {
            if rows.len() != mesh_index {
                return Err(GeometryError("temporary mesh table already populated".into()));
            }
            let mut row = add_row(rows, TEMPORARY)?;
            let triangle_lists = PerMeshRawDataFlags::IndicesAreTriangleLists.into();
            set_flags(&mut row, "flags", &[triangle_lists])?;
            with_block::<_, GeometryError>(&mut row, "raw vertices", |vertices| {
                for (index, vertex) in self.vertices.iter().enumerate() {
                    write_vertex(&mut add_row(vertices, "raw vertices")?, vertex, bounds.as_ref())
                        .map_err(|error| GeometryError(format!("{}/raw vertices[{index}]: {}", self.path, error.0)))?;
                }
                Ok(())
            })?;
            with_block(&mut row, "raw indices", |indices| {
                for &index in &self.indices {
                    let mut row = add_row(indices, "raw indices")?;
                    set_required(&mut row, "word", TagFieldData::ShortInteger(unsigned_short(index)?))?;
                }
                Ok(())
            })
        })?;
        if bounds.is_some() {
            self.check_rigid_triangles(&target.as_ref(), mesh_index)?;
        }
        Ok(())
    }

    fn check_rigid_triangles(&self, target: &TagStruct<'_>, mesh_index: usize) -> Result<()> {
        let bounds = read_compression_bounds_at(target, mesh_index).for_vertex_type(Some(MeshVertexType::Rigid));
        let raw = block(target, &format!("{TEMPORARY}[{mesh_index}]/raw vertices"))?;
        let decoded = raw.iter().enumerate().map(|(index, vertex)| {
            let position = bounds.decompress_position(vertex.read_point3d("position"));
            if !all_finite(&position.to_array()) {
                return Err(GeometryError(format!("{}/raw vertices[{index}]: Halo 3 compression decodes to a non-finite position", self.path)));
            }
            Ok(position)
        }).collect::<Result<Vec<_>>>()?;
        for (part_index, part) in self.parts.iter().enumerate() {
            for (triangle_index, triangle) in self.indices[part.indices.clone()].as_chunks::<3>().0.iter().enumerate() {
                if triangle_is_degenerate(triangle.map(|index| decoded[index]))
                    && !triangle_is_degenerate(triangle.map(|index| self.vertices[index].position))
                {
                    return Err(GeometryError(format!(
                        "{}/parts[{part_index}]: Halo 3 rigid compression collapses triangle {triangle_index} \
                         (strip index offset {})",
                        self.path, part.indices.start + triangle_index * 3,
                    )));
                }
            }
        }
        Ok(())
    }

    fn write_sort_points(&self, target: &mut TagStructMut<'_>) -> Result<usize> {
        if self.parts.iter().all(|part| part.sort_point.is_none()) {
            return Ok(0);
        }
        with_block(target, SORTING_POSITIONS, |rows| {
            let first = rows.len();
            for point in self.parts.iter().filter_map(|part| part.sort_point) {
                short(rows.len())?;
                let mut row = add_row(rows, SORTING_POSITIONS)?;
                // H2 supplies a centroid. The zero plane and radius keep
                // this as point-only sorting in H3.
                set_required(&mut row, "position", TagFieldData::RealPoint3d(point))?;
            }
            Ok(first)
        })
    }

    fn write_parts(&self, mesh: &mut TagStructMut<'_>, mut next_sort_point: usize) -> Result<()> {
        with_block::<_, GeometryError>(mesh, "parts", |parts| {
            for part in &self.parts {
                let mut row = add_row(parts, "parts")?;
                set_required(&mut row, "render method index", TagFieldData::ShortBlockIndex(part.material))?;
                let sort_index = if part.sort_point.is_some() {
                    let index = short(next_sort_point)?;
                    next_sort_point += 1;
                    index
                } else {
                    -1
                };
                set_required(&mut row, "transparent sorting index", TagFieldData::ShortBlockIndex(sort_index))?;
                set_required(&mut row, "part type", TagFieldData::CharInteger(part.kind as i8))?;
                let flags: Vec<&str> = part.flags.iter().map(|flag| (*flag).into()).collect();
                set_flags(&mut row, "part flags", &flags)?;
                set_run(&mut row, "index start", "index count", &part.indices)?;
                set_run(&mut row, "subpart start", "subpart count", &part.subparts)?;
                let vertices = self.indices[part.indices.clone()].iter().collect::<HashSet<_>>().len();
                set_required(&mut row, "budget vertex count", TagFieldData::ShortInteger(unsigned_short(vertices)?))?;
            }
            Ok(())
        })?;
        with_block(mesh, "subparts", |subparts| {
            for subpart in &self.subparts {
                let mut row = add_row(subparts, "subparts")?;
                set_run(&mut row, "index start", "index count", &subpart.indices)?;
                set_required(&mut row, "part index", TagFieldData::ShortBlockIndex(short(subpart.part)?))?;
            }
            Ok(())
        })
    }
}

fn has_nondefault_node_indices(field: TagField<'_>) -> bool {
    // An all-zero slot array or NONE sentinels do not establish a binding by
    // themselves. A nonzero weight in a slot is reported separately.
    field.as_array().is_some_and(|array| array.iter().any(|row| {
        row.fields().any(|field| field.value().and_then(|value| value.int_any()).is_some_and(|index| index > 0))
    }))
}

fn triangle_is_degenerate([a, b, c]: [RealPoint3d; 3]) -> bool {
    if a == b || a == c || b == c {
        return true;
    }
    // Check the signed area in each coordinate plane. With distinct
    // corners, a triangle is collinear exactly when all three are zero.
    [(0, 1), (0, 2), (1, 2)].into_iter().all(|(x, y)| {
        let [a, b, c] = [a, b, c].map(|point| {
            let coordinates = point.to_array();
            [f64::from(coordinates[x]), f64::from(coordinates[y])]
        });
        // Products of two f32 coordinates are exact in f64. Form the
        // determinant from those products: subtracting edges first can
        // round away small differences between widely separated vertices.
        exact_sum_is_zero([
            a[0] * b[1], b[0] * c[1], c[0] * a[1],
            -a[1] * b[0], -b[1] * c[0], -c[1] * a[0],
        ])
    })
}

fn exact_sum_is_zero(terms: [f64; 6]) -> bool {
    // Add each term with TwoSum, retaining its rounding error as a separate
    // component of the nonoverlapping expansion. No area cutoff is needed.
    let mut expansion = [0.0; 6];
    let mut len = 0;
    for mut term in terms {
        let mut next = 0;
        for index in 0..len {
            let component = expansion[index];
            let sum = term + component;
            let rounded_component = sum - term;
            let error = (term - (sum - rounded_component)) + (component - rounded_component);
            if error != 0.0 {
                expansion[next] = error;
                next += 1;
            }
            term = sum;
        }
        if term != 0.0 {
            expansion[next] = term;
            next += 1;
        }
        len = next;
    }
    len == 0
}

fn covered_triangles(parts: &[Part]) -> usize {
    // A section count describes geometry in the index buffer. Padding or a
    // second part naming the same run cannot make up for a short stream.
    // Parts group triples from their own start; overlapping words from
    // different alignments still name different triangles.
    let mut ranges: Vec<_> = parts.iter().map(|part| &part.indices)
        .filter(|range| !range.is_empty()).collect();
    ranges.sort_unstable_by_key(|range| range.start);
    let mut ends = [0; 3];
    let mut triangles = 0;
    for range in ranges {
        let end = &mut ends[range.start % 3];
        triangles += range.end.saturating_sub(range.start.max(*end)) / 3;
        *end = (*end).max(range.end);
    }
    triangles
}

fn run(row: &TagStruct<'_>, start: &str, count: &str) -> Result<std::ops::Range<usize>> {
    let first = word(row, start)?;
    let count = word(row, count)?;
    // An empty run may have a NONE first index; it addresses no rows.
    Ok(if count == 0 && first == u16::MAX as usize { 0..0 } else { first..first + count })
}

fn set_run(row: &mut TagStructMut<'_>, start: &str, count: &str, range: &std::ops::Range<usize>) -> Result<()> {
    set_required(row, start, TagFieldData::ShortInteger(unsigned_short(range.start)?))?;
    set_required(row, count, TagFieldData::ShortInteger(unsigned_short(range.len())?))?;
    Ok(())
}

fn all_finite(components: &[f32]) -> bool {
    components.iter().all(|value| value.is_finite())
}

fn checked_vertex(source: &TagStruct<'_>, section: &str, index: usize) -> Result<RenderVertex> {
    let mut vertex = read_h2_render_vertex(source);
    let check = |field: &str, components: &[f32]| {
        if !all_finite(components) {
            Err(GeometryError(format!("{section}/raw vertices[{index}]/{field} contains a non-finite value")))
        } else {
            Ok(())
        }
    };
    let Some(TagFieldData::RealPoint2d(lightmap)) = source.field("primary lightmap texcoord").and_then(|field| field.value()) else {
        return Err(MissingField(format!("{section}/raw vertices[{index}]/primary lightmap texcoord")).into());
    };
    vertex.lightmap_texcoord = lightmap;
    let RealPoint3d { x, y, z } = vertex.position;
    check("position", &[x, y, z])?;
    check("texcoord", &[vertex.texcoord.x, vertex.texcoord.y])?;
    check("primary lightmap texcoord", &[lightmap.x, lightmap.y])?;
    for (field, RealVector3d { i, j, k }) in [
        ("normal", vertex.normal), ("tangent", vertex.tangent), ("binormal", vertex.binormal),
    ] {
        check(field, &[i, j, k])?;
    }
    Ok(vertex)
}

fn write_vertex(row: &mut TagStructMut<'_>, vertex: &RenderVertex, bounds: Option<&QuantizeBounds>) -> Result<()> {
    let (mut position, mut texcoord) = (vertex.position, vertex.texcoord);
    if let Some(bounds) = bounds {
        position = bounds.normalize_position(position);
        texcoord = bounds.normalize_texcoord(texcoord);
        // Even finite source values can overflow a compression span. At
        // least the upper endpoint then fails normalization (inf / inf).
        if [position.x, position.y, position.z].into_iter().any(|value| !(0.0..=1.0).contains(&value)) {
            return Err(GeometryError("position cannot be normalized into Halo 3 compression bounds".into()));
        }
        if [texcoord.x, texcoord.y].into_iter().any(|value| !(0.0..=1.0).contains(&value)) {
            return Err(GeometryError("texcoord cannot be normalized into Halo 3 compression bounds".into()));
        }
    }
    set_required(row, "position", TagFieldData::RealPoint3d(position))?;
    set_required(row, "texcoord", TagFieldData::RealPoint2d(texcoord))?;
    for (name, RealVector3d { i: x, j: y, k: z }) in [
        ("normal", vertex.normal), ("tangent", vertex.tangent), ("binormal", vertex.binormal),
    ] {
        set_required(row, name, TagFieldData::RealPoint3d(RealPoint3d { x, y, z }))?;
    }
    set_required(row, "lightmap texcoord", TagFieldData::RealPoint2d(vertex.lightmap_texcoord))?;
    Ok(())
}

fn write_buckets(mesh: &mut TagStructMut<'_>, buckets: &[(usize, Vec<usize>)]) -> Result<()> {
    with_block(mesh, "instance buckets", |rows| {
        for (definition, instances) in buckets {
            let mut bucket = add_row(rows, "instance buckets")?;
            let definition = TagFieldData::ShortInteger(short(*definition)?);
            // Definition meshes occupy the same ordinals as their definitions.
            set_required(&mut bucket, "mesh index", definition.clone())?;
            set_required(&mut bucket, "definition index", definition)?;
            with_block::<_, GeometryError>(&mut bucket, "instances", |rows| {
                for &instance in instances {
                    let mut row = add_row(rows, "instances")?;
                    set_required(&mut row, "instance index", TagFieldData::ShortInteger(unsigned_short(instance)?))?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })
}
