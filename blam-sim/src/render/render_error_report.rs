//! The import tools' error reports a render, collision or physics model tag
//! carries, as primitives drawn over the model (Ares draws the same reports
//! from `render/render_debug`'s tag error reports). They are read when they are
//! first shown: a report can run to thousands of points.

use std::sync::Arc;

use blam_tags::{ReadPlan, Reads, TagFieldData, TagFile, TagStruct, Want};

use crate::models::models::{
    LoadedRenderModel, MODEL_ERROR_FALLBACK_COLOR, ModelErrorPoint, ModelErrorPrimitive, ModelErrorShape,
    RenderModelLayer,
};

/// Cheap presence check: no report points are decoded.
pub(crate) fn has_model_errors(root: &TagStruct<'_>) -> bool {
    root.field("errors").and_then(|field| field.as_block()).is_some_and(|categories| !categories.is_empty())
}

/// Attach every drawable error-report primitive in `tag` to `preview`.
///
/// The three model tag families share this schema, a few fields apart.
/// Missing blocks and fields are intentionally tolerated: older tags and
/// stripped shipping tags commonly retain the schema but no reports.
pub fn append_model_errors(
    tag: &TagFile,
    preview: &mut LoadedRenderModel,
    layer: RenderModelLayer,
) {
    let root = tag.root();
    let Some(categories) = root.field("errors").and_then(|field| field.as_block()) else {
        return;
    };

    for category in categories.iter() {
        let category_name = Some(category.string_id("name")).filter(|name| !name.trim().is_empty());
        // One allocation per category, shared by its every primitive: a BSP
        // report runs to thousands.
        let category_label: Arc<str> = Arc::from(category_name.unwrap_or("Model error"));
        let category_severity = read_report_severity(&category, "report type");
        let Some(reports) = category.field("reports").and_then(|field| field.as_block()) else {
            continue;
        };
        for report in reports.iter() {
            // Hover shows the concise report category ("open edge",
            // "duplicate triangle", …), not the often long per-instance log
            // sentence. Comment primitives are the one exception below.
            let label = Arc::clone(&category_label);
            let severity = read_report_severity(&report, "type")
                .or(category_severity)
                .unwrap_or_default();
            if !matches!(severity, ReportSeverity::Warning | ReportSeverity::Error) {
                continue;
            }
            let non_critical = read_non_critical_flag(&report).unwrap_or(false)
                || read_non_critical_flag(&category).unwrap_or(false);

            append_point_block(&report, "vertices", &label, non_critical, layer, preview);
            append_comment_block(&report, &label, non_critical, layer, preview);
            append_vector_block(&report, &label, non_critical, layer, preview);
            append_point_array_block(
                &report,
                "lines",
                false,
                &label,
                non_critical,
                layer,
                preview,
            );
            append_point_array_block(
                &report,
                "triangles",
                true,
                &label,
                non_critical,
                layer,
                preview,
            );
            append_point_array_block(&report, "quads", true, &label, non_critical, layer, preview);
        }
    }
}

fn append_point_block(
    report: &TagStruct<'_>,
    field_name: &str,
    label: &Arc<str>,
    non_critical: bool,
    layer: RenderModelLayer,
    preview: &mut LoadedRenderModel,
) {
    let Some(block) = report.field(field_name).and_then(|field| field.as_block()) else {
        return;
    };
    let entry_plan = block.plan::<EntryFields>();
    let mut points = PointReader::new(block.plan::<PointFields>());
    preview.errors.extend(block.iter().filter_map(|entry| {
        points.read(&entry).map(|point| ModelErrorPrimitive {
            label: Arc::clone(label),
            non_critical,
            color: read_error_color(&entry, &entry_plan),
            layer,
            shape: ModelErrorShape::Point(point),
        })
    }));
}

fn append_comment_block(
    report: &TagStruct<'_>,
    fallback_label: &Arc<str>,
    non_critical: bool,
    layer: RenderModelLayer,
    preview: &mut LoadedRenderModel,
) {
    let Some(block) = report.field("comments").and_then(|field| field.as_block()) else {
        return;
    };
    let entry_plan = block.plan::<EntryFields>();
    let mut points = PointReader::new(block.plan::<PointFields>());
    preview.errors.extend(block.iter().filter_map(|entry| {
        let point = points.read(&entry)?;
        let label = entry.planned(&entry_plan, 1).and_then(|field| read_data_text(field.as_data()?))
            .filter(|text| !text.trim().is_empty())
            .map_or_else(|| Arc::clone(fallback_label), Arc::from);
        Some(ModelErrorPrimitive {
            label,
            non_critical,
            color: read_error_color(&entry, &entry_plan),
            layer,
            shape: ModelErrorShape::Point(point),
        })
    }));
}

fn append_vector_block(
    report: &TagStruct<'_>,
    label: &Arc<str>,
    non_critical: bool,
    layer: RenderModelLayer,
    preview: &mut LoadedRenderModel,
) {
    let Some(block) = report.field("vectors").and_then(|field| field.as_block()) else {
        return;
    };
    let entry_plan = block.plan::<EntryFields>();
    let mut points = PointReader::new(block.plan::<PointFields>());
    preview.errors.extend(block.iter().filter_map(|entry| {
        let point = points.read(&entry)?;
        let TagFieldData::RealVector3d(normal) = entry.planned(&entry_plan, 2)?.value()? else { return None };
        let length = match entry.planned(&entry_plan, 3).and_then(|field| field.value()) {
            Some(TagFieldData::Real(length)) if length.is_finite() && length > 0.0 => length,
            _ => 0.1,
        };
        Some(ModelErrorPrimitive {
            label: Arc::clone(label),
            non_critical,
            color: read_error_color(&entry, &entry_plan),
            layer,
            shape: ModelErrorShape::Vector {
                point,
                normal: normal.to_array(),
                length,
            },
        })
    }));
}

fn append_point_array_block(
    report: &TagStruct<'_>,
    field_name: &str,
    face: bool,
    label: &Arc<str>,
    non_critical: bool,
    layer: RenderModelLayer,
    preview: &mut LoadedRenderModel,
) {
    let Some(block) = report.field(field_name).and_then(|field| field.as_block()) else {
        return;
    };
    let entry_plan = block.plan::<EntryFields>();
    let mut reader = None;
    preview.errors.extend(block.iter().filter_map(|entry| {
        let array = entry.planned(&entry_plan, 4)?.as_array()?;
        let first = array.element(0)?;
        let reader = reader.get_or_insert_with(|| PointReader::new(first.plan::<PointFields>()));
        let points: Vec<_> = array.iter().filter_map(|element| reader.read(&element)).collect();
        if points.len() < 2 {
            return None;
        }
        Some(ModelErrorPrimitive {
            label: Arc::clone(label),
            non_critical,
            color: read_error_color(&entry, &entry_plan),
            layer,
            // Two points make no face; drawn as the edge they are, so the
            // report still shows and can be hovered.
            shape: if face && points.len() >= 3 {
                ModelErrorShape::Face(points)
            } else {
                ModelErrorShape::Polyline(points)
            },
        })
    }));
}

struct EntryFields;
impl Reads for EntryFields {
    const FIELDS: &'static [Want] = &[
        Want::new("color"), Want::new("text"), Want::new("normal"), Want::new("screen length"), Want::new("points"),
    ];
}

struct PointFields;
impl Reads for PointFields {
    // Vertex/vector/comment rows store these directly; other report kinds
    // wrap the points of a face or line in an inline `point` struct.
    const FIELDS: &'static [Want] = &[
        Want { name: "point/position", old: &["position"], options: &[] },
        Want { name: "point/node indices", old: &["node indices"], options: &[] },
        Want { name: "point/node weights", old: &["node weights"], options: &[] },
    ];
}

struct NodeIndex;
impl Reads for NodeIndex {
    const FIELDS: &'static [Want] = &[Want::new("node index")];
}

struct NodeWeight;
impl Reads for NodeWeight {
    const FIELDS: &'static [Want] = &[Want::new("node weight")];
}

struct PointReader {
    point: Arc<ReadPlan>,
    node_index: Option<Arc<ReadPlan>>,
    node_weight: Option<Arc<ReadPlan>>,
}

impl PointReader {
    fn new(point: Arc<ReadPlan>) -> Self {
        Self { point, node_index: None, node_weight: None }
    }

    fn read(&mut self, point: &TagStruct<'_>) -> Option<ModelErrorPoint> {
        let TagFieldData::RealPoint3d(position) = point.planned(&self.point, 0)?.value()? else { return None };
        let mut node_indices = [-1; 4];
        if let Some(array) = point.planned(&self.point, 1).and_then(|field| field.as_array())
            && let Some(first) = array.element(0)
        {
            let plan = self.node_index.get_or_insert_with(|| first.plan::<NodeIndex>());
            for (out, element) in node_indices.iter_mut().zip(array.iter()) {
                *out = match element.planned(plan, 0).and_then(|field| field.value()) {
                    Some(TagFieldData::CharInteger(index)) => i16::from(index),
                    // NONE in a byte.
                    Some(TagFieldData::ByteInteger(index)) if index != u8::MAX => i16::from(index),
                    _ => -1,
                };
            }
        }
        let mut node_weights = [0.0; 4];
        if let Some(array) = point.planned(&self.point, 2).and_then(|field| field.as_array())
            && let Some(first) = array.element(0)
        {
            let plan = self.node_weight.get_or_insert_with(|| first.plan::<NodeWeight>());
            for (out, element) in node_weights.iter_mut().zip(array.iter()) {
                if let Some(TagFieldData::Real(weight)) = element.planned(plan, 0).and_then(|field| field.value()) {
                    *out = weight;
                }
            }
        }
        Some(ModelErrorPoint { position: position.to_array(), node_indices, node_weights })
    }
}

fn read_data_text(bytes: &[u8]) -> Option<String> {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    Some(String::from_utf8_lossy(&bytes[..end]).trim().to_owned())
}

fn read_error_color(value: &TagStruct<'_>, plan: &ReadPlan) -> [u8; 4] {
    let channel = |value: f32| {
        if value.is_finite() {
            (value.clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            0
        }
    };
    match value.planned(plan, 0).and_then(|field| field.value()) {
        Some(TagFieldData::RealArgbColor(color)) => [
            channel(color.red),
            channel(color.green),
            channel(color.blue),
            channel(color.alpha),
        ],
        Some(TagFieldData::RealRgbColor(color)) => [
            channel(color.red),
            channel(color.green),
            channel(color.blue),
            255,
        ],
        Some(TagFieldData::ArgbColor(color)) => {
            let raw = color.0;
            [
                ((raw >> 16) & 0xFF) as u8,
                ((raw >> 8) & 0xFF) as u8,
                (raw & 0xFF) as u8,
                ((raw >> 24) & 0xFF) as u8,
            ]
        }
        Some(TagFieldData::RgbColor(color)) => {
            let raw = color.0;
            [
                ((raw >> 16) & 0xFF) as u8,
                ((raw >> 8) & 0xFF) as u8,
                (raw & 0xFF) as u8,
                255,
            ]
        }
        _ => MODEL_ERROR_FALLBACK_COLOR,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ReportSeverity {
    Silent,
    Comment,
    Warning,
    #[default]
    Error,
}

fn read_report_severity(value: &TagStruct<'_>, field_name: &str) -> Option<ReportSeverity> {
    // By the option's name, as every game's definitions spell it
    // (`error_report_types`: silent, comment, warning, error).
    let name = value.option(field_name);
    [
        ("silent", ReportSeverity::Silent),
        ("comment", ReportSeverity::Comment),
        ("warning", ReportSeverity::Warning),
        ("error", ReportSeverity::Error),
    ]
    .into_iter()
    .find(|(option, _)| name.eq_ignore_ascii_case(option))
    .map(|(_, severity)| severity)
}

/// The report's `non-critical` flag, by name (`error_report_flags`).
fn read_non_critical_flag(value: &TagStruct<'_>) -> Option<bool> {
    Some(value.field("flags")?.flag("non-critical")?.is_set())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use blam_tags::game::GameId;
    use blam_tags::tag_file_backends::TagSource;
    use blam_tags::test_kits::{definition, definitions_root};
    use blam_tags::{OpenTag, OpenTags, TagFileName, TagInstances, TagInstancesPolicy, TagKey, TagStore, TagVersion};
    use blam_tags_definitions::runtime::TagReference;

    use crate::models::models::{LoadedObject, ModelErrorSource, load_error_reports, load_helpers};
    use crate::tag_files::{TagKit, runtime_tag::RuntimeTags};

    #[test]
    fn mesh_report_sources_are_read_only_by_the_report_job() {
        let definitions_root = definitions_root();
        let source = TagSource::LooseFolder { root: PathBuf::new(), game: Some(GameId::Halo3), definitions_root: definitions_root.clone() };
        let documents = OpenTags::default();
        let store = TagStore::new(Arc::new(source), TagInstances::new(TagInstancesPolicy { kept_bytes: 0 }), documents.clone());
        let group = u32::from_be_bytes(*b"mode");
        let reference = TagReference { group: Some(group), path: "report_fixture".to_owned() };
        let key = TagKey::of(store.id(), &TagFileName::new(group, "render_model", reference.path.as_str()));
        let mut tag = TagFile::new(definition("halo3_mcc/render_model.json")).unwrap();
        for path in ["errors", "errors[0]/reports", "errors[0]/reports[0]/vertices"] {
            tag.root_mut().field_path_mut(path).unwrap().as_block_mut().unwrap().add_element();
        }
        tag.root_mut().field_path_mut("errors[0]/reports[0]/type").unwrap()
            .set(TagFieldData::CharEnum { value: 3, name: None }).unwrap();
        documents.set(key.clone(), OpenTag { tag: Arc::new(tag), version: TagVersion::Document { id: 1, revision: 1 } });
        let kit = TagKit::new(store, definitions_root.into(), RuntimeTags::new(0));
        let mesh = LoadedRenderModel {
            error_sources: vec![ModelErrorSource { tag: reference, layer: RenderModelLayer::Render }],
            ..Default::default()
        };
        let loaded = LoadedObject::of_mesh(&key, mesh);
        let tags = kit.tags();
        assert!(load_helpers(&loaded, &tags).errors.is_empty());
        assert!(loaded.error_reports.get().is_none());
        assert!(tags.finish().get(&key).is_none());

        let tags = kit.tags();
        let reports = load_error_reports(&loaded, &tags);
        assert_eq!(reports.len(), 1);
        assert!(matches!(&reports[0].shape, ModelErrorShape::Point(_)));
        assert!(matches!(tags.finish().get(&key), Some(TagVersion::Document { revision: 1, .. })));
        assert!(Arc::ptr_eq(&reports, &load_error_reports(&loaded, &kit.tags())));
    }

    /// Severity and the non-critical flag are read by their option names: a
    /// silent report draws nothing, a warning and an error do, and a report
    /// flagged non-critical says so. A report's own type stands over its
    /// category's (a comment, which alone would draw nothing).
    #[test]
    fn reports_draw_by_their_severity_and_flag_names() {
        let mut tag = TagFile::new(definition("halo3_mcc/render_model.json")).unwrap();
        tag.root_mut().field_path_mut("errors").unwrap().as_block_mut().unwrap().add_element();
        let category = tag.root().field_path("errors[0]/report type").and_then(|field| field.option_index("comment")).expect("a comment type") as i16;
        tag.root_mut().field_path_mut("errors[0]/report type").unwrap().set(TagFieldData::ShortEnum { value: category, name: None }).unwrap();
        for (at, (kind, non_critical)) in [("silent", false), ("warning", true), ("error", false)].into_iter().enumerate() {
            tag.root_mut().field_path_mut("errors[0]/reports").unwrap().as_block_mut().unwrap().add_element();
            let report = format!("errors[0]/reports[{at}]");
            let value = tag.root().field_path(&format!("{report}/type")).and_then(|field| field.option_index(kind)).expect("the report type") as i8;
            tag.root_mut().field_path_mut(&format!("{report}/type")).unwrap().set(TagFieldData::CharEnum { value, name: None }).unwrap();
            if non_critical {
                tag.root_mut().field_path_mut(&format!("{report}/flags")).unwrap().flag_mut("non-critical").unwrap().set(true).unwrap();
            }
            tag.root_mut().field_path_mut(&format!("{report}/vertices")).unwrap().as_block_mut().unwrap().add_element();
        }
        let mut preview = LoadedRenderModel::default();
        append_model_errors(&tag, &mut preview, RenderModelLayer::Render);
        let drawn: Vec<bool> = preview.errors.iter().map(|error| error.non_critical).collect();
        assert_eq!(drawn, [true, false], "the warning (non-critical) and the error");
    }

    /// The reports of the shipped tag `path` of `game`'s kit, as the preview
    /// reads them for the tag opened on its own; `None` skips.
    fn kit_reports(game: GameId, group: [u8; 4], path: &str) -> Option<Arc<[ModelErrorPrimitive]>> {
        use crate::tag_files::object_load::{ObjectLoadSettings, load_object};
        let tags = crate::tag_files::test_kits::kit(game)?.tags();
        let tag = TagReference { group: Some(u32::from_be_bytes(group)), path: path.to_owned() };
        if !tags.exists(&tag) {
            eprintln!("skipping: {}'s kit has no {path}", game.as_str());
            return None;
        }
        let loaded = load_object(&tag, &ObjectLoadSettings::default(), &tags).unwrap_or_else(|error| panic!("{path}: {error}"));
        Some(load_error_reports(&loaded, &tags))
    }

    fn any_of(reports: &[ModelErrorPrimitive], label: &str, shape: fn(&ModelErrorShape) -> bool) -> bool {
        reports.iter().any(|error| error.label.eq_ignore_ascii_case(label) && shape(&error.shape))
    }

    fn face(shape: &ModelErrorShape) -> bool {
        matches!(shape, ModelErrorShape::Face(_))
    }

    fn line(shape: &ModelErrorShape) -> bool {
        matches!(shape, ModelErrorShape::Polyline(_))
    }

    #[test]
    fn shipped_h3_render_errors_have_drawable_primitives() {
        let Some(reports) = kit_reports(GameId::Halo3, *b"mode", r"levels\ui\mainmenu\objects\spartan_cheap\spartan_cheap") else { return };
        assert!(!reports.is_empty());
        assert!(reports.iter().any(|error| error.label.to_ascii_lowercase().contains("triangle")));
    }

    #[test]
    fn shipped_h3_collision_open_edge_is_a_hoverable_line() {
        let path = r"objects\levels\solo\120_halo\plates\half_girder\half_girder";
        let Some(reports) = kit_reports(GameId::Halo3, *b"coll", path) else { return };
        assert!(any_of(&reports, "open edge", line), "{reports:?}");
        assert!(reports.iter().all(|error| error.layer == RenderModelLayer::Collision));
    }

    #[test]
    fn shipped_h2_render_errors_have_drawable_faces() {
        let Some(reports) = kit_reports(GameId::Halo2, *b"mode", r"objects\cinematics\human\cairo\cairo") else { return };
        assert!(any_of(&reports, "duplicate triangle", face));
    }

    /// Through the `.model` that names the render model.
    #[test]
    fn shipped_h2_model_wrapper_keeps_referenced_render_errors() {
        let Some(reports) = kit_reports(GameId::Halo2, *b"hlmt", r"objects\cinematics\human\cairo\cairo") else { return };
        assert!(any_of(&reports, "duplicate triangle", face));
    }

    #[test]
    fn shipped_h2_collision_open_edge_is_a_hoverable_line() {
        let path = r"scenarios\objects\multi\triplicate\kiosk_monitor\kiosk_monitor";
        let Some(reports) = kit_reports(GameId::Halo2, *b"coll", path) else { return };
        assert!(any_of(&reports, "open edge", line));
    }

    /// Through the `.model` that names the collision model.
    #[test]
    fn shipped_h2_model_wrapper_resolves_collision_errors() {
        let path = r"scenarios\objects\multi\triplicate\kiosk_monitor\kiosk_monitor";
        let Some(reports) = kit_reports(GameId::Halo2, *b"hlmt", path) else { return };
        assert!(reports.iter().any(|error| error.layer == RenderModelLayer::Collision && error.label.eq_ignore_ascii_case("open edge") && line(&error.shape)));
    }

    /// The branding iron's reports are all flagged non-critical.
    #[test]
    fn shipped_h2_non_critical_flag_is_preserved() {
        let path = r"objects\cinematics\covenant\branding_iron\branding_iron";
        let Some(reports) = kit_reports(GameId::Halo2, *b"mode", path) else { return };
        assert!(!reports.is_empty());
        assert!(reports.iter().all(|error| error.non_critical));
    }

    /// A structure BSP opened on its own shows its own import reports, on the
    /// render layer, non-critical, in the color the tag stores.
    #[test]
    fn shipped_h2_structure_bsp_reports_reach_the_preview() {
        let path = r"digsite\scenarios\multi\03_ascension\03_ascension";
        let Some(reports) = kit_reports(GameId::Halo2, *b"sbsp", path) else { return };
        assert!(!reports.is_empty());
        assert!(reports.iter().all(|error| error.layer == RenderModelLayer::Render && error.non_critical && error.color == [255, 128, 0, 255]));
    }
}
