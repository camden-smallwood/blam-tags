//! The import tools' error reports a render, collision or physics model tag
//! carries, as primitives drawn over the model (Ares draws the same reports
//! from `render/render_debug`'s tag error reports).

use std::sync::Arc;

use crate::tag_files::tag_fields::field_name_matches;
use crate::models::models::LoadedRenderModel;
use crate::models::models::{MODEL_ERROR_FALLBACK_COLOR, ModelErrorPoint, ModelErrorPrimitive, ModelErrorShape, RenderModelLayer};
use blam_tags::{TagField, TagFieldData, TagFile, TagStruct};

/// Attach every drawable error-report primitive in `tag` to `preview`.
///
/// The three model tag families share this schema (with small naming/version
/// differences). Missing blocks and fields are intentionally tolerated: older
/// tags and stripped shipping tags commonly retain the schema but no reports.
pub fn append_model_errors(
    tag: &TagFile,
    preview: &mut LoadedRenderModel,
    layer: RenderModelLayer,
) {
    let root = tag.root();
    let Some(categories) = error_field(&root, "errors").and_then(|field| field.as_block()) else {
        return;
    };

    for category in categories.iter() {
        let category_name = read_string(&category, "name")
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| "Model error".into());
        // One allocation per category, shared by its every primitive: a BSP
        // report runs to thousands.
        let category_label: Arc<str> = Arc::from(category_name.as_str());
        let category_severity = read_report_severity(&category, "report type");
        let Some(reports) = error_field(&category, "reports").and_then(|field| field.as_block())
        else {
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
    let Some(block) = error_field(report, field_name).and_then(|field| field.as_block()) else {
        return;
    };
    preview.errors.extend(block.iter().filter_map(|entry| {
        read_error_point(&entry).map(|point| ModelErrorPrimitive {
            label: Arc::clone(label),
            non_critical,
            color: read_error_color(&entry),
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
    let Some(block) = error_field(report, "comments").and_then(|field| field.as_block()) else {
        return;
    };
    preview.errors.extend(block.iter().filter_map(|entry| {
        let point = read_error_point(&entry)?;
        let label = read_data_text(&entry, "text")
            .filter(|text| !text.trim().is_empty())
            .map_or_else(|| Arc::clone(fallback_label), Arc::from);
        Some(ModelErrorPrimitive {
            label,
            non_critical,
            color: read_error_color(&entry),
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
    let Some(block) = error_field(report, "vectors").and_then(|field| field.as_block()) else {
        return;
    };
    preview.errors.extend(block.iter().filter_map(|entry| {
        let point = read_error_point(&entry)?;
        let normal = read_vector(&entry, "normal")?;
        let length = match error_field(&entry, "screen length").and_then(|field| field.value()) {
            Some(TagFieldData::Real(value)) if value.is_finite() && value > 0.0 => value,
            _ => 0.1,
        };
        Some(ModelErrorPrimitive {
            label: Arc::clone(label),
            non_critical,
            color: read_error_color(&entry),
            layer,
            shape: ModelErrorShape::Vector {
                point,
                normal,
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
    let Some(block) = error_field(report, field_name).and_then(|field| field.as_block()) else {
        return;
    };
    preview.errors.extend(block.iter().filter_map(|entry| {
        let points = error_field(&entry, "points")?
            .as_array()?
            .iter()
            .filter_map(|element| read_error_point(&element))
            .collect::<Vec<_>>();
        if points.len() < 2 {
            return None;
        }
        Some(ModelErrorPrimitive {
            label: Arc::clone(label),
            non_critical,
            color: read_error_color(&entry),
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

fn read_error_point(value: &TagStruct<'_>) -> Option<ModelErrorPoint> {
    // Vertex/vector/comment elements contain the point definition directly;
    // line/triangle/quad arrays wrap it in a field also named `point`.
    let point = error_field(value, "point")
        .and_then(|field| field.as_struct())
        .unwrap_or(*value);
    let position = match error_field(&point, "position")?.value()? {
        TagFieldData::RealPoint3d(point) => [point.x, point.y, point.z],
        _ => return None,
    };
    let mut node_indices = [-1; 4];
    if let Some(array) = error_field(&point, "node indices").and_then(|field| field.as_array()) {
        for (slot, element) in array.iter().take(4).enumerate() {
            node_indices[slot] =
                match error_field(&element, "node index").and_then(|field| field.value()) {
                    Some(TagFieldData::CharInteger(index)) => index as i16,
                    // NONE in a byte.
                    Some(TagFieldData::ByteInteger(u8::MAX)) => -1,
                    Some(TagFieldData::ByteInteger(index)) => index as i16,
                    _ => -1,
                };
        }
    }
    let mut node_weights = [0.0; 4];
    if let Some(array) = error_field(&point, "node weights").and_then(|field| field.as_array()) {
        for (slot, element) in array.iter().take(4).enumerate() {
            if let Some(TagFieldData::Real(weight)) =
                error_field(&element, "node weight").and_then(|field| field.value())
            {
                node_weights[slot] = weight;
            }
        }
    }
    Some(ModelErrorPoint {
        position,
        node_indices,
        node_weights,
    })
}

fn read_string(value: &TagStruct<'_>, field_name: &str) -> Option<String> {
    match error_field(value, field_name)?.value()? {
        TagFieldData::String(text) | TagFieldData::LongString(text) => Some(text),
        TagFieldData::StringId(id) | TagFieldData::OldStringId(id) => Some(id.string),
        _ => None,
    }
}

fn read_data_text(value: &TagStruct<'_>, field_name: &str) -> Option<String> {
    let bytes = error_field(value, field_name)?.as_data()?;
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    Some(String::from_utf8_lossy(&bytes[..end]).trim().to_owned())
}

fn read_vector(value: &TagStruct<'_>, field_name: &str) -> Option<[f32; 3]> {
    match error_field(value, field_name)?.value()? {
        TagFieldData::RealVector3d(vector) => Some([vector.i, vector.j, vector.k]),
        _ => None,
    }
}

fn read_error_color(value: &TagStruct<'_>) -> [u8; 4] {
    let channel = |value: f32| {
        if value.is_finite() {
            (value.clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            0
        }
    };
    match error_field(value, "color").and_then(|field| field.value()) {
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
    let name = match error_field(value, field_name)?.value()? {
        TagFieldData::CharEnum { name, .. }
        | TagFieldData::ShortEnum { name, .. }
        | TagFieldData::LongEnum { name, .. } => name?,
        _ => return None,
    };
    let name = blam_tags::option_display_name(&name);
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
    Some(error_field(value, "flags")?.flag("non-critical")?.is_set())
}

/// H2A definitions retain editor annotations in field names (`errors*`,
/// `name^*`, and similar), while classic H2 definitions use plain names.
/// Match through the same cleaned-name rules used by the field editor so one
/// extractor can walk both schemas.
fn error_field<'a>(value: &TagStruct<'a>, expected: &str) -> Option<TagField<'a>> {
    value
        .fields()
        .find(|field| field_name_matches(field.name(), expected))
}
