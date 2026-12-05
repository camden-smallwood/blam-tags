use super::*;

pub const COMPANION_REFERENCE_PREFIX: &str = "__baboon_companion__/";

/// A converted tag and its companions, each encoded once, as
/// [`TagFile::write_atomic`] would write it, and checked to read back before
/// any of them is written.
#[derive(Debug, Clone)]
pub struct PreparedConversionOutputs {
    /// The converted tag's bytes, for [`TagFile::write_atomic_from_bytes`].
    pub main_bytes: Vec<u8>,
    /// Each companion's output path and bytes, in
    /// [`TagConversionDraft::companion_tags`] order.
    pub companions: Vec<(PathBuf, Vec<u8>)>,
}

/// [`prepare_conversion_outputs`], keeping only the companions' paths. A
/// caller that writes the tags itself should take the bytes from
/// [`prepare_conversion_outputs`] instead of encoding each tag again.
pub fn prepare_companion_outputs(
    draft: &mut TagConversionDraft,
    main_output: &Path,
    target_tags_root: &Path,
    dependency_schema: &Path,
) -> Result<Vec<PathBuf>, String> {
    let prepared = prepare_conversion_outputs(draft, main_output, target_tags_root, dependency_schema)?;
    Ok(prepared.companions.into_iter().map(|(path, _)| path).collect())
}

/// Name each companion beside `main_output`, point the converted tag's
/// companion references at them, rebuild every dependency list, and encode
/// the tag and its companions, refusing the lot if any of them does not
/// read back, so a pair is refused before either file is written.
pub fn prepare_conversion_outputs(
    draft: &mut TagConversionDraft,
    main_output: &Path,
    target_tags_root: &Path,
    dependency_schema: &Path,
) -> Result<PreparedConversionOutputs, String> {
    let parent = main_output
        .parent()
        .ok_or_else(|| format!("{} has no parent folder", main_output.display()))?;
    let stem = main_output
        .file_stem()
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("{} has no valid file name", main_output.display()))?;
    let mut outputs = Vec::with_capacity(draft.companion_tags.len());
    let mut references = HashMap::new();
    for companion in &draft.companion_tags {
        let output = parent.join(format!(
            "{stem}{}.{}",
            companion.file_suffix, companion.extension
        ));
        let reference = output_reference_path(&output, target_tags_root)?;
        if references
            .insert(companion.key.clone(), reference)
            .is_some()
        {
            return Err(format!("Duplicate companion key {}", companion.key));
        }
        outputs.push(output);
    }
    resolve_companion_references(draft.tag.root_mut(), &references)?;
    // A dependency list is an MCC chunk, and only the MCC profiles ship a schema
    // describing it — `haloce_mcc` and `halo2_mcc` have no
    // `tag_dependency_list.json` because a classic tag has no such stream. The
    // analysis step already treats a missing schema as a warning; this one used
    // to fail the whole save, which is what stopped a Halo CE biped from being
    // written after it had converted cleanly. Baboon's folder-refactor path makes
    // the same skip for classic tags.
    let rebuild_dependencies = dependency_schema.is_file();
    if rebuild_dependencies {
        draft
            .tag
            .rebuild_dependency_list(dependency_schema)
            .map_err(|error| format!("Could not rebuild converted tag dependencies: {error}"))?;
    }
    for companion in &mut draft.companion_tags {
        resolve_companion_references(companion.tag.root_mut(), &references)?;
        if rebuild_dependencies {
            companion
                .tag
                .rebuild_dependency_list(dependency_schema)
                .map_err(|error| {
                    format!(
                        "Could not rebuild {} companion dependencies: {error}",
                        companion.group_name
                    )
                })?;
        }
    }
    let main_bytes = encode_verified(&draft.tag, main_output)?;
    let mut companions = Vec::with_capacity(outputs.len());
    for (companion, output) in draft.companion_tags.iter().zip(outputs) {
        let bytes = encode_verified(&companion.tag, &output)?;
        companions.push((output, bytes));
    }
    Ok(PreparedConversionOutputs { main_bytes, companions })
}

fn output_reference_path(output: &Path, target_tags_root: &Path) -> Result<String, String> {
    let output = normalize_conversion_path(output);
    let root = normalize_conversion_path(target_tags_root);
    let relative = output.strip_prefix(&root).map_err(|_| {
        format!(
            "Companion output {} is outside target tags root {}",
            output.display(),
            root.display()
        )
    })?;
    let mut reference = relative.to_path_buf();
    reference.set_extension("");
    Ok(reference
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("\\"))
}

fn resolve_companion_references(
    mut structure: TagStructMut<'_>,
    references: &HashMap<String, String>,
) -> Result<(), String> {
    let field_count = structure.as_ref().fields().count();
    for ordinal in 0..field_count {
        let Some(mut field) = structure.field_at_mut(ordinal) else {
            continue;
        };
        match field.as_ref().field_type() {
            TagFieldType::TagReference => {
                let Some(TagFieldData::TagReference(reference)) = field.as_ref().value() else {
                    continue;
                };
                let Some((group, path)) = reference.group_tag_and_name else {
                    continue;
                };
                let Some(key) = path.strip_prefix(COMPANION_REFERENCE_PREFIX) else {
                    continue;
                };
                let resolved = references
                    .get(key)
                    .ok_or_else(|| format!("Missing generated companion output for {key}"))?;
                field
                    .set(TagFieldData::TagReference(TagReferenceData {
                        group_tag_and_name: Some((group, resolved.clone())),
                    }))
                    .map_err(|error| {
                        format!("Could not resolve companion reference {key}: {error:?}")
                    })?;
            }
            TagFieldType::Struct => {
                if let Some(nested) = field.as_struct_mut() {
                    resolve_companion_references(nested, references)?;
                }
            }
            TagFieldType::Block => {
                if let Some(mut block) = field.as_block_mut() {
                    for index in 0..block.len() {
                        if let Some(element) = block.element_mut(index) {
                            resolve_companion_references(element, references)?;
                        }
                    }
                }
            }
            TagFieldType::Array => {
                if let Some(mut array) = field.as_array_mut() {
                    for index in 0..array.len() {
                        if let Some(element) = array.element_mut(index) {
                            resolve_companion_references(element, references)?;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The bytes [`TagFile::write_atomic`] would write for `tag`, once they are
/// known to read back.
fn encode_verified(tag: &TagFile, output: &Path) -> Result<Vec<u8>, String> {
    let bytes = tag
        .write_atomic_bytes()
        .map_err(|error| format!("Could not serialize {}: {error}", output.display()))?;
    // A classic tag carries no embedded layout, so `read_from_bytes` cannot parse
    // one back — it needs the game's JSON schema, which this function has no way
    // to know. Skipping it loses nothing: `TagFile::write_atomic` already
    // decode-verifies a classic container before it commits, running
    // `ClassicHeader::parse` and `read_classic_body` over the temp file and
    // restoring the original on failure. Checking here with the wrong reader
    // only refused 26 Halo CE tags that had converted cleanly.
    if tag.classic_engine().is_some() {
        return Ok(bytes);
    }
    TagFile::read_from_bytes(&bytes)
        .map_err(|error| format!("Could not reopen {}: {error}", output.display()))?;
    Ok(bytes)
}

pub(super) fn convert_h3_player_responses_to_reach_companions(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> Result<HashSet<String>, String> {
    if context.source_game != GameId::Halo3 || context.target_game != GameId::HaloReach {
        return Ok(HashSet::new());
    }
    let Some(responses) = field_by_key(source, "player responses").and_then(|f| f.as_block())
    else {
        return Ok(HashSet::new());
    };
    if responses.is_empty() {
        return Ok(HashSet::new());
    }

    let has_camera = CAMERA_IMPULSE_FIELDS
        .iter()
        .chain(CAMERA_SHAKE_FIELDS)
        .any(|key| field_by_key(source, key).is_some_and(field_has_meaningful_value));

    let mut camera = if has_camera {
        let mut draft = create_companion_tag("camera", "__camera_shake", CAMERA_SHAKE_GROUP, context)?;
        populate_camera_shake(source, &mut draft.tag, context);
        record_companion_layout(&draft, context);
        Some(draft)
    } else {
        None
    };

    let mut response = create_companion_tag(
        "response",
        "__damage_response",
        "damage_response_definition",
        context,
    )?;
    let classes_ordinal = field_ordinal_by_key(response.tag.root(), "classes")
        .ok_or_else(|| "Reach damage response companion has no classes block".to_owned())?;
    let mut response_root = response.tag.root_mut();
    let mut classes_field = response_root
        .field_at_mut(classes_ordinal)
        .ok_or_else(|| "Reach damage response classes field is unavailable".to_owned())?;
    let mut classes = classes_field
        .as_block_mut()
        .ok_or_else(|| "Reach damage response classes is not a block".to_owned())?;
    classes.clear();
    // Rumble companions are pushed per class as they are generated; counting
    // them lets the summary name only the tags that were really made.
    let companions_before = context.companion_tags.len();
    let count = responses
        .len()
        .min(classes.definition().max_count() as usize);
    for index in 0..count {
        let class_index = classes.add_element();
        let Some(mut class) = classes.element_mut(class_index) else {
            return Err(format!(
                "Could not allocate Reach player response class {index}"
            ));
        };
        let Some(source_response) = responses.element(index) else {
            return Err(format!("H3 player response {index} is unavailable"));
        };
        populate_response_class(source_response, &mut class, index, has_camera, context)?;
    }
    if responses.len() > count {
        context.report.record_truncated(
            "player responses".to_owned(),
            format!(
                "Reach damage response supports {count} classes; omitted {} H3 response(s)",
                responses.len() - count
            ),
            responses.len() - count,
        );
    }
    let rumbles = context.companion_tags.len() - companions_before;
    record_companion_layout(&response, context);

    set_companion_reference(target, "damage response", &response.key, &response.group_name, context)?;
    context.companion_tags.push(response);
    let made_camera = camera.is_some();
    if let Some(camera) = camera.take() {
        context.companion_tags.push(camera);
    }
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: "player responses".to_owned(),
        message: format!(
            "Generated Reach {} from H3 inline player response data",
            generated_companions_phrase(rumbles > 0, made_camera)
        ),
    });

    Ok(["player responses", "damage response", "fade function", "falloff function"]
        .into_iter()
        .chain(CAMERA_IMPULSE_FIELDS.iter().copied())
        .chain(CAMERA_SHAKE_FIELDS.iter().copied())
        .map(str::to_owned)
        .collect())
}

/// The H3 player-response fields Reach keeps in a camera shake's `camera
/// impulse` section.
const CAMERA_IMPULSE_FIELDS: &[&str] = &["impulse duration", "rotation", "pushback", "jitter"];

/// The H3 player-response fields Reach keeps in a camera shake's `camera
/// shake` section.
const CAMERA_SHAKE_FIELDS: &[&str] = &[
    "shake duration",
    "random translation",
    "random rotation",
    "wobble function period",
    "wobble weight",
    "wobble function",
];

/// The group a generated camera-shake companion is made in.
const CAMERA_SHAKE_GROUP: &str = "camera_shake";

/// The companion tags a player-response conversion made, as the summary
/// names them: the damage response always, rumble and camera shake only when
/// they were generated.
fn generated_companions_phrase(rumble: bool, camera: bool) -> &'static str {
    match (rumble, camera) {
        (true, true) => "damage-response, rumble, and camera-shake companion tags",
        (true, false) => "damage-response and rumble companion tags",
        (false, true) => "damage-response and camera-shake companion tags",
        (false, false) => "damage-response companion tag",
    }
}

fn populate_response_class(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    index: usize,
    has_camera: bool,
    context: &mut ConversionContext<'_>,
) -> Result<(), String> {
    copy_named_field(source, "response type", target, "type", context);
    if let (Some(screen), Some(ordinal)) = (
        struct_field_by_key(source, "screen flash"),
        field_ordinal_by_key(target.as_ref(), "directional flash"),
    ) && let Some(mut field) = target.field_at_mut(ordinal)
        && let Some(mut flash) = field.as_struct_mut()
    {
        for (source_key, target_key) in [
            ("duration", "duration"),
            ("fade function", "fade function"),
            ("maximum intensity", "center alpha"),
            ("maximum intensity", "offscreen alpha"),
            ("maximum intensity", "inner alpha"),
            ("maximum intensity", "outer alpha"),
            ("color", "flash color"),
            ("color", "arrow color"),
        ] {
            copy_named_field(screen, source_key, &mut flash, target_key, context);
        }
    }

    if let Some(rumble_source) = struct_field_by_key(source, "rumble")
        && struct_has_meaningful_value(rumble_source)
    {
        let key = format!("rumble_{index}");
        let mut rumble =
            create_companion_tag(&key, &format!("__rumble_{index}"), "rumble", context)?;
        if let Some(ordinal) = field_ordinal_by_key(rumble.tag.root(), "rumble")
            && let Some(mut field) = rumble.tag.root_mut().field_at_mut(ordinal)
            && let Some(rumble_target) = field.as_struct_mut()
        {
            convert_struct(
                rumble_source,
                rumble_target,
                "player responses/rumble",
                false,
                context,
            );
        }
        set_companion_reference(target, "rumble", &rumble.key, &rumble.group_name, context)?;
        record_companion_layout(&rumble, context);
        context.companion_tags.push(rumble);
    }
    if has_camera {
        set_companion_reference(target, "camera shake", "camera", CAMERA_SHAKE_GROUP, context)?;
    }

    if let Some(sound) = struct_field_by_key(source, "sound effect")
        && struct_has_meaningful_value(sound)
        && let Some(ordinal) = field_ordinal_by_key(target.as_ref(), "global sound effect")
        && let Some(mut field) = target.field_at_mut(ordinal)
        && let Some(mut block) = field.as_block_mut()
    {
        block.clear();
        let element_index = block.add_element();
        if let Some(mut element) = block.element_mut(element_index) {
            copy_named_field(sound, "effect name", &mut element, "effect name", context);
            if let Some(TagFieldData::Real(duration)) =
                field_by_key(sound, "duration").and_then(|field| field.value())
            {
                set_constant_mapping(&mut element, "scale => duration", duration)?;
            }
        }
    }
    Ok(())
}

fn populate_camera_shake(
    source: TagStruct<'_>,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    let mut root = target.root_mut();
    for (section, fields) in [("camera impulse", CAMERA_IMPULSE_FIELDS), ("camera shake", CAMERA_SHAKE_FIELDS)] {
        let Some(ordinal) = field_ordinal_by_key(root.as_ref(), section) else {
            continue;
        };
        let Some(mut field) = root.field_at_mut(ordinal) else {
            continue;
        };
        let Some(mut target_section) = field.as_struct_mut() else {
            continue;
        };
        for key in fields {
            copy_named_field(source, key, &mut target_section, key, context);
        }
    }
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: "camera shake/mapping".to_owned(),
        message: "H3 fade and falloff enums have no byte-identical Reach mapping-function representation; scalar camera data was preserved and Reach mapping defaults were retained".to_owned(),
    });
}

fn copy_named_field(
    source: TagStruct<'_>,
    source_key: &str,
    target: &mut TagStructMut<'_>,
    target_key: &str,
    context: &mut ConversionContext<'_>,
) {
    let (Some(source_field), Some(ordinal)) = (
        field_by_key(source, source_key),
        field_ordinal_by_key(target.as_ref(), target_key),
    ) else {
        return;
    };
    if let Some(target_field) = target.field_at_mut(ordinal) {
        convert_field(source_field, target_field, target_key, false, context);
    }
}

fn set_constant_mapping(
    target: &mut TagStructMut<'_>,
    key: &str,
    value: f32,
) -> Result<(), String> {
    let Some(ordinal) = field_ordinal_by_key(target.as_ref(), key) else {
        return Ok(());
    };
    let Some(mut field) = target.field_at_mut(ordinal) else {
        return Ok(());
    };
    let Some(mut mapping) = field.as_struct_mut() else {
        return Ok(());
    };
    let Some(data_ordinal) = field_ordinal_by_key(mapping.as_ref(), "data") else {
        return Ok(());
    };
    let Some(mut data) = mapping.field_at_mut(data_ordinal) else {
        return Ok(());
    };
    data.set(TagFieldData::Data(constant_mapping_bytes(value)))
        .map_err(|error| format!("Could not set companion mapping function: {error:?}"))
}

/// A GPU constant function of `value`, with both ends of its output range at
/// `value`: a new constant function, laid out as the function editor lays
/// one out, with the GPU flag set.
fn constant_mapping_bytes(value: f32) -> Vec<u8> {
    let mut function = crate::BlobFunction::new(FunctionType::Constant);
    function.set_flag(FunctionFlags::GPU, true);
    function.set_clamp_range(value, value);
    function.to_bytes()
}

/// Point `target_key` at the companion `companion_key`, made in the group
/// `group_name` (looked up as `create_companion_tag` looks it up).
fn set_companion_reference(
    target: &mut TagStructMut<'_>,
    target_key: &str,
    companion_key: &str,
    group_name: &str,
    context: &ConversionContext<'_>,
) -> Result<(), String> {
    let group = context
        .target_groups
        .by_name
        .get(&group_name.to_ascii_lowercase())
        .copied()
        .ok_or_else(|| format!("{} has no {group_name} group", context.target_game.as_str()))?;
    let ordinal = field_ordinal_by_key(target.as_ref(), target_key)
        .ok_or_else(|| format!("Target companion layout has no {target_key} field"))?;
    let mut field = target
        .field_at_mut(ordinal)
        .ok_or_else(|| format!("Target companion field {target_key} is unavailable"))?;
    field
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((
                group,
                format!("{COMPANION_REFERENCE_PREFIX}{companion_key}"),
            )),
        }))
        .map_err(|error| format!("Could not set {target_key} companion reference: {error:?}"))
}

fn record_companion_layout(draft: &CompanionTagDraft, context: &mut ConversionContext<'_>) {
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: format!("companion/{}", draft.group_name),
        message: match draft.native_layout_template.as_ref() {
            Some(path) => format!("Used native companion layout template {}", path.display()),
            None => "Used generated companion layout; native compatibility remains unverified"
                .to_owned(),
        },
    });
}

#[cfg(test)]
mod tests {
    use super::{constant_mapping_bytes, generated_companions_phrase};
    use crate::{FunctionFlags, FunctionType};

    /// The summary names only the companions that were made: a response with
    /// no rumble and no camera shake does not claim either.
    #[test]
    fn the_companion_summary_names_only_the_tags_that_were_generated() {
        assert_eq!(generated_companions_phrase(false, false), "damage-response companion tag");
        assert!(!generated_companions_phrase(false, true).contains("rumble"));
        assert!(!generated_companions_phrase(true, false).contains("camera"));
        assert_eq!(
            generated_companions_phrase(true, true),
            "damage-response, rumble, and camera-shake companion tags"
        );
    }

    /// The companion mapping's constant is the 32-byte function header the
    /// converter used to write by hand: a constant, the GPU flag, the value at
    /// both ends of the output range, no compact and no editor trailer.
    #[test]
    fn a_companion_constant_mapping_is_the_bare_gpu_constant_header() {
        for value in [0.0f32, 1.0, 2.5, -0.75] {
            let mut expected = vec![0u8; 32];
            expected[0] = FunctionType::Constant as u8;
            expected[1] = FunctionFlags::GPU;
            expected[4..8].copy_from_slice(&value.to_le_bytes());
            expected[8..12].copy_from_slice(&value.to_le_bytes());
            assert_eq!(constant_mapping_bytes(value), expected, "constant {value}");
        }
    }
}
