//! Target layouts: the native template search and its cache, companion tags, and resetting a template to defaults.

use super::*;

/// How many of a group's shipped tags to consider before concluding the kit has
/// no usable template for it.
///
/// A bound is needed because opening a file costs far more than reading its
/// header — 10,675 opens is ~15 seconds here even at 64 bytes each — so the
/// count, not the bytes, is what has to be capped. For an MCC target the header
/// sift ([`accepts_native_header`]) no longer rules anything out on revision,
/// only on byte order and group, so every candidate up to the cap that gets
/// that far is parsed and reset.
///
/// 256 was chosen when the search took the first acceptable tag, and then the
/// first one sat at index 1 or 2 in every Halo Reach group that had one. The
/// search now ranks candidates by root size and by how many nested structs
/// disagree, and that measurement predates the ranking: when the early
/// candidates all disagree somewhere, the scan reads up to 256 whole tags, and
/// a revision that agrees everywhere but sorts past the cap is never seen. Not
/// re-measured against the kits since.
///
/// The cost of being wrong is bounded and visible: the conversion keeps the
/// best-ranked candidate it did see, or falls back to a generated layout and the
/// report says so, which is exactly what a group with no acceptable tag already
/// gets.
pub(super) const NATIVE_TEMPLATE_SCAN_LIMIT: usize = 256;

/// Whether a candidate's header marks it as a kit-authored tag worth starting
/// from: an acceptable native layout template for `target_game`.
///
/// The rule everywhere else is "not one of our own conversion drafts", and a
/// draft is recognized by `version == -1` where an editing-kit tag carries a
/// real one. That rule *inverts* for Campaign Evolved, whose shipped generation
/// is exactly `1 / 2 / 0xffffffff` — all 12,289 of its tag blobs read it. Left
/// unqualified the check rejects the entire game, and silently: the converter
/// would simply fall back to a generated layout every time with nothing saying
/// why.
///
/// Takes the header rather than the tag so the test can be applied to a
/// candidate that has not been parsed — which is the whole point, since a group
/// may ship thousands of candidates and the answer is 64 bytes in. See
/// [`TagFileHeader::peek`].
pub(super) fn accepts_native_header(header: &TagFileHeader, target_game: &str) -> bool {
    if target_game == CAMPAIGN_EVOLVED_GAME {
        let (build_version, build_number, version) = CAMPAIGN_EVOLVED_GENERATION;
        return header.build_version == build_version
            && header.build_number == build_number
            && header.version == version;
    }
    // Nothing to test for an MCC target. The header carries a generation and a
    // `version` that is a per-file *source revision*, and a source revision says
    // nothing about whether a tag is a good template — most shipped content has
    // none. What actually decides a candidate is its group, its byte order,
    // whether it parses and resets, and whether its root size matches the
    // schema; all four are checked by the search itself.
    //
    // This used to reject `version == u32::MAX`, which is the value
    // `apply_editing_kit_mcc_header` stamps on everything and the value a tag
    // with no recorded revision carries. Whole groups carry it and nothing
    // else: of Halo Reach's 9,286 shipped bitmaps and 10,624 shipped sounds not
    // one has a revision, so not one could ever be a template, and every
    // converted bitmap, sound, shader and render-method template was built from
    // a schema instead of from the kit's own tag.
    let _ = header;
    true
}

/// The root size `target_schema` declares, or `None` if it will not build.
///
/// This is what makes a template *fit* rather than merely exist. A kit ships one
/// group at many layout revisions — every tag embeds the `blay` it was authored
/// against — and H4EK's effects come in three: 96 bytes (480 tags), 104 (2,740)
/// and 108 (4). Taking whichever sorts first means taking one by accident.
///
/// Matching the definition is the principled tie-break rather than "the most
/// common one", because the definition is the schema the conversion maps fields
/// *with*. A template narrower than the definition has nowhere to put fields the
/// converter knows how to fill: measured on one Reach effect into Halo 4, the
/// 96-byte revision carried 1,758 values and the 104-byte one 2,084.
///
/// Read out of the JSON rather than taken from a built `TagFile`, because
/// *building* is the thing some groups cannot survive: Reach's
/// `contrail_system` panics in `layout.rs`, which is the whole reason a native
/// template is preferred there in the first place. The declared number is the
/// same either way — it already accounts for `tmpl` expansion, so Reach's
/// particle reads 496 from both.
pub(super) fn declared_root_size(target_schema: &Path) -> Option<usize> {
    let bytes = fs::read(target_schema).ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    let block = value.get("block")?.as_str()?;
    let root = value.get("blocks")?.get(block)?.get("struct")?.as_str()?;
    let size = value.get("structs")?.get(root)?.get("size")?.as_u64()?;
    usize::try_from(size).ok()
}

/// Every struct a schema declares, by name and packed size.
///
/// The root size alone does not tell the revisions apart. A kit can ship the
/// same group at two revisions that agree about the root and differ several
/// blocks down -- HREK's animation graphs do, 259 of them without
/// `override blend out time` on an animation and 136 with -- and a conversion
/// against the shorter one drops whatever the source had in the missing field
/// while reporting a perfectly matched root.
pub(super) fn declared_struct_sizes(target_schema: &Path) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let Ok(bytes) = fs::read(target_schema) else { return out };
    let Ok(value) = serde_json::from_slice::<Value>(&bytes) else { return out };
    let Some(structs) = value.get("structs").and_then(Value::as_object) else { return out };
    for (name, definition) in structs {
        if let Some(size) = definition.get("size").and_then(Value::as_u64) {
            out.insert(name.clone(), size as usize);
        }
    }
    out
}

/// Every struct a template's own layout declares, by name and packed size.
///
/// Walked from the root declaration rather than from data, so a block with no
/// elements still contributes the shape of the elements it would hold.
pub(super) fn template_struct_sizes(tag: &TagFile) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let mut pending = vec![tag.definitions().root_struct()];
    while let Some(structure) = pending.pop() {
        if out.insert(structure.name().to_owned(), structure.size()).is_some() {
            // Seen it: the declaration tree is a graph and a struct can name
            // itself, directly or round a loop.
            continue;
        }
        for field in structure.fields() {
            if let Some(nested) = field.as_struct() {
                pending.push(nested);
            } else if let Some(block) = field.as_block() {
                pending.push(block.struct_definition());
            } else if let Some(array) = field.as_array() {
                pending.push(array.struct_definition());
            } else if let Some(resource) = field.as_resource() {
                pending.push(resource.struct_definition());
            }
        }
    }
    out
}

/// How many structs a template disagrees with the schema about.
///
/// Only names the two share count. A template declaring structs the schema
/// does not is the normal case and the reason a kit tag is preferred over a
/// generated layout in the first place.
pub(super) fn template_disagreements(
    template: &HashMap<String, usize>,
    schema: &HashMap<String, usize>,
) -> usize {
    template
        .iter()
        .filter(|(name, size)| schema.get(*name).is_some_and(|declared| declared != *size))
        .count()
}

pub(super) fn find_native_target_template(
    templates: &NativeTemplateIndex,
    target_group_tag: u32,
    target_game: &str,
    engine_managed: Option<&SchemaFieldAliases>,
    definitions_root: &Path,
    target_schema: &Path,
) -> Result<Option<(TagFile, PathBuf)>, String> {
    // A classic target needs a kit-authored tag to start from — `TagFile::new`
    // only builds MCC containers — but a classic tag cannot be read by
    // `TagFile::read` (no embedded layout) nor cached as bytes and re-read
    // (`read_from_bytes` would not parse it either). So it takes its own pass:
    // read through the JSON layout, and skip the byte cache.
    if CLASSIC_CONVERSION_GAMES.contains(&target_game) {
        let Some(paths) = templates.by_group.get(&target_group_tag) else {
            return Ok(None);
        };
        for path in paths.iter().take(NATIVE_TEMPLATE_SCAN_LIMIT) {
            let Ok(mut tag) = read_tag_for_conversion(
                path,
                Some(target_game),
                Some(definitions_root),
                target_group_tag,
            ) else {
                continue;
            };
            if tag.group().tag == target_group_tag
                && tag.classic_engine().is_some()
                && reset_tag_to_defaults(&mut tag, engine_managed).is_ok()
            {
                return Ok(Some((tag, path.to_path_buf())));
            }
        }
        return Ok(None);
    }
    {
        let cached = templates.cached.borrow();
        if let Some(value) = cached.get(&target_group_tag) {
            return match value {
                Some((bytes, path)) => TagFile::read_from_bytes(bytes)
                    .map(|tag| Some((tag, path.clone())))
                    .map_err(|error| format!("Could not restore cached native template: {error}")),
                None => Ok(None),
            };
        }
    }
    let Some(paths) = templates.by_group.get(&target_group_tag) else {
        templates.cached.borrow_mut().insert(target_group_tag, None);
        return Ok(None);
    };
    // Which revision to hold out for. `by_group` is sorted by path, so without
    // this the choice is whichever tag sorts first — on one H4EK that is
    // everything under `2011\`, and a kit missing that folder (or holding a tag
    // sorting before it, including one a previous import wrote) silently
    // converts against a different layout. Same editor, same tag, different
    // machine, different output: that is the bug this exists to remove.
    let wanted_root_size = declared_root_size(target_schema);
    // And which revision of everything below it. The root size settles the
    // outermost shape; a kit that ships two revisions of the same group can
    // agree there and differ several blocks down, so the nested structs decide
    // between the survivors.
    let wanted_struct_sizes = declared_struct_sizes(target_schema);
    // The best of the wrong ones, kept in case the kit ships no matching
    // revision at all. A template of the wrong revision still beats none: the
    // fallback from here is a layout built from the schema, which no kit ever
    // authored. Ranked by how far its root is from the declared size, then by
    // how many structs below disagree, so the choice does not depend on which
    // tag sorts first.
    let mut fallback: Option<((usize, usize), TagFile, PathBuf)> = None;
    // The best of the right ones. A candidate that agrees about the root but
    // not about everything under it is worth keeping while the scan looks for
    // one that agrees about both.
    let mut best: Option<(usize, TagFile, PathBuf)> = None;
    for path in paths.iter().take(NATIVE_TEMPLATE_SCAN_LIMIT) {
        // Sift on the 64-byte header first, so a candidate of the wrong byte
        // order or group is never opened whole. For an MCC target that is all
        // the sift rules out (see `accepts_native_header`); the full checks
        // below run on whatever survives.
        let Ok((header, endian)) = TagFileHeader::peek(path) else {
            continue;
        };
        if endian != Endian::Le
            || header.group_tag != target_group_tag
            || !accepts_native_header(&header, target_game)
        {
            continue;
        }
        let Ok(mut tag) = TagFile::read(path) else {
            continue;
        };
        // Prefer a game-authored tag so its embedded layout carries the
        // expansions a dumped JSON schema need not describe.
        if tag.group().tag == target_group_tag
            && tag.classic_engine().is_none()
            && tag.endian == Endian::Le
            && accepts_native_header(&tag.header, target_game)
            && reset_tag_to_defaults(&mut tag, engine_managed).is_ok()
        {
            // Read after the reset, because that is the shape the conversion
            // will actually fill.
            let root_size = tag.root().definition().size();
            let disagreements =
                template_disagreements(&template_struct_sizes(&tag), &wanted_struct_sizes);
            if let Some(wanted) = wanted_root_size.filter(|&wanted| wanted != root_size) {
                let rank = (wanted.abs_diff(root_size), disagreements);
                if fallback.as_ref().is_none_or(|(kept, _, _)| rank < *kept) {
                    fallback = Some((rank, tag, path.to_path_buf()));
                }
                continue;
            }
            if disagreements == 0 {
                return cache_native_template(templates, target_group_tag, tag, path.clone());
            }
            if best.as_ref().is_none_or(|(worst, _, _)| disagreements < *worst) {
                best = Some((disagreements, tag, path.to_path_buf()));
            }
            continue;
        }
    }
    if let Some((_, tag, path)) = best {
        return cache_native_template(templates, target_group_tag, tag, path);
    }
    if let Some((_, tag, path)) = fallback {
        return cache_native_template(templates, target_group_tag, tag, path);
    }
    templates.cached.borrow_mut().insert(target_group_tag, None);
    Ok(None)
}

/// Remember a chosen template as bytes, so the next tag of the group reuses it.
pub(super) fn cache_native_template(
    templates: &NativeTemplateIndex,
    target_group_tag: u32,
    tag: TagFile,
    path: PathBuf,
) -> Result<Option<(TagFile, PathBuf)>, String> {
    let bytes = tag
        .write_to_bytes()
        .map_err(|error| format!("Could not cache native template {}: {error}", path.display()))?;
    templates
        .cached
        .borrow_mut()
        .insert(target_group_tag, Some((bytes, path.clone())));
    Ok(Some((tag, path)))
}

pub(super) fn create_companion_tag(
    key: &str,
    file_suffix: &str,
    group_name: &str,
    context: &ConversionContext<'_>,
) -> Result<CompanionTagDraft, String> {
    let group_tag = context
        .target_groups
        .by_name
        .get(&group_name.to_ascii_lowercase())
        .copied()
        .ok_or_else(|| format!("{} has no {group_name} tag group", context.target_game.as_str()))?;
    let schema = context
        .definitions_root
        .join(context.target_game.as_str())
        .join(format!("{group_name}.json"));
    // The companion group's own table of engine-managed and editor-owned
    // fields: the main group's would keep the wrong fields of the template
    // and zero the companion's own `version!`-style ones.
    let companion_aliases = match context.native_templates {
        Some(_) => Some(SchemaFieldAliases::load_cached(&schema)?),
        None => None,
    };
    let native_target = context
        .native_templates
        .map(|templates| {
            find_native_target_template(
                templates,
                group_tag,
                context.target_game.as_str(),
                companion_aliases.as_deref(),
                context.definitions_root,
                &schema,
            )
        })
        .transpose()?
        .flatten();
    let (mut tag, native_layout_template) = if let Some((template, template_path)) = native_target {
        (template, Some(template_path))
    } else {
        let mut tag = TagFile::new(&schema).map_err(|error| {
            format!(
                "Could not create companion {group_name} tag from {}: {error}",
                schema.display()
            )
        })?;
        crate::tag_files::tag_groups::default_new_element_fields(tag.root_mut());
        (tag, None)
    };
    apply_editing_kit_mcc_header(&mut tag, context.target_game.as_str())?;
    let extension = group_name.to_owned();
    Ok(CompanionTagDraft {
        key: key.to_owned(),
        file_suffix: file_suffix.to_owned(),
        group_name: group_name.to_owned(),
        extension,
        tag,
        native_layout_template,
    })
}

pub(super) fn reset_tag_to_defaults(
    tag: &mut TagFile,
    engine_managed: Option<&SchemaFieldAliases>,
) -> Result<(), String> {
    reset_struct_to_defaults(tag.root_mut(), "", engine_managed)?;
    tag.remove_dependency_list();
    tag.remove_import_info();
    tag.remove_asset_depot_storage();
    Ok(())
}

/// Is this struct an inlined render method?
///
/// `options`, `parameters` and `postprocess` appear together in the render
/// method and nowhere else, which makes the trio a reliable signature where the
/// struct's own name is not: Reach hides the whole body in an unnamed `tmpl`
/// hole, and a shipped tag's expanded layout gives the fields no distinguishing
/// parent to test against.
pub(super) fn is_render_method_struct(value: TagStruct<'_>) -> bool {
    let mut options = false;
    let mut parameters = false;
    let mut postprocess = false;
    for field in value.fields() {
        match clean_field_key(field.name()).as_str() {
            "options" => options = true,
            "parameters" => parameters = true,
            "postprocess" | "postprocess definition" => postprocess = true,
            _ => {}
        }
    }
    options && parameters && postprocess
}

pub(super) fn reset_struct_to_defaults(
    mut value: TagStructMut<'_>,
    path: &str,
    engine_managed: Option<&SchemaFieldAliases>,
) -> Result<(), String> {
    let field_count = value.as_ref().fields().count();
    // A render method's own `definition` reference survives the reset.
    //
    // The fx groups inline a render method into the tag, and which one it is
    // rides on a single `rmdf` reference. A Reach particle with that reference
    // empty crashes the mod tools, and the schema cannot protect it: Reach keeps
    // the whole render method inside a `tmpl` hole, so no fx schema declares a
    // `definition` field at all and neither the `*` nor the `!` annotation is
    // available. A kit-authored template names it only because its *shipped*
    // layout expands the hole.
    //
    // Recognised by shape, not by group or by name alone — `definition` is far
    // too common to blanket-preserve, but a struct carrying `options`,
    // `parameters` and `postprocess` together is a render method and nothing
    // else. A source with its own `definition` still overwrites this during
    // conversion, so it only decides what happens when none can be supplied.
    let render_method = is_render_method_struct(value.as_ref());
    let struct_key = struct_definition_key(value.as_ref().definition());
    for ordinal in 0..field_count {
        let Some(mut field) = value.field_at_mut(ordinal) else {
            continue;
        };
        if render_method
            && field.as_ref().field_type() == TagFieldType::TagReference
            && clean_field_key(field.as_ref().name()) == "definition"
        {
            continue;
        }
        // Engine-managed fields keep whatever the kit-authored template put
        // there. Zeroing them writes a value nothing shipped: every Halo Reach
        // particle carries `version!` 2 (one carries 1, none carries 0), and a
        // converted particle with 0 crashed the Reach mod tools. The template is
        // a real tag the kit wrote, so its own answer is the best one available —
        // and a source field of the same name still overwrites it during
        // conversion, so this only affects fields the source does not have.
        //
        // The same reasoning `apply_editing_kit_mcc_header` already records for
        // the file header: `TagFile::new` zeroes it, which the library parses
        // happily and the native tools reject.
        let key = clean_field_key(field.as_ref().name());
        // Also skipped: `*` editor-owned fields. A shipped Reach particle's
        // `actual shader?` carries `definition*` -> `shaders\particle
        // .render_method_definition`, and a particle with no render-method
        // definition crashes the mod tools. Halo 3 cannot supply that value —
        // its own render method is inlined under different field names — so the
        // kit template's is the only correct one available. `*` means the editor
        // derives this, not the author, which is precisely when the template
        // beats a zero.
        //
        // Only for leaf values. A block, struct, array, data blob or resource
        // kept from the template is another tag's contents -- its PVS, editor
        // folders, GPU buffers -- and the resource refusal below would never
        // see what was nested inside, so those are reset like any other.
        let leaf = !matches!(
            field.as_ref().field_type(),
            TagFieldType::Struct
                | TagFieldType::Block
                | TagFieldType::Array
                | TagFieldType::Data
                | TagFieldType::PageableResource
        );
        if leaf
            && engine_managed.is_some_and(|table| {
                table.is_engine_managed(&struct_key, &key) || table.is_editor_owned(&struct_key, &key)
            })
        {
            continue;
        }
        let field_path = join_path(
            path,
            if key.is_empty() {
                field.as_ref().type_name()
            } else {
                &key
            },
        );
        match field.as_ref().field_type() {
            TagFieldType::Struct => {
                if let Some(nested) = field.as_struct_mut() {
                    reset_struct_to_defaults(nested, &field_path, engine_managed)?;
                }
            }
            TagFieldType::Block => {
                if let Some(mut block) = field.as_block_mut() {
                    block.clear();
                }
            }
            TagFieldType::Array => {
                if let Some(mut array) = field.as_array_mut() {
                    for index in 0..array.len() {
                        if let Some(element) = array.element_mut(index) {
                            reset_struct_to_defaults(element, &format!("{field_path}[{index}]"), engine_managed)?;
                        }
                    }
                }
            }
            TagFieldType::PageableResource => {
                if field
                    .as_ref()
                    .as_resource()
                    .is_some_and(|resource| !matches!(resource.kind(), TagResourceKind::Null))
                {
                    return Err(format!(
                        "Native template has a non-null pageable resource at {field_path}"
                    ));
                }
            }
            TagFieldType::ApiInterop => {
                field
                    .set(TagFieldData::ApiInterop(ApiInteropData::reset()))
                    .map_err(|error| format!("Could not reset {field_path}: {error:?}"))?;
            }
            _ => {
                let Some(current) = field.as_ref().value() else {
                    continue;
                };
                if let Some(default) = default_field_value(current) {
                    field
                        .set(default)
                        .map_err(|error| format!("Could not reset {field_path}: {error:?}"))?;
                }
            }
        }
    }
    Ok(())
}

/// A newly allocated schema struct is byte-zeroed, but a block index uses -1
/// as its null value. Native post-processing treats zero as a real index, so
/// leaving a target-only index at the allocator default can make an otherwise
/// valid converted tag assert while loading.
pub(super) fn default_field_value(value: TagFieldData) -> Option<TagFieldData> {
    Some(match value {
        TagFieldData::String(_) => TagFieldData::String(String::new()),
        TagFieldData::LongString(_) => TagFieldData::LongString(String::new()),
        TagFieldData::StringId(_) => TagFieldData::StringId(StringIdData {
            string: String::new(),
        }),
        TagFieldData::OldStringId(_) => TagFieldData::OldStringId(StringIdData {
            string: String::new(),
        }),
        TagFieldData::TagReference(_) => TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: None,
        }),
        TagFieldData::Data(_) => TagFieldData::Data(Vec::new()),
        TagFieldData::ApiInterop(_) => TagFieldData::ApiInterop(ApiInteropData::reset()),
        TagFieldData::CharInteger(_) => TagFieldData::CharInteger(0),
        TagFieldData::ShortInteger(_) => TagFieldData::ShortInteger(0),
        TagFieldData::LongInteger(_) => TagFieldData::LongInteger(0),
        TagFieldData::Int64Integer(_) => TagFieldData::Int64Integer(0),
        TagFieldData::ByteInteger(_) => TagFieldData::ByteInteger(0),
        TagFieldData::WordInteger(_) => TagFieldData::WordInteger(0),
        TagFieldData::DwordInteger(_) => TagFieldData::DwordInteger(0),
        TagFieldData::QwordInteger(_) => TagFieldData::QwordInteger(0),
        TagFieldData::Tag(_) => TagFieldData::Tag(0),
        TagFieldData::CharEnum { .. } => TagFieldData::CharEnum {
            value: 0,
            name: None,
        },
        TagFieldData::ShortEnum { .. } => TagFieldData::ShortEnum {
            value: 0,
            name: None,
        },
        TagFieldData::LongEnum { .. } => TagFieldData::LongEnum {
            value: 0,
            name: None,
        },
        TagFieldData::ByteFlags { .. } => TagFieldData::ByteFlags {
            value: 0,
            names: Vec::new(),
        },
        TagFieldData::WordFlags { .. } => TagFieldData::WordFlags {
            value: 0,
            names: Vec::new(),
        },
        TagFieldData::LongFlags { .. } => TagFieldData::LongFlags {
            value: 0,
            names: Vec::new(),
        },
        TagFieldData::ByteBlockFlags(_) => TagFieldData::ByteBlockFlags(0),
        TagFieldData::WordBlockFlags(_) => TagFieldData::WordBlockFlags(0),
        TagFieldData::LongBlockFlags(_) => TagFieldData::LongBlockFlags(0),
        TagFieldData::CharBlockIndex(_) => TagFieldData::CharBlockIndex(-1),
        TagFieldData::CustomCharBlockIndex(_) => TagFieldData::CustomCharBlockIndex(-1),
        TagFieldData::ShortBlockIndex(_) => TagFieldData::ShortBlockIndex(-1),
        TagFieldData::CustomShortBlockIndex(_) => TagFieldData::CustomShortBlockIndex(-1),
        TagFieldData::LongBlockIndex(_) => TagFieldData::LongBlockIndex(-1),
        TagFieldData::CustomLongBlockIndex(_) => TagFieldData::CustomLongBlockIndex(-1),
        TagFieldData::Angle(_) => TagFieldData::Angle(0.0),
        TagFieldData::Real(_) => TagFieldData::Real(0.0),
        TagFieldData::RealSlider(_) => TagFieldData::RealSlider(0.0),
        TagFieldData::RealFraction(_) => TagFieldData::RealFraction(0.0),
        TagFieldData::Point2d(_) => TagFieldData::Point2d(Default::default()),
        TagFieldData::Rectangle2d(_) => TagFieldData::Rectangle2d(Default::default()),
        TagFieldData::RealPoint2d(_) => TagFieldData::RealPoint2d(Default::default()),
        TagFieldData::RealPoint3d(_) => TagFieldData::RealPoint3d(Default::default()),
        TagFieldData::RealVector2d(_) => TagFieldData::RealVector2d(Default::default()),
        TagFieldData::RealVector3d(_) => TagFieldData::RealVector3d(Default::default()),
        TagFieldData::RealQuaternion(_) => TagFieldData::RealQuaternion(Default::default()),
        TagFieldData::RealEulerAngles2d(_) => TagFieldData::RealEulerAngles2d(Default::default()),
        TagFieldData::RealEulerAngles3d(_) => TagFieldData::RealEulerAngles3d(Default::default()),
        TagFieldData::RealPlane2d(_) => TagFieldData::RealPlane2d(Default::default()),
        TagFieldData::RealPlane3d(_) => TagFieldData::RealPlane3d(Default::default()),
        TagFieldData::RgbColor(_) => TagFieldData::RgbColor(Default::default()),
        TagFieldData::ArgbColor(_) => TagFieldData::ArgbColor(Default::default()),
        TagFieldData::RealRgbColor(_) => TagFieldData::RealRgbColor(Default::default()),
        TagFieldData::RealArgbColor(_) => TagFieldData::RealArgbColor(Default::default()),
        TagFieldData::RealHsvColor(_) => TagFieldData::RealHsvColor(Default::default()),
        TagFieldData::RealAhsvColor(_) => TagFieldData::RealAhsvColor(Default::default()),
        TagFieldData::ShortIntegerBounds(_) => TagFieldData::ShortIntegerBounds(Default::default()),
        TagFieldData::AngleBounds(_) => TagFieldData::AngleBounds(Default::default()),
        TagFieldData::RealBounds(_) => TagFieldData::RealBounds(Default::default()),
        TagFieldData::FractionBounds(_) => TagFieldData::FractionBounds(Default::default()),
        TagFieldData::Custom(bytes) => TagFieldData::Custom(vec![0; bytes.len()]),
    })
}
