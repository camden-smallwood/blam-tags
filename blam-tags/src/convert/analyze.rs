//! One conversion from source tag to target draft: the entry points, their options, and the stages they run.

use super::*;

/// Whether the blobs a conversion carries verbatim (curves, PRT data) are in
/// the opposite byte order to the target's, so the byte-swap passes must run.
///
/// Decided by the source alone, not by whether the pair is the same profile: a
/// big-endian MCC tag may also cross to another engine, and its blobs arrive in
/// its own order either way, while the target is always little-endian. Classic
/// containers convert through their own readers and are left out.
pub(super) fn source_blobs_need_swapping(source: &TagFile) -> bool {
    source.classic_engine().is_none() && source.endian != Endian::Le
}

/// How a conversion runs.
///
/// Everything that changes a conversion's output is here, passed in, rather
/// than read from the environment: the same input and options give the same
/// tag. The default fails closed, starts from a kit template when there is one,
/// and traces nothing.
#[derive(Clone, Debug, Default)]
pub struct ConversionOptions {
    /// Whether a tag that loses audited data may be written.
    pub loss: LossPolicy,
    /// Build the target from the target game's own definitions even when the
    /// kit has a template to start from.
    ///
    /// This is the better design and the one the converter is heading for:
    /// nothing reaches the tag except what the source gave it, and the result
    /// does not depend on what a user has installed. It is not the default yet,
    /// because effects and particles built this way were reported failing to
    /// open, and crashing, in Halo 4's own tools, where kit-seeded ones opened.
    /// Never applied to a byte-order upgrade, which refuses a schema-built
    /// start whatever this says.
    pub prefer_definitions: bool,
    /// One cleaned source field name to trace through the matcher. Every target
    /// candidate considered for it is written to the report as a
    /// [`ConversionIssueKind::Warning`] at path `trace`, with each half of the
    /// match condition evaluated separately.
    pub trace_field: Option<String>,
}

/// Convert `source` from `source_game` into `target_game`.
///
/// `native_templates` is the target kit's tags, which a conversion starts from
/// when it holds a tag of the right group; without one, the target is built
/// from the target game's definitions where that is possible.
pub fn analyze(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    analyze_conversion_inner(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        options,
    )
}

/// [`analyze`] with the default options, indexing the target kit's tags
/// folder for templates on every call.
///
/// The index walks the whole kit, so a caller converting more than one tag
/// should build a [`NativeTemplateIndex`] once and pass it to [`analyze`].
#[deprecated(note = "build a `NativeTemplateIndex` once and call `analyze` with `ConversionOptions::default()`")]
pub fn analyze_conversion(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    target_tags_root: Option<&Path>,
) -> Result<TagConversionDraft, String> {
    let target_groups = GameTagIndex::load_cached(definitions_root, target_game)?;
    let native_templates =
        target_tags_root.map(|root| NativeTemplateIndex::build(root, &target_groups));
    analyze(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates.as_ref(),
        &ConversionOptions::default(),
    )
}

/// [`analyze`] under an explicit loss policy.
#[deprecated(note = "use `analyze` with `ConversionOptions { loss, .. }`")]
pub fn analyze_conversion_with_policy(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    policy: LossPolicy,
) -> Result<TagConversionDraft, String> {
    analyze(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        &ConversionOptions { loss: policy, ..ConversionOptions::default() },
    )
}

/// [`analyze`] with the default options.
#[deprecated(note = "use `analyze` with `ConversionOptions::default()`")]
pub fn analyze_conversion_with_templates(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
) -> Result<TagConversionDraft, String> {
    analyze(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates,
        &ConversionOptions::default(),
    )
}

/// What kind of conversion a source and pair make, decided before anything
/// is read from the definitions.
#[derive(Clone, Copy)]
struct PairKind {
    /// A big-endian source into its own profile: the same engine's build tag
    /// turned round.
    byte_order_upgrade: bool,
    /// The source's carried blobs need byte-swapping.
    big_endian_source: bool,
}

/// The source and target groups, their schemas and the catalog, resolved from
/// the definitions.
struct ResolvedGroups<'g> {
    source_group_name: &'g str,
    mapping_catalog: &'static ConversionMappingCatalog,
    target_group_tag: u32,
    target_group_name: String,
    schema_path: PathBuf,
    source_field_aliases: std::sync::Arc<SchemaFieldAliases>,
    target_field_aliases: std::sync::Arc<SchemaFieldAliases>,
}

/// The tag a conversion writes into, before the walk fills it.
struct StartingTarget {
    tag: TagFile,
    /// The kit tag it was borrowed from, if it was.
    template: Option<PathBuf>,
    /// Built from the schema with no kit tag to supply a template body.
    built_without_a_template_body: bool,
}

pub(super) fn analyze_conversion_inner(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    native_templates: Option<&NativeTemplateIndex>,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    let kind = classify_pair(source, source_game, target_game)?;
    let source_groups = GameTagIndex::load_cached(definitions_root, source_game)?;
    let target_groups = GameTagIndex::load_cached(definitions_root, target_game)?;
    let groups = resolve_groups(source, &source_groups, &target_groups, definitions_root, source_game, target_game)?;
    let native_target = native_templates
        .map(|templates| {
            find_native_target_template(
                templates,
                groups.target_group_tag,
                target_game,
                Some(&groups.target_field_aliases),
                definitions_root,
                &groups.schema_path,
            )
        })
        .transpose()?
        .flatten();
    refuse_catalog_incompatibilities(&groups, native_target.is_some(), kind, source_game, target_game)?;
    let start = start_target(&groups, native_target, kind, options, target_game)?;
    let StartingTarget { tag: mut target, template: target_template, built_without_a_template_body } = start;
    apply_editing_kit_mcc_header(&mut target, target_game)?;
    let template_option_counts =
        template_option_counts(target_template.as_ref(), target_game, definitions_root, groups.target_group_tag);

    // Both games' definitions folders loaded above, and every definitions
    // folder is a game id, so these name a game.
    let game_id = |id: &str| GameId::from_id(id).ok_or_else(|| format!("{id} is not a game id"));
    let mut context = ConversionContext {
        source_groups: &source_groups,
        target_groups: &target_groups,
        source_field_aliases: &groups.source_field_aliases,
        target_field_aliases: &groups.target_field_aliases,
        mapping_catalog: groups.mapping_catalog,
        definitions_root,
        native_templates,
        source_game: game_id(source_game)?,
        target_game: game_id(target_game)?,
        group_name: groups.source_group_name,
        report: TagConversionReport::default(),
        companion_tags: Vec::new(),
        fatal_error: None,
        root_matches: 0,
        wire_identical: HashMap::new(),
        match_plans: HashMap::new(),
        payloads_left_behind: Vec::new(),
        parameters_left_behind: Vec::new(),
        resources_left_behind: Vec::new(),
        references_merged: Vec::new(),
        trace_field: options.trace_field.as_deref(),
    };
    report_target_layout(
        &mut context,
        &groups.target_group_name,
        kind,
        built_without_a_template_body,
        target_template.as_deref(),
    );
    structure_geometry::check_capacity(source, &target, &context)?;
    walk_source(source, &mut target, &groups, &mut context)?;
    check_root_matched(source, &target, &context, groups.source_group_name)?;

    let gate = PassGate { byte_order_upgrade: kind.byte_order_upgrade, big_endian_source: kind.big_endian_source };
    run_passes(
        gate,
        &mut PassCx {
            source,
            target: &mut target,
            context: &mut context,
            template_option_counts: &template_option_counts,
            policy: options.loss,
        },
    )?;

    let target_group_name = groups.target_group_name;
    let target_extension = target_group_name.clone();
    Ok(TagConversionDraft {
        tag: target,
        companion_tags: context.companion_tags,
        report: context.report,
        target_group_name,
        target_extension,
        native_layout_template: target_template,
        route: Vec::new(),
    })
}

/// Whether `source` may go from `source_game` to `target_game` at all, and as
/// what kind of conversion.
fn classify_pair(source: &TagFile, source_game: &str, target_game: &str) -> Result<PairKind, String> {
    // Byte order is not a barrier in either container. Reading dispatches on
    // `TagFile::endian` all the way down (see `crate::tag_files::tag_fields`), and the target is
    // little-endian from birth — it is either built by `TagFile::new`, which
    // hard-codes `Endian::Le`, or borrowed from a kit tag, and
    // `find_native_target_template` only accepts a little-endian one. So the field
    // walk below *is* the byte-order conversion: every value is read big-endian out
    // of the source and written little-endian into the target.
    //
    // What does not cross for free is a pageable resource payload, an opaque codec
    // stream in source byte order. `transfer_resource` decides that per resource
    // and records whatever it cannot carry, so a 360 tag whose data cannot come
    // with it is held back rather than landing half-converted.
    if let Some(engine) = source.classic_engine()
        && !CLASSIC_CONVERSION_GAMES.contains(&source_game)
    {
        let classic_game = if engine.is_halo2() { "Halo 2" } else { "Halo CE" };
        return Err(format!(
            "{source_game} is not a classic profile, but this tag is a classic \
             {classic_game} container"
        ));
    }
    // Converting a profile to itself is normally meaningless, and
    // `conversion_pair_supported` refuses it. A big-endian source is the one case
    // where it is not: an Xbox 360 tag and its MCC counterpart are the same profile
    // at a different byte order, usually also at a different schema revision, so
    // "Reach to Reach" is the honest description of the work. Routing is still
    // never attempted for such a pair — there is nowhere to route through.
    let byte_order_upgrade = source_game == target_game
        && source.classic_engine().is_none()
        && source.endian != Endian::Le;
    let big_endian_source = source_blobs_need_swapping(source);
    if !byte_order_upgrade && !conversion_pair_supported(source_game, target_game) {
        return Err(unsupported_pair_message(source_game, target_game));
    }
    Ok(PairKind { byte_order_upgrade, big_endian_source })
}

/// The source's group in `source_game`, the group it becomes in `target_game`,
/// and both groups' schemas.
fn resolve_groups<'g>(
    source: &TagFile,
    source_groups: &'g GameTagIndex,
    target_groups: &GameTagIndex,
    definitions_root: &Path,
    source_game: &str,
    target_game: &str,
) -> Result<ResolvedGroups<'g>, String> {
    let source_group_name = source_groups
        .by_tag
        .get(&source.group().tag)
        .ok_or_else(|| {
            format!(
                "{} does not identify group {}",
                source_game,
                format_group_tag(source.group().tag)
            )
        })?;
    let mapping_catalog = ConversionMappingCatalog::load()?;
    let (target_group_tag, target_group_name) = resolve_target_group(
        source_group_name,
        target_groups,
        mapping_catalog,
        source_game,
        target_game,
    )
    .ok_or_else(|| format!("{target_game} has no {source_group_name} tag group"))?;
    let source_schema_path = definitions_root
        .join(source_game)
        .join(format!("{source_group_name}.json"));
    let schema_path = definitions_root
        .join(target_game)
        .join(format!("{target_group_name}.json"));
    let source_field_aliases = SchemaFieldAliases::load_cached(&source_schema_path)?;
    let target_field_aliases = SchemaFieldAliases::load_cached(&schema_path)?;
    Ok(ResolvedGroups {
        source_group_name,
        mapping_catalog,
        target_group_tag,
        target_group_name,
        schema_path,
        source_field_aliases,
        target_field_aliases,
    })
}

/// The catalog's refusals: a target schema that cannot be built safely, and
/// group layouts it marks incompatible between the two engines.
fn refuse_catalog_incompatibilities(
    groups: &ResolvedGroups<'_>,
    has_native_target: bool,
    kind: PairKind,
    source_game: &str,
    target_game: &str,
) -> Result<(), String> {
    let ResolvedGroups { source_group_name, mapping_catalog, target_group_name, .. } = groups;
    let byte_order_upgrade = kind.byte_order_upgrade;
    // An unusable schema is one this conversion would have to build, which is
    // the target's, so the rule is looked up under the target game and the
    // target's group name: a renamed class (`contrail` -> `contrail_system`)
    // otherwise never met its reviewed rule and fell through to the schema
    // build. The source schema is not built here; the source tag is already
    // read.
    if let Some(reason) = mapping_catalog.unusable_schema_reason(target_group_name, target_game) {
        let native_layout_avoids_schema_construction =
            has_native_target && target_group_name.eq_ignore_ascii_case("contrail_system");
        if !native_layout_avoids_schema_construction {
            return Err(format!(
                "{target_game} {target_group_name} schema cannot be converted safely: {reason}"
            ));
        }
    }
    // Every rule in the catalog answers "what changes between these engines?".
    // A byte-order upgrade changes no engine, so none of them is about it. The
    // sound rule is the one that matters in practice: it refuses a conversion
    // because the audio sits in a bank the *target game* does not have, which
    // cannot be true when the target game is the source game.
    if let Some(reason) = mapping_catalog
        .incompatibility_reason(source_group_name, source_game, target_game)
        .filter(|_| !byte_order_upgrade)
    {
        let native_contrail_layout =
            has_native_target && source_group_name.eq_ignore_ascii_case("contrail_system");
        if !native_contrail_layout {
            return Err(format!(
                "{source_game} and {target_game} {source_group_name} layouts are explicitly incompatible: {reason}"
            ));
        }
    }
    Ok(())
}

/// The tag the walk fills: a kit template, or one built from the target's
/// definitions, by the rules below.
fn start_target(
    groups: &ResolvedGroups<'_>,
    native_target: Option<(TagFile, PathBuf)>,
    kind: PairKind,
    options: &ConversionOptions,
    target_game: &str,
) -> Result<StartingTarget, String> {
    let ResolvedGroups { target_group_name, schema_path, .. } = groups;
    let byte_order_upgrade = kind.byte_order_upgrade;
    // A tag built from the target game's own definitions, which is where a
    // conversion should start: the fields are then filled from the source and
    // nothing else is carried. `None` when the definitions cannot produce one —
    // a classic container, or a schema that does not survive construction.
    // Which starting point wins when both are available.
    //
    // Building from the target's own definitions is the better design and the
    // one this is heading for: nothing reaches the tag except what the source
    // gave it, and the result does not depend on what a user has installed. It
    // is not the default yet, because it is not yet proven where it counts —
    // effects and particles built this way were reported failing to open, and
    // crashing, in Halo 4's own tools, where kit-seeded ones opened. Until that
    // is understood, a user with a populated kit keeps the path that works.
    //
    // A user with an *empty* kit gets the definitions either way, which is the
    // case that started this: it is a fallback, not a preference.
    let prefer_definitions = options.prefer_definitions;
    // Built only when it can win: with a kit template and no preference for
    // the definitions, the template is used and a schema build (a layout parse,
    // a fresh tag and every default element, once per tag in a folder run)
    // would be thrown away.
    let from_definitions = if CLASSIC_CONVERSION_GAMES.contains(&target_game) {
        // `TagFile::new` can only build an MCC container: it hard-codes
        // `TagContainer::Mcc` and `Endian::Le`, there is no `ClassicHeader`
        // writer, and Halo 2's root block header is never synthesized. So a
        // classic target has to start from a tag the kit authored.
        None
    } else if native_target.is_none() || prefer_definitions {
        build_target_from_definitions(schema_path, false)
    } else {
        None
    };
    let mut built_without_a_template_body = false;
    // A byte-order upgrade will not fall back to the schema.
    //
    // Everywhere else the schema is a legitimate fallback: somebody converting
    // into an empty kit has nothing to start from, and a partial tag beats no
    // tag. Here the destination is the *same engine* as the source, so a class
    // it ships none of is a class its own tools have never written — and,
    // measured against Halo Reach's ManagedBlam, a schema-built tag of such a
    // class is one the loader takes down the process over rather than reports.
    //
    // It costs almost nothing to refuse. Of the 103,182 tags in the July 2011
    // Reach build, 14 are in a class HREK ships no example of.
    if byte_order_upgrade && native_target.is_none() {
        return Err(format!(
            "{target_game} ships no {target_group_name} to start from, and one built from the \
             schema is a tag its own tools refuse to load. Nothing was written."
        ));
    }
    // A compiled shader does not change byte order, it changes instruction set.
    //
    // The build's tags carry Xenon microcode -- the Xbox 360 GPU's own -- and
    // the kit's carry DX9 bytecode: a `pixel_shader` here begins `FF FF 03 00`,
    // which is `ps_3_0`, where the build's begins `10 2A 11 00`. No byte order
    // relates the two, and turning one into the other is a shader compiler.
    //
    // Worse than useless to try: these are the rasterizer's own shared tables,
    // and the build's are *shorter* than the kit's -- 24 entry points against
    // 27, 31 vertex types against 32. Written over the kit's, every lookup past
    // the end of the shorter list finds the wrong shader, which is an artifact
    // on a model whose own tags converted perfectly.
    //
    // The kit already ships its DX9 build of the same shaders, so refusing
    // leaves the right thing in place rather than losing anything.
    if byte_order_upgrade && is_compiled_shader_group(target_group_name) {
        return Err(format!(
            "a {target_group_name} holds compiled Xbox 360 shader microcode, and this engine \
             runs DX9 bytecode -- no byte order relates them, and {target_game} already ships \
             its own build of these shaders. Nothing was written."
        ));
    }
    let (target, target_template) = match (from_definitions, native_target) {
        (Some(target), None) => (target, None),
        // Never for a byte-order upgrade: the schema-built start is the tag the
        // refusal above exists to prevent, whatever the options ask for.
        (Some(target), Some(_)) if prefer_definitions && !byte_order_upgrade => (target, None),
        (Some(target), Some((template, template_path))) => {
            let _ = target;
            (template, Some(template_path))
        }
        (None, Some((template, template_path))) => (template, Some(template_path)),
        (None, None) if CLASSIC_CONVERSION_GAMES.contains(&target_game) => {
            return Err(format!(
                "Converting to {target_game} needs a {target_group_name} tag from its \
                 editing kit to start from, because a classic tag cannot be built \
                 from a schema alone. Configure the {target_game} kit and make sure \
                 it ships at least one {target_group_name}."
            ));
        }
        // A `tmpl` group with no kit tag to borrow a template body from. Build it
        // from the schema anyway rather than refusing outright: the tag converts,
        // and what cannot be carried is exactly what the loss guard already
        // measures and reports. Refusing here turned an answerable question —
        // "this loses the render method, do you still want it?" — into 375 dead
        // rows in a folder report, which is worse for a user with an empty kit
        // than the honest partial result they asked for.
        (None, None) => match build_target_from_definitions(schema_path, true) {
            Some(target) => {
                built_without_a_template_body = true;
                (target, None)
            }
            None => {
                return Err(format!(
                    "Could not build a {target_group_name} for {target_game} from \
                     {}, and the kit has none to start from either.",
                    schema_path.display()
                ));
            }
        },
    };
    Ok(StartingTarget { tag: target, template: target_template, built_without_a_template_body })
}

/// How many render-method options each slot of the kit template had.
fn template_option_counts(
    template: Option<&PathBuf>,
    target_game: &str,
    definitions_root: &Path,
    target_group_tag: u32,
) -> HashMap<String, usize> {
    // From the template as the kit wrote it, not from `target`: the reset clears
    // every block on the way to a blank starting point, so by now the count is
    // gone. One extra read of a tag already on disk, and only when a native
    // template was used at all.
    template
        .and_then(|path| {
            read_tag_for_conversion(
                path,
                Some(target_game),
                Some(definitions_root),
                target_group_tag,
            )
            .ok()
        })
        .map(|template| render_method_option_counts(&template))
        .unwrap_or_default()
}

/// The warnings that say where the target's layout came from, and that a
/// compiled-geometry group should be reimported instead.
fn report_target_layout(
    context: &mut ConversionContext<'_>,
    target_group_name: &str,
    kind: PairKind,
    built_without_a_template_body: bool,
    target_template: Option<&Path>,
) {
    let (source_game, target_game) = (context.source_game.as_str(), context.target_game.as_str());
    let byte_order_upgrade = kind.byte_order_upgrade;
    // Groups whose substance is compiled geometry, not authored fields.
    //
    // A converted one is structurally valid and the numbers all carry, but the
    // meshes, collision hulls and rigid bodies were built by the *source* game's
    // tool from source art, and each generation's importer produces different
    // vertex formats, compression and node layouts. So the honest advice is to
    // reimport from the original assets rather than trust the upgrade. Stated as a
    // warning rather than a refusal because the conversion is still useful for
    // reading the settings across, which is what the user asked for: "cool and
    // somewhat useful", but reimport is what they should actually do.
    //
    // `bitmap` is deliberately absent — pixel data carried forward avoids a
    // recompression pass, which is the one case where the upgrade beats reimporting.
    //
    // A byte-order upgrade is the same engine's own build tag turned round: the
    // geometry is that engine's, there is no source art behind it, and the
    // resource passes exist to carry it, so the advice does not apply.
    const REIMPORT_INSTEAD: &[&str] = &["render_model", "physics_model", "collision_model"];
    if !byte_order_upgrade
        && REIMPORT_INSTEAD
            .iter()
            .any(|group| group.eq_ignore_ascii_case(target_group_name))
    {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: target_group_name.to_owned(),
            message: format!(
                "{target_group_name} holds geometry compiled by {source_game}'s own importer. \
                 The settings convert, but the meshes, collision and rigid-body data were \
                 built for a different engine's vertex formats and compression — reimport \
                 from the source art with {target_game}'s tool rather than relying on this."
            ),
        });
    }
    if built_without_a_template_body {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "target layout".to_owned(),
            message: format!(
                "Built {target_group_name} from {target_game}'s own definitions with no kit tag \
                 to start from. The definitions describe this group's render method as a \
                 fixed-size hole rather than as fields, so its options, parameters and \
                 postprocess have nowhere to be written — a {target_group_name} anywhere in the \
                 {target_game} kit would supply them. Everything else converts."
            ),
        });
    }
    if let Some(template_path) = target_template {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "target layout".to_owned(),
            message: format!(
                "Used native {target_group_name} layout template {} and cleared its values before conversion",
                template_path.display()
            ),
        });
    } else {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "target layout".to_owned(),
            message: format!(
                "Used generated {target_group_name} layout; round-trip verification cannot prove native editing-kit stream compatibility"
            ),
        });
    }
}

/// The field walk: the source root into the target root, or the reviewed
/// struct path the catalog maps it to.
fn walk_source(
    source: &TagFile,
    target: &mut TagFile,
    groups: &ResolvedGroups<'_>,
    context: &mut ConversionContext<'_>,
) -> Result<(), String> {
    let ResolvedGroups { source_group_name, mapping_catalog, target_group_name, .. } = groups;
    let (source_game, target_game) = (context.source_game.as_str(), context.target_game.as_str());
    if let Some((source_path, target_path)) =
        mapping_catalog.struct_mapping(source_group_name, source_game, target_game)
    {
        let source_struct = struct_at_path(source.root(), source_path).ok_or_else(|| {
            format!(
                "Configured source struct path '{source_path}' was not found in {source_game} {source_group_name}"
            )
        })?;
        // A kit-authored template carries its *own* layout, which does not always
        // agree with the dumped JSON the rule was reviewed against — the same
        // divergence the particle work turned up. Fall back to root-to-root
        // rather than refusing a tag that converts fine without the reparent.
        if !convert_to_struct_path(
            source_struct,
            target.root_mut(),
            target_path,
            source_path,
            context,
        ) {
            context.report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: target_path.to_owned(),
                message: format!(
                    "Reviewed reparent target '{target_path}' is absent from this {target_game} {target_group_name} layout; converted root to root instead"
                ),
            });
            convert_struct(source.root(), target.root_mut(), "", true, context);
        } else {
            // Only the struct at `source_path` went across. Every other field of
            // the source root was never visited, so without this its values
            // would vanish with no issue raised and nothing for a fail-closed
            // import to refuse over (a Reach shader's `material name`, a
            // sound environment's `lowpass settings`).
            let reparented =
                clean_field_key(source_path.split('/').next().unwrap_or(source_path));
            for field in source.root().fields() {
                let key = clean_field_key(field.name());
                if key == reparented {
                    continue;
                }
                let path = if key.is_empty() { field.type_name().to_owned() } else { key };
                record_unmatched_field_values(field, &path, context);
            }
        }
    } else {
        convert_struct(source.root(), target.root_mut(), "", true, context);
    }
    if let Some(error) = context.fatal_error.take() {
        return Err(error);
    }
    Ok(())
}

/// Refuses a conversion in which nothing matched at the root, unless both roots
/// are the same empty struct.
fn check_root_matched(
    source: &TagFile,
    target: &TagFile,
    context: &ConversionContext<'_>,
    source_group_name: &str,
) -> Result<(), String> {
    let (source_game, target_game) = (context.source_game.as_str(), context.target_game.as_str());
    // Nothing matched at the root. Usually that means the two profiles disagree
    // about what this group even is, and writing the template out under the
    // source's name would be worse than refusing.
    //
    // Not always, though: a few groups carry nothing at the root at all.
    // `scenario_structure_lighting_resource` is one -- both sides declare a
    // single byte of padding and put the substance in the resource -- so there
    // is no field for a match to happen on and zero matches is the whole
    // conversion rather than the absence of one. Only when the two roots are
    // the same struct: the GUID says so outright, and a shared name says so for
    // the profiles that carry no GUIDs.
    if context.root_matches == 0 {
        let source_root = source.root();
        let target_root = target.root();
        let (source_definition, target_definition) =
            (source_root.definition(), target_root.definition());
        let same_struct = (source_definition.guid() == target_definition.guid()
            && source_definition.guid() != [0u8; 16])
            || source_definition.name() == target_definition.name();
        let nothing_to_match =
            source_root.fields().count() == 0 && target_root.fields().count() == 0;
        if !(same_struct && nothing_to_match) {
            return Err(format!(
                "{} and {} do not share a compatible root structure for {}",
                source_game, target_game, source_group_name
            ));
        }
    }
    Ok(())
}
