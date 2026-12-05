//! Materials: render-method option slots, default materials and material parameter seeding.

use super::*;

/// How many `options` a kit-authored template's render methods started with,
/// keyed by the struct's field path.
///
/// Captured before conversion because conversion is what loses them: the block
/// is resized to match the source, and a source with fewer options than the
/// destination's rmdf declares leaves the target short.
pub(super) fn render_method_option_counts(tag: &TagFile) -> HashMap<String, usize> {
    fn walk(value: TagStruct<'_>, prefix: &str, out: &mut HashMap<String, usize>) {
        if is_render_method_struct(value)
            && let Some(options) = field_by_key(value, "options").and_then(|field| field.as_block())
            {
                out.insert(prefix.to_owned(), options.len());
            }
        for field in value.fields() {
            if let Some(nested) = field.as_struct() {
                let path = if prefix.is_empty() {
                    field.name().to_owned()
                } else {
                    format!("{prefix}/{}", field.name())
                };
                walk(nested, &path, out);
            }
        }
    }
    let mut out = HashMap::new();
    walk(tag.root(), "", &mut out);
    out
}

/// The value a render-method option slot carries when nothing selected it.
///
/// Halo's universal "no index" sentinel, and what most shipped tags use: across
/// 400 Halo 4 particles the tenth slot holds `-1` in 240, an explicit option in
/// the other 160. A slot the source never had an opinion about is unset, not set
/// to the first option.
pub(super) const UNSET_RENDER_METHOD_OPTION: i16 = -1;

/// Give a converted render method back the option slots its rmdf requires.
///
/// A render method's `options` block is one element per category of the
/// `render_method_definition` it points at, in order — the count is fixed by the
/// rmdf, not by the tag. Conversion resizes the block to match the source, which
/// is wrong whenever the source is shorter than the destination needs.
///
/// Reach tolerates a short block and Halo 4 does not: 30 of 400 shipped Reach
/// particles carry 9 options where their rmdf declares 10, while **all 900**
/// shipped Halo 4 particles carry exactly 10. So a faithful conversion of one of
/// those 30 produces a Halo 4 particle its mod tools will not open — reported as
/// `smoke_fiery_large.particle`.
///
/// The template is the reference for the count rather than the rmdf tag itself:
/// it is a real destination-game tag of the same group, so its block is already
/// the length that game's tools expect, and reading it costs nothing where
/// resolving and parsing an rmdf would need the target kit threaded in. The
/// count is matched by field path only: the converted struct's `definition`
/// is not compared with the template's, so a tag pointing at a different
/// render method is still padded to the template's count.
pub(super) fn restore_render_method_option_slots(
    target: &mut TagFile,
    template_counts: &HashMap<String, usize>,
    context: &mut ConversionContext<'_>,
) {
    if template_counts.is_empty() {
        return;
    }
    // Each padded block: its path, the count it had, the count it has now,
    // and how many of the added slots would not take the unset value (and so
    // select the first option instead).
    let mut padded: Vec<(String, usize, usize, usize)> = Vec::new();
    fn walk(
        mut value: TagStructMut<'_>,
        prefix: &str,
        counts: &HashMap<String, usize>,
        padded: &mut Vec<(String, usize, usize, usize)>,
    ) {
        if is_render_method_struct(value.as_ref())
            && let Some(&wanted) = counts.get(prefix) {
                let ordinal = field_ordinal_by_key(value.as_ref(), "options");
                if let Some(ordinal) = ordinal
                    && let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(mut options) = field.as_block_mut() {
                            let had = options.len();
                            let mut not_unset = 0;
                            while options.len() < wanted {
                                let index = options.add_element();
                                let unset = options.element_mut(index).is_some_and(|mut element| {
                                    element.field_at_mut(0).is_some_and(|mut slot| {
                                        slot.set(TagFieldData::ShortInteger(UNSET_RENDER_METHOD_OPTION))
                                            .is_ok()
                                    })
                                });
                                if !unset {
                                    not_unset += 1;
                                }
                            }
                            if options.len() != had {
                                padded.push((prefix.to_owned(), had, options.len(), not_unset));
                            }
                        }
            }
        let field_count = value.as_ref().fields().count();
        for ordinal in 0..field_count {
            let name = match value.as_ref().fields().nth(ordinal) {
                Some(field) if field.as_struct().is_some() => field.name().to_owned(),
                _ => continue,
            };
            let path = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if let Some(mut field) = value.field_at_mut(ordinal)
                && let Some(nested) = field.as_struct_mut() {
                    walk(nested, &path, counts, padded);
                }
        }
    }
    walk(target.root_mut(), "", template_counts, &mut padded);
    for (path, had, now, not_unset) in padded {
        if not_unset > 0 {
            context.report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: format!("{path}/options"),
                message: format!(
                    "{not_unset} added render-method option slot(s) would not take the unset \
                     value {UNSET_RENDER_METHOD_OPTION}, so they select the first option instead"
                ),
            });
        }
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: format!("{path}/options"),
            message: format!(
                "{} declares fewer render-method options than {} requires ({had} against \
                 {now}); the missing slots were added unset. The option block has one entry \
                 per category of the render method definition, so a short one is a tag the \
                 destination's tools cannot open.",
                context.source_game, context.target_game
            ),
        });
    }
}

/// The material a converted fx tag starts with, by target game and *source*
/// group.
///
/// Halo 4 puts a `material` where the older engines put a render method, so a tag
/// converted forward has nothing to fill it with and arrives holding a null
/// `mats` reference. For a particle that is survivable — 7 of 900 shipped Halo 4
/// particles are the same, all with a working render method — but a tracer has no
/// render method at all, and **none** of the 316 shipped tracer entries has a null
/// material. There the tag has simply nothing to draw with.
///
/// Each default is the plain member of its family: `particle_base` leads Halo 4's
/// own particles at 344 of 900, and `tracer_base` is the unadorned tracer (124
/// entries, behind `tracer_palettized` at 146 only because palettized is a look
/// rather than a baseline). A starting point, not a guess at the original — which
/// material a Reach effect *should* become is an art decision the tag does not
/// carry, and the report says so. Both verified present in both kits.
///
/// A decal and a light volume need one for a harder reason than a particle: a
/// converted Reach `decal_system` **crashed Halo 4** the moment the decal was
/// triggered, with `#0 is not a valid material_postprocess_block index in
/// [#0, #0)`. Nothing indexes that block in the schema — it is the renderer,
/// building a material's postprocess from the material shader and finding no
/// material shader to build one from. Shipped Halo 4 content ships that block
/// empty too, in all 466 decal slots and all 400 particle slots sampled, so an
/// empty postprocess is normal and a *null shader* is what is not.
///
/// `decals\base` is the plain member again rather than the most common:
/// `decals\normal` leads at 221 of 504 against `base`'s 119, but a normal-mapped
/// decal wants a normal map a Reach decal has no way to supply, and `base` is the
/// one whose name says baseline. `light_volume_smooth` needs no such judgement —
/// it is 232 of 236.
pub(super) const DEFAULT_MATERIALS: &[(&str, &str, &str)] = &[
    ("halo4_mcc", "particle", r"shaders\material_shaders\fx\particle_base"),
    ("halo2amp_mcc", "particle", r"shaders\material_shaders\fx\particle_base"),
    ("halo4_mcc", "contrail_system", r"shaders\material_shaders\fx\tracer_base"),
    ("halo2amp_mcc", "contrail_system", r"shaders\material_shaders\fx\tracer_base"),
    ("halo4_mcc", "decal_system", r"shaders\material_shaders\decals\base"),
    ("halo2amp_mcc", "decal_system", r"shaders\material_shaders\decals\base"),
    (
        "halo4_mcc",
        "light_volume_system",
        r"shaders\material_shaders\fx\light_volume_smooth",
    ),
    (
        "halo2amp_mcc",
        "light_volume_system",
        r"shaders\material_shaders\fx\light_volume_smooth",
    ),
];

/// Whether a struct is a material: the shader reference, its parameters, and the
/// physics material names together.
///
/// Shape rather than name, for the same reason the render method is: `material
/// shader` alone is not distinctive enough to blanket-match on, and the group is
/// not the right key when the same struct appears in several.
pub(super) fn is_material_struct(value: TagStruct<'_>) -> bool {
    let has = |name: &str| field_by_key(value, name).is_some();
    has("material shader") && has("material parameters") && has("physics material name")
}

/// Give a converted fx tag a material to draw with.
///
/// Only where the conversion left the reference empty: a source that supplied one
/// keeps it, and a target game or group with no entry in the table is untouched.
///
/// Descends into block elements as well as nested structs, because that is where
/// the material usually is — a particle keeps one at the root, but a tracer keeps
/// one per entry in the `tracers` block, and only handling the root would have
/// fixed the case that was already survivable while leaving the one that is not.
/// Whether the source game's own version of the group being converted keeps
/// materials, so its empty material blocks and null material shaders are the
/// author's choice rather than something an older engine could not express.
pub(super) fn source_has_materials(context: &ConversionContext<'_>) -> bool {
    DEFAULT_MATERIALS.iter().any(|(game, group, _)| {
        *game == context.source_game && context.group_name.eq_ignore_ascii_case(group)
    })
}

pub(super) fn apply_default_material(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    let Some((_, _, default_path)) = DEFAULT_MATERIALS.iter().find(|(game, group, _)| {
        *game == context.target_game && context.group_name.eq_ignore_ascii_case(group)
    }) else {
        return;
    };
    // A source game with materials of its own for this group (Halo 2
    // Anniversary into Halo 4, or a byte-order upgrade) left an empty one
    // empty on purpose: null is a shipped configuration there, not a gap the
    // conversion has to fill.
    if source_has_materials(context) {
        return;
    }
    let default_path = (*default_path).to_owned();
    let group = parse_group_tag("mats").unwrap_or(u32::from_be_bytes(*b"mats"));

    fn walk(
        mut value: TagStructMut<'_>,
        default_path: &str,
        group: u32,
        applied: &mut usize,
    ) {
        if is_material_struct(value.as_ref()) {
            let shader_ordinal = field_ordinal_by_key(value.as_ref(), "material shader");
            if let Some(ordinal) = shader_ordinal
                && let Some(mut shader) = value.field_at_mut(ordinal) {
                    let empty = match shader.as_ref().value() {
                        Some(TagFieldData::TagReference(reference)) => reference
                            .group_tag_and_name
                            .as_ref()
                            .is_none_or(|(_, path)| path.is_empty()),
                        _ => false,
                    };
                    if empty
                        && shader
                            .set(TagFieldData::TagReference(TagReferenceData {
                                group_tag_and_name: Some((group, default_path.to_owned())),
                            }))
                            .is_ok()
                    {
                        *applied += 1;
                    }
                }
        }
        let field_count = value.as_ref().fields().count();
        for ordinal in 0..field_count {
            let kind = match value.as_ref().fields().nth(ordinal) {
                Some(field) => field.field_type(),
                None => continue,
            };
            match kind {
                TagFieldType::Struct => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(nested) = field.as_struct_mut() {
                            walk(nested, default_path, group, applied);
                        }
                }
                TagFieldType::Block => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(mut block) = field.as_block_mut() {
                            for index in 0..block.len() {
                                if let Some(element) = block.element_mut(index) {
                                    walk(element, default_path, group, applied);
                                }
                            }
                        }
                }
                _ => {}
            }
        }
    }

    let mut applied = 0usize;
    walk(target.root_mut(), &default_path, group, &mut applied);
    if applied == 0 {
        return;
    }
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: context.group_name.to_owned(),
        message: format!(
            "{} has no material for {} to carry across, so {applied} started on \
             `{default_path}` — the plain member of {}'s family for this group. Point them \
             somewhere else if the original wanted a palettized, scrolling or plasma look.",
            context.source_game, context.group_name, context.target_game
        ),
    });
}

/// Report any material the conversion leaves with nothing to draw with.
///
/// A null `material shader` is not a cosmetic gap: Halo 4's renderer builds a
/// material's postprocess from its material shader, so a material without one
/// crashes the moment the effect plays — `#0 is not a valid
/// material_postprocess_block index in [#0, #0)` on a converted Reach
/// `decal_system`. [`DEFAULT_MATERIALS`] exists to stop that happening, and this
/// exists so the next group nobody has put in that table says so in the report
/// rather than in the game.
///
/// A finding, not a refusal. Halo 4 does ship a handful of particles with a null
/// material and a working render method behind it, so this is survivable for some
/// groups and fatal for others, and the difference is not something the tag
/// carries.
pub(super) fn report_materials_without_a_shader(target: &TagFile, context: &mut ConversionContext<'_>) {
    fn walk(value: TagStruct<'_>, prefix: &str, empty: &mut Vec<String>) {
        if is_material_struct(value) {
            let shader = field_by_key(value, "material shader")
                .and_then(|field| match field.value() {
                    Some(TagFieldData::TagReference(reference)) => reference
                        .group_tag_and_name
                        .map(|(_, path)| path),
                    _ => None,
                })
                .unwrap_or_default();
            if shader.is_empty() {
                // At the root the tag *is* the material (a Reach shader
                // reparented onto a Halo 4 `.material`); there is no field
                // path to name.
                empty.push(if prefix.is_empty() {
                    "(root)".to_owned()
                } else {
                    prefix.to_owned()
                });
            }
        }
        for field in value.fields() {
            let key = clean_field_key(field.name());
            let name = if key.is_empty() {
                field.type_name().to_owned()
            } else {
                key
            };
            let path = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if let Some(child) = field.as_struct() {
                walk(child, &path, empty);
            }
            if let Some(block) = field.as_block() {
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        walk(element, &format!("{path}[{index}]"), empty);
                    }
                }
            }
        }
    }

    let mut empty = Vec::new();
    walk(target.root(), "", &mut empty);
    if empty.is_empty() {
        return;
    }
    let shown = empty.len().min(6);
    // Through `record_unsupported`, so the report's count agrees with its
    // issue list.
    let message = format!(
        "{} material(s) arrived with no material shader, because {} has nothing to fill one \
         from and this group has no reviewed default. {} builds a material's postprocess from \
         its material shader, so an effect like this can crash when it plays rather than \
         merely look wrong — point them at a material shader before using the tag.",
        empty.len(),
        context.source_game,
        context.target_game
    );
    record_unsupported(context, empty[..shown].join(", "), message);
}

/// Build an empty target tag from the game's own definitions.
///
/// This is where a conversion starts. Reading the source and filling a tag built
/// from the target's schema is both what a user expects an importer to do and
/// what makes the result clean: nothing arrives in the tag except what came from
/// the source or what the schema says the field defaults to. Starting from a tag
/// the kit happened to ship means inheriting whichever revision and whichever
/// leftover values that tag had, and it means a user with an empty editing kit
/// gets nothing at all — which is the case that made this the default.
///
/// `None` rather than an error when the definitions cannot produce a usable tag,
/// because the caller has a second option. Three cases, and each is decided by
/// asking rather than by consulting a list:
///
/// - **A classic container**, which has no writer at all. The caller checks that.
/// - **A schema that will not build.** Reach's `contrail_system` *panics* in
///   `layout.rs` with an out-of-range layout index, so the panic is caught rather
///   than predicted and a schema that starts or stops building needs no list
///   maintained anywhere.
/// - **A schema with a `tmpl` hole of non-zero width.** This is the one that
///   cannot be worked around, and it is why the kit-template path is kept rather
///   than deleted. A `tmpl` custom field stands in for another group's inlined
///   render method: the definitions know how many bytes it occupies and nothing
///   about what is in it, so the `options`, `parameters` and `postprocess` blocks
///   inside it have no field list and no field index, and a tag built from the
///   schema cannot hold them. Converting an H3 particle into Reach from a
///   schema-built tag loses 18 authored `options` entries and is refused — which
///   is the guard working, since a Reach particle with no render-method
///   definition is what crashed the mod tools in the first place.
///
/// A zero-width hole is not a reason to fall back: the template it names resolves
/// to nothing, so there is nothing the schema is failing to describe.
///
/// **As of the template fold in `schema.rs`, no hole has width any more** —
/// `fold_template_bases` puts the inherited render method's fields in the struct
/// that carries them, so `options`, `parameters` and `postprocess` have a field
/// list and a schema-built particle can hold them. This check is left standing
/// rather than deleted: it costs a scan of an already-built layout, and it is
/// how a template that stops folding — a new group, a renamed ancestor, a
/// `_meta.json` that loses an entry — announces itself instead of quietly
/// converting into padding again.
pub(super) fn build_target_from_definitions(schema_path: &Path, allow_template_hole: bool) -> Option<TagFile> {
    std::panic::catch_unwind(|| {
        let layout = crate::layout::TagLayout::from_json(schema_path).ok()?;
        if !allow_template_hole && layout.tmpl_holes.iter().any(|hole| hole.size > 0) {
            return None;
        }
        let mut target = TagFile::new(schema_path).ok()?;
        crate::api::default_new_element_fields(target.root_mut());
        Some(target)
    })
    .ok()
    .flatten()
}

/// A parameter, as the name it answers to plus every value it carries.
pub(super) type ParameterFields = (String, Vec<(String, TagFieldData)>);

/// What a material shader calls one of its inputs, and what kind it is.
///
/// Only the identity, not the values: a `TagFieldData` cannot be cloned, and the
/// values a seeded parameter should carry come from the source anyway.
#[derive(Clone)]
pub(super) struct DeclaredParameter {
    name: String,
    /// The `parameter type` option's name, resolved against the target
    /// field's own option list when it is written.
    parameter_type: Option<String>,
}

/// What each material in [`DEFAULT_MATERIALS`] declares its inputs to be.
///
/// So that seeding works with **no editing kit at all**. Reading the kit's own
/// `.material_shader` is more accurate and still preferred when one is there — it
/// covers materials outside this table, and it carries each parameter's declared
/// type — but a user whose target kit is empty was getting a material with no
/// inputs, which is the case this exists for.
///
/// Measured from both kits that declare the field, which agree parameter for
/// parameter on all four. Names only: the type is inferred from whichever value
/// the source actually carried, since `material_shader_parameter_type_enum` is
/// `bitmap, real, int, bool, color` and the value says which it is.
pub(super) const DEFAULT_MATERIAL_PARAMETERS: &[(&str, &[&str])] = &[
    (
        r"shaders\material_shaders\fx\particle_base",
        &[
            "newschoolframeindex",
            "constantscreensize",
            "lightingperparticle",
            "lighting_per_particle_strength",
            "lighting_bright_intensity_decrease",
            "lighting_dim_alpha_increase",
            "lighting_bright_alpha_decrease",
            "lightingsmooth",
            "lightingcontrastscale",
            "lightingcontrastoffset",
            "lightingstrength",
            "spherewarpstrength",
            "depthfadeasvcoord",
            "basemap",
            "depthfaderange",
            "depthfadeinvert",
        ],
    ),
    (r"shaders\material_shaders\fx\tracer_base", &["basemap"]),
    (r"shaders\material_shaders\decals\base", &["color_map"]),
    (
        r"shaders\material_shaders\fx\light_volume_smooth",
        &["centeroffset", "falloff", "depthfaderange", "depthfadeinvert"],
    ),
];

/// The `material_shader_parameter_type_enum` option name for a parameter, when
/// no kit says what it should be.
///
/// The source's own `parameter type` decides when it has one: a render-method
/// parameter's enum (`bitmap, color, real, int, bool, argb color`) names the
/// same kinds as the material's (`bitmap, real, int, bool, color`), so the name
/// carries, and `argb color` is a colour. Only without one is the kind inferred
/// from the values: a parameter carrying a bitmap reference is a bitmap, then
/// whichever value field it has. Every element of a block has the same fields,
/// so that last step can only tell a colour block from one without colour,
/// which is why the source's own answer comes first.
pub(super) fn inferred_parameter_type(fields: &[(String, TagFieldData)]) -> Option<String> {
    let declared = fields.iter().find_map(|(key, data)| match (key.as_str(), data) {
        (
            "parameter type",
            TagFieldData::CharEnum { name: Some(name), .. }
            | TagFieldData::ShortEnum { name: Some(name), .. }
            | TagFieldData::LongEnum { name: Some(name), .. },
        ) => Some(name.as_str()),
        _ => None,
    });
    if let Some(name) = declared {
        return Some(if name.eq_ignore_ascii_case("argb color") { "color" } else { name }.to_owned());
    }
    for (key, data) in fields {
        match (key.as_str(), data) {
            ("bitmap", TagFieldData::TagReference(reference))
                if reference
                    .group_tag_and_name
                    .as_ref()
                    .is_some_and(|(_, path)| !path.is_empty()) =>
            {
                return Some("bitmap".to_owned());
            }
            _ => {}
        }
    }
    for (key, _) in fields {
        match key.as_str() {
            "color" => return Some("color".to_owned()),
            "real" => return Some("real".to_owned()),
            "int/bool" => return Some("int".to_owned()),
            _ => {}
        }
    }
    None
}

/// Point the enum field `key` at the option named `option`, found in the
/// field's own option list, never by a remembered index. Leaves the field as
/// it is when it has no such option.
pub(super) fn set_named_enum_option(element: &mut TagStructMut<'_>, key: &str, option: &str) {
    let Some(ordinal) = field_ordinal_by_key(element.as_ref(), key) else {
        return;
    };
    let Some(mut field) = element.field_at_mut(ordinal) else {
        return;
    };
    let view = field.as_ref();
    let Some(TagOptions::Enum { names, .. }) = view.options() else {
        return;
    };
    let Some((index, _)) = enum_option_index(&names, option, |_| false) else {
        return;
    };
    let name = Some(names[index].to_owned());
    let data = match view.field_type() {
        TagFieldType::CharEnum => i8::try_from(index).ok().map(|value| TagFieldData::CharEnum { value, name }),
        TagFieldType::ShortEnum => i16::try_from(index).ok().map(|value| TagFieldData::ShortEnum { value, name }),
        TagFieldType::LongEnum => i32::try_from(index).ok().map(|value| TagFieldData::LongEnum { value, name }),
        _ => None,
    };
    if let Some(data) = data {
        let _ = field.set(data);
    }
}

/// Reviewed parameter renames, where squashing the punctuation is not enough.
///
/// By *source* group, as `(group, render method name, material name)`. Mined from
/// Halo 4's own ports rather than guessed: taking every pair of parameters in a
/// shipped tag that name the same bitmap and disagree on their name, decals give
/// `base_map` -> `color_map` consistently across all three material families it
/// uses (44 on `normal`, 38 on `base`, 24 on `palette_alpha`), plus `bump_map` ->
/// `normal_map` and `palette` -> `palette_map`. Halo 4's `impact.decal_system` is
/// literally the ported Reach decal of the same name, and that is the rename it
/// carries.
///
/// Deliberately decals only. The same mining over particles returns contradictory
/// pairs — `alpha_map` -> `basemap` 534 times *and* `base_map` -> `alpha_map` 99
/// times — because a particle that uses one bitmap for both slots makes every
/// combination look like a rename. Squashing already handles the particle cases
/// that are real, so nothing is added on the strength of evidence that cannot
/// tell a rename from a coincidence.
pub(super) const MATERIAL_PARAMETER_ALIASES: &[(&str, &str, &str)] = &[
    ("decal_system", "base_map", "color_map"),
    ("decal_system", "bump_map", "normal_map"),
    ("decal_system", "palette", "palette_map"),
];

/// A parameter name with the punctuation taken out.
///
/// The two blocks name the same input differently — `base_map` against
/// `basemap`, `depth_fade_range` against `depthfaderange`, `alpha_map` against
/// `alphamap`. Measured across the 1,986 H4EK particles that fill both blocks,
/// squashing is what lines them up; nothing subtler was needed.
pub(super) fn squashed_parameter_name(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Every element of `block_name`, as its parameter name plus its field values.
pub(super) fn parameter_elements(value: TagStruct<'_>, block_name: &str) -> Vec<ParameterFields> {
    let Some(block) = field_by_key(value, block_name).and_then(|field| field.as_block())
    else {
        return Vec::new();
    };
    (0..block.len())
        .filter_map(|index| block.element(index))
        .filter_map(|element| {
            let mut fields = Vec::new();
            let mut name = None;
            for field in element.fields() {
                let Some(data) = field.value() else { continue };
                let key = clean_field_key(field.name());
                if key == "parameter name"
                    && let TagFieldData::StringId(value) | TagFieldData::OldStringId(value) = &data
                {
                    name = Some(value.string.clone());
                }
                fields.push((key, data));
            }
            name.map(|name| (name, fields))
        })
        .collect()
}

/// What the kit's own `.material_shader` says its inputs are called.
///
/// Read from the target kit rather than derived, because the answer is per
/// material shader: `particle_base` declares 16 parameters and `tracer_base`
/// exactly one. Cached, since a folder run converts hundreds of particles that
/// all name the same handful of shaders.
pub(super) fn material_shader_parameters(
    templates: Option<&NativeTemplateIndex>,
    tag_path: &str,
    target_game: &str,
    definitions_root: &Path,
) -> Vec<DeclaredParameter> {
    // The reviewed table, for when there is no kit to ask. Not a fallback of last
    // resort so much as the answer for the materials this converter chose itself.
    let from_table = || -> Vec<DeclaredParameter> {
        DEFAULT_MATERIAL_PARAMETERS
            .iter()
            .find(|(material, _)| material.eq_ignore_ascii_case(tag_path))
            .map(|(_, names)| {
                names
                    .iter()
                    .map(|name| DeclaredParameter {
                        name: (*name).to_owned(),
                        parameter_type: None,
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let Some(templates) = templates else {
        return from_table();
    };
    if let Some(cached) = templates.material_parameters.borrow().get(tag_path) {
        return cached.clone();
    }
    let group = parse_group_tag("mats").unwrap_or(u32::from_be_bytes(*b"mats"));
    let wanted = crate::paths::resolve_tag_path(&templates.tags_root, tag_path, "material_shader");
    let found: Vec<DeclaredParameter> = templates
        .by_group
        .get(&group)
        .into_iter()
        .flatten()
        .find(|path| path.as_os_str().eq_ignore_ascii_case(wanted.as_os_str()))
        .and_then(|path| {
            read_tag_for_conversion(path, Some(target_game), Some(definitions_root), group).ok()
        })
        .map(|tag| {
            parameter_elements(tag.root(), "material parameters")
                .into_iter()
                .map(|(name, fields)| DeclaredParameter {
                    name,
                    parameter_type: fields.into_iter().find_map(|(key, data)| match data {
                        TagFieldData::CharEnum { name, .. }
                        | TagFieldData::ShortEnum { name, .. }
                        | TagFieldData::LongEnum { name, .. }
                            if key == "parameter type" =>
                        {
                            name
                        }
                        _ => None,
                    }),
                })
                .collect()
        })
        .unwrap_or_else(from_table);
    templates
        .material_parameters
        .borrow_mut()
        .insert(tag_path.to_owned(), found.clone());
    found
}

/// Give a converted fx tag's material the inputs its own render method carries.
///
/// Halo 4 keeps two parameter blocks side by side: the legacy render method's,
/// under `actual shader?`, and the material's, under `actual material?`. Both are
/// populated in shipped content — 3,429 of H4EK's 3,916 particles fill the
/// material block — and only the material one feeds the material shader the tag
/// actually draws with. A conversion carries the render method faithfully and, up
/// to now, left the material block empty, so a ported particle named a material
/// shader and gave it nothing: the texture sat in the deprecated half and the
/// visible half fell back to the shader's own defaults.
///
/// Only parameters the material shader *declares* are seeded, and the element is
/// built from that declaration so its type and sampler settings are the shader's
/// own — with just the values overlaid from the render method. For a Reach
/// particle on `particle_base` that is `base_map` -> `basemap`, the particle's
/// texture, and `depth_fade_range` -> `depthfaderange`.
///
/// Seeding, not translating, and the report says so. Halo 4's artists re-authored
/// these when they ported content: of the shipped pairs that share a squashed
/// name and carry a bitmap, 2,491 agree and 796 deliberately do not. An automatic
/// port cannot know which it is looking at, and the source's own texture is a far
/// better starting point than none.
pub(super) fn seed_material_parameters(
    target: &mut TagFile,
    source: &TagFile,
    context: &mut ConversionContext<'_>,
) {
    // Seeding fills a material an older engine had no way to describe. A source
    // that has materials itself left an empty block empty on purpose.
    if source_has_materials(context) {
        return;
    }
    // A kit is welcome but not required: without one the reviewed table answers
    // for the materials this converter assigns itself, which is the whole of what
    // a from-scratch conversion needs.
    let templates = context.native_templates;

    // Keyed by block path as the *target* spells it — `/decals[0]`,
    // `/tracers[1]`, or the empty string for a particle's root. Struct names are
    // left out deliberately: the two engines disagree about them and about how
    // many struct layers there are, while a block and its index mean the same
    // thing on both sides once a reviewed rename (a Reach `contrails` block is
    // Halo 4's `tracers`) is applied to the source's block names.
    let mut by_path: HashMap<String, Vec<ParameterFields>> = HashMap::new();
    let catalog = context.mapping_catalog;
    let (group, source_game, target_game) = (context.group_name, context.source_game, context.target_game);
    let target_block_name = |name: &str| {
        catalog
            .renamed_field(group, source_game, target_game, name)
            .map_or_else(|| name.to_owned(), clean_field_key)
    };
    collect_render_parameters(source.root(), "", &target_block_name, &mut by_path);

    /// What every material in the walk is seeded against.
    #[derive(Clone, Copy)]
    struct Seeding<'a> {
        templates: Option<&'a NativeTemplateIndex>,
        target_game: &'a str,
        definitions_root: &'a Path,
        group: &'a str,
    }

    fn walk(
        mut value: TagStructMut<'_>,
        path: &str,
        by_path: &mut HashMap<String, Vec<ParameterFields>>,
        seeding: Seeding<'_>,
        seeded: &mut Vec<String>,
    ) {
        let Seeding { templates, target_game, definitions_root, group } = seeding;
        // Found by shape rather than by field name, because the slot is at the
        // root of a particle and inside a block element of a tracer, and named
        // for its own group either way.
        let material_ordinal = value
            .as_ref()
            .fields()
            .position(|field| field.as_struct().is_some_and(is_material_struct));
        if let Some(material_ordinal) = material_ordinal {
            let carried: Vec<ParameterFields> = by_path.remove(path).unwrap_or_default();
            let existing = value
                .as_ref()
                .fields()
                .nth(material_ordinal)
                .and_then(|field| field.as_struct())
                .map(|material| parameter_elements(material, "material parameters"))
                .unwrap_or_default();
            let shader_path = value
                .as_ref()
                .fields()
                .nth(material_ordinal)
                .and_then(|field| field.as_struct())
                .and_then(|material| field_by_key(material, "material shader"))
                .and_then(|field| match field.value() {
                    Some(TagFieldData::TagReference(reference)) => {
                        reference.group_tag_and_name.map(|(_, path)| path)
                    }
                    _ => None,
                })
                .unwrap_or_default();

            // A material the author already parameterised is left exactly as it
            // is: this fills a blank, it does not second-guess a filled one.
            if !carried.is_empty() && existing.is_empty() && !shader_path.is_empty() {
                let declared =
                    material_shader_parameters(templates, &shader_path, target_game, definitions_root);
                let mut carried = carried;
                let wanted: Vec<(DeclaredParameter, Vec<(String, TagFieldData)>)> = declared
                    .into_iter()
                    .filter_map(|declaration| {
                        let squashed = squashed_parameter_name(&declaration.name);
                        let position = carried.iter().position(|(name, _)| {
                            squashed_parameter_name(name) == squashed
                                || MATERIAL_PARAMETER_ALIASES.iter().any(|(scope, from, to)| {
                                    scope.eq_ignore_ascii_case(group)
                                        && squashed_parameter_name(from)
                                            == squashed_parameter_name(name)
                                        && squashed_parameter_name(to) == squashed
                                })
                        })?;
                        // Taken, not borrowed: the values move into the new
                        // element, and no parameter should be seeded twice.
                        let (_, fields) = carried.remove(position);
                        Some((declaration, fields))
                    })
                    .collect();
                if !wanted.is_empty()
                    && let Some(mut field) = value.field_at_mut(material_ordinal)
                    && let Some(mut material) = field.as_struct_mut()
                {
                    let block_ordinal = field_ordinal_by_key(material.as_ref(), "material parameters");
                    if let Some(block_ordinal) = block_ordinal
                        && let Some(mut block_field) = material.field_at_mut(block_ordinal)
                        && let Some(mut block) = block_field.as_block_mut()
                    {
                        for (declaration, fields) in wanted {
                            let index = block.add_element();
                            let Some(mut element) = block.element_mut(index) else {
                                continue;
                            };
                            let mut source_name = String::new();
                            // Worked out before the values are moved out, so the
                            // type can be inferred from what the source carried
                            // when no kit told us what it should be.
                            let inferred = inferred_parameter_type(&fields);
                            for (key, data) in fields {
                                if key == "parameter name" {
                                    if let TagFieldData::StringId(value)
                                    | TagFieldData::OldStringId(value) = &data
                                    {
                                        source_name.clone_from(&value.string);
                                    }
                                    // The material shader's own spelling wins.
                                    continue;
                                }
                                if key == "parameter type" {
                                    continue;
                                }
                                set_named_field(&mut element, &key, data);
                            }
                            // Identity from the declaration, so the element
                            // names an input the shader actually has and types
                            // it the way the shader does.
                            set_named_field(
                                &mut element,
                                "parameter name",
                                TagFieldData::StringId(StringIdData {
                                    string: declaration.name.clone(),
                                }),
                            );
                            if let Some(option) = declaration.parameter_type.as_deref().or(inferred.as_deref()) {
                                set_named_enum_option(&mut element, "parameter type", option);
                            }
                            seeded.push(format!("{} <- {source_name}", declaration.name));
                        }
                    }
                }
            }
        }

        let field_count = value.as_ref().fields().count();
        for ordinal in 0..field_count {
            let (kind, name) = match value.as_ref().fields().nth(ordinal) {
                Some(field) => (field.field_type(), clean_field_key(field.name())),
                None => continue,
            };
            match kind {
                TagFieldType::Struct => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(nested) = field.as_struct_mut()
                    {
                        // A struct does not move the path; only a block does.
                        walk(nested, path, by_path, seeding, seeded);
                    }
                }
                TagFieldType::Block => {
                    if let Some(mut field) = value.field_at_mut(ordinal)
                        && let Some(mut block) = field.as_block_mut()
                    {
                        for index in 0..block.len() {
                            if let Some(element) = block.element_mut(index) {
                                let child = format!("{path}/{name}[{index}]");
                                walk(element, &child, by_path, seeding, seeded);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut seeded = Vec::new();
    let seeding = Seeding {
        templates,
        target_game: context.target_game,
        definitions_root: context.definitions_root,
        group: context.group_name,
    };
    walk(target.root_mut(), "", &mut by_path, seeding, &mut seeded);
    if seeded.is_empty() {
        return;
    }
    seeded.sort();
    seeded.dedup();
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: context.group_name.to_owned(),
        message: format!(
            "Seeded the material with {} input(s) from the render method it came with ({}). \
             Only inputs the material shader declares were filled, from the values the source \
             already had — Halo 4's own ports often re-authored these, so check them against \
             the look you want.",
            seeded.len(),
            seeded.join(", ")
        ),
    });
}

/// Every render-method `parameters` block in a tag, keyed by block path.
///
/// Read from the *source*, because the target need not have anywhere to keep a
/// render method at all. Halo 4's declared `decal_system` revision holds only the
/// material in a decal entry — no `actual shader?` beside it — so a Reach decal's
/// `base_map` has no slot to land in, and looking for it next to the material in
/// the converted tag finds nothing. The source always has it.
///
/// `block_name` turns a source block's cleaned name into the target's, so the
/// keys match the paths the target walk builds.
pub(super) fn collect_render_parameters(
    value: TagStruct<'_>,
    path: &str,
    block_name: &dyn Fn(&str) -> String,
    out: &mut HashMap<String, Vec<ParameterFields>>,
) {
    for field in value.fields() {
        if let Some(child) = field.as_struct() {
            let parameters = parameter_elements(child, "parameters");
            if !parameters.is_empty() {
                out.entry(path.to_owned()).or_insert(parameters);
            }
            collect_render_parameters(child, path, block_name, out);
        }
    }
    for field in value.fields() {
        if field.field_type() != TagFieldType::Block {
            continue;
        }
        let Some(block) = field.as_block() else {
            continue;
        };
        let name = block_name(&clean_field_key(field.name()));
        for index in 0..block.len() {
            if let Some(element) = block.element(index) {
                collect_render_parameters(element, &format!("{path}/{name}[{index}]"), block_name, out);
            }
        }
    }
}

/// Set the field called `key`, if the element has one that will take the value.
///
/// A mismatch is not an error worth reporting: the two parameter blocks share
/// most of their fields but not all, and a field the material's element does not
/// have is one the material shader has no use for.
pub(super) fn set_named_field(element: &mut TagStructMut<'_>, key: &str, data: TagFieldData) {
    let Some(ordinal) = field_ordinal_by_key(element.as_ref(), key) else {
        return;
    };
    if let Some(mut field) = element.field_at_mut(ordinal) {
        let _ = field.set(data);
    }
}
