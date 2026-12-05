//! Materials: render-method option slots and default materials; their parameters are in `material_parameters`.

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
