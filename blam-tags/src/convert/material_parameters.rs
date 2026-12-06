//! Material parameters: the inputs a material shader declares and seeding them from the source.

use super::*;

/// A parameter, as the name it answers to plus every value it carries.
pub(super) type ParameterFields = (String, Vec<(String, TagFieldData)>);

/// A source render-method parameter: its values, and the animated functions
/// that drive it.
pub(super) struct RenderParameter {
    fields: ParameterFields,
    functions: Vec<AnimatedFunction>,
    /// Where the element sat in the source, spelled as the field walk spells
    /// paths, so a parameter seeding could not place can be matched with what
    /// the walk reported lost.
    source_path: String,
}

/// One element of a render-method parameter's `animated parameters`, read from
/// the source.
///
/// A Halo 4 material parameter keeps the same thing in its `function
/// parameters` block: `type`, `input name`, `range name`, `time period` and a
/// `function` mapping (the same `mapping_function` struct, same GUID, in both
/// definitions). Halo 4 adds only engine-managed output-modifier fields.
pub(super) struct AnimatedFunction {
    /// Every value field of the element (the enum keeps its option name, so
    /// it is resolved against the target's own list).
    values: Vec<(String, TagFieldData)>,
    /// The bytes of the element's `function/data` curve.
    curve: Option<Vec<u8>>,
    /// Where the element sat in the source, spelled as the field walk spells
    /// paths, so a carried function can be taken back off the loss lists.
    source_path: String,
}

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
    set_enum_option_matching(element, key, option, |_| false);
}

/// [`set_named_enum_option`], also taking a target option `catalog_matches`
/// accepts for `option` when no name matches as written (a reviewed rename).
pub(super) fn set_enum_option_matching(
    element: &mut TagStructMut<'_>,
    key: &str,
    option: &str,
    catalog_matches: impl Fn(&str) -> bool,
) {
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
    let Some((index, _)) = enum_option_index(&names, option, catalog_matches) else {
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
        .filter_map(parameter_fields)
        .collect()
}

/// One parameter element's name and value fields; `None` when it has no name.
fn parameter_fields(element: TagStruct<'_>) -> Option<ParameterFields> {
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
}

/// A render method's `parameters`, each with its animated functions.
/// `source_path` is the path of `value` in the source tag, empty at the root.
fn render_parameters(value: TagStruct<'_>, source_path: &str) -> Vec<RenderParameter> {
    let Some(field) = field_by_key(value, "parameters") else {
        return Vec::new();
    };
    let block_path = join_field_path(source_path, &clean_field_key(field.name()));
    let Some(block) = field.as_block() else {
        return Vec::new();
    };
    (0..block.len())
        .filter_map(|index| block.element(index).map(|element| (index, element)))
        .filter_map(|(index, element)| {
            let fields = parameter_fields(element)?;
            let source_path = format!("{block_path}[{index}]");
            let functions = animated_functions(element, &source_path);
            Some(RenderParameter { fields, functions, source_path })
        })
        .collect()
}

/// The `animated parameters` of one render-method parameter element at
/// `element_path`.
fn animated_functions(element: TagStruct<'_>, element_path: &str) -> Vec<AnimatedFunction> {
    let Some(field) = field_by_key(element, "animated parameters") else {
        return Vec::new();
    };
    let block_path = join_field_path(element_path, &clean_field_key(field.name()));
    let Some(block) = field.as_block() else {
        return Vec::new();
    };
    (0..block.len())
        .filter_map(|index| block.element(index).map(|function| (index, function)))
        .map(|(index, function)| {
            let values = function
                .fields()
                .filter_map(|field| field.value().map(|data| (clean_field_key(field.name()), data)))
                .collect();
            let curve = field_by_key(function, "function")
                .and_then(|field| field.as_struct())
                .and_then(|mapping| field_by_key(mapping, "data"))
                .and_then(|field| match field.value() {
                    Some(TagFieldData::Data(bytes)) => Some(bytes),
                    _ => None,
                });
            AnimatedFunction { values, curve, source_path: format!("{block_path}[{index}]") }
        })
        .collect()
}

/// `name` beneath `path`, as the field walk joins them.
fn join_field_path(path: &str, name: &str) -> String {
    if path.is_empty() { name.to_owned() } else { format!("{path}/{name}") }
}

/// Give a new material parameter element its source parameter's animated
/// functions, as elements of its `function parameters` block.
///
/// The `type` enum is resolved by option name against the target's own list,
/// through the catalog's reviewed renames (Halo 4 calls the texture-transform
/// axes `scale u` and `offset u` where Reach says `scale x` and `translation
/// x`). Returns the source paths of the functions it wrote.
fn seed_animated_functions(
    element: &mut TagStructMut<'_>,
    functions: Vec<AnimatedFunction>,
    seeding: &Seeding<'_>,
) -> Vec<String> {
    let mut carried = Vec::new();
    if functions.is_empty() {
        return carried;
    }
    let Some(ordinal) = field_ordinal_by_key(element.as_ref(), "function parameters") else {
        return carried;
    };
    let Some(mut field) = element.field_at_mut(ordinal) else {
        return carried;
    };
    let Some(mut block) = field.as_block_mut() else {
        return carried;
    };
    for function in functions {
        let index = block.add_element();
        let Some(mut target) = block.element_mut(index) else {
            continue;
        };
        for (key, data) in function.values {
            if key == "type" {
                let (TagFieldData::CharEnum { name: Some(name), .. }
                | TagFieldData::ShortEnum { name: Some(name), .. }
                | TagFieldData::LongEnum { name: Some(name), .. }) = &data
                else {
                    continue;
                };
                set_enum_option_matching(&mut target, "type", name, |candidate| {
                    seeding.catalog.option_names_match(
                        seeding.group,
                        "type",
                        seeding.source_game,
                        seeding.target_game,
                        name,
                        candidate,
                    )
                });
                continue;
            }
            set_named_field(&mut target, &key, data);
        }
        if let Some(curve) = function.curve
            && let Some(ordinal) = field_ordinal_by_key(target.as_ref(), "function")
            && let Some(mut mapping_field) = target.field_at_mut(ordinal)
            && let Some(mut mapping) = mapping_field.as_struct_mut()
        {
            set_named_field(&mut mapping, "data", TagFieldData::Data(curve));
        }
        carried.push(function.source_path);
    }
    carried
}

/// What a seeding walk did: the inputs it filled, the animated functions it
/// carried (by source path), and the parameters it could not place.
#[derive(Default)]
struct SeedingOutcome {
    seeded: Vec<String>,
    carried_functions: Vec<String>,
    /// `(source element path, parameter name)` of every render-method
    /// parameter no material took.
    unseeded: Vec<(String, String)>,
}

/// What every material in a seeding walk is seeded against.
#[derive(Clone, Copy)]
struct Seeding<'a> {
    templates: Option<&'a NativeTemplateIndex>,
    catalog: &'a ConversionMappingCatalog,
    source_game: &'a str,
    target_game: &'a str,
    definitions_root: &'a Path,
    group: &'a str,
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
/// A parameter the material shader does not declare is not seeded. When the
/// target has nowhere else to keep it (a Halo 4 decal holds only its
/// material), it goes on `parameters_left_behind` and the safety check refuses
/// the tag, static value or animated, unless a reviewed drop covers it.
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
    let mut by_path: HashMap<String, Vec<RenderParameter>> = HashMap::new();
    let catalog = context.mapping_catalog;
    let (group, source_game, target_game) = (context.group_name, context.source_game.as_str(), context.target_game.as_str());
    let target_block_name = |name: &str| {
        catalog
            .renamed_field(group, source_game, target_game, name)
            .map_or_else(|| name.to_owned(), clean_field_key)
    };
    collect_render_parameters(source.root(), "", "", &target_block_name, &mut by_path);

    fn walk(
        mut value: TagStructMut<'_>,
        path: &str,
        by_path: &mut HashMap<String, Vec<RenderParameter>>,
        seeding: Seeding<'_>,
        outcome: &mut SeedingOutcome,
    ) {
        let Seeding { templates, target_game, definitions_root, group, .. } = seeding;
        // Found by shape rather than by field name, because the slot is at the
        // root of a particle and inside a block element of a tracer, and named
        // for its own group either way.
        let material_ordinal = value
            .as_ref()
            .fields()
            .position(|field| field.as_struct().is_some_and(is_material_struct));
        if let Some(material_ordinal) = material_ordinal {
            let mut carried: Vec<RenderParameter> = by_path.remove(path).unwrap_or_default();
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
                let wanted: Vec<(DeclaredParameter, RenderParameter)> = declared
                    .into_iter()
                    .filter_map(|declaration| {
                        let squashed = squashed_parameter_name(&declaration.name);
                        let position = carried.iter().position(|RenderParameter { fields: (name, _), .. }| {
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
                        Some((declaration, carried.remove(position)))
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
                        for (declaration, RenderParameter { fields: (_, fields), functions, .. }) in wanted {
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
                            let animated = seed_animated_functions(&mut element, functions, &seeding);
                            outcome.seeded.push(match animated.len() {
                                0 => format!("{} <- {source_name}", declaration.name),
                                count => format!("{} <- {source_name}, with {count} animated function(s)", declaration.name),
                            });
                            outcome.carried_functions.extend(animated);
                        }
                    }
                }
            }
            // Whatever the material shader did not declare (or every
            // parameter, when there was no material to fill).
            outcome.unseeded.extend(carried.into_iter().map(unseeded_parameter));
        }

        value.for_each_field_mut(|mut field| {
            let (kind, name) = {
                let view = field.as_ref();
                (view.field_type(), clean_field_key(view.name()))
            };
            match kind {
                TagFieldType::Struct => {
                    if let Some(nested) = field.as_struct_mut() {
                        // A struct does not move the path; only a block does.
                        walk(nested, path, by_path, seeding, outcome);
                    }
                }
                TagFieldType::Block => {
                    if let Some(mut block) = field.as_block_mut() {
                        for index in 0..block.len() {
                            if let Some(element) = block.element_mut(index) {
                                let child = format!("{path}/{name}[{index}]");
                                walk(element, &child, by_path, seeding, outcome);
                            }
                        }
                    }
                }
                _ => {}
            }
        });
    }

    let mut outcome = SeedingOutcome::default();
    let seeding = Seeding {
        templates,
        catalog,
        source_game,
        target_game,
        definitions_root: context.definitions_root,
        group,
    };
    walk(target.root_mut(), "", &mut by_path, seeding, &mut outcome);
    // Parameters at a path the target has no material for were never taken.
    outcome.unseeded.extend(by_path.into_values().flatten().map(unseeded_parameter));
    // A parameter no material took is lost only when the target had nowhere
    // else to keep it: the field walk reported its name (or a block holding
    // it) unsupported. A Halo 4 particle keeps its render method beside the
    // material, so its undeclared parameters still arrive there; a decal
    // keeps only the material, so they would vanish. The safety check
    // refuses those, unless a reviewed drop covers them.
    let homeless = |parameter: &str| {
        let name = format!("{parameter}/parameter name");
        context.report.issues.iter().any(|issue| {
            issue.kind == ConversionIssueKind::Unsupported
                && (issue.path == name
                    || issue.path == parameter
                    || parameter
                        .strip_prefix(issue.path.as_str())
                        .is_some_and(|rest| rest.starts_with('/') || rest.starts_with('[')))
        })
    };
    let left_behind: Vec<(String, String)> =
        outcome.unseeded.into_iter().filter(|(path, _)| homeless(path)).collect();
    context.parameters_left_behind.extend(left_behind);
    let SeedingOutcome { mut seeded, carried_functions, .. } = outcome;
    if seeded.is_empty() {
        return;
    }
    // A function carried into the material is not lost: its curve comes off
    // the payload check's list, and its fields off the unsupported report,
    // which the field walk filled in before the material existed.
    let carried = |path: &str| {
        carried_functions
            .iter()
            .any(|function| path == function || path.strip_prefix(function.as_str()).is_some_and(|rest| rest.starts_with('/')))
    };
    context.payloads_left_behind.retain(|path| !carried(path));
    context
        .report
        .issues
        .retain(|issue| !(issue.kind == ConversionIssueKind::Unsupported && carried(&issue.path)));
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

/// A parameter seeding did not place, as `(source element path, name)`.
fn unseeded_parameter(parameter: RenderParameter) -> (String, String) {
    (parameter.source_path, parameter.fields.0)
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
/// keys match the paths the target walk builds. `source_path` is the same
/// place spelled as the source's field walk spells it (struct names included,
/// blocks not renamed), which is what the loss lists record.
pub(super) fn collect_render_parameters(
    value: TagStruct<'_>,
    path: &str,
    source_path: &str,
    block_name: &dyn Fn(&str) -> String,
    out: &mut HashMap<String, Vec<RenderParameter>>,
) {
    for field in value.fields() {
        if let Some(child) = field.as_struct() {
            let child_source_path = join_field_path(source_path, &clean_field_key(field.name()));
            let parameters = render_parameters(child, &child_source_path);
            if !parameters.is_empty() {
                out.entry(path.to_owned()).or_insert(parameters);
            }
            collect_render_parameters(child, path, &child_source_path, block_name, out);
        }
    }
    for field in value.fields() {
        if field.field_type() != TagFieldType::Block {
            continue;
        }
        let Some(block) = field.as_block() else {
            continue;
        };
        let source_name = clean_field_key(field.name());
        let name = block_name(&source_name);
        let source_block = join_field_path(source_path, &source_name);
        for index in 0..block.len() {
            if let Some(element) = block.element(index) {
                collect_render_parameters(
                    element,
                    &format!("{path}/{name}[{index}]"),
                    &format!("{source_block}[{index}]"),
                    block_name,
                    out,
                );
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
