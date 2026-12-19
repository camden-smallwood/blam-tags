//! The struct walk: pairing a source struct with its target, reparenting, lifting unmatched structs, and the cached match plan.

use super::*;

/// Convert `source` into the struct at `path` inside `target`.
///
/// `source_prefix` is where `source` sits in the *source* tag, and it becomes the
/// path every issue inside is reported at. That matters because the
/// reference-fidelity check explains a dropped reference by looking for an issue at
/// (or above) the field's absolute source path: with a reparent whose source is
/// nested — `shader`'s `render_method` is the first — reporting `definition`
/// instead of `render_method/definition` left every dropped reference looking
/// "unexplained", i.e. like a field-matching bug, and turned a reviewed loss into a
/// fatal error.
pub(super) fn convert_to_struct_path(
    source: TagStruct<'_>,
    mut target: TagStructMut<'_>,
    path: &str,
    source_prefix: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    let mut components = path.split('/').filter(|component| !component.is_empty());
    let Some(component) = components.next() else {
        convert_struct(source, target, source_prefix, true, context);
        return true;
    };
    let remainder = components.collect::<Vec<_>>().join("/");
    let ordinal = field_ordinal_by_key(target.as_ref(), component);
    let Some(ordinal) = ordinal else {
        return false;
    };
    let Some(mut field) = target.field_at_mut(ordinal) else {
        return false;
    };
    let Some(nested) = field.as_struct_mut() else {
        return false;
    };
    convert_to_struct_path(source, nested, &remainder, source_prefix, context)
}

pub(super) fn convert_struct(
    source: TagStruct<'_>,
    mut target: TagStructMut<'_>,
    path: &str,
    root: bool,
    context: &mut ConversionContext<'_>,
) {
    let source_guid = source.definition().guid();
    let target_guid = target.as_ref().definition().guid();
    // Two all-zero GUIDs are not evidence of anything: every classic struct has
    // one. Require a real GUID before treating the pair as the same type, which
    // is what unlocks empty-name matching and verbatim `Data`/`Custom` copies.
    let same_guid = source_guid == target_guid && source_guid != [0u8; 16];
    // A second identity key, for the profiles that have no GUIDs at all.
    //
    // Every Halo 1 and Halo 2 struct carries an all-zero GUID, so `same_guid` is
    // permanently false for a classic pair and the verbatim `Data`/`Custom` copy
    // path is unreachable — which is why a Halo 1 bitmap's `processed pixel data`
    // was refused on the way to Halo 2 even though both games store the same
    // bytes in the same field. Wire-identical struct trees prove the pair
    // describes the same thing without needing a GUID to say so.
    //
    // Used *only* to unlock the opaque-copy path. Empty-name matching still
    // requires a real GUID, because congruence is a weaker claim: it says the
    // shapes agree, not that the structs share a lineage.
    let structurally_identical = !same_guid && {
        let key = (
            struct_pair_shape_key(source, target.as_ref(), source_guid, target_guid),
            source.definition().index() as u32,
            target.as_ref().definition().index() as u32,
        );
        match context.wire_identical.get(&key) {
            Some(known) => *known,
            None => {
                let identical = crate::struct_trees_are_wire_identical(
                    source.definition(),
                    target.as_ref().definition(),
                )
                .is_ok();
                context.wire_identical.insert(key, identical);
                identical
            }
        }
    };
    // The plan is schema only, so it is the same before and after the
    // reparents below change the target's values.
    let plan = match_plan(source, target.as_ref(), source_guid, target_guid, same_guid, context);
    let mut reparents = ReparentCx {
        source,
        target: &mut target,
        plan: &plan,
        path,
        context,
        consumed: HashSet::new(),
        filled: HashSet::new(),
    };
    run_reparents(root, &mut reparents);
    let ReparentCx { consumed: reparented_fields, filled: reparent_filled, .. } = reparents;
    let families = &plan.families;
    let in_family: HashSet<usize> = families
        .iter()
        .flat_map(|family| family.sources.iter().map(|member| member.source))
        .collect();

    for (index, (source_field, planned)) in source.fields().zip(plan.fields.iter()).enumerate() {
        let key = &planned.key;
        let field_path = join_path(
            path,
            if key.is_empty() {
                source_field.type_name()
            } else {
                key
            },
        );
        let Some(matched) = planned.target else {
            // An unpaired member of a numbered family still finds its bits
            // in the family's other fields, below.
            if !reparented_fields.contains(key) && !in_family.contains(&index) {
                record_unmatched_field_values(source_field, &field_path, context);
            }
            continue;
        };
        if matched.aliased {
            context.report.tally(Tally::MappedAlias);
        }
        if root {
            context.root_matches += 1;
        }
        // Converted with the rest of its numbered family, below.
        if in_family.contains(&index) {
            continue;
        }
        let Some(target_field) = target.field_at_mut(matched.ordinal) else {
            continue;
        };
        convert_field(
            source_field,
            target_field,
            &field_path,
            same_guid || structurally_identical,
            context,
        );
    }
    // A family can fill a target field the plan left unpaired (Halo 3's
    // `Behaviors7` for ODST's six), which the plan counted as defaulted.
    let mut family_filled = 0;
    for family in families {
        family_filled += convert_flag_family(source, &mut target, family, path, context);
    }

    let left_by_reparents = plan.defaulted.iter().filter(|ordinal| !reparent_filled.contains(ordinal)).count();
    context.report.tally_n(Tally::DefaultedTarget, left_by_reparents.saturating_sub(family_filled));
}

/// A group-specific helper that fills part of the target from source fields
/// the ordinary matcher cannot pair: a struct moved into a block, a block
/// folded into a struct, a struct flattened into its parent.
///
/// Each runs from [`convert_struct`] before the main field loop, in [`REPARENTS`]
/// order, and records in [`ReparentCx::consumed`] the source keys it placed or
/// reported itself, so the loop does not also report them unmatched.
pub(super) struct Reparent {
    /// The group it is for, or `None` for every group.
    group: Option<&'static str>,
    /// Runs only on the tag's root struct.
    root_only: bool,
    run: fn(&mut ReparentCx<'_, '_, '_, '_>) -> Result<(), String>,
}

/// What a [`Reparent`] works on, and what it reports back.
pub(super) struct ReparentCx<'r, 's, 't, 'c> {
    source: TagStruct<'s>,
    target: &'r mut TagStructMut<'t>,
    /// The ordinary matcher's plan for this struct pair.
    plan: &'r MatchPlan,
    /// The struct's source path; issues are reported under it.
    path: &'r str,
    context: &'r mut ConversionContext<'c>,
    /// Source keys a reparent placed or reported itself.
    consumed: HashSet<String>,
    /// Ordinals of the target fields a reparent filled, so the ones the plan
    /// left unpaired are not also counted as left at defaults.
    filled: HashSet<usize>,
}

impl ReparentCx<'_, '_, '_, '_> {
    /// Take a reshape's result: the source keys it placed or reported, and,
    /// when it did anything, the target fields (by clean key) it fills. A key
    /// ending in `*` matches every target key it starts.
    fn reshaped(&mut self, consumed: HashSet<String>, fills: &[&str]) {
        if !consumed.is_empty() {
            let target = self.target.as_ref();
            for (ordinal, field) in target.fields().enumerate() {
                let key = clean_field_key(field.name());
                let named = fills.iter().any(|fill| match fill.strip_suffix('*') {
                    Some(prefix) => key.starts_with(prefix),
                    None => key == *fill,
                });
                if named {
                    self.filled.insert(ordinal);
                }
            }
        }
        self.consumed.extend(consumed);
    }
}

pub(super) const REPARENTS: &[Reparent] = &[
    // Local animation payload.
    Reparent {
        group: Some("model_animation_graph"),
        root_only: false,
        run: |cx| {
            if cx.path.contains("animations")
                && cx
                    .source
                    .fields()
                    .all(|field| !clean_field_key(field.name()).starts_with("shared animation data"))
            {
                let consumed = convert_local_animation_payload(cx.source, cx.target, cx.path, cx.context);
                cx.reshaped(consumed, &["shared animation data*"]);
            }
            Ok(())
        },
    },
    // Weapon melee layout.
    Reparent {
        group: Some("weapon"),
        root_only: true,
        run: |cx| {
            let consumed = convert_weapon_melee_layout(cx.source, cx.target, cx.context);
            // The struct one engine has where the other has a block, either way.
            cx.reshaped(consumed, &["melee damage parameters"]);
            Ok(())
        },
    },
    // Effect looping sound layout.
    Reparent {
        group: Some("effect"),
        root_only: true,
        run: |cx| {
            let consumed = convert_effect_looping_sound_layout(cx.source, cx.target, cx.context);
            // The block (Reach on), or the legacy root's three fields.
            cx.reshaped(consumed, &["looping sounds", "looping sound", "location", "bind scale to event"]);
            Ok(())
        },
    },
    // Legacy explicit function.
    Reparent {
        group: None,
        root_only: false,
        run: |cx| {
            // Reports the curve; fills nothing.
            let consumed = report_legacy_explicit_function(cx.source, cx.target, cx.path, cx.context);
            cx.reshaped(consumed, &[]);
            Ok(())
        },
    },
    // Vehicle physics types.
    Reparent {
        group: Some("vehicle"),
        root_only: true,
        run: |cx| {
            let consumed = convert_vehicle_physics_types(cx.source, cx.target, cx.context);
            cx.reshaped(consumed, &["physics types"]);
            Ok(())
        },
    },
    // H3 player responses to Reach companions.
    Reparent {
        group: Some("damage_effect"),
        root_only: true,
        run: |cx| {
            let consumed =
                convert_h3_player_responses_to_reach_companions(cx.source, cx.target, cx.context)?;
            // The reference to the generated damage response.
            cx.reshaped(consumed, &["damage response"]);
            Ok(())
        },
    },
    Reparent {
        group: Some("scenario_structure_bsp"),
        root_only: false,
        run: |cx| {
            if let Some(consumed) = structure_geometry::convert_material_shader(cx.source, cx.target, cx.path, cx.context) {
                cx.reshaped(HashSet::from([consumed.into()]), &["render method"]);
            }
            Ok(())
        },
    },
    // Last: it opens only source structs the plan left unmatched, and fills
    // only target fields the plan left unmatched.
    // Lift unmatched source structs.
    Reparent {
        group: None,
        root_only: false,
        run: |cx| {
            let lifted = lift_unmatched_source_structs(cx.source, cx.target, cx.plan, cx.path, cx.context);
            cx.consumed.extend(lifted.consumed);
            cx.filled.extend(lifted.filled);
            Ok(())
        },
    },
];

/// Run every [`Reparent`] that applies to this struct. A refusal is the
/// conversion's fatal error; the rest still run, as the walk does.
pub(super) fn run_reparents(root: bool, cx: &mut ReparentCx<'_, '_, '_, '_>) {
    for reparent in REPARENTS {
        if (reparent.root_only && !root)
            || reparent
                .group
                .is_some_and(|group| !cx.context.group_name.eq_ignore_ascii_case(group))
        {
            continue;
        }
        if let Err(error) = (reparent.run)(cx) {
            cx.context.fatal_error = Some(error);
        }
    }
}

/// What [`lift_unmatched_source_structs`] did.
pub(super) struct LiftedFields {
    /// Source struct keys whose children were placed or reported one by one, so
    /// the main loop must not also report the struct whole.
    consumed: HashSet<String>,
    /// Ordinals of the target fields filled, which the plan had left unpaired.
    filled: HashSet<usize>,
}

/// Place the children of a source struct the target has no struct for into the
/// same-named fields at the target's own level: the mirror of
/// [`fill_nested_target_from_flat_source`]. Only for a struct a
/// `flattened_structs` rule declares.
///
/// The ordinary matcher pairs fields within one struct level, so a source
/// sub-struct the target has flattened goes unmatched as a whole and every
/// value in it is dropped, leaving each target field holding whatever the
/// native layout template held.
///
/// Conservative on purpose. Only a declared source struct the plan left
/// unmatched is opened, only a target field the plan left unmatched is filled,
/// each at most once, and only by cleaned name and compatible shape; nothing is
/// placed positionally, and a child with no home is reported on its own. One
/// level deep.
pub(super) fn lift_unmatched_source_structs(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    plan: &MatchPlan,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> LiftedFields {
    let mut lifted = LiftedFields {
        consumed: HashSet::new(),
        filled: HashSet::new(),
    };
    let mut taken: HashSet<usize> = plan
        .fields
        .iter()
        .filter_map(|planned| planned.target.map(|target| target.ordinal))
        .collect();
    // Target fields by cleaned name, gathered only if some struct is unmatched.
    let mut target_fields: Option<Vec<(usize, String, TagFieldType)>> = None;
    for (source_field, planned) in source.fields().zip(plan.fields.iter()) {
        if planned.target.is_some()
            || planned.key.is_empty()
            || source_field.field_type() != TagFieldType::Struct
        {
            continue;
        }
        let struct_path = join_path(path, &planned.key);
        if !context.mapping_catalog.flattens_struct(
            context.group_name,
            context.source_game.as_str(),
            context.target_game.as_str(),
            &struct_path,
        ) {
            continue;
        }
        let Some(nested) = source_field.as_struct() else {
            continue;
        };
        let target_fields = target_fields.get_or_insert_with(|| {
            target
                .as_ref()
                .fields()
                .enumerate()
                .map(|(ordinal, field)| (ordinal, clean_field_key(field.name()), field.field_type()))
                .collect()
        });
        for child in nested.fields() {
            let key = clean_field_key(child.name());
            if key.is_empty() {
                continue;
            }
            let home = target_fields
                .iter()
                .find(|(ordinal, target_key, target_type)| {
                    !taken.contains(ordinal)
                        && *target_key == key
                        && compatible_field_shapes(child.field_type(), *target_type)
                })
                .map(|(ordinal, _, _)| *ordinal);
            match home.and_then(|ordinal| target.field_at_mut(ordinal).map(|field| (ordinal, field))) {
                Some((ordinal, target_field)) => {
                    // Issues are reported at the source's path, which is the
                    // one the reviewed-drop and fidelity checks look up.
                    convert_field(child, target_field, &join_path(&struct_path, &key), false, context);
                    taken.insert(ordinal);
                    lifted.filled.insert(ordinal);
                }
                None => record_unmatched_field_values(child, &join_path(&struct_path, &key), context),
            }
        }
        lifted.consumed.insert(planned.key.clone());
    }
    lifted
}

/// How one struct's fields map onto another's, for [`convert_struct`].
///
/// Everything the matcher reads is schema: the two structs' GUIDs and names,
/// each field's name and type, and the conversion's group and games. So the
/// answer is the same for every element of a block, and for every struct of
/// the same pair of shapes anywhere in the tag — and working it out again for
/// each one (every source field tried against every target field, cleaning and
/// aliasing names as it goes) was most of what converting a big tag cost.
pub(super) struct MatchPlan {
    /// One per source field, in `TagStruct::fields` order.
    pub(super) fields: Vec<PlannedField>,
    /// Ordinals of the target fields left unmatched that count as defaulted.
    defaulted: Vec<usize>,
    /// The numbered flags families of this struct pair ([`flag_families`]).
    /// Schema only, like the rest of the plan, so cached with it rather than
    /// rebuilt for every element.
    pub(super) families: Vec<FlagFamily>,
}

pub(super) struct PlannedField {
    /// The source field's [`clean_field_key`].
    pub(super) key: String,
    pub(super) target: Option<PlannedTarget>,
}

#[derive(Clone, Copy)]
pub(super) struct PlannedTarget {
    /// Ordinal of the target field, as `TagStructMut::field_at_mut` takes it.
    pub(super) ordinal: usize,
    /// Matched under a different key — an alias, not the same name.
    aliased: bool,
}

/// The [`MatchPlan`] for a source/target struct pair, built once per pair of
/// struct *shapes* and then reused. Keyed by content rather than by layout and
/// index: one conversion also writes companion tags, each with its own layout,
/// and a companion built on the stack and then moved away can leave a later
/// one at the same address.
pub(super) fn match_plan(
    source: TagStruct<'_>,
    target: TagStruct<'_>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
    same_guid: bool,
    context: &mut ConversionContext<'_>,
) -> std::rc::Rc<MatchPlan> {
    // A trace is written from inside the matcher, so it has to run.
    if context.trace_field.is_some() {
        return std::rc::Rc::new(build_match_plan(source, target, source_guid, target_guid, same_guid, context));
    }
    let key = struct_pair_shape_key(source, target, source_guid, target_guid);
    if let Some(plan) = context.match_plans.get(&key) {
        return plan.clone();
    }
    let plan = std::rc::Rc::new(build_match_plan(source, target, source_guid, target_guid, same_guid, context));
    context.match_plans.insert(key, plan.clone());
    plan
}

/// A hash of everything [`build_match_plan`] reads from the two structs.
pub(super) fn struct_pair_shape_key(
    source: TagStruct<'_>,
    target: TagStruct<'_>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (guid, structure) in [(source_guid, source), (target_guid, target)] {
        guid.hash(&mut hasher);
        structure.definition().name().hash(&mut hasher);
        for field in structure.fields() {
            field.name().hash(&mut hasher);
            std::mem::discriminant(&field.field_type()).hash(&mut hasher);
        }
        // Separates the two field lists, so fields can't slide between them.
        u8::MAX.hash(&mut hasher);
    }
    hasher.finish()
}

pub(super) fn build_match_plan(
    source: TagStruct<'_>,
    target: TagStruct<'_>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
    same_guid: bool,
    context: &mut ConversionContext<'_>,
) -> MatchPlan {
    let source_struct_name = source.definition().name().to_owned();
    let target_struct_name = target.definition().name().to_owned();
    let target_fields = target
        .fields()
        .enumerate()
        .map(|(ordinal, field)| TargetFieldInfo {
            ordinal,
            name: field.name().to_owned(),
            key: clean_field_key(field.name()),
            field_type: field.field_type(),
        })
        .collect::<Vec<_>>();
    let mut used = vec![false; target_fields.len()];
    let mut fields = Vec::new();

    for source_field in source.fields() {
        let key = clean_field_key(source_field.name());
        // `ConversionOptions::trace_field` names one cleaned source field, and
        // every target candidate for it is written to the report with each half
        // of the match condition evaluated separately. Reasoning about the
        // clauses in isolation proved every precondition true while the match
        // still did not fire, so the trace shows what the matcher itself sees
        // rather than what the schemas say it should.
        if context.trace_field == Some(key.as_str()) {
            let mut lines = vec![format!(
                "DEBUG {key:?}: source struct {source_struct_name:?} -> target struct \
                 {target_struct_name:?} (target guid {}), {} candidate(s)",
                target_guid
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>(),
                target_fields.len(),
            )];
            for (index, candidate) in target_fields.iter().enumerate() {
                lines.push(format!(
                    "   cand[{index}] used={} name={:?} key={:?} name_match={} alias_target={} \
                     alias_source={} shape={}",
                    used[index],
                    candidate.name,
                    candidate.key,
                    field_names_match(source_field.name(), &candidate.name),
                    context.target_field_aliases.matches(
                        target_guid,
                        &target_struct_name,
                        &candidate.key,
                        &key,
                    ),
                    context.source_field_aliases.matches(
                        source_guid,
                        &source_struct_name,
                        &key,
                        &candidate.key,
                    ),
                    compatible_field_shapes(source_field.field_type(), candidate.field_type),
                ));
            }
            for message in lines {
                context.report.issues.push(ConversionIssue {
                    kind: ConversionIssueKind::Warning,
                    path: "trace".to_owned(),
                    message,
                });
            }
        }
        let pair = StructPair {
            source_guid,
            target_guid,
            source_name: &source_struct_name,
            target_name: &target_struct_name,
            same_guid,
        };
        let matched = target_fields.iter().enumerate().find(|(index, candidate)| {
            !used[*index] && fields_pair(context, &pair, source_field, &key, candidate)
        });
        let planned_target = matched.map(|(target_index, target_info)| {
            used[target_index] = true;
            PlannedTarget { ordinal: target_info.ordinal, aliased: key != target_info.key }
        });
        fields.push(PlannedField { key, target: planned_target });
    }

    let defaulted = used
        .iter()
        .zip(&target_fields)
        .filter(|(used, field)| !**used && is_reportable_target_default(field.field_type))
        .map(|(_, field)| field.ordinal)
        .collect();
    let mut plan = MatchPlan { fields, defaulted, families: Vec::new() };
    plan.families = flag_families(source, target, &plan);
    plan
}
