//! The passes a conversion runs after the field walk, in one ordered table.
//!
//! The walk fills the target field by field. Everything after it reads or
//! rewrites the tag as a whole, and the order matters: a pass that adds a
//! reference has to run before the dependency list is rebuilt, and a curve swap
//! has to run before the passes that write fresh little-endian data. Those rules
//! used to live in comments beside a hand-kept list of calls. Here each is a
//! [`Stage`], [`PASSES`] is sorted by stage, and whether a pass applies to this
//! conversion is decided in one place, [`PassGate`].

use super::*;

/// Where a pass runs, in order. A pass that has to follow another goes in a
/// later stage; passes in one stage run in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Stage {
    /// Checks of what the walk produced, before anything rewrites it: every
    /// source reference arrived, or the report says why not.
    Fidelity,
    /// Rewrites of fields the walk filled.
    Rewrite,
    /// Passes that add references to the target.
    AddReferences,
    /// Settling compiled geometry and taking verified resources back off the
    /// lost list.
    Geometry,
    /// Byte-swapping the function curves the walk carried. Before
    /// [`Stage::Resources`], whose fresh little-endian data (a bitmap's pixels,
    /// an animation graph's streams) a curve swap would otherwise offer to the
    /// curve validator too.
    CurveSwap,
    /// Carrying a byte-order upgrade's resource payloads, and forgiving the
    /// payloads that live outside the tag.
    Resources,
    /// Byte-swapping geometry user data.
    UserDataSwap,
    /// Rebuilding the dependency list from the references the tag now holds.
    /// After every stage that can add a reference.
    Dependencies,
    /// The safety check that decides whether the tag may be written.
    Validate,
}

/// What decides whether a pass applies to this conversion: the one place
/// gating lives.
#[derive(Clone, Copy)]
pub(super) struct PassGate {
    /// A big-endian source into its own profile (see `analyze_conversion_inner`).
    pub byte_order_upgrade: bool,
    /// The source's blobs are in big-endian order and need turning round.
    pub big_endian_source: bool,
}

/// Everything a pass may read or change.
pub(super) struct PassCx<'r, 'a> {
    pub source: &'r TagFile,
    pub target: &'r mut TagFile,
    pub context: &'r mut ConversionContext<'a>,
    /// How many render-method options the kit template started with.
    pub template_option_counts: &'r HashMap<String, usize>,
    pub policy: LossPolicy,
}

pub(super) struct Pass {
    pub name: &'static str,
    pub stage: Stage,
    pub applies: fn(PassGate) -> bool,
    pub run: fn(&mut PassCx<'_, '_>) -> Result<(), String>,
}

fn always(_: PassGate) -> bool {
    true
}

fn big_endian_source(gate: PassGate) -> bool {
    gate.big_endian_source
}

fn byte_order_upgrade(gate: PassGate) -> bool {
    gate.byte_order_upgrade
}

/// Every post-walk pass, sorted by [`Stage`].
pub(super) const PASSES: &[Pass] = &[
    Pass {
        name: "validate_reference_fidelity",
        stage: Stage::Fidelity,
        applies: always,
        run: |cx| {
            let context = &mut *cx.context;
            validate_reference_fidelity(
                ReferenceSide { tag: cx.source, game: context.source_game.as_str(), groups: context.source_groups },
                ReferenceSide { tag: cx.target, game: context.target_game.as_str(), groups: context.target_groups },
                context.group_name,
                context.mapping_catalog,
                &context.references_merged,
                &mut context.report,
            )
        },
    },
    Pass {
        name: "strip_cross_engine_scripts",
        stage: Stage::Rewrite,
        applies: always,
        run: |cx| {
            strip_cross_engine_scripts(cx.target, cx.context);
            Ok(())
        },
    },
    // Install the definition/material links before index validation sees
    // the newly populated definition and mesh blocks.
    Pass {
        name: "convert_halo2_structure_geometry",
        stage: Stage::Rewrite,
        applies: always,
        run: structure_geometry::convert,
    },
    // After the walk has cut every block to the target's maximum.
    Pass {
        name: "clear_indices_past_truncated_blocks",
        stage: Stage::Rewrite,
        applies: always,
        run: |cx| {
            clear_indices_past_truncated_blocks(cx.target, cx.context);
            Ok(())
        },
    },
    // Before the dependency list and the safety check, which read the
    // rewritten tag.
    Pass {
        name: "rebuild_converted_string_list",
        stage: Stage::Rewrite,
        applies: always,
        run: |cx| rebuild_converted_string_list(cx.source, cx.target, cx.context),
    },
    Pass {
        name: "restore_render_method_option_slots",
        stage: Stage::Rewrite,
        applies: always,
        run: |cx| {
            restore_render_method_option_slots(cx.target, cx.template_option_counts, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "apply_default_material",
        stage: Stage::AddReferences,
        applies: always,
        run: |cx| {
            apply_default_material(cx.target, cx.context);
            Ok(())
        },
    },
    // After the default, because the material it names is what decides which
    // inputs there are to seed.
    Pass {
        name: "seed_material_parameters",
        stage: Stage::AddReferences,
        applies: always,
        run: |cx| {
            seed_material_parameters(cx.target, cx.source, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "report_materials_without_a_shader",
        stage: Stage::AddReferences,
        applies: always,
        run: |cx| {
            report_materials_without_a_shader(cx.target, cx.context);
            Ok(())
        },
    },
    // Before the safety check: only take a resource off the lost list once
    // the target's author-format geometry is populated.
    Pass {
        name: "forgive_hydrated_geometry",
        stage: Stage::Geometry,
        applies: always,
        run: |cx| {
            forgive_hydrated_geometry(cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "settle_uncompiled_geometry",
        stage: Stage::Geometry,
        applies: big_endian_source,
        run: |cx| {
            settle_uncompiled_geometry(cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "swap_function_curves",
        stage: Stage::CurveSwap,
        applies: big_endian_source,
        run: |cx| {
            swap_function_curves(cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "carry_animation_resources",
        stage: Stage::Resources,
        applies: byte_order_upgrade,
        run: |cx| {
            carry_animation_resources(cx.source, cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "carry_structure_resources",
        stage: Stage::Resources,
        applies: byte_order_upgrade,
        run: |cx| {
            carry_structure_resources(cx.source, cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "convert_x360_bitmap_pixels",
        stage: Stage::Resources,
        applies: always,
        run: |cx| {
            convert_x360_bitmap_pixels(cx.source, cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "forgive_externally_stored_payload",
        stage: Stage::Resources,
        applies: byte_order_upgrade,
        run: |cx| {
            forgive_externally_stored_payload(cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "swap_geometry_user_data",
        stage: Stage::UserDataSwap,
        applies: big_endian_source,
        run: |cx| {
            swap_geometry_user_data(cx.target, cx.context);
            Ok(())
        },
    },
    Pass {
        name: "rebuild_dependency_list",
        stage: Stage::Dependencies,
        applies: always,
        run: rebuild_dependency_list,
    },
    Pass {
        name: "validate_critical_runtime_safety",
        stage: Stage::Validate,
        applies: always,
        run: record_fail_closed_losses,
    },
];

/// Run every pass in [`PASSES`] that applies, stopping at the first refusal.
pub(super) fn run_passes(gate: PassGate, cx: &mut PassCx<'_, '_>) -> Result<(), String> {
    let mut stage = Stage::Fidelity;
    for pass in PASSES {
        debug_assert!(stage <= pass.stage, "{} runs out of stage order", pass.name);
        stage = pass.stage;
        if (pass.applies)(gate) {
            (pass.run)(cx)?;
        }
    }
    Ok(())
}

/// Set to NONE every block index left pointing past the end of its block once
/// the walk cut a source block to the target's maximum, and report each one.
/// The walk copies an index's number as it is, so an index into a cut element
/// would otherwise be written dangling, which the target's own post-processing
/// asserts on. Only runs when something was truncated; a conversion into
/// Campaign Evolved is left as it was.
fn clear_indices_past_truncated_blocks(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    if context.report.truncated() == 0 || context.target_game == GameId::CampaignEvolved {
        return;
    }
    let game_dir = context.definitions_root.join(context.target_game.as_str());
    let cleared = crate::tag_files::tag_group_editing::block_index_targets::IndexTargets::load(&game_dir)
        .and_then(|targets| crate::tag_files::tag_group_editing::block_references::clear_block_indices_past_the_end(target, &targets));
    match cleared {
        Ok(cleared) => {
            for (path, block) in cleared {
                context.report.issues.push(ConversionIssue {
                    kind: ConversionIssueKind::Warning,
                    path,
                    message: format!(
                        "Pointed past the end of {block}, which was cut to the target's limit; set to NONE"
                    ),
                });
            }
        }
        Err(error) => context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "block indices".to_owned(),
            message: format!("Indices into truncated blocks were not checked: {error}"),
        }),
    }
}

/// Rebuild the target's dependency list from the references it holds now.
fn rebuild_dependency_list(cx: &mut PassCx<'_, '_>) -> Result<(), String> {
    let dependency_schema = cx
        .context
        .definitions_root
        .join(cx.context.target_game.as_str())
        .join("tag_dependency_list.json");
    if dependency_schema.is_file() {
        cx.target
            .rebuild_dependency_list(&dependency_schema)
            .map_err(|error| format!("Could not rebuild target dependencies: {error}"))?;
    } else {
        cx.context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: "dependency list".to_owned(),
            message: format!(
                "Target dependency schema is missing: {}",
                dependency_schema.display()
            ),
        });
    }
    Ok(())
}

/// Refuse a tag that loses audited data under [`LossPolicy::FailClosed`], or
/// record the loss on the report under [`LossPolicy::Accept`].
fn record_fail_closed_losses(cx: &mut PassCx<'_, '_>) -> Result<(), String> {
    let context = &mut *cx.context;
    let fail_closed_losses = validate_critical_runtime_safety(context, cx.policy)?;
    if !fail_closed_losses.is_empty() {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: fail_closed_losses.join(", "),
            message: format!(
                "Imported with {} audited field(s) lost, because that was asked for. {} has no counterpart for them.",
                fail_closed_losses.len(),
                context.target_game.as_str()
            ),
        });
    }
    context.report.fail_closed_losses = fail_closed_losses;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_passes_are_sorted_by_stage() {
        for pair in PASSES.windows(2) {
            assert!(
                pair[0].stage <= pair[1].stage,
                "{} ({:?}) is listed before {} ({:?})",
                pair[0].name,
                pair[0].stage,
                pair[1].name,
                pair[1].stage
            );
        }
    }

    #[test]
    fn the_dependency_list_follows_every_pass_that_adds_a_reference() {
        let dependencies = PASSES
            .iter()
            .position(|pass| pass.stage == Stage::Dependencies)
            .expect("a dependency pass");
        assert!(PASSES[dependencies..].iter().all(|pass| pass.stage != Stage::AddReferences));
        assert!(PASSES[..dependencies].iter().any(|pass| pass.stage == Stage::AddReferences));
    }

    #[test]
    fn byte_order_passes_skip_a_little_endian_source() {
        let gate = PassGate { byte_order_upgrade: false, big_endian_source: false };
        let skipped: Vec<&str> =
            PASSES.iter().filter(|pass| !(pass.applies)(gate)).map(|pass| pass.name).collect();
        assert_eq!(
            skipped,
            [
                "settle_uncompiled_geometry",
                "swap_function_curves",
                "carry_animation_resources",
                "carry_structure_resources",
                "forgive_externally_stored_payload",
                "swap_geometry_user_data",
            ]
        );
    }
}
