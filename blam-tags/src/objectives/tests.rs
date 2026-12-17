use super::*;
use crate::test_kits::{ODST_KIT, definition, kit_tags};

/// A tree written out and read back is the same tree: the links it stores
/// are a valid encoding of it.
fn assert_round_trips(tree: &TaskTree) {
    let (first, links) = tree.to_links();
    let back = TaskTree::from_links(first, &links).unwrap_or_else(|e| panic!("{e}: {tree:?}"));
    assert_eq!(&back, tree);
}

fn links(rows: &[(i16, i16, i16, i16)]) -> Vec<TaskLinks> {
    rows.iter()
        .map(|&(priority, parent, first_child, next_sibling)| TaskLinks { priority, parent, first_child, next_sibling })
        .collect()
}

/// obj_cav_cov from 030_outskirts: `main_gate` (2) at the top level over
/// `forward` (1) then `starting` (0).
fn outskirts_cav_cov() -> TaskTree {
    TaskTree::from_links(2, &links(&[(99, 2, -1, -1), (100, 2, -1, 0), (100, -1, 1, -1)])).unwrap()
}

/// Two top-level gates, the first with three children.
///
/// ```text
/// 0 gate_a 100
///   2 a1 100
///   3 a2 99
///   4 a3 99
/// 1 gate_b 98
///   5 b1 100
/// ```
fn sample() -> TaskTree {
    TaskTree::from_links(
        0,
        &links(&[
            (100, -1, 2, 1),
            (98, -1, 5, -1),
            (100, 0, -1, 3),
            (99, 0, -1, 4),
            (99, 0, -1, -1),
            (100, 1, -1, -1),
        ]),
    )
    .unwrap()
}

#[test]
fn reads_a_stock_objective() {
    let tree = outskirts_cav_cov();
    assert_eq!(tree.roots(), &[2]);
    assert_eq!(tree.children(Some(2)), &[1, 0]);
    assert_eq!(tree.walk(), vec![(2, 0), (1, 1), (0, 1)]);
    assert_round_trips(&tree);
}

#[test]
fn an_empty_objective_is_an_empty_tree() {
    let tree = TaskTree::from_links(-1, &[]).unwrap();
    assert!(tree.is_empty());
    assert_eq!(tree.to_links(), (-1, vec![]));
}

#[test]
fn broken_links_are_reported() {
    // A sibling chain that loops back on itself.
    let looped = links(&[(100, -1, -1, 1), (99, -1, -1, 0)]);
    assert_eq!(TaskTree::from_links(0, &looped), Err(TaskTreeError::ReachedTwice { task: 0 }));
    // A child whose `parent` names another task.
    let wrong_parent = links(&[(100, -1, 1, -1), (100, 5, -1, -1)]);
    assert!(matches!(
        TaskTree::from_links(0, &wrong_parent),
        Err(TaskTreeError::ParentMismatch { task: 1, stored: 5, expected: 0 })
    ));
    // A task no chain reaches.
    let orphan = links(&[(100, -1, -1, -1), (100, -1, -1, -1)]);
    assert_eq!(TaskTree::from_links(0, &orphan), Err(TaskTreeError::Unreached { tasks: vec![1] }));
    // A link past the end.
    let past_end = links(&[(100, -1, 7, -1)]);
    assert!(matches!(TaskTree::from_links(0, &past_end), Err(TaskTreeError::LinkOutOfRange { value: 7, .. })));
    // A chain that rises in priority.
    let rising = links(&[(98, -1, -1, 1), (99, -1, -1, -1)]);
    assert_eq!(TaskTree::from_links(0, &rising), Err(TaskTreeError::PriorityOrder { task: 1, previous: 0 }));
}

#[test]
fn from_parents_rebuilds_a_broken_tree() {
    // The chains are gone; the parents and priorities rebuild the sample.
    let tree = TaskTree::from_parents(&[-1, -1, 0, 0, 0, 1], &[100, 98, 100, 99, 99, 100]);
    assert_eq!(tree, sample());
    // A loop of parents is broken rather than lost.
    let looped = TaskTree::from_parents(&[1, 0], &[100, 100]);
    assert_eq!(looped.len(), 2);
    assert_round_trips(&looped);
}

/// `obj_airsupport_cov` from Reach's m10, as stock:
///
/// ```text
/// 2 gate_banshees   100
///   4 tasks_4       100
///   3 tasks_3        99
/// 0 meadow_fallback  99
/// 1 meadow_start     98
/// ```
fn m10_airsupport_cov() -> TaskTree {
    TaskTree::from_links(
        2,
        &links(&[(99, -1, -1, 1), (98, -1, -1, -1), (100, -1, 4, 0), (99, 2, -1, -1), (100, 2, -1, 3)]),
    )
    .unwrap()
}

fn priority(tree: &TaskTree, task: usize) -> i16 {
    tree.node(task).unwrap().priority
}

/// Each key, pressed in Reach's Sapien on a fresh copy of m10 and saved,
/// against the same move here.
#[test]
fn moves_match_sapien() {
    // Ctrl+Up on meadow_start, alone at 98: joins meadow_fallback's level.
    let mut tree = m10_airsupport_cov();
    assert!(tree.move_up(1).unwrap());
    assert_eq!((tree.roots(), priority(&tree, 1)), (&[2, 0, 1][..], 99));
    assert_round_trips(&tree);

    // Ctrl+Up on tasks_3, alone at 99: joins tasks_4's level, after it.
    let mut tree = m10_airsupport_cov();
    assert!(tree.move_up(3).unwrap());
    assert_eq!((tree.children(Some(2)), priority(&tree, 3)), (&[4, 3][..], 100));

    // Ctrl+Down on tasks_4, alone at 100: joins tasks_3's level, after it,
    // and the one level left is numbered from the old top, 100.
    let mut tree = m10_airsupport_cov();
    assert!(tree.move_down(4).unwrap());
    assert_eq!(tree.children(Some(2)), &[3, 4]);
    assert_eq!((priority(&tree, 3), priority(&tree, 4)), (100, 100));
    assert_round_trips(&tree);

    // Ctrl+Right on meadow_start: the only child of meadow_fallback, at 100.
    let mut tree = m10_airsupport_cov();
    assert!(tree.indent(1).unwrap());
    assert_eq!((tree.roots(), tree.children(Some(0)), priority(&tree, 1)), (&[2, 0][..], &[1][..], 100));
    assert_round_trips(&tree);

    // Ctrl+Left on tasks_3: just below gate_banshees, tying it.
    let mut tree = m10_airsupport_cov();
    assert!(tree.outdent(3).unwrap());
    assert_eq!((tree.roots(), priority(&tree, 3)), (&[2, 3, 0, 1][..], 100));
    assert_round_trips(&tree);

    // Add: tasks_5 at the end of the top level, one below meadow_start.
    let mut tree = m10_airsupport_cov();
    assert_eq!(tree.push(None, usize::MAX).unwrap(), 5);
    assert_eq!((tree.roots(), priority(&tree, 5)), (&[2, 0, 1, 5][..], 97));
    assert_round_trips(&tree);
}

/// Ctrl+Up and Ctrl+Down on a task that ties others split it into a level of
/// its own, as the user did in Sapien on ff_echoes: three children all at
/// 100 saved as 100, 99, 98, in the same order.
#[test]
fn moves_split_a_shared_level() {
    // inf_g with main_follow and tasks_5 under it, tasks_2..4 under tasks_5,
    // every task at 100.
    let tied = || {
        TaskTree::from_links(
            0,
            &links(&[
                (100, -1, 1, -1),
                (100, 0, -1, 5),
                (100, 5, -1, 3),
                (100, 5, -1, 4),
                (100, 5, -1, -1),
                (100, 0, 2, -1),
            ]),
        )
        .unwrap()
    };
    let priorities = |tree: &TaskTree, list: &[usize]| list.iter().map(|&t| priority(tree, t)).collect::<Vec<_>>();

    // Down on the last of a tie, then up on the first of what is left.
    let mut tree = tied();
    assert!(tree.move_down(4).unwrap());
    assert_eq!((tree.children(Some(5)), priorities(&tree, &[2, 3, 4])), (&[2, 3, 4][..], vec![100, 100, 99]));
    assert!(tree.move_up(2).unwrap());
    assert_eq!((tree.children(Some(5)), priorities(&tree, &[2, 3, 4])), (&[2, 3, 4][..], vec![100, 99, 98]));
    assert!(tree.move_down(5).unwrap());
    assert_eq!((tree.children(Some(0)), priorities(&tree, &[1, 5])), (&[1, 5][..], vec![100, 99]));
    assert_round_trips(&tree);
    assert_eq!(tree.priority_level(3), Some((1, 3)));

    // A middle task split up goes to the top of its old level's place.
    let mut tree = tied();
    assert!(tree.move_up(3).unwrap());
    assert_eq!((tree.children(Some(5)), priorities(&tree, &[3, 2, 4])), (&[3, 2, 4][..], vec![100, 99, 99]));

    // Up then down on the same task puts the level back together.
    let mut tree = tied();
    assert!(tree.move_down(4).unwrap());
    assert!(tree.move_up(4).unwrap());
    assert_eq!(tree, tied());
}

#[test]
fn moves_at_the_ends_of_a_list_do_nothing() {
    let mut tree = sample();
    let before = tree.clone();
    assert!(!tree.move_up(0).unwrap(), "alone in the top level");
    assert!(!tree.move_up(2).unwrap(), "first child, alone in its top level");
    assert!(!tree.move_down(1).unwrap(), "alone in the bottom level");
    assert!(!tree.move_down(5).unwrap(), "only child");
    assert!(!tree.indent(2).unwrap(), "nothing above a first child");
    assert!(!tree.outdent(0).unwrap(), "already top level");
    assert_eq!(tree, before);
}

#[test]
fn indent_ties_the_last_child_and_keeps_the_subtree() {
    let mut tree = sample();
    // gate_b under gate_a, after a3, tying a3's 99.
    assert!(tree.indent(1).unwrap());
    assert_eq!(tree.roots(), &[0]);
    assert_eq!(tree.children(Some(0)), &[2, 3, 4, 1]);
    assert_eq!(priority(&tree, 1), 99);
    assert_eq!(tree.children(Some(1)), &[5], "it takes its children with it");
    assert_round_trips(&tree);
}

#[test]
fn move_to_refuses_a_cycle_and_clamps_priority() {
    let mut tree = sample();
    assert_eq!(tree.move_to(0, Some(3), 0), Err(TaskEditError::WouldCycle { task: 0, parent: 3 }));
    assert_eq!(tree.move_to(0, Some(0), 0), Err(TaskEditError::WouldCycle { task: 0, parent: 0 }));
    // b1 (100) between a1 (100) and a2 (99) keeps 100; at the end it drops to 99.
    tree.move_to(5, Some(0), 1).unwrap();
    assert_eq!(tree.children(Some(0)), &[2, 5, 3, 4]);
    assert_eq!(tree.node(5).unwrap().priority, 100);
    tree.move_to(5, Some(0), usize::MAX).unwrap();
    assert_eq!(tree.children(Some(0)), &[2, 3, 4, 5]);
    assert_eq!(tree.node(5).unwrap().priority, 99);
    assert!(tree.children(Some(1)).is_empty());
    assert_round_trips(&tree);
}

#[test]
fn dragging_between_rows() {
    let mut tree = sample();
    // a3 dropped above a1: 99 doesn't fit above a 100, so it rises to 100.
    assert!(tree.move_between(4, Some(0), 0).unwrap());
    assert_eq!((tree.children(Some(0)), priority(&tree, 4)), (&[4, 2, 3][..], 100));
    // Dropped on either side of where it is: nothing to do.
    assert!(!tree.move_between(4, Some(0), 0).unwrap());
    assert!(!tree.move_between(4, Some(0), 1).unwrap());
    // a1 dragged down past a2 (the gap below a2 is 3 in the shown list).
    assert!(tree.move_between(2, Some(0), 3).unwrap());
    assert_eq!((tree.children(Some(0)), priority(&tree, 2)), (&[4, 3, 2][..], 99));
    // b1 dragged to the top level between the gates, keeping what fits.
    assert!(tree.move_between(5, None, 1).unwrap());
    assert_eq!((tree.roots(), priority(&tree, 5)), (&[0, 5, 1][..], 100));
    // Not into itself or below itself.
    assert_eq!(tree.move_between(0, Some(3), 0), Err(TaskEditError::WouldCycle { task: 0, parent: 3 }));
    assert_round_trips(&tree);
}

#[test]
fn dragging_onto_a_row() {
    let mut tree = sample();
    // gate_b onto a1: a1's only child, at 100.
    assert!(tree.move_into(1, 2).unwrap());
    assert_eq!((tree.children(Some(2)), priority(&tree, 1)), (&[1][..], 100));
    assert_eq!(tree.children(Some(1)), &[5], "it keeps its children");
    // a3 onto gate_a, where it already is last: nothing to do.
    assert!(!tree.move_into(4, 0).unwrap());
    // a1 onto its own child's child is a cycle.
    assert_eq!(tree.move_into(2, 5), Err(TaskEditError::WouldCycle { task: 2, parent: 5 }));
    assert_round_trips(&tree);
}

#[test]
fn set_priority_reorders_among_siblings() {
    let mut tree = sample();
    // a3 raised to tie a1: first of the 100s.
    assert!(tree.set_priority(4, 100).unwrap());
    assert_eq!(tree.children(Some(0)), &[4, 2, 3]);
    // a1 lowered to tie a2: last of the 99s.
    assert!(tree.set_priority(2, 99).unwrap());
    assert_eq!(tree.children(Some(0)), &[4, 3, 2]);
    assert!(!tree.set_priority(2, 99).unwrap());
    assert_round_trips(&tree);
}

#[test]
fn push_and_remove_subtree() {
    let mut tree = sample();
    let new = tree.push(Some(1), 1).unwrap();
    assert_eq!(new, 6);
    assert_eq!(tree.children(Some(1)), &[5, 6]);
    assert_eq!(priority(&tree, 6), 99, "at the end, one below b1's 100");
    // In an empty list, or ahead of a sibling, it takes the default clamped.
    let in_empty = tree.push(Some(2), 0).unwrap();
    assert_eq!(priority(&tree, in_empty), 100);
    let ahead = tree.push(Some(1), 0).unwrap();
    assert_eq!(priority(&tree, ahead), 100);
    tree.remove_subtree(8).unwrap();
    tree.remove_subtree(7).unwrap();
    assert_round_trips(&tree);
    // Removing gate_a takes a1..a3; gate_b, b1 and the new task close up.
    let removed = tree.remove_subtree(0).unwrap();
    assert_eq!(removed, vec![0, 2, 3, 4]);
    assert_eq!(tree.len(), 3);
    assert_eq!(tree.roots(), &[0]);
    assert_eq!(tree.children(Some(0)), &[1, 2]);
    assert_round_trips(&tree);
}

// --- Against the editing kits ------------------------------------------------

/// Stock scenarios with objectives, per kit: (variable, game, paths under tags).
const KIT_SCENARIOS: &[(&str, &str, &[&str])] = &[
    ("BLAM_TEST_H3EK", "halo3_mcc", &["levels/solo/030_outskirts/030_outskirts.scenario"]),
    (ODST_KIT, "halo3odst_mcc", &["levels/atlas/sc100/sc100.scenario"]),
    ("BLAM_TEST_HREK", "haloreach_mcc", &["levels/solo/m10/m10.scenario"]),
    (
        "BLAM_TEST_H4EK",
        "halo4_mcc",
        &[
            "environments/solo/m40_invasion/m40_chopper_design.scenario",
            "environments/solo/m40_invasion/m40_citadel_ext_design.scenario",
            "levels/firefight/ff81_courtyard/ff81_courtyard_e2_m1.scenario",
        ],
    ),
];

/// Every kit scenario that is present: (game, path, tag).
fn kit_scenarios() -> Vec<(&'static str, std::path::PathBuf, TagFile)> {
    let mut out = Vec::new();
    for &(var, game, paths) in KIT_SCENARIOS {
        let Some(tags) = kit_tags(var) else { continue };
        for path in paths {
            let path = tags.join(path);
            if !path.is_file() {
                eprintln!("skipping {}: not in this kit", path.display());
                continue;
            }
            let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            out.push((game, path, tag));
        }
    }
    out
}

#[test]
fn stock_trees_read_and_store_unchanged() {
    for (_, path, tag) in kit_scenarios() {
        let before = tag.write_to_bytes().unwrap();
        let mut edited = tag.clone();
        let mut tasks = 0;
        for o in 0..objective_count(&tag) {
            let tree = read_task_tree(objective(&tag, o).unwrap())
                .unwrap_or_else(|e| panic!("{} objective {o}: {e}", path.display()));
            tasks += tree.len();
            assert_eq!(write_task_tree(&mut edited, o, &tree).unwrap(), 0, "{} objective {o}", path.display());
        }
        assert!(tasks > 0, "{} has no tasks", path.display());
        assert!(edited.write_to_bytes().unwrap() == before, "{} changed on a no-op store", path.display());
    }
}

/// The same edits on every task of every objective, stored, serialised and
/// read back, give the tree that was edited.
#[test]
fn stock_trees_survive_edits() {
    for (_, path, tag) in kit_scenarios() {
        let mut edited = tag.clone();
        let mut expected = Vec::new();
        for o in 0..objective_count(&tag) {
            let tree = edit_task_tree(&mut edited, o, |tree| {
                for task in 0..tree.len() {
                    match task % 4 {
                        0 => tree.indent(task)?,
                        1 => tree.outdent(task)?,
                        2 => tree.move_up(task)?,
                        _ => tree.set_priority(task, 95)?,
                    };
                }
                Ok(tree.clone())
            })
            .unwrap_or_else(|e| panic!("{} objective {o}: {e}", path.display()));
            assert_round_trips(&tree);
            expected.push(tree);
        }
        let bytes = edited.write_to_bytes().unwrap();
        let back = TagFile::read_from_bytes(&bytes).unwrap();
        for (o, tree) in expected.iter().enumerate() {
            assert_eq!(&read_task_tree(objective(&back, o).unwrap()).unwrap(), tree, "{} objective {o}", path.display());
        }
    }
}

fn squad_initial_tasks(tag: &TagFile) -> Vec<(i16, i16)> {
    let Some(squads) = tag.root().field("squads").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    squads
        .iter()
        .map(|s| (s.read_block_index("initial objective"), s.read_block_index("initial task")))
        .collect()
}

fn task_name(tag: &TagFile, o: usize, t: i16) -> Option<String> {
    let task = objective(tag, o)?.field("tasks")?.as_block()?.element(usize::try_from(t).ok()?)?;
    match task.field("name")?.value()? {
        TagFieldData::StringId(s) | TagFieldData::OldStringId(s) => Some(s.string),
        _ => None,
    }
}

/// Deleting a task with squads pointing past it: they follow their task, and
/// those that pointed into the deleted subtree point at none.
#[test]
fn deleting_a_task_repairs_squads() {
    let mut tried = 0;
    for (game, path, tag) in kit_scenarios() {
        let targets = IndexTargets::load(definition(game)).unwrap();
        // The objective with the most squads starting in it, and the lowest
        // task any of them start in: deleting that one shifts every other.
        let squads = squad_initial_tasks(&tag);
        let mut per_objective = std::collections::HashMap::<i16, Vec<i16>>::new();
        for &(o, t) in &squads {
            if o >= 0 && t >= 0 {
                per_objective.entry(o).or_default().push(t);
            }
        }
        let Some((&o, starts)) = per_objective.iter().max_by_key(|(o, s)| (s.len(), -**o)) else { continue };
        let o = o as usize;
        let victim = *starts.iter().min().unwrap() as usize;
        let mut edited = tag.clone();
        let removed = delete_task(&mut edited, o, victim, &targets).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        tried += 1;

        let tree = read_task_tree(objective(&edited, o).unwrap()).unwrap();
        assert_eq!(tree.len() + removed.len(), read_task_tree(objective(&tag, o).unwrap()).unwrap().len());
        for (before, after) in squads.iter().zip(squad_initial_tasks(&edited)) {
            if before.0 as usize != o || before.1 < 0 {
                assert_eq!(before, &after, "{}: a squad of another objective changed", path.display());
            } else if removed.binary_search(&(before.1 as usize)).is_ok() {
                assert_eq!(after, (before.0, -1), "{}: a squad in the deleted subtree", path.display());
            } else {
                assert_eq!(
                    task_name(&tag, o, before.1),
                    task_name(&edited, o, after.1),
                    "{}: a squad lost its task",
                    path.display()
                );
            }
        }
        let bytes = edited.write_to_bytes().unwrap();
        TagFile::read_from_bytes(&bytes).unwrap();
    }
    if tried == 0 {
        eprintln!("skipping deleting_a_task_repairs_squads: no kit scenario with squads");
    }
}

#[test]
fn adding_a_task_appends_and_names_it() {
    for (_, path, tag) in kit_scenarios() {
        let mut edited = tag.clone();
        let Some(o) = (0..objective_count(&tag)).find(|&o| {
            read_task_tree(objective(&tag, o).unwrap()).is_ok_and(|t| !t.roots().is_empty())
        }) else {
            continue;
        };
        let before = read_task_tree(objective(&tag, o).unwrap()).unwrap();
        let parent = before.roots()[0];
        let task = add_task(&mut edited, o, Some(parent), 0).unwrap();
        assert_eq!(task, before.len());
        let after = read_task_tree(objective(&edited, o).unwrap()).unwrap();
        assert_eq!(after.children(Some(parent))[0], task, "{}", path.display());
        assert_eq!(task_name(&edited, o, task as i16).as_deref(), Some(format!("tasks_{task}").as_str()));
        let bytes = edited.write_to_bytes().unwrap();
        TagFile::read_from_bytes(&bytes).unwrap();
    }
}

/// An edited script is stored as Sapien stores one it hasn't compiled, and
/// nothing else in the task moves.
#[test]
fn edited_scripts_are_saved_as_sapien_saves_them() {
    for (_, path, tag) in kit_scenarios() {
        // A task with a compiled script, and one with no fragment at all.
        let mut with_script = None;
        let mut without = None;
        for o in 0..objective_count(&tag) {
            let tasks = objective(&tag, o).unwrap().field("tasks").unwrap().as_block().unwrap();
            for t in 0..tasks.len() {
                let fragments = tasks.element(t).unwrap().field("activation script").unwrap().as_block().unwrap().len();
                match activation_script(&tag, o, t) {
                    Some((source, true)) if !source.is_empty() && with_script.is_none() => with_script = Some((o, t)),
                    None if fragments == 0 && without.is_none() => without = Some((o, t)),
                    _ => {}
                }
            }
        }
        for (o, t) in with_script.into_iter().chain(without) {
            let mut edited = tag.clone();
            let entry_index = |tag: &TagFile| {
                objective(tag, o).unwrap().field("tasks").unwrap().as_block().unwrap().element(t).unwrap().read_int_any("Script index")
            };
            set_activation_script(&mut edited, o, t, "(= 1 1)").unwrap();
            let back = TagFile::read_from_bytes(&edited.write_to_bytes().unwrap()).unwrap();
            assert_eq!(activation_script(&back, o, t), Some(("(= 1 1)".to_owned(), false)), "{}", path.display());
            let task = objective(&back, o).unwrap().field("tasks").unwrap().as_block().unwrap().element(t).unwrap();
            assert_eq!(task.read_block_index("script index"), -1);
            assert_eq!(entry_index(&back), entry_index(&tag), "the entry script's index is left alone");
            assert_eq!(
                read_task_tree(objective(&back, o).unwrap()),
                read_task_tree(objective(&tag, o).unwrap()),
                "the tree is untouched"
            );
        }
    }
}

/// The priorities of `parent`'s list, in order.
fn priorities(tree: &TaskTree, parent: Option<usize>) -> Vec<i16> {
    tree.children(parent).iter().map(|&t| priority(tree, t)).collect()
}

#[test]
fn a_dropped_task_takes_its_own_level_by_position() {
    // gate_a's children are a1 100, a2 99, a3 99.
    let mut tree = sample();
    // b1 dropped between a2 and a3, which tie: their level splits around it.
    assert!(tree.drop_between(5, Some(0), 2).unwrap());
    assert_eq!(tree.children(Some(0)), &[2, 3, 5, 4]);
    assert_eq!(priorities(&tree, Some(0)), vec![100, 99, 98, 97]);
    assert_round_trips(&tree);
    // a1 dragged to the end of its own list: below a3, renumbered from 100.
    assert!(tree.drop_between(2, Some(0), 4).unwrap());
    assert_eq!(tree.children(Some(0)), &[3, 5, 4, 2]);
    assert_eq!(priorities(&tree, Some(0)), vec![100, 99, 98, 97]);
    // Dropped where it already is: nothing to do.
    assert!(!tree.drop_between(2, Some(0), 3).unwrap());
    assert!(!tree.drop_between(2, Some(0), 4).unwrap());
    // Dropped at the top of the top level: a level of its own above gate_a.
    assert!(tree.drop_between(4, None, 0).unwrap());
    assert_eq!(tree.roots(), &[4, 0, 1]);
    assert_eq!(priorities(&tree, None), vec![100, 99, 98]);
    assert_eq!(tree.drop_between(0, Some(3), 0), Err(TaskEditError::WouldCycle { task: 0, parent: 3 }));
    assert_round_trips(&tree);
}

#[test]
fn a_task_dropped_onto_a_row_is_its_last_child_in_its_own_level() {
    let mut tree = sample();
    // b1 onto gate_a: below a3, in a level of its own.
    assert!(tree.drop_into(5, 0).unwrap());
    assert_eq!(tree.children(Some(0)), &[2, 3, 4, 5]);
    assert_eq!(priorities(&tree, Some(0)), vec![100, 99, 99, 98]);
    // Onto a task with no children: it keeps its priority.
    assert!(tree.drop_into(1, 2).unwrap());
    assert_eq!((tree.children(Some(2)), priority(&tree, 1)), (&[1][..], 98));
    assert!(!tree.drop_into(1, 2).unwrap(), "already its last child");
    assert_eq!(tree.drop_into(2, 1), Err(TaskEditError::WouldCycle { task: 2, parent: 1 }));
    assert_round_trips(&tree);
}

#[test]
fn toggling_the_gap_between_siblings_splits_or_joins_their_levels() {
    let mut tree = sample();
    // a2 and a3 tie at 99: splitting them gives a3 a level below.
    assert_eq!(tree.tie_below(3), Some((4, true)));
    assert!(tree.toggle_tie(3).unwrap());
    assert_eq!(priorities(&tree, Some(0)), vec![100, 99, 98]);
    assert_eq!(tree.tie_below(3), Some((4, false)));
    // a1 and a2 are apart: joining them pulls a2 up to a1's level, and a3
    // (a level of its own) follows one below.
    assert!(tree.toggle_tie(2).unwrap());
    assert_eq!(priorities(&tree, Some(0)), vec![100, 100, 99]);
    // Joining a level of two with the one below makes all three one level.
    assert!(tree.toggle_tie(3).unwrap());
    assert_eq!(priorities(&tree, Some(0)), vec![100, 100, 100]);
    // Splitting the middle of a level of three leaves the top two tied.
    assert!(tree.toggle_tie(3).unwrap());
    assert_eq!(priorities(&tree, Some(0)), vec![100, 100, 99]);
    assert_eq!(tree.children(Some(0)), &[2, 3, 4], "the order never changes");
    // The last task has no gap below it.
    assert_eq!(tree.tie_below(4), None);
    assert!(!tree.toggle_tie(4).unwrap());
    assert_round_trips(&tree);
}

#[test]
fn removing_several_subtrees_at_once() {
    let mut tree = sample();
    // a2 and gate_b (with b1); a3's index shifts past the removed a2.
    let removed = tree.remove_subtrees(&[3, 1]).unwrap();
    assert_eq!(removed, vec![1, 3, 5]);
    // gate_a 0, a1 1, a3 2.
    assert_eq!(tree.roots(), &[0]);
    assert_eq!(tree.children(Some(0)), &[1, 2]);
    assert_round_trips(&tree);
    // A task under another chosen one goes with it, counted once.
    let mut tree = sample();
    assert_eq!(tree.remove_subtrees(&[2, 0, 2]).unwrap(), vec![0, 2, 3, 4]);
    assert_eq!(tree.len(), 2);
    assert_round_trips(&tree);
}

#[test]
fn inserted_levels_split_a_level_and_renumber() {
    let mut tree = sample();
    // Two new tasks, one level of two, between a2 and a3 (tied at 99).
    for _ in 0..2 {
        tree.nodes.push(TaskNode { priority: 50, parent: None, children: Vec::new() });
    }
    tree.insert_levels(Some(0), 2, vec![vec![6, 7]], 100);
    assert_eq!(tree.children(Some(0)), &[2, 3, 6, 7, 4]);
    assert_eq!(priorities(&tree, Some(0)), vec![100, 99, 98, 98, 97]);
    assert_round_trips(&tree);
}

/// The first objective whose first top-level task has children: (objective,
/// that task, its first child).
fn objective_with_a_parent(tag: &TagFile) -> Option<(usize, usize, usize)> {
    (0..objective_count(tag)).find_map(|o| {
        let tree = read_task_tree(objective(tag, o)?).ok()?;
        let parent = *tree.roots().first()?;
        let child = *tree.children(Some(parent)).first()?;
        Some((o, parent, child))
    })
}

fn tasks_block<'a>(tag: &'a TagFile, o: usize) -> crate::TagBlock<'a> {
    objective(tag, o).unwrap().field("tasks").unwrap().as_block().unwrap()
}

/// Duplicating a parent with one of its children: the copies sit just below
/// their originals, tied with them, the child's copy under the parent's, and
/// every field but the name and the tree's is the original's.
#[test]
fn duplicated_tasks_sit_below_their_originals() {
    let mut tried = 0;
    for (_, path, tag) in kit_scenarios() {
        let Some((o, parent, child)) = objective_with_a_parent(&tag) else { continue };
        tried += 1;
        let before = read_task_tree(objective(&tag, o).unwrap()).unwrap();
        let n = before.len();
        let mut edited = tag.clone();
        let new = duplicate_tasks(&mut edited, o, &[child, parent]).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(new, vec![n, n + 1], "parent first, in display order");
        let tree = read_task_tree(objective(&edited, o).unwrap()).unwrap();
        assert_round_trips(&tree);
        let at = tree.roots().iter().position(|&t| t == parent).unwrap();
        assert_eq!(tree.roots()[at + 1], n, "{}", path.display());
        assert_eq!(priority(&tree, n), priority(&before, parent));
        assert_eq!(tree.children(Some(n)), &[n + 1], "only the copied child");
        assert_eq!(priority(&tree, n + 1), priority(&before, child));
        // The originals and every other task keep their places.
        for t in 0..n {
            assert_eq!(tree.node(t).unwrap().parent, before.node(t).unwrap().parent);
        }

        let name = |tag: &TagFile, t: usize| task_name(tag, o, t as i16).unwrap();
        assert_eq!(name(&edited, n), format!("{}_copy", name(&tag, parent)));
        assert_eq!(name(&edited, n + 1), format!("{}_copy", name(&tag, child)));
        assert_eq!(activation_script(&edited, o, n), activation_script(&tag, o, parent));
        let field = |tag: &TagFile, t: usize, f: &str| {
            tasks_block(tag, o).element(t).unwrap().field(f).and_then(|f| f.value()).map(|v| format!("{v:?}"))
        };
        for f in ["filter", "capacity", "max body count", "areas", "flags"] {
            assert_eq!(field(&edited, n, f), field(&tag, parent, f), "{}: {f}", path.display());
        }
        // Again: a copy of the copy is `_copy2`, not `_copy_copy`.
        let again = duplicate_tasks(&mut edited, o, &[n]).unwrap();
        assert_eq!(name(&edited, again[0]), format!("{}_copy2", name(&tag, parent)));
        let bytes = edited.write_to_bytes().unwrap();
        let back = TagFile::read_from_bytes(&bytes).unwrap();
        read_task_tree(objective(&back, o).unwrap()).unwrap();
    }
    if tried == 0 {
        eprintln!("skipping duplicated_tasks_sit_below_their_originals: no kit");
    }
}

/// Copied tasks pasted into another objective: below the chosen task in its
/// own level, or at the end of the top level, keeping their names there.
#[test]
fn pasted_tasks_go_below_the_chosen_task() {
    for (_, path, tag) in kit_scenarios() {
        let Some((o, parent, child)) = objective_with_a_parent(&tag) else { continue };
        let Some(other) = (0..objective_count(&tag))
            .filter(|&x| x != o)
            .find(|&x| read_task_tree(objective(&tag, x).unwrap()).is_ok_and(|t| t.roots().len() >= 2))
        else {
            continue;
        };
        let copies = copy_tasks(&tag, o, &[parent, child]).unwrap();
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[1].parent, Some(0));

        // Below the target's first top-level task.
        let before = read_task_tree(objective(&tag, other).unwrap()).unwrap();
        let anchor = before.roots()[0];
        let n = before.len();
        let mut edited = tag.clone();
        let new = paste_tasks(&mut edited, other, &copies, PastePlace::After(Some(anchor))).unwrap();
        assert_eq!(new, vec![n, n + 1]);
        let tree = read_task_tree(objective(&edited, other).unwrap()).unwrap();
        assert_round_trips(&tree);
        assert_eq!(&tree.roots()[..2], &[anchor, n], "{}", path.display());
        assert!(priority(&tree, n) < priority(&tree, anchor), "a level of its own");
        assert!(priority(&tree, tree.roots()[2]) < priority(&tree, n));
        assert_eq!(tree.children(Some(n)), &[n + 1]);
        let names: Vec<String> = (0..n).map(|t| task_name(&tag, other, t as i16).unwrap()).collect();
        let original = task_name(&tag, o, parent as i16).unwrap();
        let pasted = task_name(&edited, other, n as i16).unwrap();
        if names.contains(&original) {
            assert_eq!(pasted, format!("{original}_copy"));
        } else {
            assert_eq!(pasted, original, "a name free in the objective is kept");
        }

        // At the end of the top level.
        let mut edited = tag;
        paste_tasks(&mut edited, other, &copies, PastePlace::After(None)).unwrap();
        let tree = read_task_tree(objective(&edited, other).unwrap()).unwrap();
        assert_eq!(tree.roots().last(), Some(&n));
        let roots = tree.roots();
        assert!(priority(&tree, n) < priority(&tree, roots[roots.len() - 2]));
        TagFile::read_from_bytes(&edited.write_to_bytes().unwrap()).unwrap();
    }
}

#[test]
fn deleting_several_tasks_at_once() {
    for (game, path, tag) in kit_scenarios() {
        let Some((o, parent, _)) = objective_with_a_parent(&tag) else { continue };
        let before = read_task_tree(objective(&tag, o).unwrap()).unwrap();
        let Some(&last) = before.roots().last().filter(|&&t| t != parent) else { continue };
        let targets = IndexTargets::load(definition(game)).unwrap();
        let mut edited = tag;
        let removed = delete_tasks(&mut edited, o, &[last, parent], &targets).unwrap();
        let tree = read_task_tree(objective(&edited, o).unwrap()).unwrap();
        assert_eq!(tree.len() + removed.len(), before.len(), "{}", path.display());
        assert!(removed.contains(&parent) && removed.contains(&last));
        assert_round_trips(&tree);
    }
}

// --- Objectives and their folders --------------------------------------------

/// m10's objectives tree, as Sapien shows it: `obj_1stbowl` holds
/// `obj_1stbowl_hum`, `_cov` and `_civ`, and so on. The folders of the
/// objectives tree are the ones objectives point at, in block order, and all
/// are top level.
#[test]
fn m10s_objectives_are_in_its_objective_folders() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let path = tags.join("levels/solo/m10/m10.scenario");
    if !path.is_file() {
        return;
    }
    let tag = TagFile::read(&path).unwrap();
    assert!(objectives_have_folders(&tag));
    let folders = objective_folders(&tag);
    let names: Vec<String> = folders.iter().map(|&f| editor_folder_name(&tag, f).unwrap()).collect();
    assert_eq!(&names[..4], ["obj_1stbowl", "obj_barn", "obj_meadow", "obj_3kiva"]);
    // Folder 9 is the squads' `3kiva01`; 12 is the objectives'.
    assert!(!folders.contains(&9) && folders.contains(&12));
    let in_first: Vec<String> = (0..objective_count(&tag))
        .filter(|&o| objective_folder(&tag, o) == Some(folders[0]))
        .map(|o| text_of(&objective(&tag, o).unwrap(), "name"))
        .collect();
    assert_eq!(in_first, ["obj_1stbowl_hum", "obj_1stbowl_cov", "obj_1stbowl_civ"]);
    let root = tag.root();
    let block = root.field(EDITOR_FOLDERS_BLOCK).unwrap();
    let block = block.as_block().unwrap();
    assert!(folders.iter().all(|&f| block.element(f).unwrap().field("parent folder").unwrap().value().unwrap().int_any() == Some(-1)));
    assert_eq!(default_objective_name(&tag), "ai_objectives_28");
    assert_eq!(max_objectives(&tag), 64);
    assert!(zone_names(&tag).len() > 5);
}

/// A new folder is top level and empty; a new objective goes in it, with
/// its name and zone, no tasks and `first task index` none; and an existing
/// objective can move into it.
#[test]
fn new_folders_and_objectives() {
    for (game, path, tag) in kit_scenarios() {
        let mut tag = tag;
        let count = objective_count(&tag);
        let folders = objectives_have_folders(&tag);
        assert_eq!(folders, game != "halo3_mcc", "{}", path.display());
        let folder = folders.then(|| add_editor_folder(&mut tag, "obj_new").unwrap());
        if let Some(f) = folder {
            assert_eq!(editor_folder_name(&tag, f).as_deref(), Some("obj_new"));
            assert!(!objective_folders(&tag).contains(&f), "empty until an objective is in it");
        }
        let name = default_objective_name(&tag);
        let o = add_objective(&mut tag, &name, Some(1), folder).unwrap();
        assert_eq!(o, count);
        let new = objective(&tag, o).unwrap();
        assert_eq!(text_of(&new, "name"), name);
        assert_eq!(new.field("zone index").unwrap().value().unwrap().int_any(), Some(1));
        assert_eq!(new.field("first task index").unwrap().value().unwrap().int_any(), Some(-1));
        assert!(read_task_tree(new).unwrap().is_empty());
        assert_eq!(objective_folder(&tag, o), folder, "{}", path.display());
        if let Some(f) = folder {
            assert!(objective_folders(&tag).contains(&f));
            assert!(set_objective_folder(&mut tag, 0, Some(f)).unwrap());
            assert_eq!(objective_folder(&tag, 0), Some(f));
            assert!(set_objective_folder(&mut tag, 0, None).unwrap());
            assert_eq!(objective_folder(&tag, 0), None);
        } else {
            assert!(set_objective_folder(&mut tag, 0, None).is_err(), "Halo 3 has no folders");
        }
        // It saves and reads back.
        let back = TagFile::read_from_bytes(&tag.write_to_bytes().unwrap()).unwrap();
        assert_eq!(objective_count(&back), count + 1);
    }
}

#[test]
fn rename_and_rezone_an_objective() {
        for (_, path, mut tag) in kit_scenarios() {
            if objective_count(&tag) < 2 {
                continue;
            }
            let other = text_of(&objective(&tag, 1).unwrap(), "name");
            assert!(objective_name_problem(&tag, &other, Some(0)).is_some(), "{}", path.display());
            assert!(objective_name_problem(&tag, "has space", Some(0)).is_some());
            let own = text_of(&objective(&tag, 0).unwrap(), "name");
            assert!(objective_name_problem(&tag, &own, Some(0)).is_none(), "its own name is no clash");
            assert!(rename_objective(&mut tag, 0, "obj_renamed").unwrap());
            assert!(!rename_objective(&mut tag, 0, "obj_renamed").unwrap());
            let zone = usize::try_from(objective(&tag, 0).unwrap().read_block_index("zone index")).ok();
            let areas = task_area_count(&tag, 0);
            assert!(!set_objective_zone(&mut tag, 0, zone).unwrap(), "the same zone changes nothing");
            assert_eq!(task_area_count(&tag, 0), areas, "and keeps the areas: {}", path.display());
            assert!(set_objective_zone(&mut tag, 0, None).unwrap());
            assert_eq!(task_area_count(&tag, 0), 0, "a new zone empties the areas, as Sapien does");
            let back = TagFile::read_from_bytes(&tag.write_to_bytes().unwrap()).unwrap();
            let o = objective(&back, 0).unwrap();
            assert_eq!(text_of(&o, "name"), "obj_renamed");
            assert_eq!(o.read_block_index("zone index"), -1);
        }
    }

#[test]
fn task_areas_block_paths() {
    assert_eq!(task_areas_block("ai objectives[3]/tasks[2]/areas"), Some((3, 2)));
    assert_eq!(task_areas_block("ai objectives#42[3]/tasks#7[0]/areas#12"), Some((3, 0)));
    assert_eq!(task_areas_block("ai objectives[3]/tasks[2]/direction"), None);
    assert_eq!(task_areas_block("ai objectives[3]/tasks[2]/areas[0]/zone"), None);
    assert_eq!(task_areas_block("zones[1]/areas"), None);
}

/// The name of the objective `field` (an objectives-block index) names, or
/// `None` for none.
fn named_objective(tag: &TagFile, index: i64) -> Option<String> {
    usize::try_from(index).ok().and_then(|o| objective(tag, o)).map(|o| text_of(&o, "name"))
}

/// Each squad's initial objective, by name.
fn squads_initial_objectives(tag: &TagFile) -> Vec<Option<String>> {
    let Some(squads) = tag.root().field("squads").and_then(|f| f.as_block()) else { return Vec::new() };
    squads.iter().map(|squad| named_objective(tag, squad.read_block_index("initial objective").into())).collect()
}

#[test]
fn delete_an_objective_repairs_what_names_objectives() {
    for (game, path, mut tag) in kit_scenarios() {
        let count = objective_count(&tag);
        if count < 3 {
            continue;
        }
        let targets = IndexTargets::load(definition(game)).unwrap();
        let gone = text_of(&objective(&tag, 1).unwrap(), "name");
        let before = squads_initial_objectives(&tag);
        delete_objective(&mut tag, 1, &targets).unwrap();
        assert_eq!(objective_count(&tag), count - 1, "{}", path.display());
        let after = squads_initial_objectives(&tag);
        assert_eq!(before.len(), after.len());
        for (was, now) in before.iter().zip(&after) {
            match was {
                Some(name) if *name == gone => assert_eq!(now, &None, "{}", path.display()),
                was => assert_eq!(was, now, "{}: a squad's objective moved with it", path.display()),
            }
        }
        let back = TagFile::read_from_bytes(&tag.write_to_bytes().unwrap()).unwrap();
        assert_eq!(objective_count(&back), count - 1);
    }
}

#[test]
fn duplicate_an_objective_with_its_tasks() {
    for (_, path, mut tag) in kit_scenarios() {
        if objective_count(&tag) == 0 {
            continue;
        }
        let count = objective_count(&tag);
        let name = text_of(&objective(&tag, 0).unwrap(), "name");
        let tree = read_task_tree(objective(&tag, 0).unwrap()).unwrap();
        let at = duplicate_objective(&mut tag, 0).unwrap();
        assert_eq!(at, count, "{}", path.display());
        let copy = objective(&tag, at).unwrap();
        assert_eq!(text_of(&copy, "name"), format!("{name}_copy"));
        assert_eq!(read_task_tree(copy).unwrap(), tree, "{}", path.display());
        assert_eq!(objective_folder(&tag, at), objective_folder(&tag, 0));
        let again = duplicate_objective(&mut tag, at).unwrap();
        assert_eq!(text_of(&objective(&tag, again).unwrap(), "name"), format!("{name}_copy2"));
    }
}

#[test]
fn paste_an_objective_into_another_scenario() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let from = TagFile::read(tags.join("levels/solo/m10/m10.scenario")).unwrap();
    let targets = IndexTargets::load(definition("haloreach_mcc")).unwrap();
    // obj_3kiva01c_cov: areas, a squad filter-free tree, conditions.
    let copy = copy_objective(&from, 14).unwrap();
    let source_tree = read_task_tree(objective(&from, 14).unwrap()).unwrap();
    let some = ObjectivePaste { squads: true, conditions: true, ..ObjectivePaste::default() };
    for how in [ObjectivePaste::default(), ObjectivePaste::ALL, some] {
        let mut to = TagFile::read(tags.join("levels/solo/m20/m20.scenario")).unwrap();
        let count = objective_count(&to);
        let name = free_objective_name(&to, &copy.name);
        let (at, cleared) = paste_objective(&mut to, &copy, &name, how, Some(0), None, &targets).unwrap();
        assert_eq!(at, count);
        let pasted = objective(&to, at).unwrap();
        assert_eq!(text_of(&pasted, "name"), "obj_3kiva01c_cov");
        assert_eq!(read_task_tree(pasted).unwrap(), source_tree, "{how:?}: the tree is kept");
        let tasks = pasted.field("tasks").unwrap().as_block().unwrap();
        let blocks = |name: &str| tasks.iter().map(|t| t.field(name).unwrap().as_block().unwrap().len()).sum::<usize>();
        if how == ObjectivePaste::default() {
            assert_eq!(pasted.read_block_index("zone index"), 0);
            assert_eq!(blocks("areas") + blocks("direction") + blocks("activation script"), 0);
            for task in tasks.iter() {
                assert_eq!(task.read_block_index("follow squad"), -1);
                assert_eq!(text_of(&task, "Entry Script"), "");
            }
            assert!(cleared.is_empty());
        } else if how == ObjectivePaste::ALL {
            assert!(blocks("areas") > 0, "everything keeps the areas");
            assert!(blocks("activation script") > 0);
            // Whatever is still set names something that exists.
            for path in &cleared {
                assert!(path.starts_with("ai objectives#"), "{path}");
            }
        } else {
            // Conditions kept; zone, areas and directions not.
            assert_eq!(pasted.read_block_index("zone index"), 0);
            assert_eq!(blocks("areas") + blocks("direction"), 0);
            assert!(blocks("activation script") > 0);
            assert_eq!(blocks("activation script"), {
                let source = objective(&from, 14).unwrap();
                let tasks = source.field("tasks").unwrap().as_block().unwrap();
                tasks.iter().map(|t| t.field("activation script").unwrap().as_block().unwrap().len()).sum::<usize>()
            });
        }
        let back = TagFile::read_from_bytes(&to.write_to_bytes().unwrap()).unwrap();
        assert_eq!(objective_count(&back), count + 1);
    }
}


/// Every kit game: each objective pastes back into its own scenario with
/// nothing, everything, or squads and conditions kept. The tree is the
/// same, what is not kept is gone, and the tag writes and reads back.
#[test]
fn kit_objectives_paste_with_every_choice() {
    for (game, path, from) in kit_scenarios() {
        let targets = IndexTargets::load(definition(game)).unwrap();
        let some = ObjectivePaste { squads: true, conditions: true, ..ObjectivePaste::default() };
        let mut pasted_count = 0;
        for o in 0..objective_count(&from) {
            let copy = copy_objective(&from, o).unwrap();
            let tree = read_task_tree(objective(&from, o).unwrap()).unwrap();
            for how in [ObjectivePaste::default(), ObjectivePaste::ALL, some] {
                let mut to = from.clone();
                let count = objective_count(&to);
                let name = free_objective_name(&to, &copy.name);
                let (at, _) = paste_objective(&mut to, &copy, &name, how, Some(0), None, &targets)
                    .unwrap_or_else(|e| panic!("{}: objective {o} {how:?}: {e:?}", path.display()));
                let pasted = objective(&to, at).unwrap();
                assert_eq!(read_task_tree(pasted).unwrap(), tree, "{}: objective {o} {how:?}", path.display());
                let tasks = pasted.field("tasks").unwrap().as_block().unwrap();
                let blocks = |name: &str| tasks.iter().filter_map(|t| t.field(name)?.as_block().map(|b| b.len())).sum::<usize>();
                if !how.zone_and_areas {
                    assert_eq!(blocks("areas"), 0, "{}: objective {o} {how:?}", path.display());
                }
                if !how.conditions {
                    assert_eq!(blocks("activation script"), 0, "{}: objective {o} {how:?}", path.display());
                }
                if !how.squads {
                    for task in tasks.iter() {
                        assert_eq!(task.read_block_index("follow squad"), -1);
                    }
                }
                let back = TagFile::read_from_bytes(&to.write_to_bytes().unwrap()).unwrap();
                assert_eq!(objective_count(&back), count + 1);
                pasted_count += 1;
            }
        }
        println!("{game} {}: {pasted_count} pastes", path.display());
        assert!(pasted_count > 0);
    }
}

/// A copy from a scenario whose layout tables sit in another order (one
/// Sapien saved) pastes by field name, landing the same values a
/// same-layout paste does.
#[test]
fn paste_an_objective_across_layouts() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let m10 = TagFile::read(tags.join("levels/solo/m10/m10.scenario")).unwrap();
    let targets = IndexTargets::load(definition("haloreach_mcc")).unwrap();
    let copy = copy_objective(&m10, 14).unwrap();
    // Through the names, as if the layouts disagreed.
    let mut by_name = TagFile::read(tags.join("levels/solo/m20/m20.scenario")).unwrap();
    let at = objective_count(&by_name);
    {
        let mut root = by_name.root_mut();
        let mut field = root.field_mut(OBJECTIVES_BLOCK).unwrap();
        let mut block = field.as_block_mut().unwrap();
        let added = block.add_element();
        let mut element = block.element_mut(added).unwrap();
        assert_eq!(write_named(&mut element, &copy.values, ""), Vec::<String>::new());
    }
    // As the paste below does: no folder (m20 has fewer than m10).
    set_objective_folder(&mut by_name, at, None).unwrap();
    let mut by_snapshot = TagFile::read(tags.join("levels/solo/m20/m20.scenario")).unwrap();
    let (snap_at, notes) = paste_objective(&mut by_snapshot, &copy, &copy.name, ObjectivePaste::ALL, None, None, &targets).unwrap();
    assert_eq!(snap_at, at);
    assert!(notes.is_empty(), "{notes:?}");
    let a = format!("{:#?}", read_named(objective(&by_name, at).unwrap()));
    let b = format!("{:#?}", read_named(objective(&by_snapshot, at).unwrap()));
    assert_same_lines(&a, &b, "by name vs snapshot");
}

/// Fail at the first line where `a` and `b` differ, with a little context.
fn assert_same_lines(a: &str, b: &str, what: &str) {
    let (a, b): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
    if let Some(i) = (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i)) {
        let from = i.saturating_sub(12);
        panic!(
            "{what}: line {i}\n--- a\n{}\n--- b\n{}",
            a[from..(i + 3).min(a.len())].join("\n"),
            b[from..(i + 3).min(b.len())].join("\n")
        );
    }
}

/// The scenario Sapien saved (`m10_deltest`, when it is there) lays its
/// tables out unlike Tool's m20, so the paste takes the name route.
#[test]
fn paste_an_objective_from_a_sapien_save() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let path = tags.join("levels/solo/m10/m10_deltest.scenario");
    if !path.is_file() {
        return;
    }
    let from = TagFile::read(&path).unwrap();
    let mut to = TagFile::read(tags.join("levels/solo/m20/m20.scenario")).unwrap();
    let targets = IndexTargets::load(definition("haloreach_mcc")).unwrap();
    let copy = copy_objective(&from, 14).unwrap();
    let (at, notes) = paste_objective(&mut to, &copy, "pasted", ObjectivePaste::default(), Some(0), None, &targets).unwrap();
    assert!(notes.is_empty(), "{notes:?}");
    let pasted = objective(&to, at).unwrap();
    assert_eq!(text_of(&pasted, "name"), "pasted");
    assert_eq!(pasted.field("tasks").and_then(|f| f.as_block()).map(|b| b.len()), Some(copy.task_count));
    let back = TagFile::read_from_bytes(&to.write_to_bytes().unwrap()).unwrap();
    assert_eq!(objective_count(&back), at + 1);
}

/// A click on an area adds it to the task; a second takes it out again,
/// leaving the task's other areas as they were.
#[test]
fn toggle_a_task_area() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let mut tag = TagFile::read(tags.join("levels/solo/m10/m10.scenario")).unwrap();
    let areas = |tag: &TagFile| -> Vec<(i16, i16)> {
        let objective = objective(tag, 0).unwrap();
        let tasks = objective.field("tasks").and_then(|f| f.as_block()).unwrap();
        let task = tasks.element(0).unwrap();
        task.field("areas").and_then(|f| f.as_block()).unwrap().iter().map(|a| (a.read_block_index("zone"), a.read_block_index("area"))).collect()
    };
    let before = areas(&tag);
    assert!(toggle_task_area(&mut tag, 0, 0, 0, 7).unwrap());
    let mut expected = before.clone();
    expected.push((0, 7));
    assert_eq!(areas(&tag), expected);
    assert!(!toggle_task_area(&mut tag, 0, 0, 0, 7).unwrap());
    assert_eq!(areas(&tag), before);
    assert!(toggle_task_area(&mut tag, 0, 99, 0, 7).is_err());
}
