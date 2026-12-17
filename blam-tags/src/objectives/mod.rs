//! AI objectives: the task tree of a scenario's `ai objectives`, as Sapien's
//! objectives window edits it.
//!
//! An objective's `tasks` block is flat and in the order the tasks were made.
//! The tree lives in four hidden fields on every task — `parent`,
//! `first_child`, `next_sibling` and `priority` — plus the objective's
//! `first task index`, the head of its top-level chain. In every stock
//! scenario of the H3, ODST, Reach and H4 kits:
//!
//! - each sibling chain runs from the highest priority to the lowest, ties
//!   allowed;
//! - `priority` ranks a task among its siblings only (stock values run from
//!   about 90 to 100), so a child can be above or below its parent;
//! - `first task index` names the first task of the top-level chain;
//! - every task is reached from it, and each task's `parent` names the task
//!   whose chain holds it.
//!
//! [`TaskTree`] holds that tree as ordered child lists and rebuilds the four
//! fields from them, so a move never touches the block's order. Its moves are
//! Sapien's (checked against Reach's Sapien saving m10 and ff_echoes).
//! Sapien shows each run of equal-priority siblings as one coloured block, a
//! priority level. Ctrl+Up and Ctrl+Down split a task out of a shared level
//! into its own level just above or below, or move a task that is alone into
//! the neighbouring level; the siblings are then renumbered so that levels
//! step down by one from the top level's priority. Ctrl+Right and Ctrl+Left
//! set the moved task's priority from its new neighbours. The layout is the
//! same in all four games; only the fields around it differ.

use crate::tag_files::tag_group_editing::block_references::{BlockElementRemap, remap_block_index_references};
use crate::tag_files::tag_group_editing::block_index_targets::IndexTargets;
use crate::{StringIdData, TagBlockElement, TagFieldData, TagFile, TagStruct, TagStructMut};

#[cfg(test)]
mod tests;

/// The scenario's block of objectives.
pub const OBJECTIVES_BLOCK: &str = "ai objectives";

/// The priority a task gets when nothing around it says otherwise: the top of
/// the range stock tasks use.
pub const DEFAULT_PRIORITY: i16 = 100;

/// One task's place in the tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskNode {
    /// Its rank among its siblings: higher first.
    pub priority: i16,
    /// The task whose chain holds it, or `None` at the top level.
    pub parent: Option<usize>,
    /// Its children, highest priority first.
    pub children: Vec<usize>,
}

/// The four tree fields of one task, as stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskLinks {
    pub priority: i16,
    pub parent: i16,
    pub first_child: i16,
    pub next_sibling: i16,
}

/// What is wrong with an objective's stored tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskTreeError {
    /// A link names a task past the end of the block.
    LinkOutOfRange { task: Option<usize>, field: &'static str, value: i16, len: usize },
    /// A task is reached twice: a chain loops or two chains share it.
    ReachedTwice { task: usize },
    /// A task's `parent` is not the task whose chain holds it.
    ParentMismatch { task: usize, stored: i16, expected: i16 },
    /// A chain rises in priority: `task` ranks above the sibling before it.
    PriorityOrder { task: usize, previous: usize },
    /// Tasks no chain reaches.
    Unreached { tasks: Vec<usize> },
    /// The objective has no `tasks` block, or a task lacks a tree field.
    MissingField { field: &'static str },
}

impl std::fmt::Display for TaskTreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LinkOutOfRange { task: Some(task), field, value, len } => {
                write!(f, "task {task}'s {field} is {value}, past the {len} tasks")
            }
            Self::LinkOutOfRange { task: None, field, value, len } => {
                write!(f, "the objective's {field} is {value}, past the {len} tasks")
            }
            Self::ReachedTwice { task } => write!(f, "task {task} is reached twice"),
            Self::ParentMismatch { task, stored, expected } => {
                write!(f, "task {task}'s parent is {stored}, but it is in {expected}'s chain")
            }
            Self::PriorityOrder { task, previous } => {
                write!(f, "task {task} outranks task {previous}, which comes before it")
            }
            Self::Unreached { tasks } => write!(f, "no chain reaches tasks {tasks:?}"),
            Self::MissingField { field } => write!(f, "no `{field}` field"),
        }
    }
}

impl std::error::Error for TaskTreeError {}

/// Why an edit was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskEditError {
    /// No task with this index.
    NoSuchTask(usize),
    /// The move would put a task under itself or one of its descendants.
    WouldCycle { task: usize, parent: usize },
}

impl std::fmt::Display for TaskEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchTask(task) => write!(f, "there is no task {task}"),
            Self::WouldCycle { task, parent } => write!(f, "task {parent} is task {task} or below it"),
        }
    }
}

impl std::error::Error for TaskEditError {}

/// An objective's tasks as a tree. Task numbers are their indices in the
/// `tasks` block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskTree {
    nodes: Vec<TaskNode>,
    roots: Vec<usize>,
}

impl TaskTree {
    /// The tree the stored links describe. `first_task` is the objective's
    /// `first task index`; `links[n]` is task `n`'s fields.
    pub fn from_links(first_task: i16, links: &[TaskLinks]) -> Result<Self, TaskTreeError> {
        let len = links.len();
        let index = |task: Option<usize>, field: &'static str, value: i16| -> Result<Option<usize>, TaskTreeError> {
            match usize::try_from(value) {
                Err(_) => Ok(None),
                Ok(n) if n < len => Ok(Some(n)),
                Ok(_) => Err(TaskTreeError::LinkOutOfRange { task, field, value, len }),
            }
        };
        let mut nodes: Vec<TaskNode> = links
            .iter()
            .map(|l| TaskNode { priority: l.priority, parent: None, children: Vec::new() })
            .collect();
        let mut reached = vec![false; len];
        // Each chain is walked once, from the head its parent (or the
        // objective) names; a task reached twice ends the walk, so a loop
        // cannot run forever.
        let chain = |head: Option<usize>, parent: Option<usize>, reached: &mut Vec<bool>| -> Result<Vec<usize>, TaskTreeError> {
            let mut out: Vec<usize> = Vec::new();
            let mut at = head;
            while let Some(task) = at {
                if std::mem::replace(&mut reached[task], true) {
                    return Err(TaskTreeError::ReachedTwice { task });
                }
                let expected = parent.map_or(-1, |p| p as i16);
                if links[task].parent != expected {
                    return Err(TaskTreeError::ParentMismatch { task, stored: links[task].parent, expected });
                }
                if let Some(&previous) = out.last()
                    && links[task].priority > links[previous].priority
                {
                    return Err(TaskTreeError::PriorityOrder { task, previous });
                }
                out.push(task);
                at = index(Some(task), "next_sibling", links[task].next_sibling)?;
            }
            Ok(out)
        };
        let roots = chain(index(None, "first task index", first_task)?, None, &mut reached)?;
        let mut pending = roots.clone();
        while let Some(task) = pending.pop() {
            let head = index(Some(task), "first_child", links[task].first_child)?;
            let children = chain(head, Some(task), &mut reached)?;
            for &child in &children {
                nodes[child].parent = Some(task);
            }
            pending.extend(children.iter().copied());
            nodes[task].children = children;
        }
        let unreached: Vec<usize> = (0..len).filter(|&t| !reached[t]).collect();
        if !unreached.is_empty() {
            return Err(TaskTreeError::Unreached { tasks: unreached });
        }
        Ok(Self { nodes, roots })
    }

    /// A tree built from each task's `parent` and `priority` alone, for an
    /// objective whose chains are broken: siblings ordered by priority, then
    /// by block order. A parent out of range or a loop of parents puts the
    /// task at the top level.
    pub fn from_parents(parents: &[i16], priorities: &[i16]) -> Self {
        let len = parents.len().min(priorities.len());
        let mut parent: Vec<Option<usize>> = parents[..len]
            .iter()
            .map(|&p| usize::try_from(p).ok().filter(|&p| p < len))
            .collect();
        // Break any loop of parents by lifting the task that closes it.
        for start in 0..len {
            let mut seen = vec![false; len];
            let mut at = start;
            seen[at] = true;
            while let Some(p) = parent[at] {
                if seen[p] {
                    parent[at] = None;
                    break;
                }
                seen[p] = true;
                at = p;
            }
        }
        let mut nodes: Vec<TaskNode> = (0..len)
            .map(|t| TaskNode { priority: priorities[t], parent: parent[t], children: Vec::new() })
            .collect();
        let mut roots = Vec::new();
        for (t, &p) in parent.iter().enumerate() {
            match p {
                Some(p) => nodes[p].children.push(t),
                None => roots.push(t),
            }
        }
        let by_rank = |nodes: &[TaskNode], list: &mut Vec<usize>| {
            list.sort_by(|&a, &b| nodes[b].priority.cmp(&nodes[a].priority).then(a.cmp(&b)));
        };
        by_rank(&nodes, &mut roots);
        for t in 0..len {
            let mut children = std::mem::take(&mut nodes[t].children);
            by_rank(&nodes, &mut children);
            nodes[t].children = children;
        }
        Self { nodes, roots }
    }

    /// The links that store this tree: the objective's `first task index`
    /// and each task's fields.
    pub fn to_links(&self) -> (i16, Vec<TaskLinks>) {
        let as_index = |t: Option<usize>| t.map_or(-1, |t| t as i16);
        let mut links: Vec<TaskLinks> = self
            .nodes
            .iter()
            .map(|n| TaskLinks {
                priority: n.priority,
                parent: as_index(n.parent),
                first_child: as_index(n.children.first().copied()),
                next_sibling: -1,
            })
            .collect();
        for list in std::iter::once(&self.roots).chain(self.nodes.iter().map(|n| &n.children)) {
            for pair in list.windows(2) {
                links[pair[0]].next_sibling = pair[1] as i16;
            }
        }
        (as_index(self.roots.first().copied()), links)
    }

    /// How many tasks the tree holds.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the objective has no tasks.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The top-level tasks, highest priority first.
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    /// One task's place in the tree.
    pub fn node(&self, task: usize) -> Option<&TaskNode> {
        self.nodes.get(task)
    }

    /// The tasks under `parent` (the top level for `None`), highest priority
    /// first.
    pub fn children(&self, parent: Option<usize>) -> &[usize] {
        match parent {
            None => &self.roots,
            Some(p) => self.nodes.get(p).map_or(&[], |n| &n.children),
        }
    }

    /// Every task in display order: depth first, each list highest priority
    /// first, with its depth (0 at the top level).
    pub fn walk(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(self.nodes.len());
        let mut stack: Vec<(usize, usize)> = self.roots.iter().rev().map(|&t| (t, 0)).collect();
        while let Some((task, depth)) = stack.pop() {
            out.push((task, depth));
            stack.extend(self.nodes[task].children.iter().rev().map(|&c| (c, depth + 1)));
        }
        out
    }

    /// Whether `task` is `ancestor` or below it.
    pub fn is_within(&self, task: usize, ancestor: usize) -> bool {
        let mut at = Some(task);
        while let Some(t) = at {
            if t == ancestor {
                return true;
            }
            at = self.nodes.get(t).and_then(|n| n.parent);
        }
        false
    }

    fn check(&self, task: usize) -> Result<(), TaskEditError> {
        if task < self.nodes.len() { Ok(()) } else { Err(TaskEditError::NoSuchTask(task)) }
    }

    fn list_mut(&mut self, parent: Option<usize>) -> &mut Vec<usize> {
        match parent {
            None => &mut self.roots,
            Some(p) => &mut self.nodes[p].children,
        }
    }

    /// Take `task` out of its parent's list; returns where it was.
    fn detach(&mut self, task: usize) -> usize {
        let parent = self.nodes[task].parent;
        let list = self.list_mut(parent);
        let at = list.iter().position(|&t| t == task).expect("a task is in its parent's list");
        list.remove(at);
        at
    }

    /// Put `task` into `parent`'s list at `at`, its priority clamped between
    /// its new neighbours' so the list stays in order.
    fn attach(&mut self, task: usize, parent: Option<usize>, at: usize) {
        let list = match parent {
            None => &self.roots,
            Some(p) => &self.nodes[p].children,
        };
        let at = at.min(list.len());
        let upper = at.checked_sub(1).map_or(i16::MAX, |i| self.nodes[list[i]].priority);
        let lower = list.get(at).map_or(i16::MIN, |&t| self.nodes[t].priority);
        let node = &mut self.nodes[task];
        node.priority = node.priority.clamp(lower, upper);
        node.parent = parent;
        self.list_mut(parent).insert(at, task);
    }

    /// `task`'s siblings (itself included) grouped into priority levels, the
    /// runs of equal priority Sapien draws as one coloured block, highest
    /// first; and which level holds `task`.
    fn levels_of(&self, task: usize) -> (Vec<Vec<usize>>, usize) {
        let mut levels: Vec<Vec<usize>> = Vec::new();
        for &t in self.children(self.nodes[task].parent) {
            match levels.last_mut() {
                Some(level) if self.nodes[level[0]].priority == self.nodes[t].priority => level.push(t),
                _ => levels.push(vec![t]),
            }
        }
        let at = levels.iter().position(|level| level.contains(&task)).expect("a task is in its parent's list");
        (levels, at)
    }

    /// Store `levels` as `parent`'s list, numbered as Sapien numbers them:
    /// the top level keeps the old top priority, each one below one less.
    fn set_levels(&mut self, parent: Option<usize>, levels: Vec<Vec<usize>>, top: i16) {
        let mut list = Vec::new();
        for (rank, level) in levels.into_iter().enumerate() {
            let priority = top.saturating_sub(rank as i16);
            for t in level {
                self.nodes[t].priority = priority;
                list.push(t);
            }
        }
        *self.list_mut(parent) = list;
    }

    /// Sapien's Ctrl+Up. A task sharing its priority level is split out into
    /// a level of its own just above the rest; a task alone in its level
    /// joins the level above, after the tasks already there. Siblings are
    /// then renumbered so levels step down by one from the top level's
    /// priority. `false` when it is alone in the top level.
    pub fn move_up(&mut self, task: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        let parent = self.nodes[task].parent;
        let top = self.nodes[self.children(parent)[0]].priority;
        let (mut levels, at) = self.levels_of(task);
        if levels[at].len() > 1 {
            levels[at].retain(|&t| t != task);
            levels.insert(at, vec![task]);
        } else if at > 0 {
            levels.remove(at);
            levels[at - 1].push(task);
        } else {
            return Ok(false);
        }
        self.set_levels(parent, levels, top);
        Ok(true)
    }

    /// Sapien's Ctrl+Down. A task sharing its priority level is split out
    /// into a level of its own just below the rest; a task alone in its
    /// level joins the level below, after the tasks already there. Siblings
    /// are renumbered as [`Self::move_up`] does. `false` when it is alone in
    /// the bottom level.
    pub fn move_down(&mut self, task: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        let parent = self.nodes[task].parent;
        let top = self.nodes[self.children(parent)[0]].priority;
        let (mut levels, at) = self.levels_of(task);
        if levels[at].len() > 1 {
            levels[at].retain(|&t| t != task);
            levels.insert(at + 1, vec![task]);
        } else if at + 1 < levels.len() {
            levels.remove(at);
            levels[at].push(task);
        } else {
            return Ok(false);
        }
        self.set_levels(parent, levels, top);
        Ok(true)
    }

    /// The priority level (0 = highest) of `task` among its siblings, and how
    /// many levels its list has: what Sapien's coloured blocks show.
    pub fn priority_level(&self, task: usize) -> Option<(usize, usize)> {
        self.check(task).ok()?;
        let (levels, at) = self.levels_of(task);
        Some((at, levels.len()))
    }

    /// Sapien's Ctrl+Right: make `task` the last child of the sibling above
    /// it, tying the last child already there, or at [`DEFAULT_PRIORITY`]
    /// when it is the only one. `false` when it is first in its list.
    pub fn indent(&mut self, task: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        let parent = self.nodes[task].parent;
        let list = self.children(parent);
        let at = list.iter().position(|&t| t == task).expect("a task is in its parent's list");
        let Some(&new_parent) = at.checked_sub(1).map(|i| &list[i]) else {
            return Ok(false);
        };
        self.move_into(task, new_parent)
    }

    /// Sapien's Ctrl+Left: make `task` the sibling just below its parent,
    /// tying the parent's priority. `false` at the top level.
    pub fn outdent(&mut self, task: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        let Some(parent) = self.nodes[task].parent else {
            return Ok(false);
        };
        let grandparent = self.nodes[parent].parent;
        self.detach(task);
        let at = self.children(grandparent).iter().position(|&t| t == parent).expect("parent is listed") + 1;
        self.nodes[task].priority = self.nodes[parent].priority;
        self.attach(task, grandparent, at);
        Ok(true)
    }

    /// Move `task` (with everything under it) into `parent`'s list at `at`
    /// (clamped to the list's end). Its priority is kept where it fits
    /// between its new neighbours and clamped to them where it doesn't.
    pub fn move_to(&mut self, task: usize, parent: Option<usize>, at: usize) -> Result<(), TaskEditError> {
        self.check(task)?;
        if let Some(p) = parent {
            self.check(p)?;
            if self.is_within(p, task) {
                return Err(TaskEditError::WouldCycle { task, parent: p });
            }
        }
        self.detach(task);
        self.attach(task, parent, at);
        Ok(())
    }

    /// Drop `task` (with everything under it) onto `parent`'s row: it becomes
    /// `parent`'s last child, tying the last child already there, or at
    /// [`DEFAULT_PRIORITY`] when it is the only one, as Ctrl+Right places it.
    /// `false` when it is already there.
    pub fn move_into(&mut self, task: usize, parent: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        self.check(parent)?;
        if self.is_within(parent, task) {
            return Err(TaskEditError::WouldCycle { task, parent });
        }
        if self.nodes[parent].children.last() == Some(&task) {
            return Ok(false);
        }
        self.detach(task);
        let siblings = &self.nodes[parent].children;
        let end = siblings.len();
        self.nodes[task].priority = siblings.last().map_or(DEFAULT_PRIORITY, |&t| self.nodes[t].priority);
        self.attach(task, Some(parent), end);
        Ok(true)
    }

    /// Drop `task` (with everything under it) between two rows of `parent`'s
    /// list: before the task now at `at`, or at the end past the last. Its
    /// priority is kept where it fits between its new neighbours and clamped
    /// to them where it doesn't, so a drag changes no more than it must.
    /// Dropping a task where it already is changes nothing.
    pub fn move_between(&mut self, task: usize, parent: Option<usize>, at: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        if let Some(p) = parent {
            self.check(p)?;
            if self.is_within(p, task) {
                return Err(TaskEditError::WouldCycle { task, parent: p });
            }
        }
        // `at` counts the list as shown, with `task` still in it.
        let list = self.children(parent);
        let at = at.min(list.len());
        let current = list.iter().position(|&t| t == task);
        if self.nodes[task].parent == parent && current.is_some_and(|i| at == i || at == i + 1) {
            return Ok(false);
        }
        let at = match current {
            Some(i) if self.nodes[task].parent == parent && i < at => at - 1,
            _ => at,
        };
        self.detach(task);
        self.attach(task, parent, at);
        Ok(true)
    }

    /// Put `task` into `parent`'s list at `at` as a priority level of its
    /// own: a level it lands inside is split around it, and the list is
    /// renumbered as Sapien numbers levels (the top level keeps the list's
    /// top priority `top`, as it was before the task moved, and each one
    /// below is one less). An empty list leaves the task's priority as it
    /// was.
    fn insert_own_level(&mut self, task: usize, parent: Option<usize>, at: usize, top: i16) {
        if self.children(parent).is_empty() {
            self.nodes[task].parent = parent;
            self.list_mut(parent).push(task);
            return;
        }
        self.insert_levels(parent, at, vec![vec![task]], top);
    }

    /// A drag's drop between two rows of `parent`'s list: before the task now
    /// at `at` (counting the list as shown, `task` still in it), or at the
    /// end past the last. Unlike [`Self::move_between`], the task takes a
    /// priority level of its own there, splitting a level it lands inside,
    /// so its place in the list is its rank; [`Self::toggle_tie`] can then
    /// tie it with a neighbour. Dropping a task where it already is changes
    /// nothing.
    pub fn drop_between(&mut self, task: usize, parent: Option<usize>, at: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        if let Some(p) = parent {
            self.check(p)?;
            if self.is_within(p, task) {
                return Err(TaskEditError::WouldCycle { task, parent: p });
            }
        }
        let list = self.children(parent);
        let at = at.min(list.len());
        let current = list.iter().position(|&t| t == task);
        let same_list = self.nodes[task].parent == parent;
        if same_list && current.is_some_and(|i| at == i || at == i + 1) {
            return Ok(false);
        }
        let at = match current {
            Some(i) if same_list && i < at => at - 1,
            _ => at,
        };
        let top = self.top_priority(parent);
        self.detach(task);
        self.insert_own_level(task, parent, at, top);
        Ok(true)
    }

    /// A drag's drop onto `parent`'s row: `task` becomes `parent`'s last
    /// child, in a priority level of its own below the children already
    /// there. `false` when it is already there.
    pub fn drop_into(&mut self, task: usize, parent: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        self.check(parent)?;
        if self.is_within(parent, task) {
            return Err(TaskEditError::WouldCycle { task, parent });
        }
        if self.nodes[parent].children.last() == Some(&task) {
            return Ok(false);
        }
        let top = self.top_priority(Some(parent));
        self.detach(task);
        let end = self.nodes[parent].children.len();
        self.insert_own_level(task, Some(parent), end, top);
        Ok(true)
    }

    /// The priority of the first task in `parent`'s list, or the default for
    /// an empty one.
    fn top_priority(&self, parent: Option<usize>) -> i16 {
        self.children(parent).first().map_or(DEFAULT_PRIORITY, |&t| self.nodes[t].priority)
    }

    /// The sibling just below `task` and whether the two share a priority
    /// level, or `None` when `task` is last in its list: the gap
    /// [`Self::toggle_tie`] acts on.
    pub fn tie_below(&self, task: usize) -> Option<(usize, bool)> {
        self.check(task).ok()?;
        let list = self.children(self.nodes[task].parent);
        let at = list.iter().position(|&t| t == task)?;
        let below = *list.get(at + 1)?;
        Some((below, self.nodes[below].priority == self.nodes[task].priority))
    }

    /// Toggle the gap between `task` and the sibling just below it: when the
    /// two share a priority level, split the level there (the tasks from
    /// the lower one on form their own level); when they don't, join the
    /// two levels into one. The list is then renumbered as Sapien numbers
    /// levels. `false` when `task` is last in its list.
    pub fn toggle_tie(&mut self, task: usize) -> Result<bool, TaskEditError> {
        self.check(task)?;
        let Some((below, tied)) = self.tie_below(task) else { return Ok(false) };
        let parent = self.nodes[task].parent;
        let top = self.nodes[self.children(parent)[0]].priority;
        let (mut levels, at) = self.levels_of(task);
        if tied {
            let split = levels[at].iter().position(|&t| t == below).expect("tied tasks share a level");
            let rest = levels[at].split_off(split);
            levels.insert(at + 1, rest);
        } else {
            let next = levels.remove(at + 1);
            levels[at].extend(next);
        }
        self.set_levels(parent, levels, top);
        Ok(true)
    }

    /// Give `task` a new priority and move it to its place among its
    /// siblings: first of any it now ties with when raised, last when
    /// lowered. `false` when the priority is unchanged.
    pub fn set_priority(&mut self, task: usize, priority: i16) -> Result<bool, TaskEditError> {
        self.check(task)?;
        let old = self.nodes[task].priority;
        if old == priority {
            return Ok(false);
        }
        let parent = self.nodes[task].parent;
        self.detach(task);
        let nodes = &self.nodes;
        let list = self.children(parent);
        let at = if priority > old {
            list.iter().position(|&t| nodes[t].priority <= priority)
        } else {
            list.iter().position(|&t| nodes[t].priority < priority)
        }
        .unwrap_or(list.len());
        self.nodes[task].priority = priority;
        self.nodes[task].parent = parent;
        self.list_mut(parent).insert(at, task);
        Ok(true)
    }

    /// Add a task numbered `self.len()` (the next block element) to
    /// `parent`'s list at `at`. At the end of a list it ranks one step below
    /// the last task there, as Sapien adds them; elsewhere, or in an empty
    /// list, it gets [`DEFAULT_PRIORITY`] clamped between its neighbours.
    /// Returns its number.
    pub fn push(&mut self, parent: Option<usize>, at: usize) -> Result<usize, TaskEditError> {
        if let Some(p) = parent {
            self.check(p)?;
        }
        let list = self.children(parent);
        let priority = match list.last() {
            Some(&last) if at >= list.len() => self.nodes[last].priority.saturating_sub(1),
            _ => DEFAULT_PRIORITY,
        };
        let task = self.nodes.len();
        self.nodes.push(TaskNode { priority, parent, children: Vec::new() });
        self.attach(task, parent, at);
        Ok(task)
    }

    /// Remove `task` and everything under it, renumbering the rest as the
    /// block closes up. Returns the removed numbers, ascending.
    pub fn remove_subtree(&mut self, task: usize) -> Result<Vec<usize>, TaskEditError> {
        self.remove_subtrees(&[task])
    }

    /// Remove each of `tasks` and everything under it, as one edit: a task
    /// under another of them goes with that one. The rest are renumbered as
    /// the block closes up. Returns the removed numbers, ascending.
    pub fn remove_subtrees(&mut self, tasks: &[usize]) -> Result<Vec<usize>, TaskEditError> {
        for &task in tasks {
            self.check(task)?;
        }
        let tops: Vec<usize> = self.tops(tasks);
        let mut removed = tops.clone();
        let mut i = 0;
        while i < removed.len() {
            removed.extend(self.nodes[removed[i]].children.iter().copied());
            i += 1;
        }
        removed.sort_unstable();
        for &top in &tops {
            self.detach(top);
        }
        let mut new_index = vec![None; self.nodes.len()];
        let mut next = 0;
        for (old, slot) in new_index.iter_mut().enumerate() {
            if removed.binary_search(&old).is_err() {
                *slot = Some(next);
                next += 1;
            }
        }
        let map = |t: usize| new_index[t].expect("kept tasks only point at kept tasks");
        let nodes = std::mem::take(&mut self.nodes);
        self.nodes = nodes
            .into_iter()
            .enumerate()
            .filter(|(old, _)| new_index[*old].is_some())
            .map(|(_, n)| TaskNode {
                priority: n.priority,
                parent: n.parent.map(map),
                children: n.children.into_iter().map(map).collect(),
            })
            .collect();
        self.roots = self.roots.iter().map(|&t| map(t)).collect();
        Ok(removed)
    }

    /// Those of `tasks` that are not under another of them, once each, in
    /// display order.
    fn tops(&self, tasks: &[usize]) -> Vec<usize> {
        let chosen: std::collections::HashSet<usize> = tasks.iter().copied().collect();
        self.walk()
            .into_iter()
            .map(|(t, _)| t)
            .filter(|&t| chosen.contains(&t))
            .filter(|&t| {
                let mut at = self.nodes[t].parent;
                while let Some(p) = at {
                    if chosen.contains(&p) {
                        return false;
                    }
                    at = self.nodes[p].parent;
                }
                true
            })
            .collect()
    }

    /// Add a task numbered `self.len()` to `parent`'s list at `at`, its
    /// priority `priority` clamped between its new neighbours'.
    fn push_with_priority(&mut self, parent: Option<usize>, at: usize, priority: i16) -> usize {
        let task = self.nodes.len();
        self.nodes.push(TaskNode { priority, parent, children: Vec::new() });
        self.attach(task, parent, at);
        task
    }

    /// Put `new_levels`, tasks not yet in any list, into `parent`'s list at
    /// `at` as priority levels of their own: a level they land inside is
    /// split around them, and the list is renumbered as Sapien numbers
    /// levels from `top`.
    fn insert_levels(&mut self, parent: Option<usize>, at: usize, new_levels: Vec<Vec<usize>>, top: i16) {
        for &t in new_levels.iter().flatten() {
            self.nodes[t].parent = parent;
        }
        let list = self.children(parent).to_vec();
        let at = at.min(list.len());
        let mut levels: Vec<Vec<usize>> = Vec::new();
        for (i, &t) in list.iter().enumerate() {
            let same = levels.last().is_some_and(|level| self.nodes[level[0]].priority == self.nodes[t].priority);
            if same && i != at {
                levels.last_mut().expect("checked").push(t);
            } else {
                levels.push(vec![t]);
            }
        }
        let mut start = 0;
        let mut index = levels.len();
        for (i, level) in levels.iter().enumerate() {
            if start == at {
                index = i;
                break;
            }
            start += level.len();
        }
        levels.splice(index..index, new_levels);
        self.set_levels(parent, levels, top);
    }
}

/// One task copied out of an objective by [`copy_tasks`], to be put back by
/// [`paste_tasks`]: the whole block element, and its place among the other
/// tasks copied with it.
#[derive(Debug, Clone)]
pub struct TaskCopy {
    /// The task's element, every field of it.
    pub element: TagBlockElement,
    /// The copy (an index into the same list) it goes under: the nearest of
    /// its ancestors that was copied too. `None` for a top of the copy.
    pub parent: Option<usize>,
    /// Its priority when copied.
    pub priority: i16,
    /// The task it was copied from, in the objective it was copied from.
    pub source: usize,
}

/// Where [`paste_tasks`] puts the tops of a copy (the copies whose parent
/// was not copied with them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PastePlace {
    /// Each just below the task it was copied from, tying its priority. The
    /// copy must come from the same objective.
    BesideOriginals,
    /// In the list holding this task, just below it; the top level's end
    /// for `None`. The tops keep their priority levels relative to each
    /// other, as levels of their own, and the list is renumbered as Sapien
    /// numbers levels.
    After(Option<usize>),
}

// --- The tag side -----------------------------------------------------------

/// Why an edit to a scenario's objectives failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectiveError {
    /// The scenario has no objective with this index.
    NoSuchObjective(usize),
    /// The stored tree is broken; [`TaskTree::from_parents`] can rebuild it.
    Tree(TaskTreeError),
    /// The edit itself was refused.
    Edit(TaskEditError),
    /// A field could not be written.
    Write(String),
}

impl std::fmt::Display for ObjectiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchObjective(i) => write!(f, "there is no objective {i}"),
            Self::Tree(e) => write!(f, "{e}"),
            Self::Edit(e) => write!(f, "{e}"),
            Self::Write(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ObjectiveError {}

impl From<TaskTreeError> for ObjectiveError {
    fn from(e: TaskTreeError) -> Self {
        Self::Tree(e)
    }
}

impl From<TaskEditError> for ObjectiveError {
    fn from(e: TaskEditError) -> Self {
        Self::Edit(e)
    }
}

/// The path of objective `index`'s tasks block, as the remap names it.
pub fn tasks_path(objective: usize) -> String {
    format!("{OBJECTIVES_BLOCK}[{objective}]/tasks")
}

fn read_i16(holder: &TagStruct<'_>, field: &'static str) -> Result<i16, TaskTreeError> {
    holder
        .field(field)
        .and_then(|f| f.value())
        .and_then(|v| v.int_any())
        .map(|v| v as i16)
        .ok_or(TaskTreeError::MissingField { field })
}

/// The stored links of one objective: its `first task index` and each task's
/// tree fields.
pub fn read_links(objective: TagStruct<'_>) -> Result<(i16, Vec<TaskLinks>), TaskTreeError> {
    let tasks = objective
        .field("tasks")
        .and_then(|f| f.as_block())
        .ok_or(TaskTreeError::MissingField { field: "tasks" })?;
    let first = read_i16(&objective, "first task index")?;
    let links = tasks
        .iter()
        .map(|task| {
            Ok(TaskLinks {
                priority: read_i16(&task, "priority")?,
                parent: read_i16(&task, "parent")?,
                first_child: read_i16(&task, "first_child")?,
                next_sibling: read_i16(&task, "next_sibling")?,
            })
        })
        .collect::<Result<Vec<_>, TaskTreeError>>()?;
    Ok((first, links))
}

/// One objective's task tree.
pub fn read_task_tree(objective: TagStruct<'_>) -> Result<TaskTree, TaskTreeError> {
    let (first, links) = read_links(objective)?;
    TaskTree::from_links(first, &links)
}

/// Objective `index` of the scenario.
pub fn objective(tag: &TagFile, index: usize) -> Option<TagStruct<'_>> {
    tag.root().field(OBJECTIVES_BLOCK)?.as_block()?.element(index)
}

/// How many objectives the scenario has (0 for a tag without the block).
pub fn objective_count(tag: &TagFile) -> usize {
    tag.root().field(OBJECTIVES_BLOCK).and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

/// Run `edit` on objective `index` for writing.
fn with_objective_mut<T>(
    tag: &mut TagFile,
    index: usize,
    edit: impl FnOnce(TagStructMut<'_>) -> Result<T, ObjectiveError>,
) -> Result<T, ObjectiveError> {
    let mut root = tag.root_mut();
    let mut field = root.field_mut(OBJECTIVES_BLOCK).ok_or(ObjectiveError::NoSuchObjective(index))?;
    let mut block = field.as_block_mut().ok_or(ObjectiveError::NoSuchObjective(index))?;
    let element = block.element_mut(index).ok_or(ObjectiveError::NoSuchObjective(index))?;
    edit(element)
}

/// Set an integer field, keeping its stored type. `true` when the value
/// changed.
fn set_i16(holder: &mut TagStructMut<'_>, field: &str, value: i16) -> Result<bool, ObjectiveError> {
    let current = holder.as_ref().field(field).and_then(|f| f.value());
    let new = match current {
        Some(TagFieldData::ShortInteger(v)) if v == value => return Ok(false),
        Some(TagFieldData::ShortBlockIndex(v)) if v == value => return Ok(false),
        Some(TagFieldData::ShortInteger(_)) => TagFieldData::ShortInteger(value),
        Some(TagFieldData::ShortBlockIndex(_)) => TagFieldData::ShortBlockIndex(value),
        Some(TagFieldData::CustomShortBlockIndex(v)) if v == value => return Ok(false),
        Some(TagFieldData::CustomShortBlockIndex(_)) => TagFieldData::CustomShortBlockIndex(value),
        other => return Err(ObjectiveError::Write(format!("`{field}` is {other:?}, not a short index"))),
    };
    holder
        .field_mut(field)
        .ok_or_else(|| ObjectiveError::Write(format!("no `{field}`")))?
        .set(new)
        .map_err(|e| ObjectiveError::Write(format!("{field}: {e:?}")))?;
    Ok(true)
}

/// Store `tree` in objective `index`: its `first task index` and every
/// task's tree fields. Writes only what differs; returns how many fields
/// changed. The tree must have one node per task.
pub fn write_task_tree(tag: &mut TagFile, index: usize, tree: &TaskTree) -> Result<usize, ObjectiveError> {
    let (first, links) = tree.to_links();
    with_objective_mut(tag, index, |mut objective| {
        let mut changed = usize::from(set_i16(&mut objective, "first task index", first)?);
        let mut field = objective.field_mut("tasks").ok_or_else(|| ObjectiveError::Write("no `tasks`".into()))?;
        let mut tasks = field.as_block_mut().ok_or_else(|| ObjectiveError::Write("`tasks` is not a block".into()))?;
        if tasks.len() != links.len() {
            return Err(ObjectiveError::Write(format!(
                "the tree has {} tasks, the block {}",
                links.len(),
                tasks.len()
            )));
        }
        for (t, l) in links.iter().enumerate() {
            let mut task = tasks.element_mut(t).expect("checked length");
            changed += usize::from(set_i16(&mut task, "priority", l.priority)?);
            changed += usize::from(set_i16(&mut task, "parent", l.parent)?);
            changed += usize::from(set_i16(&mut task, "first_child", l.first_child)?);
            changed += usize::from(set_i16(&mut task, "next_sibling", l.next_sibling)?);
        }
        Ok(changed)
    })
}

/// Read objective `index`'s tree, apply `edit` to it, and store the result.
/// Nothing is written when `edit` fails. Returns `edit`'s result.
pub fn edit_task_tree<T>(
    tag: &mut TagFile,
    index: usize,
    edit: impl FnOnce(&mut TaskTree) -> Result<T, TaskEditError>,
) -> Result<T, ObjectiveError> {
    let mut tree = read_task_tree(objective(tag, index).ok_or(ObjectiveError::NoSuchObjective(index))?)?;
    let out = edit(&mut tree)?;
    write_task_tree(tag, index, &tree)?;
    Ok(out)
}

/// Add a task to objective `index` under `parent` (the top level for `None`)
/// at `at` in that list. The task is appended to the block, so no other index
/// moves. Its fields are the block's defaults, which are what Sapien gives a
/// new task, but for its name — `tasks_<n>` after its block index — and the
/// `area connectivity valid` runtime flag. Returns its index.
pub fn add_task(tag: &mut TagFile, index: usize, parent: Option<usize>, at: usize) -> Result<usize, ObjectiveError> {
    let mut tree = read_task_tree(objective(tag, index).ok_or(ObjectiveError::NoSuchObjective(index))?)?;
    let task = tree.push(parent, at)?;
    with_objective_mut(tag, index, |mut objective| {
        let mut field = objective.field_mut("tasks").ok_or_else(|| ObjectiveError::Write("no `tasks`".into()))?;
        let mut tasks = field.as_block_mut().ok_or_else(|| ObjectiveError::Write("`tasks` is not a block".into()))?;
        let added = tasks.add_element();
        debug_assert_eq!(added, task);
        let mut element = tasks.element_mut(added).expect("just added");
        set_task_name(&mut element, &format!("tasks_{added}"))?;
        // Sapien marks a new task's areas as connected (it has none yet).
        // H3 has no runtime flags.
        if let Some(mut flags) = element.field_mut("runtime flags")
            && let Some(mut connected) = flags.flag_mut("area connectivity valid")
        {
            connected.set(true).map_err(|e| ObjectiveError::Write(format!("runtime flags: {e:?}")))?;
        }
        Ok(())
    })?;
    write_task_tree(tag, index, &tree)?;
    Ok(task)
}

/// Delete task `task` of objective `index` and everything under it. Every
/// index into the tasks block elsewhere in the scenario (a squad's
/// `initial task`, Reach's task distributions, …) is repaired through
/// `targets`: one naming a deleted task becomes none, the rest follow their
/// task. Returns the deleted indices, ascending.
pub fn delete_task(
    tag: &mut TagFile,
    index: usize,
    task: usize,
    targets: &IndexTargets,
) -> Result<Vec<usize>, ObjectiveError> {
    delete_tasks(tag, index, &[task], targets)
}

/// [`delete_task`] for several tasks at once: each of `tasks` and everything
/// under it. Returns the deleted indices, ascending.
pub fn delete_tasks(
    tag: &mut TagFile,
    index: usize,
    tasks: &[usize],
    targets: &IndexTargets,
) -> Result<Vec<usize>, ObjectiveError> {
    let mut tree = read_task_tree(objective(tag, index).ok_or(ObjectiveError::NoSuchObjective(index))?)?;
    let old_len = tree.len();
    let removed = tree.remove_subtrees(tasks)?;
    with_objective_mut(tag, index, |mut objective| {
        let mut field = objective.field_mut("tasks").ok_or_else(|| ObjectiveError::Write("no `tasks`".into()))?;
        let mut tasks = field.as_block_mut().ok_or_else(|| ObjectiveError::Write("`tasks` is not a block".into()))?;
        for &t in removed.iter().rev() {
            tasks.delete_element(t).map_err(|e| ObjectiveError::Write(format!("delete task {t}: {e:?}")))?;
        }
        Ok(())
    })?;
    let remap = BlockElementRemap::deleted_many(old_len, &removed);
    remap_block_index_references(tag, &tasks_path(index), &remap, targets).map_err(ObjectiveError::Write)?;
    write_task_tree(tag, index, &tree)?;
    Ok(removed)
}

/// Copy `tasks` of objective `index`, each with every field it has, for
/// [`paste_tasks`]. A copied task under another copied task stays under its
/// copy; tasks under a copied task that are not copied themselves are left
/// out. The copies are in display order, so each comes after its parent.
pub fn copy_tasks(tag: &TagFile, index: usize, tasks: &[usize]) -> Result<Vec<TaskCopy>, ObjectiveError> {
    let objective = objective(tag, index).ok_or(ObjectiveError::NoSuchObjective(index))?;
    let tree = read_task_tree(objective)?;
    for &task in tasks {
        tree.check(task)?;
    }
    let block = objective
        .field("tasks")
        .and_then(|f| f.as_block())
        .ok_or(ObjectiveError::Tree(TaskTreeError::MissingField { field: "tasks" }))?;
    let chosen: std::collections::HashSet<usize> = tasks.iter().copied().collect();
    let mut copy_of = std::collections::HashMap::new();
    let mut copies = Vec::new();
    for (task, _) in tree.walk() {
        if !chosen.contains(&task) {
            continue;
        }
        let mut parent = None;
        let mut at = tree.nodes[task].parent;
        while let Some(p) = at {
            if let Some(&copy) = copy_of.get(&p) {
                parent = Some(copy);
                break;
            }
            at = tree.nodes[p].parent;
        }
        let element = block
            .element_snapshot(task)
            .ok_or_else(|| ObjectiveError::Write(format!("task {task} could not be copied")))?;
        copy_of.insert(task, copies.len());
        copies.push(TaskCopy { element, parent, priority: tree.nodes[task].priority, source: task });
    }
    Ok(copies)
}

/// Put `copies` (from [`copy_tasks`], of this scenario) into objective
/// `index`: each appended to the tasks block, so no other index moves. The
/// tops go where `place` says; the rest under their parent's copy, keeping
/// their priorities. A copy keeps every field (its areas, its activation
/// script, …) but its name, when another task of the objective has that name
/// already: it is then `<name>_copy`, or `<name>_copy2` and so on. Returns
/// the new tasks' indices, in the copies' order.
pub fn paste_tasks(
    tag: &mut TagFile,
    index: usize,
    copies: &[TaskCopy],
    place: PastePlace,
) -> Result<Vec<usize>, ObjectiveError> {
    let objective_struct = objective(tag, index).ok_or(ObjectiveError::NoSuchObjective(index))?;
    let mut tree = read_task_tree(objective_struct)?;
    let mut names: std::collections::HashSet<String> = objective_struct
        .field("tasks")
        .and_then(|f| f.as_block())
        .map(|tasks| tasks.iter().map(|t| task_name_of(&t)).collect())
        .unwrap_or_default();
    let old_len = tree.len();
    for (i, copy) in copies.iter().enumerate() {
        if copy.parent.is_some_and(|p| p >= i) {
            return Err(ObjectiveError::Write(format!("copy {i} comes before its parent")));
        }
        if copy.parent.is_none() && place == PastePlace::BesideOriginals {
            tree.check(copy.source)?;
        }
    }
    let anchor = match place {
        PastePlace::After(Some(task)) => {
            tree.check(task)?;
            Some(task)
        }
        _ => None,
    };

    // The tree: every copy a new node, numbered as it will be appended.
    let mut new_tops = Vec::new();
    for (i, copy) in copies.iter().enumerate() {
        match copy.parent {
            Some(p) => {
                let parent = old_len + p;
                let end = tree.nodes[parent].children.len();
                tree.push_with_priority(Some(parent), end, copy.priority);
            }
            None if place == PastePlace::BesideOriginals => {
                let parent = tree.nodes[copy.source].parent;
                let at = tree.children(parent).iter().position(|&t| t == copy.source).expect("listed") + 1;
                let priority = tree.nodes[copy.source].priority;
                tree.push_with_priority(parent, at, priority);
            }
            None => {
                // Into its list below, all tops at once.
                tree.nodes.push(TaskNode { priority: copy.priority, parent: None, children: Vec::new() });
                new_tops.push(old_len + i);
            }
        }
    }
    if !new_tops.is_empty() {
        let parent = anchor.and_then(|a| tree.nodes[a].parent);
        let list = tree.children(parent);
        let at = anchor.map_or(list.len(), |a| list.iter().position(|&t| t == a).expect("listed") + 1);
        let top = if list.is_empty() { tree.nodes[new_tops[0]].priority } else { tree.top_priority(parent) };
        let mut levels: Vec<Vec<usize>> = Vec::new();
        for &t in &new_tops {
            match levels.last_mut() {
                Some(level) if tree.nodes[level[0]].priority == tree.nodes[t].priority => level.push(t),
                _ => levels.push(vec![t]),
            }
        }
        tree.insert_levels(parent, at, levels, top);
    }

    // The block: the elements, appended in the same order.
    with_objective_mut(tag, index, |mut objective| {
        let mut field = objective.field_mut("tasks").ok_or_else(|| ObjectiveError::Write("no `tasks`".into()))?;
        let mut tasks = field.as_block_mut().ok_or_else(|| ObjectiveError::Write("`tasks` is not a block".into()))?;
        for copy in copies {
            let at = tasks.len();
            tasks
                .paste_element(at, &copy.element)
                .map_err(|e| ObjectiveError::Write(format!("paste task: {e:?}")))?;
            let mut element = tasks.element_mut(at).expect("just pasted");
            let name = task_name_of(&element.as_ref());
            let free = if name.is_empty() {
                format!("tasks_{at}")
            } else if !names.contains(&name) {
                name
            } else {
                let stem = copy_stem(&name);
                (1..)
                    .map(|n| if n == 1 { format!("{stem}_copy") } else { format!("{stem}_copy{n}") })
                    .find(|candidate| !names.contains(candidate))
                    .expect("some name is free")
            };
            set_task_name(&mut element, &free)?;
            names.insert(free);
        }
        Ok(())
    })?;
    write_task_tree(tag, index, &tree)?;
    Ok((old_len..old_len + copies.len()).collect())
}

/// Duplicate `tasks` of objective `index`: each copy just below the task it
/// was copied from, tying its priority, as [`copy_tasks`] then
/// [`paste_tasks`] with [`PastePlace::BesideOriginals`]. Returns the new
/// tasks' indices.
pub fn duplicate_tasks(tag: &mut TagFile, index: usize, tasks: &[usize]) -> Result<Vec<usize>, ObjectiveError> {
    let copies = copy_tasks(tag, index, tasks)?;
    paste_tasks(tag, index, &copies, PastePlace::BesideOriginals)
}

/// A task's name, or empty.
fn task_name_of(task: &TagStruct<'_>) -> String {
    match task.field("name").and_then(|f| f.value()) {
        Some(TagFieldData::StringId(s) | TagFieldData::OldStringId(s)) => s.string,
        _ => String::new(),
    }
}

/// `name` without a `_copy` or `_copyN` it ends in, so a copy of a copy is
/// `<name>_copy2` rather than `<name>_copy_copy`.
fn copy_stem(name: &str) -> &str {
    match name.rfind("_copy") {
        Some(at) if name[at + 5..].chars().all(|c| c.is_ascii_digit()) && at > 0 => &name[..at],
        _ => name,
    }
}

/// Set a task's name, in the string id kind its layout stores.
fn set_task_name(task: &mut TagStructMut<'_>, name: &str) -> Result<(), ObjectiveError> {
    let name = StringIdData { string: name.to_owned() };
    let value = match task.as_ref().field("name").and_then(|f| f.value()) {
        Some(TagFieldData::OldStringId(_)) => TagFieldData::OldStringId(name),
        _ => TagFieldData::StringId(name),
    };
    if let Some(mut field) = task.field_mut("name") {
        field.set(value).map_err(|e| ObjectiveError::Write(format!("name: {e:?}")))?;
    }
    Ok(())
}

/// The fragment's `compile state` that Sapien saves an edited, not yet
/// compiled script with. The same first value in all four games.
pub const SCRIPT_EDITED: i16 = 0;

/// Give task `task` of objective `index` a new activation script, saved as
/// Sapien saves an edit it has not compiled: the source, `compile state`
/// "edited", and the task's `script index` cleared. The compiled script the
/// old index named is left in the `scripts` block. Sapien compiles the
/// fragment when it saves the scenario as a new file, and Tool when it builds
/// the map. A task without a fragment gets one; an existing fragment keeps its
/// name.
pub fn set_activation_script(tag: &mut TagFile, index: usize, task: usize, source: &str) -> Result<(), ObjectiveError> {
    with_objective_mut(tag, index, |mut objective| {
        let mut field = objective.field_mut("tasks").ok_or_else(|| ObjectiveError::Write("no `tasks`".into()))?;
        let mut tasks = field.as_block_mut().ok_or_else(|| ObjectiveError::Write("`tasks` is not a block".into()))?;
        let mut task_struct = tasks.element_mut(task).ok_or(ObjectiveError::Edit(TaskEditError::NoSuchTask(task)))?;
        {
            let mut fragments_field = task_struct
                .field_mut("activation script")
                .ok_or_else(|| ObjectiveError::Write("no `activation script`".into()))?;
            let mut fragments = fragments_field
                .as_block_mut()
                .ok_or_else(|| ObjectiveError::Write("`activation script` is not a block".into()))?;
            if fragments.is_empty() {
                fragments.add_element();
            }
            let mut fragment = fragments.element_mut(0).expect("at least one fragment");
            fragment
                .field_mut("script source")
                .ok_or_else(|| ObjectiveError::Write("no `script source`".into()))?
                .set(TagFieldData::LongString(source.to_owned()))
                .map_err(|e| ObjectiveError::Write(format!("script source: {e:?}")))?;
            fragment
                .field_mut("compile state")
                .ok_or_else(|| ObjectiveError::Write("no `compile state`".into()))?
                .set(TagFieldData::ShortEnum { value: SCRIPT_EDITED, name: None })
                .map_err(|e| ObjectiveError::Write(format!("compile state: {e:?}")))?;
        }
        // `script index`, lower case: the fragment's compiled script. Not the
        // `Script index` of the entry script beside it.
        set_i16(&mut task_struct, "script index", -1)?;
        Ok(())
    })
}

/// Task `task`'s activation script source and whether it is compiled, or
/// `None` when the task has no fragment.
pub fn activation_script(tag: &TagFile, index: usize, task: usize) -> Option<(String, bool)> {
    let task = objective(tag, index)?.field("tasks")?.as_block()?.element(task)?;
    let fragment = task.field("activation script")?.as_block()?.element(0)?;
    let source = match fragment.field("script source")?.value()? {
        TagFieldData::LongString(s) | TagFieldData::String(s) => s,
        _ => return None,
    };
    let compiled = fragment.read_int_any("compile state") == Some(1);
    Some((source, compiled))
}


// ---------------------------------------------------------------------------
// Objectives and their editor folders
// ---------------------------------------------------------------------------

/// The scenario's block of editor folders. One block serves every tree in
/// Sapien's scenario window (squads, objects, trigger volumes, objectives, …);
/// a folder records no tree of its own. Sapien makes a separate folder for
/// each tree (m10 has a `3kiva01` for squads and another for objectives), so
/// the objectives tree's folders are the ones objectives point at. Sapien's
/// objectives tree is one level deep: `Objectives`, which is Sapien's own and
/// not in the tag, then folders, then objectives. Every folder of the stock
/// scenarios is top-level (`parent folder` none).
pub const EDITOR_FOLDERS_BLOCK: &str = "editor folders";

/// An objective's folder field. Halo 3's objectives have none.
const OBJECTIVE_FOLDER: &str = "editor folder";

/// Whether this scenario's objectives can be put in folders: not Halo 3.
pub fn objectives_have_folders(tag: &TagFile) -> bool {
    let Some(field) = tag.root().field(OBJECTIVES_BLOCK) else { return false };
    let Some(block) = field.as_block() else { return false };
    block
        .definition()
        .struct_definition()
        .fields()
        .any(|f| crate::clean_field_name(f.name()) == OBJECTIVE_FOLDER)
}

/// A string field's text: a string, long string or string id.
pub fn text_of(holder: &TagStruct<'_>, field: &str) -> String {
    match holder.field(field).and_then(|f| f.value()) {
        Some(TagFieldData::String(s) | TagFieldData::LongString(s)) => s,
        Some(TagFieldData::StringId(s) | TagFieldData::OldStringId(s)) => s.string,
        _ => String::new(),
    }
}

/// The name of editor folder `folder`, if there is one.
pub fn editor_folder_name(tag: &TagFile, folder: usize) -> Option<String> {
    let element = tag.root().field(EDITOR_FOLDERS_BLOCK)?.as_block()?.element(folder)?;
    Some(text_of(&element, "name"))
}

/// Objective `index`'s editor folder, `None` when it is in none (or the
/// game has no folders).
pub fn objective_folder(tag: &TagFile, index: usize) -> Option<usize> {
    let objective = objective(tag, index)?;
    let folder = objective.field(OBJECTIVE_FOLDER)?.value()?.int_any()?;
    usize::try_from(folder).ok()
}

/// The folders of the objectives tree: every folder an objective is in,
/// in block order (the order Sapien lists them in).
pub fn objective_folders(tag: &TagFile) -> Vec<usize> {
    let count = tag.root().field(EDITOR_FOLDERS_BLOCK).and_then(|f| f.as_block()).map_or(0, |b| b.len());
    let mut folders: Vec<usize> =
        (0..objective_count(tag)).filter_map(|o| objective_folder(tag, o)).filter(|&f| f < count).collect();
    folders.sort_unstable();
    folders.dedup();
    folders
}

/// The scenario's zones, by name, in block order: what an objective's
/// `zone index` picks from.
pub fn zone_names(tag: &TagFile) -> Vec<String> {
    let Some(field) = tag.root().field("zones") else { return Vec::new() };
    let Some(block) = field.as_block() else { return Vec::new() };
    block.iter().map(|zone| text_of(&zone, "name")).collect()
}

/// The name Sapien gives a new objective: `ai_objectives_<index>`, after
/// the index it gets.
pub fn default_objective_name(tag: &TagFile) -> String {
    format!("ai_objectives_{}", objective_count(tag))
}

/// How many objectives the scenario may have (64 in Reach and H4).
pub fn max_objectives(tag: &TagFile) -> usize {
    tag.root()
        .field(OBJECTIVES_BLOCK)
        .and_then(|f| f.as_block())
        .map_or(0, |b| b.definition().max_count() as usize)
}

/// Add a top-level editor folder named `name` and return its index. Nothing
/// points at it yet; [`add_objective`] or [`set_objective_folder`] puts an
/// objective in it. Folders are never made inside folders: Sapien's
/// objectives tree is one level deep.
pub fn add_editor_folder(tag: &mut TagFile, name: &str) -> Result<usize, ObjectiveError> {
    let mut root = tag.root_mut();
    let mut field = root.field_mut(EDITOR_FOLDERS_BLOCK).ok_or_else(|| ObjectiveError::Write("no `editor folders`".into()))?;
    let mut folders = field.as_block_mut().ok_or_else(|| ObjectiveError::Write("`editor folders` is not a block".into()))?;
    let added = folders.add_element();
    let mut folder = folders.element_mut(added).expect("just added");
    // `parent folder` is a block index, so it starts as none: top level.
    folder
        .field_mut("name")
        .ok_or_else(|| ObjectiveError::Write("no folder `name`".into()))?
        .set(TagFieldData::LongString(name.to_owned()))
        .map_err(|e| ObjectiveError::Write(format!("folder name: {e:?}")))?;
    Ok(added)
}

/// Put objective `index` in editor folder `folder` (none for `None`). An
/// error on Halo 3, whose objectives have no folder.
pub fn set_objective_folder(tag: &mut TagFile, index: usize, folder: Option<usize>) -> Result<bool, ObjectiveError> {
    let value = folder.map_or(-1, |f| f as i16);
    with_objective_mut(tag, index, |mut objective| set_i16(&mut objective, OBJECTIVE_FOLDER, value))
}

/// Add an objective named `name` for zone `zone` and in editor folder
/// `folder` (none for `None`; ignored on Halo 3). It has no tasks and the
/// block's defaults otherwise: no flags, no opposing objectives,
/// `first task index` none. Appended, so no other index moves. Returns its
/// index.
pub fn add_objective(
    tag: &mut TagFile,
    name: &str,
    zone: Option<usize>,
    folder: Option<usize>,
) -> Result<usize, ObjectiveError> {
    let has_folders = objectives_have_folders(tag);
    let added = {
        let mut root = tag.root_mut();
        let mut field = root.field_mut(OBJECTIVES_BLOCK).ok_or_else(|| ObjectiveError::Write("no `ai objectives`".into()))?;
        let mut objectives =
            field.as_block_mut().ok_or_else(|| ObjectiveError::Write("`ai objectives` is not a block".into()))?;
        objectives.add_element()
    };
    with_objective_mut(tag, added, |mut objective| {
        set_task_name(&mut objective, name)?;
        set_i16(&mut objective, "zone index", zone.map_or(-1, |z| z as i16))?;
        set_i16(&mut objective, "first task index", -1)?;
        if has_folders {
            set_i16(&mut objective, OBJECTIVE_FOLDER, folder.map_or(-1, |f| f as i16))?;
        }
        Ok(())
    })?;
    Ok(added)
}

/// Why `name` can't name an objective of this scenario, or `None` when it
/// can. `except` is the objective being renamed, whose own name is no clash.
/// Scripts name objectives, so a name is one word and unique.
pub fn objective_name_problem(tag: &TagFile, name: &str, except: Option<usize>) -> Option<String> {
    let name = name.trim();
    if name.is_empty() {
        return Some("Give it a name.".to_owned());
    }
    if name.contains(char::is_whitespace) {
        return Some("Scripts name objectives, so the name can't have spaces.".to_owned());
    }
    let taken = (0..objective_count(tag))
        .filter(|&o| Some(o) != except)
        .any(|o| objective(tag, o).is_some_and(|objective| text_of(&objective, "name") == name));
    taken.then(|| format!("There is already an objective named {name}."))
}

/// Rename objective `index`. `true` when the name changed. Scripts that
/// name the old one are not changed.
pub fn rename_objective(tag: &mut TagFile, index: usize, name: &str) -> Result<bool, ObjectiveError> {
    let before = text_of(&objective(tag, index).ok_or(ObjectiveError::NoSuchObjective(index))?, "name");
    if before == name {
        return Ok(false);
    }
    with_objective_mut(tag, index, |mut objective| set_task_name(&mut objective, name))?;
    Ok(true)
}

/// Set objective `index`'s zone (none for `None`). As Sapien does, a
/// change empties every task's areas: they were picked from the old zone.
/// `true` when the zone changed.
pub fn set_objective_zone(tag: &mut TagFile, index: usize, zone: Option<usize>) -> Result<bool, ObjectiveError> {
    let value = zone.map_or(-1, |z| z as i16);
    with_objective_mut(tag, index, |mut objective| {
        if !set_i16(&mut objective, "zone index", value)? {
            return Ok(false);
        }
        if let Some(mut tasks) = objective.field_mut("tasks")
            && let Some(mut tasks) = tasks.as_block_mut()
        {
            for t in 0..tasks.len() {
                let Some(mut task) = tasks.element_mut(t) else { continue };
                if let Some(mut areas) = task.field_mut("areas")
                    && let Some(mut areas) = areas.as_block_mut()
                {
                    areas.clear();
                }
            }
        }
        Ok(true)
    })
}

/// How many task areas objective `index` has in all: what a zone change
/// would empty.
pub fn task_area_count(tag: &TagFile, index: usize) -> usize {
    let Some(objective) = objective(tag, index) else { return 0 };
    let Some(tasks) = objective.field("tasks").and_then(|f| f.as_block()) else { return 0 };
    tasks.iter().filter_map(|task| task.field("areas").and_then(|f| f.as_block()).map(|a| a.len())).sum()
}

/// The objective and task whose `areas` block `block_path` names
/// (`ai objectives[o]/tasks[t]/areas`), if it names one. A segment's
/// `#ordinal`, as editors write paths, is allowed.
pub fn task_areas_block(block_path: &str) -> Option<(usize, usize)> {
    let mut clean = String::with_capacity(block_path.len());
    let mut chars = block_path.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '#' && chars.peek().is_some_and(char::is_ascii_digit) {
            while chars.peek().is_some_and(char::is_ascii_digit) {
                chars.next();
            }
        } else {
            clean.push(c);
        }
    }
    let rest = clean.strip_prefix(OBJECTIVES_BLOCK)?.strip_prefix('[')?;
    let (o, rest) = rest.split_once(']')?;
    let rest = rest.strip_prefix("/tasks[")?;
    let (t, rest) = rest.split_once(']')?;
    (rest == "/areas").then_some(())?;
    Some((o.parse().ok()?, t.parse().ok()?))
}

/// A task area just added at `area`: put it in its objective's zone, which
/// is where Sapien's area picker looks, rather than leaving it in none.
/// `true` when the zone was set; an objective with no zone leaves it none.
pub fn default_new_task_area(tag: &mut TagFile, objective_index: usize, task: usize, area: usize) -> Result<bool, ObjectiveError> {
    let zone = objective(tag, objective_index).ok_or(ObjectiveError::NoSuchObjective(objective_index))?.read_block_index("zone index");
    if zone < 0 {
        return Ok(false);
    }
    with_objective_mut(tag, objective_index, |mut objective| {
        let mut tasks = objective.field_mut("tasks").ok_or(ObjectiveError::Edit(TaskEditError::NoSuchTask(task)))?;
        let mut tasks = tasks.as_block_mut().ok_or(ObjectiveError::Edit(TaskEditError::NoSuchTask(task)))?;
        let mut task_struct = tasks.element_mut(task).ok_or(ObjectiveError::Edit(TaskEditError::NoSuchTask(task)))?;
        let mut areas = task_struct.field_mut("areas").ok_or(ObjectiveError::Edit(TaskEditError::NoSuchTask(task)))?;
        let mut areas = areas.as_block_mut().ok_or(ObjectiveError::Edit(TaskEditError::NoSuchTask(task)))?;
        let Some(mut element) = areas.element_mut(area) else { return Ok(false) };
        set_i16(&mut element, "zone", zone)
    })
}

/// Add area `area` of zone `zone` to task `task`'s areas, or take it out if
/// the task has it already, as a click on an area in Sapien's game view
/// does. `true` when it was added. The task's runtime flags are left as
/// they are.
pub fn toggle_task_area(tag: &mut TagFile, objective_index: usize, task: usize, zone: usize, area: usize) -> Result<bool, ObjectiveError> {
    let zone = i16::try_from(zone).map_err(|_| ObjectiveError::Write(format!("zone {zone} is out of range")))?;
    let area = i16::try_from(area).map_err(|_| ObjectiveError::Write(format!("area {area} is out of range")))?;
    let no_task = || ObjectiveError::Edit(TaskEditError::NoSuchTask(task));
    let existing = {
        let objective = objective(tag, objective_index).ok_or(ObjectiveError::NoSuchObjective(objective_index))?;
        let tasks = objective.field("tasks").and_then(|f| f.as_block()).ok_or_else(no_task)?;
        let task_struct = tasks.element(task).ok_or_else(no_task)?;
        let areas = task_struct.field("areas").and_then(|f| f.as_block()).ok_or_else(no_task)?;
        areas
            .iter()
            .position(|element| element.read_block_index("zone") == zone && element.read_block_index("area") == area)
    };
    with_objective_mut(tag, objective_index, |mut objective| {
        let mut tasks = objective.field_mut("tasks").ok_or_else(no_task)?;
        let mut tasks = tasks.as_block_mut().ok_or_else(no_task)?;
        let mut task_struct = tasks.element_mut(task).ok_or_else(no_task)?;
        let mut areas = task_struct.field_mut("areas").ok_or_else(no_task)?;
        let mut areas = areas.as_block_mut().ok_or_else(no_task)?;
        if let Some(at) = existing {
            areas.delete_element(at).map_err(|e| ObjectiveError::Write(format!("delete task area {at}: {e:?}")))?;
            return Ok(false);
        }
        let added = areas.add_element();
        let mut element = areas.element_mut(added).expect("just added");
        set_i16(&mut element, "zone", zone)?;
        set_i16(&mut element, "area", area)?;
        Ok(true)
    })
}

// ---------------------------------------------------------------------------
// Whole objectives: delete, duplicate, copy between scenarios.
// ---------------------------------------------------------------------------

/// Delete objective `index` and its tasks. Every index into the objectives
/// block elsewhere (a squad's `initial objective`, another objective's
/// `opposing objectives`, patrol points, Reach and H4's task distributions
/// and performances, …) is repaired through `targets`: one naming the
/// deleted objective becomes none, the rest follow their objective. Indices
/// into its tasks (a squad's `initial task`) are chosen through the objective
/// and so go with it. Scripts that name it are not changed.
pub fn delete_objective(tag: &mut TagFile, index: usize, targets: &IndexTargets) -> Result<(), ObjectiveError> {
    let old_len = objective_count(tag);
    if index >= old_len {
        return Err(ObjectiveError::NoSuchObjective(index));
    }
    {
        let mut root = tag.root_mut();
        let mut field = root.field_mut(OBJECTIVES_BLOCK).ok_or(ObjectiveError::NoSuchObjective(index))?;
        let mut block = field.as_block_mut().ok_or(ObjectiveError::NoSuchObjective(index))?;
        block.delete_element(index).map_err(|e| ObjectiveError::Write(format!("delete objective {index}: {e:?}")))?;
    }
    let remap = BlockElementRemap::deleted_many(old_len, &[index]);
    remap_block_index_references(tag, OBJECTIVES_BLOCK, &remap, targets).map_err(ObjectiveError::Write)?;
    Ok(())
}

/// A copied objective, its tasks and everything else included, for
/// [`paste_objective`] into this scenario or another of the same game.
#[derive(Clone, Debug)]
pub struct ObjectiveCopy {
    /// The element as its scenario lays it out: pasted as it is into a
    /// scenario whose layout agrees.
    pub element: TagBlockElement,
    /// The same values by field name, for a scenario of the same game whose
    /// layout tables sit in another order (one Sapien saved, another Tool
    /// or Baboon did).
    values: NamedStruct,
    pub name: String,
    pub task_count: usize,
}

/// A struct's values keyed by clean field name, in field order: what a copy
/// carries when the target lays the same definition out differently.
type NamedStruct = Vec<(String, NamedValue)>;

#[derive(Clone, Debug)]
enum NamedValue {
    Leaf(TagFieldData),
    Struct(NamedStruct),
    Block(Vec<NamedStruct>),
    Array(Vec<NamedStruct>),
}

fn read_named(holder: TagStruct<'_>) -> NamedStruct {
    holder
        .fields()
        .filter_map(|field| {
            let value = match field.field_type() {
                crate::TagFieldType::Struct => NamedValue::Struct(read_named(field.as_struct()?)),
                crate::TagFieldType::Block => NamedValue::Block(field.as_block()?.iter().map(read_named).collect()),
                crate::TagFieldType::Array => {
                    let array = field.as_array()?;
                    NamedValue::Array((0..array.len()).filter_map(|i| array.element(i)).map(read_named).collect())
                }
                crate::TagFieldType::PageableResource => return None,
                _ => NamedValue::Leaf(field.value()?),
            };
            Some((crate::clean_field_name(field.name()).into_owned(), value))
        })
        .collect()
}

/// Write `values` into `holder`, matching fields by clean name (the n-th of a
/// name to the n-th). Returns the paths of values that found no field or
/// could not be written, under `path`.
fn write_named(holder: &mut TagStructMut<'_>, values: &NamedStruct, path: &str) -> Vec<String> {
    let names: Vec<String> =
        holder.as_ref().fields().map(|f| crate::clean_field_name(f.name()).into_owned()).collect();
    let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut missed = Vec::new();
    for (name, value) in values {
        let nth = seen.entry(name.as_str()).or_default();
        let here = format!("{path}{name}");
        let position = names.iter().enumerate().filter(|(_, n)| *n == name).map(|(i, _)| i).nth(*nth);
        *nth += 1;
        let Some(mut field) = position.and_then(|p| holder.field_at_mut(p)) else {
            missed.push(here);
            continue;
        };
        match value {
            NamedValue::Leaf(data) => {
                if field.set(data.clone()).is_err() {
                    missed.push(here);
                }
            }
            NamedValue::Struct(inner) => match field.as_struct_mut() {
                Some(mut inner_struct) => missed.extend(write_named(&mut inner_struct, inner, &format!("{here}/"))),
                None => missed.push(here),
            },
            NamedValue::Block(elements) => match field.as_block_mut() {
                Some(mut block) => {
                    block.resize(elements.len());
                    for (i, element) in elements.iter().enumerate() {
                        if let Some(mut target) = block.element_mut(i) {
                            missed.extend(write_named(&mut target, element, &format!("{here}[{i}]/")));
                        }
                    }
                }
                None => missed.push(here),
            },
            NamedValue::Array(elements) => match field.as_array_mut() {
                Some(mut array) => {
                    for (i, element) in elements.iter().enumerate() {
                        match array.element_mut(i) {
                            Some(mut target) => missed.extend(write_named(&mut target, element, &format!("{here}[{i}]/"))),
                            None => missed.push(format!("{here}[{i}]")),
                        }
                    }
                }
                None => missed.push(here),
            },
        }
    }
    missed
}

/// Copy objective `index` whole.
pub fn copy_objective(tag: &TagFile, index: usize) -> Result<ObjectiveCopy, ObjectiveError> {
    let objective = objective(tag, index).ok_or(ObjectiveError::NoSuchObjective(index))?;
    let task_count = objective.field("tasks").and_then(|f| f.as_block()).map_or(0, |b| b.len());
    let element = tag
        .root()
        .field(OBJECTIVES_BLOCK)
        .and_then(|f| f.as_block())
        .and_then(|b| b.element_snapshot(index))
        .ok_or_else(|| ObjectiveError::Write(format!("objective {index} could not be copied")))?;
    Ok(ObjectiveCopy { element, values: read_named(objective), name: text_of(&objective, "name"), task_count })
}

/// `name`, or the first of `<name>_copy`, `<name>_copy2`, … that no
/// objective of this scenario has.
pub fn free_objective_name(tag: &TagFile, name: &str) -> String {
    let taken: std::collections::HashSet<String> =
        (0..objective_count(tag)).filter_map(|o| objective(tag, o)).map(|o| text_of(&o, "name")).collect();
    if !name.is_empty() && !taken.contains(name) {
        return name.to_owned();
    }
    let stem = copy_stem(name);
    (1..)
        .map(|n| if n == 1 { format!("{stem}_copy") } else { format!("{stem}_copy{n}") })
        .find(|candidate| !taken.contains(candidate))
        .expect("some name is free")
}

/// What [`paste_objective`] keeps of what the copy names in the scenario it
/// came from. The task tree and every setting that means the same in any
/// scenario (names, flags, filters, attitudes, counts, …) are always kept;
/// each of these is kept only when set, and cleared otherwise. What is kept
/// is kept as copied: its indices then name whatever is at the same place
/// in the scenario it is pasted into, and any past the end of their block
/// become none. The default keeps none of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ObjectivePaste {
    /// The objective's zone and each task's areas (in that zone). Without
    /// them the paste takes the zone it is given.
    pub zone_and_areas: bool,
    /// Each task's direction.
    pub directions: bool,
    /// Each task's follow squad.
    pub squads: bool,
    /// Each task's squad group filter.
    pub squad_groups: bool,
    /// Each task's entry, command and exhaustion scripts (names and
    /// compiled indices).
    pub scripts: bool,
    /// Each task's condition (its activation script) and compiled index.
    pub conditions: bool,
    /// The objective's opposing objectives.
    pub opposing_objectives: bool,
}

impl ObjectivePaste {
    /// Keep everything.
    pub const ALL: Self = Self {
        zone_and_areas: true,
        directions: true,
        squads: true,
        squad_groups: true,
        scripts: true,
        conditions: true,
        opposing_objectives: true,
    };
}

/// Duplicate objective `index` in its own scenario: everything kept, its
/// tasks included, appended to the block (so no index moves) with a free
/// `<name>_copy` name. Returns the new objective's index.
pub fn duplicate_objective(tag: &mut TagFile, index: usize) -> Result<usize, ObjectiveError> {
    let copy = copy_objective(tag, index)?;
    let name = free_objective_name(tag, &copy.name);
    let folder = objective_folder(tag, index);
    let (at, _) = append_objective(tag, &copy, &name)?;
    if objectives_have_folders(tag) {
        set_objective_folder(tag, at, folder)?;
    }
    Ok(at)
}

/// Paste `copy` as a new objective named `name` (which must be free),
/// appended to the block, in editor folder `folder`, keeping what `keep`
/// says. Without [`ObjectivePaste::zone_and_areas`] it takes zone `zone`.
/// Returns the new objective's index and notes: the paths of the kept
/// indices that were past the end of their block and are now none, and any
/// value the target's layout had no field for.
pub fn paste_objective(
    tag: &mut TagFile,
    copy: &ObjectiveCopy,
    name: &str,
    keep: ObjectivePaste,
    zone: Option<usize>,
    folder: Option<usize>,
    targets: &IndexTargets,
) -> Result<(usize, Vec<String>), ObjectiveError> {
    let (at, missed) = append_objective(tag, copy, name)?;
    if objectives_have_folders(tag) {
        set_objective_folder(tag, at, folder)?;
    }
    let mut cleared: Vec<String> = missed.into_iter().map(|path| format!("{path}: no such field here")).collect();
    clean_objective(tag, at, keep)?;
    if !keep.zone_and_areas {
        set_i16_on_objective(tag, at, "zone index", zone.map_or(-1, |z| z as i16))?;
    }
    let ordinal = tag.root().field(OBJECTIVES_BLOCK).map(|f| f.ordinal()).unwrap_or_default();
    let under = format!("{OBJECTIVES_BLOCK}#{ordinal}[{at}]");
    cleared.extend(
        crate::tag_files::tag_group_editing::block_references::clear_block_indices_past_the_end_under(tag, targets, &under)
            .map_err(ObjectiveError::Write)?
            .into_iter()
            .map(|(path, _)| path),
    );
    Ok((at, cleared))
}

/// Append `copy` as objective `name`: as its snapshot when this scenario's
/// layout agrees with the one it came from, else rebuilt field by field by
/// name. Also returns the values the rebuild found no place for (none
/// between scenarios of one game).
fn append_objective(tag: &mut TagFile, copy: &ObjectiveCopy, name: &str) -> Result<(usize, Vec<String>), ObjectiveError> {
    let at = objective_count(tag);
    let mut missed = Vec::new();
    {
        let mut root = tag.root_mut();
        let mut field = root
            .field_mut(OBJECTIVES_BLOCK)
            .ok_or_else(|| ObjectiveError::Write("the scenario has no objectives block".into()))?;
        let mut block = field.as_block_mut().ok_or_else(|| ObjectiveError::Write("objectives is not a block".into()))?;
        match block.paste_element(at, &copy.element) {
            Ok(_) => {}
            Err(crate::TagPasteError::Incompatible | crate::TagPasteError::EndianMismatch) => {
                let added = block.add_element();
                let mut element = block
                    .element_mut(added)
                    .ok_or_else(|| ObjectiveError::Write("the new objective could not be written".into()))?;
                missed = write_named(&mut element, &copy.values, "");
            }
            Err(e) => return Err(ObjectiveError::Write(format!("paste objective: {e:?}"))),
        }
    }
    with_objective_mut(tag, at, |mut objective| set_task_name(&mut objective, name))?;
    Ok((at, missed))
}

fn set_i16_on_objective(tag: &mut TagFile, index: usize, field: &str, value: i16) -> Result<bool, ObjectiveError> {
    with_objective_mut(tag, index, |mut objective| set_i16(&mut objective, field, value))
}

/// Clear what objective `index` names in its scenario's other blocks, but
/// what `keep` keeps.
fn clean_objective(tag: &mut TagFile, index: usize, keep: ObjectivePaste) -> Result<(), ObjectiveError> {
    with_objective_mut(tag, index, |mut objective| {
        if !keep.opposing_objectives
            && let Some(mut field) = objective.field_mut("opposing objectives")
            && let Some(mut block) = field.as_block_mut()
        {
            block.clear();
        }
        let Some(mut field) = objective.field_mut("tasks") else { return Ok(()) };
        let Some(mut tasks) = field.as_block_mut() else { return Ok(()) };
        for t in 0..tasks.len() {
            let Some(mut task) = tasks.element_mut(t) else { continue };
            clean_task(&mut task, keep)?;
        }
        Ok(())
    })
}

fn clean_task(task: &mut TagStructMut<'_>, keep: ObjectivePaste) -> Result<(), ObjectiveError> {
    for (block, kept) in [("areas", keep.zone_and_areas), ("direction", keep.directions), ("activation script", keep.conditions)] {
        if !kept
            && let Some(mut field) = task.field_mut(block)
            && let Some(mut block) = field.as_block_mut()
        {
            block.clear();
        }
    }
    let fields: Vec<(String, Option<TagFieldData>)> =
        task.as_ref().fields().map(|f| (f.name().to_owned(), f.value())).collect();
    for (name, value) in fields {
        use TagFieldData as D;
        let clean = crate::clean_field_name(&name).to_ascii_lowercase();
        let kept = match (clean.as_str(), &value) {
            ("follow squad", _) => keep.squads,
            ("squad group filter", _) => keep.squad_groups,
            // The condition's compiled script (a block index), not the
            // entry script's (a short integer) of the same name.
            ("script index", Some(D::ShortBlockIndex(_))) => keep.conditions,
            ("script index" | "command script index" | "exhaustion script index", _) => keep.scripts,
            ("entry script" | "command script" | "exhaustion script", _) => keep.scripts,
            _ => continue,
        };
        if kept {
            continue;
        }
        let new = match value {
            Some(D::ShortBlockIndex(v)) if v != -1 => D::ShortBlockIndex(-1),
            Some(D::ShortInteger(v)) if v != -1 => D::ShortInteger(-1),
            Some(D::StringId(s)) if !s.string.is_empty() => D::StringId(StringIdData { string: String::new() }),
            Some(D::OldStringId(s)) if !s.string.is_empty() => D::OldStringId(StringIdData { string: String::new() }),
            Some(D::String(s)) if !s.is_empty() => D::String(String::new()),
            _ => continue,
        };
        task.field_mut(&name)
            .ok_or_else(|| ObjectiveError::Write(format!("no `{name}`")))?
            .set(new)
            .map_err(|e| ObjectiveError::Write(format!("{name}: {e:?}")))?;
    }
    Ok(())
}
