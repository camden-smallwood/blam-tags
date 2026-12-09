//! Super lists: one Rust enum per option-list lineage.
//!
//! Lists join when one super field uses them in different games. A super list's
//! options are in the order of its longest member list (the newest game's on a
//! tie), so a variant's discriminant is that game's value; every member keeps a
//! map from its own values to variants, which is the identity wherever a game
//! only appended options. Options match by base name or `{old}` names; repeated
//! or blank names (`unused`, ``) fall back to position.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::Merged;
use crate::games::{Game, GameMask};
use crate::markup::fold;
use crate::schema::{FieldDef, GameSchema, ListId};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperOption {
    /// Folded base name.
    pub key: String,
    /// The display base of the member it came from first.
    pub name: String,
    pub games: GameMask,
}

/// One game's list in a super list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListMember {
    pub game: Game,
    pub list: ListId,
    /// The game's value (index or bit) → variant.
    pub map: Vec<u32>,
}

impl ListMember {
    /// Whether every value is its own variant: no per-game map needed.
    pub fn is_identity(&self) -> bool {
        self.map.iter().enumerate().all(|(i, v)| *v as usize == i)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperList {
    pub options: Vec<SuperOption>,
    pub members: Vec<ListMember>,
    /// Used by a flags field in some game (bits) rather than an enum (values).
    pub flags: bool,
}

/// How a candidate base ranks: games renumbered, then the longest list, then
/// the newest game (lower is better).
type BaseScore = (usize, std::cmp::Reverse<usize>, std::cmp::Reverse<Game>);

/// A candidate base for a class of lists: its score, the member order it
/// gives, and the merged options and members that order produces.
type BaseCandidate = (BaseScore, Vec<usize>, Vec<SuperOption>, Vec<ListMember>);

fn find(parent: &mut [usize], x: usize) -> usize {
    let mut r = x;
    while parent[r] != r {
        r = parent[r];
    }
    let mut x = x;
    while parent[x] != r {
        let next = parent[x];
        parent[x] = r;
        x = next;
    }
    r
}

pub(super) fn build(merged: &mut Merged, schemas: &[GameSchema]) {
    let schema = |g: Game| schemas.iter().find(|s| s.game == g).unwrap();
    // Nodes: every (game, list) a field uses.
    let mut node: HashMap<(Game, ListId), usize> = HashMap::new();
    let mut nodes: Vec<(Game, ListId)> = Vec::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut flags_node: Vec<bool> = Vec::new();
    let mut field_nodes: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (si, s) in merged.structs.iter().enumerate() {
        for (fi, f) in s.fields.iter().enumerate() {
            let mut ns = Vec::new();
            for r in &f.per_game {
                let field = &schema(r.game).structs[r.structure as usize].fields[r.field as usize];
                if let FieldDef::List(l) = field.def {
                    let n = *node.entry((r.game, l)).or_insert_with(|| {
                        nodes.push((r.game, l));
                        parent.push(parent.len());
                        flags_node.push(false);
                        nodes.len() - 1
                    });
                    if field.ty.is_flags() {
                        flags_node[n] = true;
                    }
                    ns.push(n);
                }
            }
            if !ns.is_empty() {
                field_nodes.push((si, fi, ns));
            }
        }
    }
    for (_, _, ns) in &field_nodes {
        for w in ns.windows(2) {
            let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
            if a != b {
                parent[a] = b;
            }
        }
    }
    // Classes in first-seen order.
    let mut class_of: HashMap<usize, usize> = HashMap::new();
    let mut classes: Vec<Vec<usize>> = Vec::new();
    for n in 0..nodes.len() {
        let r = find(&mut parent, n);
        let c = *class_of.entry(r).or_insert_with(|| {
            classes.push(Vec::new());
            classes.len() - 1
        });
        classes[c].push(n);
    }
    let mut node_list: HashMap<usize, usize> = HashMap::new();
    for class_members in &classes {
        // The base decides the variant order: try each member and keep the one
        // that leaves the fewest games renumbered (then the longest, then the
        // newest game).
        let mut best: Option<BaseCandidate> = None;
        for &first in class_members {
            let mut members: Vec<usize> = std::iter::once(first).chain(class_members.iter().copied().filter(|&n| n != first)).collect();
            members[1..].sort_by_key(|&n| {
                let (g, l) = nodes[n];
                (std::cmp::Reverse(schema(g).lists[l as usize].options.len()), std::cmp::Reverse(g))
            });
            let (options, out_members) = merge_members(&members, &nodes, &schema);
            let renumbered = out_members.iter().filter(|m| !m.is_identity()).count();
            let (g, l) = nodes[first];
            let score = (renumbered, std::cmp::Reverse(schema(g).lists[l as usize].options.len()), std::cmp::Reverse(g));
            if best.as_ref().is_none_or(|b| score < b.0) {
                best = Some((score, members, options, out_members));
            }
        }
        let (_, members, options, out_members) = best.expect("a class has members");
        let flags = members.iter().any(|&n| flags_node[n]);
        let at = merged.lists.len();
        for &n in &members {
            node_list.insert(n, at);
        }
        merged.lists.push(SuperList { options, members: out_members, flags });
    }
    for (si, fi, ns) in field_nodes {
        merged.structs[si].fields[fi].list = ns.first().and_then(|n| node_list.get(n)).copied();
    }
}

/// Merge `members` (the first is the base) into options and per-member maps.
fn merge_members<'a>(
    members: &[usize],
    nodes: &[(Game, ListId)],
    schema: &dyn Fn(Game) -> &'a GameSchema,
) -> (Vec<SuperOption>, Vec<ListMember>) {
    let mut out_members = Vec::new();
        let mut options: Vec<SuperOption> = Vec::new();
        let mut aliases: HashMap<String, Vec<usize>> = HashMap::new();
        for &n in members {
            let (game, list) = nodes[n];
            let opts = &schema(game).lists[list as usize].options;
            let mut used = vec![false; options.len()];
            let mut map = Vec::with_capacity(opts.len());
            for (i, o) in opts.iter().enumerate() {
                let key = fold(&o.base);
                let names: Vec<String> = std::iter::once(key.clone())
                    .chain(o.old_names.iter().filter_map(|x| x.name.as_deref()).map(fold))
                    .filter(|k| !k.is_empty())
                    .collect();
                let by_name = names
                    .iter()
                    .filter_map(|k| aliases.get(k))
                    .flatten()
                    .copied()
                    .find(|&v| !used.get(v).copied().unwrap_or(true));
                // A blank or repeated name keeps its position when that slot is free.
                let positional = (i < options.len() && !used[i] && (key.is_empty() || options[i].key == key)).then_some(i);
                let v = match by_name.or(positional) {
                    Some(v) => v,
                    None => {
                        options.push(SuperOption { key, name: o.base.clone(), games: GameMask::default() });
                        used.push(false);
                        options.len() - 1
                    }
                };
                used[v] = true;
                options[v].games.insert(game);
                for k in &names {
                    let entry = aliases.entry(k.clone()).or_default();
                    if !entry.contains(&v) {
                        entry.push(v);
                    }
                }
                map.push(v as u32);
            }
            out_members.push(ListMember { game, list, map });
        }
    (options, out_members)
}
