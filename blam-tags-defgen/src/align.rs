//! Naming a definition struct's fields after Bungie's members.
//!
//! The decompiled headers come from builds close to, but not always the same
//! as, the kits' (Ares' `_weapon_definition` is 852 bytes, the H3 kit's 848),
//! so fields are matched to members by **sequence**, not by offset: the
//! best-scoring common subsequence where a pair needs the member's size
//! (the gap to the next member) to equal the field's and both to be float or
//! both not, and scores higher the more their names share; a pair whose names
//! share nothing is kept only between two that do. Ares sometimes flattens a struct the definitions nest
//! (a barrel's firing parameters), so each struct is also tried with its
//! inline structs expanded, and the better alignment wins.

use crate::definitions::{Field, Group, Struct};
use crate::headers::{CStruct, HeaderIndex};
use crate::sizes::Sizes;

/// A field reached while expanding a struct: which struct it belongs to,
/// its index there, and its size.
#[derive(Debug, Clone)]
struct Slot<'a> {
    owner: &'a str,
    index: usize,
    field: &'a Field,
    size: u32,
}

/// Kinds that hold no data.
pub fn is_layout_only(kind: &str) -> bool {
    matches!(kind, "explanation" | "custom" | "terminator" | "pad" | "skip" | "useless_pad")
}

fn is_float_kind(kind: &str) -> bool {
    kind.starts_with("real") || kind == "angle" || kind == "angle_bounds" || kind == "fraction_bounds"
}

/// Whether a struct's first field is its parent group's struct inlined
/// (`object`, `item`, `unit`, `device`), which Bungie declares separately.
pub fn inherits_parent(s: &Struct) -> bool {
    s.fields
        .first()
        .is_some_and(|f| f.kind == "struct" && matches!(f.name.as_deref(), Some("object" | "item" | "unit" | "device")))
}

fn expand<'a>(group: &'a Group, sizes: &mut Sizes, s: &'a Struct, flatten: bool, out: &mut Vec<Slot<'a>>, depth: u32) {
    for (index, field) in s.fields.iter().enumerate() {
        if is_layout_only(&field.kind) {
            continue;
        }
        if depth == 0 && index == 0 && inherits_parent(s) {
            continue;
        }
        let size = sizes.field(field).unwrap_or(0);
        if flatten && field.kind == "struct" && depth < 4 {
            if let Some(inner) = group.element_struct(field) {
                expand(group, sizes, inner, true, out, depth + 1);
                continue;
            }
        }
        out.push(Slot { owner: &s.name, index, field, size });
    }
}

fn matches(slot: &Slot, member_size: Option<u32>, member_float: bool) -> bool {
    if member_size.is_some_and(|m| m != slot.size) {
        return false;
    }
    is_float_kind(&slot.field.kind) == member_float
}

/// How alike a field's display name and a member's name are, 0..1: shared
/// words over the longer list, a word matching when one is a prefix of the
/// other (`msg`/`message`) or they are equal.
fn field_similarity(display: &str, member: &str) -> f32 {
    let split = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_ascii_lowercase())
            .collect()
    };
    let (a, b) = (split(display), split(member));
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let alike = |x: &str, y: &str| x == y || (x.len().min(y.len()) >= 3 && (x.starts_with(y) || y.starts_with(x)));
    let shared = a.iter().filter(|x| b.iter().any(|y| alike(x, y))).count();
    shared as f32 / a.len().max(b.len()) as f32
}

fn display_base(field: &Field) -> String {
    crate::names::parse(field.name.as_deref().unwrap_or("")).base
}

/// The best alignment of fields to members: a pair needs equal size and
/// float-ness, and scores 1 plus twice its name similarity, so a field Bungie
/// added after the decompiled build doesn't shift every name after it.
/// Returns `(slot, member, similarity)`.
fn align(slots: &[Slot], c: &CStruct) -> Vec<(usize, usize, f32)> {
    let sizes = c.member_sizes();
    let (n, m) = (slots.len(), c.members.len());
    let bases: Vec<String> = slots.iter().map(|s| display_base(s.field)).collect();
    let pair = |i: usize, j: usize| -> Option<f32> {
        matches(&slots[i], sizes[j], c.members[j].is_float()).then(|| field_similarity(&bases[i], &c.members[j].name))
    };
    let mut dp = vec![vec![0f32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            let skip = dp[i + 1][j].max(dp[i][j + 1]);
            dp[i][j] = match pair(i, j) {
                Some(sim) => skip.max(dp[i + 1][j + 1] + 1.0 + 2.0 * sim),
                None => skip,
            };
        }
    }
    let (mut i, mut j, mut pairs) = (0, 0, Vec::new());
    while i < n && j < m {
        if let Some(sim) = pair(i, j) {
            if (dp[i][j] - (dp[i + 1][j + 1] + 1.0 + 2.0 * sim)).abs() < 1e-4 {
                pairs.push((i, j, sim));
                i += 1;
                j += 1;
                continue;
            }
        }
        if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    pairs
}

/// Whether a pair whose names share nothing is still trusted: only when it
/// sits between two pairs that are adjacent to it on both sides and do share
/// words (Bungie's name and the display name simply differ there).
fn trusted(pairs: &[(usize, usize, f32)], k: usize) -> bool {
    let (i, j, sim) = pairs[k];
    if sim > 0.0 {
        return true;
    }
    let before = k.checked_sub(1).map(|p| pairs[p]).is_some_and(|(pi, pj, ps)| pi + 1 == i && pj + 1 == j && ps > 0.0);
    let after = pairs.get(k + 1).is_some_and(|&(ni, nj, ns)| ni == i + 1 && nj == j + 1 && ns > 0.0);
    before && after
}

/// The member names found for one definition struct.
#[derive(Debug, Default)]
pub struct Naming {
    /// The C struct the fields were aligned to.
    pub c_struct: Option<String>,
    /// How much of the larger side matched, 0..1.
    pub score: f32,
    /// `(owner struct, field index) → member name`. With flattening, fields
    /// of inline structs are named here too, under their own struct.
    pub names: Vec<(String, usize, String)>,
}

/// The C struct names a `size_string` like `sizeof(struct aim_assist_parameters)` mentions.
fn size_string_name(s: &Struct) -> Option<String> {
    let text = s.size_string.as_deref()?;
    let inner = text.split_once("sizeof(")?.1.split(')').next()?;
    Some(inner.trim().trim_start_matches("struct ").trim().to_owned())
}

/// The words of a struct name, for comparing a definition's name with a
/// declaration's (`weapon_barrel_firing_error_struct`, `WeaponBarrelIronSightsStruct`).
fn words(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for c in name.chars() {
        if c == '_' || (c.is_ascii_uppercase() && prev_lower) {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        }
        if c != '_' {
            cur.push(c.to_ascii_lowercase());
        }
        prev_lower = c.is_ascii_lowercase();
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out.retain(|w| !matches!(w.as_str(), "s" | "c" | "struct" | "block" | "definition" | "definitions" | "group"));
    out
}

/// Shared words over all words, 0..1.
fn name_similarity(a: &str, b: &str) -> f32 {
    let (wa, wb) = (words(a), words(b));
    if wa.is_empty() || wb.is_empty() {
        return 0.0;
    }
    let shared = wa.iter().filter(|w| wb.contains(w)).count();
    shared as f32 / wa.len().max(wb.len()) as f32
}

/// Align a definition struct to the best-matching declaration in `index`:
/// the structs of the header its `source_file` names, plus any struct its
/// `size_string` names. Below half a match, no names are taken.
pub fn name_struct(group: &Group, index: &HeaderIndex, s: &Struct) -> Naming {
    let mut sizes = Sizes::new(group);
    let mut candidates: Vec<&CStruct> = s.source_file.as_deref().map(|f| index.for_source_file(f).iter().collect()).unwrap_or_default();
    if let Some(name) = size_string_name(s) {
        candidates.extend(index.all().filter(|c| c.name == name));
    }
    let mut best: Option<(f32, &CStruct, Vec<Slot>, Vec<(usize, usize, f32)>)> = None;
    for flatten in [false, true] {
        let mut slots = Vec::new();
        expand(group, &mut sizes, s, flatten, &mut slots, 0);
        if slots.is_empty() {
            continue;
        }
        for c in &candidates {
            if c.members.is_empty() {
                continue;
            }
            let pairs = align(&slots, c);
            // A struct of one or two fields matches nearly anything of the same
            // shape, so the name decides there; elsewhere it only breaks ties.
            let similarity = name_similarity(&s.name, &c.name);
            if pairs.len() < 3 && similarity < 0.5 {
                continue;
            }
            let score = pairs.len() as f32 / slots.len().max(c.members.len()) as f32 + 0.1 * similarity;
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, c, slots.clone(), pairs));
            }
        }
    }
    let Some((score, c, slots, pairs)) = best else { return Naming::default() };
    let score = score.min(1.0);
    let names = if score >= 0.5 {
        (0..pairs.len())
            .filter(|&k| trusted(&pairs, k))
            .map(|k| {
                let (i, j, _) = pairs[k];
                (slots[i].owner.to_owned(), slots[i].index, c.members[j].name.clone())
            })
            .collect()
    } else {
        Vec::new()
    };
    Naming { c_struct: (score >= 0.5).then(|| c.name.clone()), score, names }
}
