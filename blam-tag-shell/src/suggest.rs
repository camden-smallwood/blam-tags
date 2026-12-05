//! Fuzzy "did you mean ...?" hints for the CLI.
//!
//! When the user mistypes a field path, we walk the parent struct's
//! field names and pick the closest by Levenshtein distance —
//! tolerant of small typos but rejecting matches that diverge too far
//! (`distance > typed.len() / 2 + 1`). This is a UX heuristic, not a
//! schema operation, so it lives in the shell rather than the lib.

use blam_tags::TagStruct;

/// If `typed` doesn't resolve to an actual field on `parent`, return
/// the closest existing field name when it's near enough to be worth
/// suggesting. Returns `None` when no field is within tolerance —
/// callers fall back to a plain "not found" error in that case.
pub fn suggest_field_name<'a>(parent: &TagStruct<'a>, typed: &str) -> Option<&'a str> {
    let typed_lower = typed.to_lowercase();
    let mut best: Option<(usize, &'a str)> = None;
    for candidate in parent.field_names() {
        let distance = edit_distance(&typed_lower, &candidate.to_lowercase());
        match best {
            Some((d, _)) if distance >= d => {}
            _ => best = Some((distance, candidate)),
        }
    }
    best.filter(|(d, _)| *d <= typed.len() / 2 + 1).map(|(_, s)| s)
}

/// Like [`suggest_field_name`], but for a whole `/`-separated path: the
/// last segment is compared with the fields of the struct its parent path
/// descends to, not with the root's, and the suggestion comes back as the
/// full path with that segment replaced. `None` when the parent itself does
/// not resolve (the typo is further up) or nothing is close enough.
pub fn suggest_field_path(root: &TagStruct<'_>, path: &str) -> Option<String> {
    let (parent_path, last) = match path.rsplit_once('/') {
        Some((parent, last)) => (Some(parent), last),
        None => (None, path),
    };
    let parent = match parent_path {
        Some(p) if !p.is_empty() => root.descend(p)?,
        _ => *root,
    };
    // Compare the name alone: an element index or a `Type:` filter is not
    // part of any field's name.
    let name = last.split('[').next().unwrap_or(last);
    let name = name.rsplit_once(':').map_or(name, |(_, n)| n);
    let suggestion = suggest_field_name(&parent, name)?;
    Some(match parent_path {
        Some(p) => format!("{p}/{suggestion}"),
        None => suggestion.to_owned(),
    })
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (m, n) = (a.len(), b.len());
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    // A DP table: the indices are the edit distance's coordinates.
    #[allow(clippy::needless_range_loop)]
    for i in 0..=m { dp[i][0] = i; }
    // A DP table: the indices are the edit distance's coordinates.
    #[allow(clippy::needless_range_loop)]
    for j in 0..=n { dp[0][j] = j; }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1).min(dp[i][j - 1] + 1).min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[m][n]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typo_in_a_nested_segment_is_matched_against_its_own_struct() {
        let mut tag = blam_tags::TagFile::new("../definitions/halo3_mcc/collision_model.json").expect("a new tag");
        tag.root_mut()
            .field_path_mut("regions")
            .and_then(|mut field| field.as_block_mut().map(|mut block| block.add_element()))
            .expect("a regions block to add to");
        let root = tag.root();
        let suggestion = suggest_field_path(&root, "regions[0]/permutationz").expect("a suggestion");
        assert!(suggestion.starts_with("regions[0]/permutations"), "{suggestion}");
        assert!(suggest_field_path(&root, "regionz[0]/permutations").is_none(), "the parent does not resolve");
    }
}
