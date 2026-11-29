//! The markup in a definition's display names, read the way tool reads it.
//!
//! A name is `base{old names}` followed, in any order, by `:units`, flag
//! characters (`*` read-only, `!` runtime or hidden, `^` element label, `~`),
//! `&alias`, `|suffix` and finally `#help`:
//!
//! - `ready time:seconds#…`
//! - `max blur{max blur x}:[0 - 0.2]#…`
//! - `xenon compiled shader{..:xenon compiled shader}`
//! - `overlay group{pose overlay|overlay}`
//! - `name^*`
//!
//! The base runs to the first of `: * # ^ | ! { } & ~` (Reach tool's
//! `tag_group_editing.cpp`), and it is what a saved layout stores: tool's
//! layout writer cuts every name there. The `{…}` qualifiers are only read when
//! `{` follows the base directly; each is an old name the field was saved
//! under, optionally reached through a `:`-separated scope path where `..` is
//! the enclosing struct and `.` the current one (`tag_group_fixup.cpp`).

use serde::{Deserialize, Serialize};

const BASE_END: &[char] = &[':', '*', '#', '^', '|', '!', '{', '}', '&', '~', '\u{1}'];

/// One step of an old name's scope path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScopeStep {
    /// `..`: the struct enclosing the current one (structs only; never out
    /// of a block or array element).
    Parent,
    /// A child struct of the current scope, by its base name.
    Child(String),
}

/// A name a field was saved under before a rename or a move.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OldName {
    /// Where to look, from the scope that holds the field now.
    pub scope: Vec<ScopeStep>,
    /// The old base name; `None` for `{.}`/`{..}`, which say an aggregate's
    /// fields used to sit directly in that scope.
    pub name: Option<String>,
}

/// A parsed display name.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayName {
    /// What saved layouts store and what fields are matched on.
    pub base: String,
    pub old_names: Vec<OldName>,
    /// The text after `:` (`seconds`, `[0,1]`, `world units`).
    pub units: Option<String>,
    pub help: Option<String>,
    /// `&alias`.
    pub alias: Option<String>,
    /// `*`
    pub read_only: bool,
    /// `!`
    pub hidden: bool,
    /// `^`
    pub element_label: bool,
}

pub fn parse(raw: &str) -> DisplayName {
    let mut out = DisplayName::default();
    let (body, help) = match raw.split_once('#') {
        Some((b, h)) => (b, Some(h.to_owned()).filter(|h| !h.is_empty())),
        None => (raw, None),
    };
    out.help = help;
    let end = body.find(BASE_END).unwrap_or(body.len());
    out.base = body[..end].trim().to_owned();
    let mut rest = &body[end..];
    if let Some(inner) = rest.strip_prefix('{') {
        if let Some(close) = inner.find('}') {
            out.old_names = inner[..close].split('|').map(old_name).collect();
            rest = &inner[close + 1..];
        }
    }
    // Flags, alias, suffix and units, in any order.
    let mut units = String::new();
    let mut in_units = false;
    let mut chars = rest.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' => out.read_only = true,
            '!' => out.hidden = true,
            '^' => out.element_label = true,
            '~' | '\u{1}' => {}
            '&' => {
                let alias: String = std::iter::from_fn(|| chars.next_if(|c| !matches!(c, '|' | ':'))).collect();
                out.alias = Some(alias.trim().to_owned()).filter(|a| !a.is_empty());
                in_units = false;
            }
            '|' => {
                // A display suffix (`|CCBBAA`): not part of the name.
                while chars.next_if(|c| !matches!(c, ':' | '&')).is_some() {}
                in_units = false;
            }
            ':' if !in_units => in_units = true,
            other if in_units => units.push(other),
            _ => {}
        }
    }
    out.units = Some(units.trim().to_owned()).filter(|u| !u.is_empty());
    out
}

fn old_name(text: &str) -> OldName {
    let parts: Vec<&str> = text.split(':').map(str::trim).collect();
    let mut scope = Vec::new();
    let mut name = None;
    for (i, part) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        match *part {
            ".." => scope.push(ScopeStep::Parent),
            "." | "" => {}
            p if last => name = Some(p.to_owned()),
            p => scope.push(ScopeStep::Child(p.to_owned())),
        }
    }
    OldName { scope, name }
}

/// The key names are compared on across games: lowercase letters and digits
/// of a base name. (Tool compares bases case-sensitively within one game; across
/// games the spelling of case and spaces drifts, `reticle_screen_name` vs
/// `reticle screen name`.)
pub fn fold(base: &str) -> String {
    base.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_units_and_help() {
        let n = parse("ready time:seconds#how long it takes");
        assert_eq!(n.base, "ready time");
        assert_eq!(n.units.as_deref(), Some("seconds"));
        assert_eq!(n.help.as_deref(), Some("how long it takes"));
        assert!(n.old_names.is_empty());
    }

    #[test]
    fn qualifiers_before_units() {
        let n = parse("max blur{max blur x}:[0 - 0.2]#help");
        assert_eq!(n.base, "max blur");
        assert_eq!(n.old_names, vec![OldName { scope: vec![], name: Some("max blur x".into()) }]);
        assert_eq!(n.units.as_deref(), Some("[0 - 0.2]"));
    }

    #[test]
    fn scope_paths_and_several_old_names() {
        let n = parse("xenon compiled shader{..:xenon compiled shader}");
        assert_eq!(n.base, "xenon compiled shader");
        assert_eq!(n.old_names, vec![OldName { scope: vec![ScopeStep::Parent], name: Some("xenon compiled shader".into()) }]);
        assert_eq!(n.units, None);
        let n = parse("overlay groups{pose overlays|NEW overlays}|CCBBAA");
        assert_eq!(n.old_names.len(), 2);
        assert_eq!(n.units, None);
        let n = parse("distance parameters{.}");
        assert_eq!(n.old_names, vec![OldName { scope: vec![], name: None }]);
    }

    #[test]
    fn flags_alias_and_trailing_flags_on_units() {
        let n = parse("name^*");
        assert!(n.element_label && n.read_only);
        assert_eq!(n.base, "name");
        let n = parse("item flags{flags}&flags");
        assert_eq!(n.alias.as_deref(), Some("flags"));
        assert_eq!(n.old_names[0].name.as_deref(), Some("flags"));
        let n = parse("radius:world units*!");
        assert_eq!(n.units.as_deref(), Some("world units"));
        assert!(n.read_only && n.hidden);
    }

    #[test]
    fn option_qualifiers() {
        let n = parse("missile launcher{missle launcher}");
        assert_eq!(n.base, "missile launcher");
        assert_eq!(n.old_names[0].name.as_deref(), Some("missle launcher"));
    }
}
