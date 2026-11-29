//! Field display names: their markup, and the forms used to match and to name.
//!
//! A display name reads `base:units#help`, with flag characters after the
//! base: `*` read-only, `!` runtime or hidden, `^` element label, `&` alias
//! follows. Examples: `ready time:seconds`, `node list checksum*`,
//! `heat recovery threshold:[0,1]#the heat value…`.

/// The parts of a display name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisplayName {
    /// The name without units, help or flag characters.
    pub base: String,
    /// The text after `:`, before `#` (`seconds`, `[0,1]`, `world units`).
    pub units: Option<String>,
    /// Whether `!` marks it a runtime field.
    pub runtime: bool,
}

pub fn parse(raw: &str) -> DisplayName {
    let before_help = raw.split('#').next().unwrap_or("");
    let before_alias = before_help.split('&').next().unwrap_or("");
    let (base, units) = match before_alias.split_once(':') {
        Some((b, u)) => (b, Some(u.trim().to_owned()).filter(|u| !u.is_empty())),
        None => (before_alias, None),
    };
    let runtime = base.contains('!');
    let base: String = base.chars().filter(|c| !matches!(c, '*' | '!' | '^')).collect();
    DisplayName { base: base.trim().to_owned(), units, runtime }
}

/// The key two games' fields are matched on: lowercase letters and digits.
pub fn fold(base: &str) -> String {
    base.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

/// A Rust field name from a display base: snake_case, keywords escaped.
pub fn snake(base: &str) -> String {
    let mut out = String::new();
    let mut last_sep = true;
    for c in base.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            last_sep = false;
        } else if !last_sep {
            out.push('_');
            last_sep = true;
        }
    }
    let out = out.trim_end_matches('_').to_owned();
    let out = if out.starts_with(|c: char| c.is_ascii_digit()) { format!("_{out}") } else { out };
    if matches!(out.as_str(), "self" | "super" | "crate") {
        format!("{out}_")
    } else if matches!(
        out.as_str(),
        "as" | "async" | "await" | "box" | "break" | "const" | "continue" | "do" | "dyn" | "else" | "enum" | "extern"
            | "false" | "final" | "fn" | "for" | "gen" | "if" | "impl" | "in" | "let" | "loop" | "macro" | "match"
            | "mod" | "move" | "mut" | "override" | "priv" | "pub" | "ref" | "return" | "static" | "struct" | "trait"
            | "true" | "try" | "type" | "typeof" | "unsafe" | "use" | "virtual" | "where" | "while" | "yield"
    ) {
        format!("r#{out}")
    } else if out.is_empty() {
        "unnamed".to_owned()
    } else {
        out
    }
}

/// A Rust type name from a C struct name: prefixes (`s_`, `c_`, `_`) dropped,
/// CamelCase.
pub fn type_name(c_name: &str) -> String {
    let trimmed = c_name.trim_start_matches('_');
    let trimmed = ["s_", "c_", "e_", "u_", "x_", "k_"]
        .iter()
        .find_map(|p| trimmed.strip_prefix(p))
        .unwrap_or(trimmed);
    trimmed
        .split('_')
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            c.next().map(|f| f.to_ascii_uppercase().to_string() + c.as_str()).unwrap_or_default()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_display_name_splits_into_base_units_and_flags() {
        let n = parse("heat recovery threshold:[0,1]#the heat value");
        assert_eq!(n.base, "heat recovery threshold");
        assert_eq!(n.units.as_deref(), Some("[0,1]"));
        assert!(!n.runtime);
        let r = parse("runtime weapon power on velocity!");
        assert_eq!(r.base, "runtime weapon power on velocity");
        assert!(r.runtime);
        assert_eq!(parse("node list checksum*").base, "node list checksum");
    }

    #[test]
    fn names_fold_snake_and_camel() {
        assert_eq!(fold("Zoom-In Sound"), "zoominsound");
        assert_eq!(snake("zoom-in sound"), "zoom_in_sound");
        assert_eq!(snake("type"), "r#type");
        assert_eq!(snake("2d scale"), "_2d_scale");
        assert_eq!(type_name("_weapon_definition"), "WeaponDefinition");
        assert_eq!(type_name("s_melee_damage_parameters"), "MeleeDamageParameters");
        assert_eq!(type_name("weapon_barrel_definition"), "WeaponBarrelDefinition");
    }
}
