//! Rust names for definitions: fields in snake_case, types in CamelCase after
//! Bungie's C names with the C++ prefixes dropped.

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
    let trimmed = ["s_", "c_", "e_", "u_", "x_", "k_"].iter().find_map(|p| trimmed.strip_prefix(p)).unwrap_or(trimmed);
    // Words split at anything not a letter or digit (`trans. flag data`).
    trimmed
        .split(|c: char| !c.is_ascii_alphanumeric())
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
    fn snake_and_camel() {
        assert_eq!(snake("zoom-in sound"), "zoom_in_sound");
        assert_eq!(snake("type"), "r#type");
        assert_eq!(snake("self"), "self_");
        assert_eq!(snake("2d scale"), "_2d_scale");
        assert_eq!(type_name("_weapon_definition"), "WeaponDefinition");
        assert_eq!(type_name("s_melee_damage_parameters"), "MeleeDamageParameters");
        assert_eq!(type_name("weapon_barrel_definition"), "WeaponBarrelDefinition");
        assert_eq!(type_name("node trans. flag dataStruct"), "NodeTransFlagDataStruct");
    }
}
