//! The binding policy manifest.
//!
//! The generator applies defaults by rule; this file is where a human
//! overrides them. Every exclusion carries a `reason`, and every reason is
//! reproduced in the coverage report — so "we bound the whole crate" stays an
//! auditable claim rather than an assertion.

use serde::Deserialize;
use std::collections::HashMap;

/// Top-level manifest, deserialized from `bindings.toml`.
#[derive(Debug, Deserialize)]
pub struct Policy {
    /// Global emission settings.
    pub options: Options,
    /// Per-module rules, keyed by module path without the crate name
    /// (`math`, `tag_files::tag_fields`, …). A key covers its module and
    /// every module under it; the longest covering key wins.
    #[serde(default)]
    pub module: HashMap<String, ModuleRule>,
    /// Per-type overrides, keyed by Rust type name.
    #[serde(default)]
    pub types: HashMap<String, TypeRule>,
}

/// Global emission settings.
#[derive(Debug, Deserialize)]
pub struct Options {
    /// The Rust crate being wrapped, as named in generated `use` paths.
    pub krate: String,
    /// The Python module name the extension registers as.
    pub python_module: String,
}

/// What to do with a whole module.
#[derive(Debug, Deserialize)]
pub struct ModuleRule {
    /// `"auto"` to generate, `"skip"` to exclude wholesale.
    pub strategy: Strategy,
    /// Required when `strategy = "skip"`; surfaced in the coverage report.
    #[serde(default)]
    pub reason: Option<String>,
}

/// What to do with a single type.
#[derive(Debug, Deserialize, Default)]
pub struct TypeRule {
    /// Overrides the module-level strategy for this type.
    #[serde(default)]
    pub strategy: Option<Strategy>,
    /// Required when skipping or deferring to a hand-written impl.
    #[serde(default)]
    pub reason: Option<String>,
    /// Python-visible class name. Defaults to the Rust type name.
    #[serde(default)]
    pub python_name: Option<String>,
    /// Concrete instantiations to emit for a generic type. A generic struct
    /// has no single ABI, so it cannot be wrapped directly — each
    /// monomorphization becomes its own Python class.
    #[serde(default)]
    pub monomorphize: Vec<Mono>,
}

/// One concrete instantiation of a generic type.
#[derive(Debug, Deserialize)]
pub struct Mono {
    /// Concrete type arguments, in declaration order (e.g. `["f32"]`).
    pub args: Vec<String>,
    /// Python class name for this instantiation.
    pub name: String,
    /// Extra Python-level names bound to the same class. Several Rust
    /// aliases often collapse onto one instantiation — `RealBounds`,
    /// `AngleBounds`, and `FractionBounds` are all `Bounds<f32>`.
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// How a module or type should be handled.
#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Strategy {
    /// Generate a wrapper from the rustdoc description.
    Auto,
    /// Do not generate; a hand-written wrapper is expected in `manual/`.
    Manual,
    /// Deliberately unbound.
    Skip,
}

impl Policy {
    /// Load and validate the manifest.
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {path}: {e}"))?;
        let policy: Policy =
            toml::from_str(&text).map_err(|e| format!("parsing {path}: {e}"))?;

        // A skip with no reason is exactly the silent-gap failure the
        // coverage report exists to prevent — reject it at load time.
        for (name, rule) in &policy.module {
            if rule.strategy != Strategy::Auto && rule.reason.is_none() {
                return Err(format!("module `{name}`: {:?} requires a `reason`", rule.strategy));
            }
        }
        for (name, rule) in &policy.types {
            if matches!(rule.strategy, Some(s) if s != Strategy::Auto) && rule.reason.is_none() {
                return Err(format!("type `{name}`: non-auto strategy requires a `reason`"));
            }
        }
        Ok(policy)
    }

    /// The rule for a module path: the longest key that is the path itself
    /// or one of its ancestors (`tag_files` covers
    /// `tag_files::tag_groups::tag_instances`), with that key.
    pub fn rule_for_module(&self, module: &str) -> Option<(&str, &ModuleRule)> {
        self.module
            .iter()
            .filter(|(key, _)| {
                module == key.as_str()
                    || module.strip_prefix(key.as_str()).is_some_and(|rest| rest.starts_with("::"))
            })
            .max_by_key(|(key, _)| key.len())
            .map(|(key, rule)| (key.as_str(), rule))
    }

    /// Resolve the effective strategy for a type in a module. A type rule
    /// wins over the module's; a module no key covers is skipped (the
    /// generator refuses to run while any item's module is uncovered).
    pub fn strategy_for(&self, module: &str, ty: &str) -> Strategy {
        if let Some(rule) = self.types.get(ty)
            && let Some(s) = rule.strategy
        {
            return s;
        }
        self.rule_for_module(module).map(|(_, m)| m.strategy).unwrap_or(Strategy::Skip)
    }

    /// The reason a type or its module is not being generated.
    pub fn reason_for(&self, module: &str, ty: &str) -> String {
        self.types
            .get(ty)
            .and_then(|r| r.reason.clone())
            .or_else(|| self.rule_for_module(module).and_then(|(_, m)| m.reason.clone()))
            .unwrap_or_else(|| "module not listed in policy".into())
    }

    /// Per-type override record, if one exists.
    pub fn rule(&self, ty: &str) -> Option<&TypeRule> {
        self.types.get(ty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A nested key overrides its ancestor for its own subtree only.
    #[test]
    fn the_longest_covering_key_wins() {
        let policy: Policy = toml::from_str(
            "[options]\nkrate = \"blam_tags\"\npython_module = \"blam_tags\"\n\
             [module.tag_files]\nstrategy = \"skip\"\nreason = \"internals\"\n\
             [module.\"tag_files::tag_fields\"]\nstrategy = \"auto\"\n",
        )
        .expect("a valid policy");
        assert_eq!(policy.strategy_for("tag_files::tag_fields", "X"), Strategy::Auto);
        assert_eq!(policy.strategy_for("tag_files::tag_fields::inner", "X"), Strategy::Auto);
        assert_eq!(policy.strategy_for("tag_files::tag_groups", "X"), Strategy::Skip);
        assert_eq!(policy.reason_for("tag_files::tag_groups", "X"), "internals");
        assert_eq!(policy.strategy_for("tag_files", "X"), Strategy::Skip);
        // A key covers by whole segments: `tag_files` is no ancestor of `tag_files_x`.
        assert!(policy.rule_for_module("tag_files_x").is_none());
        assert_eq!(policy.rule_for_module("tag_files::tag_fields::inner").map(|(key, _)| key), Some("tag_files::tag_fields"));
    }
}
