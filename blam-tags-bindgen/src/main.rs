//! Generates the PyO3 bindings for `blam-tags` from rustdoc JSON.
//!
//! ```text
//! cargo run -p blam-tags-bindgen [-- <rustdoc json>... [<bindings.toml>]]
//! ```
//!
//! With no JSON arguments it documents the engine itself first: `blam-tags`,
//! then `blam-tags-core`, which `blam-tags` re-exports with a glob that
//! rustdoc does not inline. Both run with the pinned nightly in
//! [`RUSTDOC_TOOLCHAIN`], the features `blam-tags-py` enables by default
//! (and the core features those forward to), and a target directory of the
//! generator's own, `<workspace>/target/bindgen`, whatever `CARGO_TARGET_DIR`
//! says. So the input is always the engine as it stands: a JSON left in
//! `target/doc` could be from before the last edit, from another toolchain,
//! or deleted by a plain `cargo doc`. JSON paths given on the command line
//! are read as they are, the engine's first, for when that is the point; an
//! argument ending in `.toml` is the policy manifest.
//!
//! Only this generator needs nightly (`rustup toolchain install` the pinned
//! one). Its output is checked into the repository, so the `blam-tags-py`
//! wheel builds on stable. CI regenerates it and fails on any difference.

mod emit;
mod policy;
mod rdoc;

use std::path::{Path, PathBuf};
use std::process::Command;

/// The nightly whose rustdoc JSON this generator reads. The format is
/// unstable and changes between nightlies; [`rdoc::EXPECTED_FORMAT_VERSION`]
/// is this toolchain's. CI installs the same one.
const RUSTDOC_TOOLCHAIN: &str = "nightly-2026-07-02";

fn main() {
    if let Err(e) = run() {
        eprintln!("blam-tags-bindgen: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("no workspace root")?
        .to_path_buf();

    let (mut dumps, mut manifest) = (Vec::new(), None);
    for arg in std::env::args().skip(1) {
        if arg.ends_with(".toml") {
            if manifest.replace(arg).is_some() {
                return Err("more than one bindings manifest given".to_owned());
            }
        } else {
            dumps.push(arg);
        }
    }
    if dumps.is_empty() {
        dumps = document_crates(&root)?.iter().map(|p| p.display().to_string()).collect();
    }
    let manifest = manifest
        .unwrap_or_else(|| root.join("blam-tags-py/bindings.toml").display().to_string());

    let krate = rdoc::Crate::load_many(&dumps)?;
    let policy = policy::Policy::load(&manifest)?;
    check_policy(&krate, &policy, &manifest, &dumps.join(", "))?;

    let features = feature_map(&root.join("blam-tags-py/Cargo.toml"), &root.join("blam-tags/Cargo.toml"))?;
    let mut emitter = emit::Emitter::with_features(&krate, &policy, features)?;
    let emit::Output { rs, mut pyi, coverage, stubs } = emitter.run()?;

    let out = root.join("blam-tags-py");

    // The `manual/` facade types are skipped by the generator (they carry
    // lifetimes that cannot be mechanically wrapped), so their stubs are
    // hand-written. Append them verbatim so the `.pyi` covers the whole module.
    let manual_pyi = out.join("manual.pyi");
    if manual_pyi.exists() {
        let stubs = std::fs::read_to_string(&manual_pyi)
            .map_err(|e| format!("reading {}: {e}", manual_pyi.display()))?;
        pyi.push('\n');
        pyi.push_str(&stubs);
    }

    write(&out.join("src/generated.rs"), &rs)?;
    write(&out.join("COVERAGE.md"), &coverage)?;

    // The stubs go in the wheel's package source, `python/blam_tags/`: the
    // extension's own as its `__init__.pyi`, each submodule's beside it
    // (`math/__init__.pyi`, `math/real_math.pyi`). Every stub there is
    // regenerated, so a submodule that went away loses its; the hand-written
    // `__init__.py` and `py.typed` stay.
    let stub_root = out.join("python").join(&policy.options.python_module);
    clear_stubs(&stub_root)?;
    write(&stub_root.join("__init__.pyi"), &pyi)?;
    for (file, stub) in &stubs {
        let path = stub_root.join(file);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        }
        write(&path, stub)?;
    }

    let classes = rs.matches("#[pyclass(").count();
    let methods = rs.matches("    fn ").count();
    println!("generated {classes} classes, {methods} methods");
    println!("  src/generated.rs, COVERAGE.md and python/ with {} submodule stub(s) under {}", stubs.len(), out.display());
    Ok(())
}

/// Check the policy against the crates, before anything is generated.
///
/// - **Unlisted:** every public top-level module of every crate needs a key
///   of its own, so a new module is a decision someone made rather than a
///   silent skip. Keys for nested modules are optional overrides.
/// - **Stale:** every module key must name a public module, at any depth,
///   and every type key a public struct or enum; a renamed module or type
///   would otherwise leave its rule silently applying to nothing.
/// - **Uncovered:** every public struct, enum and function must sit in a
///   module some key covers. One that does not (an item of a private
///   top-level module, or of a crate root) would be dropped unreported.
fn check_policy(krate: &rdoc::Crate, policy: &policy::Policy, manifest: &str, json: &str) -> Result<(), String> {
    let top = krate.public_top_modules();
    if top.is_empty() {
        return Err(format!("{json}: found no public modules in the crate roots"));
    }
    let unlisted: Vec<&String> = top.iter().filter(|m| !policy.module.contains_key(*m)).collect();
    if !unlisted.is_empty() {
        return Err(format!(
            "{} public module(s) not listed in {manifest}; add a `[module.<name>]` \
             entry (strategy \"auto\", or \"skip\" with a reason) for each:\n  {}",
            unlisted.len(),
            unlisted.iter().map(|m| m.as_str()).collect::<Vec<_>>().join("\n  ")
        ));
    }

    let modules = krate.public_modules();
    let mut stale: Vec<String> = policy
        .module
        .keys()
        .filter(|m| !modules.contains(m))
        .map(|m| format!("[module.{}]", toml_key(m)))
        .collect();
    let type_names: std::collections::BTreeSet<&str> = krate
        .ids_of_kind("struct")
        .chain(krate.ids_of_kind("enum"))
        .filter_map(|id| krate.item(id).and_then(rdoc::Crate::name))
        .collect();
    stale.extend(
        policy
            .types
            .keys()
            .filter(|t| !type_names.contains(t.as_str()))
            .map(|t| format!("[types.{t}]")),
    );
    if !stale.is_empty() {
        stale.sort();
        return Err(format!(
            "{} entr(y/ies) in {manifest} name no public module or type of the crate; \
             remove or rename each:\n  {}",
            stale.len(),
            stale.join("\n  ")
        ));
    }

    let mut uncovered: Vec<String> = ["struct", "enum", "function"]
        .into_iter()
        .flat_map(|kind| krate.ids_of_kind(kind))
        .filter(|id| krate.item(id).is_some_and(rdoc::Crate::is_public))
        .filter_map(|id| {
            let module = krate.module_path(id).unwrap_or_default();
            policy.rule_for_module(&module).is_none().then(|| {
                let name = krate.item(id).and_then(rdoc::Crate::name).unwrap_or("?");
                if module.is_empty() { name.to_owned() } else { format!("{module}::{name}") }
            })
        })
        .collect();
    if !uncovered.is_empty() {
        uncovered.sort();
        return Err(format!(
            "{} public item(s) sit in a module no `[module.*]` entry in {manifest} covers:\n  {}",
            uncovered.len(),
            uncovered.join("\n  ")
        ));
    }
    Ok(())
}

/// A module path as a TOML table key: quoted once it has a `::`.
fn toml_key(path: &str) -> String {
    if path.contains("::") { format!("\"{path}\"") } else { path.to_owned() }
}

/// Run rustdoc over `blam-tags` and then `blam-tags-core`, and return the
/// JSON each wrote, the engine's first.
fn document_crates(root: &Path) -> Result<Vec<PathBuf>, String> {
    let features = python_crate_features(&root.join("blam-tags-py/Cargo.toml"))?;
    let core_features = core_features(&root.join("blam-tags/Cargo.toml"), &features)?;
    let target = root.join("target/bindgen");
    let mut out = Vec::new();
    for (package, features) in [("blam-tags", &features), ("blam-tags-core", &core_features)] {
        println!("documenting {package} with {RUSTDOC_TOOLCHAIN} (features: {features})");
        // `cargo` from PATH, which is rustup's proxy and honours `+toolchain`,
        // rather than `$CARGO`, the stable cargo running this program. The
        // outer cargo's own settings are not this build's.
        let mut command = Command::new("cargo");
        command.arg(format!("+{RUSTDOC_TOOLCHAIN}")).args(["rustdoc", "-p", package]);
        if !features.is_empty() {
            command.args(["--features", features]);
        }
        let status = command
            .arg("--manifest-path")
            .arg(root.join("Cargo.toml"))
            .arg("--target-dir")
            .arg(&target)
            .args(["--", "-Z", "unstable-options", "--output-format", "json"])
            .env_remove("RUSTUP_TOOLCHAIN")
            .env_remove("RUSTC")
            .env_remove("RUSTDOC")
            .env_remove("CARGO_TARGET_DIR")
            .status()
            .map_err(|e| format!("running cargo: {e}"))?;
        if !status.success() {
            return Err(format!(
                "rustdoc of {package} failed ({status}); is the toolchain installed? \
                 rustup toolchain install {RUSTDOC_TOOLCHAIN}"
            ));
        }
        out.push(target.join(format!("doc/{}.json", package.replace('-', "_"))));
    }
    Ok(out)
}

/// The `blam-tags-core` features the given `blam-tags` features enable,
/// comma-separated (possibly empty): every `blam-tags-core/<name>` they
/// reach in `blam-tags`' manifest, directly or through its other features.
/// The core has to be documented as the wheel builds it, or a module behind
/// a missing feature would be invisible to the policy check.
fn core_features(manifest: &Path, engine_features: &str) -> Result<String, String> {
    let text = std::fs::read_to_string(manifest)
        .map_err(|e| format!("reading {}: {e}", manifest.display()))?;
    let starts: Vec<String> = engine_features.split(',').filter(|f| !f.is_empty()).map(str::to_owned).collect();
    let mut core = forwarded_features(&text, &starts, "blam-tags-core/")
        .map_err(|e| format!("{}: {e}", manifest.display()))?;
    core.sort();
    Ok(core.join(","))
}

/// The features `start` reaches in a manifest's `[features]` table that
/// forward to another crate as `<prefix><name>`, by name, in discovery
/// order. Features of the manifest's own are followed; `dep:` and other
/// crates' features are not.
fn forwarded_features(manifest: &str, start: &[String], prefix: &str) -> Result<Vec<String>, String> {
    let value: toml::Value = toml::from_str(manifest).map_err(|e| format!("parsing: {e}"))?;
    let features = value.get("features").and_then(toml::Value::as_table);
    let list = |name: &str| -> Vec<String> {
        features
            .and_then(|table| table.get(name))
            .and_then(toml::Value::as_array)
            .map(|items| items.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
            .unwrap_or_default()
    };
    let mut found: Vec<String> = Vec::new();
    let mut visited = std::collections::BTreeSet::new();
    let mut pending: Vec<String> = start.to_vec();
    while let Some(feature) = pending.pop() {
        if !visited.insert(feature.clone()) {
            continue;
        }
        for item in list(&feature) {
            if let Some(name) = item.strip_prefix(prefix) {
                if !found.iter().any(|known| known == name) {
                    found.push(name.to_owned());
                }
            } else if !item.contains('/') && !item.starts_with("dep:") {
                // Another of this crate's own features.
                pending.push(item);
            }
        }
    }
    Ok(found)
}

/// The engine features `blam-tags-py` enables by default, comma-separated:
/// every `blam-tags/<name>` its default features reach, directly or through
/// other features of its own. Read from its manifest, since the bindings have
/// to describe the engine the wheel is built against, and a module behind a
/// missing feature would be invisible to the policy check.
fn python_crate_features(manifest: &Path) -> Result<String, String> {
    let text = std::fs::read_to_string(manifest)
        .map_err(|e| format!("reading {}: {e}", manifest.display()))?;
    let mut engine = forwarded_features(&text, &["default".to_owned()], "blam-tags/")
        .map_err(|e| format!("{}: {e}", manifest.display()))?;
    if engine.is_empty() {
        return Err(format!(
            "{}: no default feature forwards to blam-tags",
            manifest.display()
        ));
    }
    engine.sort();
    Ok(engine.join(","))
}

/// Delete every `.pyi` under `dir`, and the folders below it that leaves
/// empty; `dir` itself and anything else in it stay.
fn clear_stubs(dir: &Path) -> Result<(), String> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Ok(()) };
    for entry in entries {
        let path = entry.map_err(|e| format!("reading {}: {e}", dir.display()))?.path();
        if path.is_dir() {
            clear_stubs(&path)?;
            if std::fs::read_dir(&path).map_err(|e| format!("reading {}: {e}", path.display()))?.next().is_none() {
                std::fs::remove_dir(&path).map_err(|e| format!("removing {}: {e}", path.display()))?;
            }
        } else if path.extension().is_some_and(|ext| ext == "pyi") {
            std::fs::remove_file(&path).map_err(|e| format!("removing {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

/// Which blam-tags-py feature turns on each engine feature: every
/// `blam-tags/<e>` a wheel feature forwards to, and every
/// `blam-tags-core/<c>` that `e` forwards to in turn, keyed by the crate as
/// rustdoc names it. A gated binding is compiled under that wheel feature.
fn feature_map(python_manifest: &Path, engine_manifest: &Path) -> Result<emit::FeatureMap, String> {
    let read = |path: &Path| std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()));
    let (python, engine) = (read(python_manifest)?, read(engine_manifest)?);
    let value: toml::Value = toml::from_str(&python).map_err(|e| format!("parsing {}: {e}", python_manifest.display()))?;
    let mut wheel: Vec<String> = value
        .get("features")
        .and_then(toml::Value::as_table)
        .map(|table| table.keys().filter(|k| *k != "default").cloned().collect())
        .unwrap_or_default();
    wheel.sort();
    let mut map = emit::FeatureMap::new();
    for feature in wheel {
        for engine_feature in forwarded_features(&python, std::slice::from_ref(&feature), "blam-tags/")? {
            for core_feature in forwarded_features(&engine, std::slice::from_ref(&engine_feature), "blam-tags-core/")? {
                map.entry(("blam_tags_core".to_owned(), core_feature)).or_insert_with(|| feature.clone());
            }
            map.entry(("blam_tags".to_owned(), engine_feature)).or_insert_with(|| feature.clone());
        }
    }
    Ok(map)
}

fn write(path: &std::path::Path, contents: &str) -> Result<(), String> {
    std::fs::write(path, contents).map_err(|e| format!("writing {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(modules: &str) -> policy::Policy {
        toml::from_str(&format!("[options]\nkrate = \"blam_tags\"\npython_module = \"blam_tags\"\n{modules}"))
            .expect("a valid policy")
    }

    /// The engine's `models` and the core's `math`, each with one struct.
    fn two_crates() -> rdoc::Crate {
        rdoc::Crate::from_dumps(vec![
            ("engine".to_owned(), emit::tests::one_struct_dump("blam_tags", "models", "Variant")),
            ("core".to_owned(), emit::tests::one_struct_dump("blam_tags_core", "math", "Point")),
        ])
        .expect("merged")
    }

    const BOTH: &str = "[module.models]\nstrategy = \"auto\"\n[module.math]\nstrategy = \"auto\"\n";

    #[test]
    fn a_policy_naming_every_top_module_passes() {
        check_policy(&two_crates(), &policy(BOTH), "bindings.toml", "dumps").expect("clean");
    }

    /// The core's top-level modules need keys as much as the engine's.
    #[test]
    fn a_missing_top_level_key_is_an_error() {
        let error = check_policy(&two_crates(), &policy("[module.models]\nstrategy = \"auto\"\n"), "bindings.toml", "dumps")
            .expect_err("unlisted");
        assert!(error.contains("not listed") && error.contains("math"), "{error}");
    }

    /// A nested key naming no module (renamed, say) is stale, not ignored.
    #[test]
    fn a_stale_nested_key_is_an_error() {
        let rules = policy(&format!("{BOTH}[module.\"math::gone\"]\nstrategy = \"skip\"\nreason = \"r\"\n"));
        let error = check_policy(&two_crates(), &rules, "bindings.toml", "dumps").expect_err("stale");
        assert!(error.contains("[module.\"math::gone\"]"), "{error}");
    }

    /// An item of a module no key covers (here, one rustdoc placed in a
    /// private top-level module) is an error rather than a silent skip.
    #[test]
    fn an_uncovered_item_is_an_error() {
        let mut krate = two_crates();
        krate.paths.get_mut("c1_2").unwrap()["path"] = serde_json::json!(["blam_tags_core", "hidden", "Point"]);
        let error = check_policy(&krate, &policy(BOTH), "bindings.toml", "dumps").expect_err("uncovered");
        assert!(error.contains("hidden::Point"), "{error}");
    }

    /// Engine features forward to the core's through `blam-tags`' manifest.
    #[test]
    fn core_features_follow_the_engine_manifest() {
        let manifest = "[features]\naudio = [\"blam-tags-core/audio\", \"dep:lewton\"]\n\
                        iostore = [\"blam-tags-core/iostore\", \"inner\"]\ninner = [\"blam-tags-core/deep\"]\n\
                        halo5 = [\"blam-tags-core/halo5\"]\n";
        let mut found = forwarded_features(manifest, &["audio".to_owned(), "iostore".to_owned()], "blam-tags-core/").unwrap();
        found.sort();
        assert_eq!(found, ["audio", "deep", "iostore"]);
    }
}
