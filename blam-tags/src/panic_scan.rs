//! The source scan behind each data-reading module's "never panics on data"
//! test.
//!
//! Those modules deny `clippy::panic`, `unwrap_used`, `expect_used`,
//! `indexing_slicing` and `unreachable` at their root, but clippy is not part of
//! the test suite. This scan is: it fails `cargo test` when product code in the
//! module calls one of the panicking macros or methods without saying why the
//! value it trusts cannot come from the file. Indexing it leaves to clippy, as
//! a text scan cannot tell `a[i]` from an array type.
//!
//! A site that data cannot reach says so with a `data-invariant:` comment on
//! its line or the line above, naming where the value came from. Test code is
//! exempt: everything after a file's first `#[cfg(test)]` line, files named
//! `tests.rs`, `tests/` folders, and modules their parent declares under
//! `#[cfg(test)]`.

use std::path::Path;

/// Calls that end the process instead of returning an error.
const FORBIDDEN: [&str; 4] = ["panic!(", ".unwrap()", ".expect(", "unreachable!("];

/// What a scan saw, so a test can check it read what it meant to.
#[derive(Debug, Default)]
pub(crate) struct PanicScan {
    /// Source files read.
    pub files: usize,
    /// Forbidden calls carrying a `data-invariant:` comment.
    pub marked: usize,
    /// Forbidden calls without one, as `file:line: pattern  text`.
    pub unmarked: Vec<String>,
}

/// Scan every `.rs` file under `src/<module>` (recursively) and fail with the
/// unmarked sites. `least_files` guards the scan itself: a path that stopped
/// matching would otherwise pass by reading nothing.
pub(crate) fn assert_module_never_panics(module: &str, least_files: usize) -> PanicScan {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(module);
    let mut scan = PanicScan::default();
    scan_dir(&root, &root, &mut scan);
    assert!(
        scan.files >= least_files,
        "the scan of {module} read {} files, expected at least {least_files}; it is probably reading the wrong place",
        scan.files,
    );
    assert!(
        scan.unmarked.is_empty(),
        "these sites in {module} end the process on data instead of reporting it:\n{}",
        scan.unmarked.join("\n"),
    );
    scan
}

/// The child modules a folder's `mod.rs` (or the `<folder>.rs` beside it)
/// declares under `#[cfg(test)]`.
fn test_only_children(dir: &Path) -> Vec<String> {
    let parent = [dir.join("mod.rs"), dir.with_extension("rs")];
    let Some(source) = parent.iter().find_map(|path| std::fs::read_to_string(path).ok()) else {
        return Vec::new();
    };
    let lines: Vec<&str> = source.lines().map(str::trim).collect();
    lines
        .windows(2)
        .filter(|pair| pair[0] == "#[cfg(test)]")
        .filter_map(|pair| {
            let declaration = pair[1].strip_suffix(';')?;
            let name = declaration.rsplit(' ').next()?;
            declaration.contains("mod ").then(|| name.to_owned())
        })
        .collect()
}

fn scan_dir(root: &Path, dir: &Path, scan: &mut PanicScan) {
    let test_only = test_only_children(dir);
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("{} is readable: {error}", dir.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("");
        if stem == "tests" || test_only.iter().any(|name| name == stem) {
            continue;
        }
        if path.is_dir() {
            scan_dir(root, &path, scan);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("the source is readable");
        scan.files += 1;
        let body = source.split("\n#[cfg(test)]").next().unwrap_or("");
        let lines: Vec<&str> = body.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            let Some(pattern) = FORBIDDEN.iter().find(|p| code.contains(**p)) else {
                continue;
            };
            let previous = if index == 0 { "" } else { lines[index - 1] };
            if line.contains("data-invariant") || previous.contains("data-invariant") {
                scan.marked += 1;
            } else {
                scan.unmarked.push(format!(
                    "{}:{}: {pattern}  {}",
                    path.strip_prefix(root).unwrap_or(&path).display(),
                    index + 1,
                    line.trim(),
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scan flags an unmarked call, passes a marked one and a commented
    /// one, and ignores test code: a scan that agreed with everything would
    /// keep no rule at all.
    #[test]
    fn the_scan_flags_only_unmarked_product_code() {
        let dir = std::env::temp_dir().join(format!("blam-tags-panic-scan-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("inner")).unwrap();
        std::fs::write(
            dir.join("inner").join("reader.rs"),
            "fn a(x: Option<u8>) -> u8 { x.unwrap() }\n\
             // data-invariant: the caller built `x`\n\
             fn b(x: Option<u8>) -> u8 { x.expect(\"built\") }\n\
             /// Never calls `.unwrap()`.\n\
             fn c() {}\n\
             #[cfg(test)]\n\
             mod tests { fn d() { panic!(\"tests may\") } }\n",
        )
        .unwrap();
        std::fs::write(dir.join("tests.rs"), "fn e() { unreachable!() }\n").unwrap();
        std::fs::write(dir.join("mod.rs"), "mod inner;\n#[cfg(test)]\nmod probe;\n").unwrap();
        std::fs::write(dir.join("probe.rs"), "fn f() { panic!() }\n").unwrap();
        let mut scan = PanicScan::default();
        scan_dir(&dir, &dir, &mut scan);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(scan.files, 2, "inner/reader.rs and mod.rs; probe.rs and tests.rs are test code");
        assert_eq!(scan.marked, 1);
        assert_eq!(scan.unmarked.len(), 1, "{:?}", scan.unmarked);
        assert!(scan.unmarked[0].contains("reader.rs:1: .unwrap()"), "{:?}", scan.unmarked);
    }
}
