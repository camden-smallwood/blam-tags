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
//! exempt: the item each `#[cfg(test)]` line marks (a `mod x;` declaration or
//! a braced item, to its closing brace), files named `tests.rs`, `tests/`
//! folders, and modules their parent declares under `#[cfg(test)]`. A
//! `#[cfg(any(test, feature = "test-kits"))]` line marks test code the same
//! way: fixtures other crates' tests share, never built into a product. Product
//! code after a test item is still read: cutting the file at its first
//! `#[cfg(test)]` skipped everything below an early `mod corpus_tests;`.

use std::path::Path;

/// Calls that end the process instead of returning an error.
const FORBIDDEN: [&str; 4] = ["panic!(", ".unwrap()", ".expect(", "unreachable!("];

/// What a scan saw, so a test can check it read what it meant to.
#[derive(Debug, Default)]
pub struct PanicScan {
    /// Source files read.
    pub files: usize,
    /// Forbidden calls carrying a `data-invariant:` comment.
    pub marked: usize,
    /// Forbidden calls without one, as `file:line: pattern  text`.
    pub unmarked: Vec<String>,
}

/// Scan every `.rs` file under `<manifest_dir>/src/<module>` (recursively) and
/// fail with the unmarked sites. `manifest_dir` is the calling crate's
/// `env!("CARGO_MANIFEST_DIR")`, so one scanner serves every crate. `least_files` guards the scan itself: a path that stopped
/// matching would otherwise pass by reading nothing.
pub fn assert_module_never_panics(manifest_dir: &str, module: &str, least_files: usize) -> PanicScan {
    let root = Path::new(manifest_dir).join("src").join(module);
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
        .filter(|pair| is_test_cfg(pair[0]))
        .filter_map(|pair| {
            let declaration = pair[1].strip_suffix(';')?;
            let name = declaration.rsplit(' ').next()?;
            declaration.contains("mod ").then(|| name.to_owned())
        })
        .collect()
}

/// Whether a trimmed line is an attribute that builds the next item only for
/// tests: `#[cfg(test)]`, or the shared-fixture gate `test-kits` adds to it.
fn is_test_cfg(line: &str) -> bool {
    line == "#[cfg(test)]" || line == r#"#[cfg(any(test, feature = "test-kits"))]"#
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
        let lines: Vec<&str> = source.lines().collect();
        let product = product_lines(&lines);
        for (index, line) in lines.iter().enumerate() {
            if !product[index] {
                continue;
            }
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

/// Which of a file's lines are product code: every line except the items
/// marked `#[cfg(test)]`. A marked item ends at its first line ending in `;`
/// when no brace opened before it (a `mod tests;` declaration or a `use`),
/// otherwise where its braces balance. An item whose braces never balance
/// runs to the end of the file, as the old whole-tail cut did.
fn product_lines(lines: &[&str]) -> Vec<bool> {
    let mut product = vec![true; lines.len()];
    let mut index = 0;
    while index < lines.len() {
        if !is_test_cfg(lines[index].trim()) {
            index += 1;
            continue;
        }
        let mut depth: i64 = 0;
        let mut opened = false;
        let mut end = lines.len();
        for (offset, line) in lines[index..].iter().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            for ch in code.chars() {
                match ch {
                    '{' => {
                        depth += 1;
                        opened = true;
                    }
                    '}' => depth -= 1,
                    _ => {}
                }
            }
            if offset > 0 && ((opened && depth <= 0) || (!opened && code.trim_end().ends_with(';'))) {
                end = index + offset + 1;
                break;
            }
        }
        for flag in &mut product[index..end] {
            *flag = false;
        }
        index = end;
    }
    product
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scan flags an unmarked call, passes a marked one and a commented
    /// one, and ignores test code: a scan that agreed with everything would
    /// keep no rule at all.
    #[test]
    fn the_scan_flags_only_unmarked_product_code() {
        let dir = crate::test_kits::TempDir::new("blam-tags-panic-scan");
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
        std::fs::write(
            dir.join("mod.rs"),
            "mod inner;\n#[cfg(test)]\nmod probe;\n#[cfg(any(test, feature = \"test-kits\"))]\npub mod fixtures;\n",
        )
        .unwrap();
        std::fs::write(dir.join("probe.rs"), "fn f() { panic!() }\n").unwrap();
        std::fs::write(dir.join("fixtures.rs"), "pub fn g() { None::<u8>.unwrap(); }\n").unwrap();
        let mut scan = PanicScan::default();
        scan_dir(&dir, &dir, &mut scan);
        assert_eq!(
            scan.files, 2,
            "inner/reader.rs and mod.rs; probe.rs, fixtures.rs and tests.rs are test code"
        );
        assert_eq!(scan.marked, 1);
        assert_eq!(scan.unmarked.len(), 1, "{:?}", scan.unmarked);
        assert!(scan.unmarked[0].contains("reader.rs:1: .unwrap()"), "{:?}", scan.unmarked);
    }

    /// Product code below a `#[cfg(test)]` item is still read. Cutting the
    /// file at its first `#[cfg(test)]` (the old rule) passed both of these
    /// unwraps, so this case disagrees with it.
    #[test]
    fn product_code_after_a_test_item_is_still_scanned() {
        let lines: Vec<&str> = "#[cfg(test)]\n\
             mod corpus_tests;\n\
             fn a(x: Option<u8>) -> u8 { x.unwrap() }\n\
             #[cfg(test)]\n\
             mod tests {\n\
                 fn d() { panic!() }\n\
             }\n\
             fn b(x: Option<u8>) -> u8 { x.unwrap() }\n"
            .lines()
            .collect();
        let product = product_lines(&lines);
        assert_eq!(product, [false, false, true, false, false, false, false, true]);
    }
}
