//! Helpers shared by the integration tests.
//!
//! Each file under `tests/` is its own crate, so this module is compiled into
//! every suite that says `mod common;` and most of them use only part of it.
#![allow(dead_code, reason = "every suite and probe that includes this module uses only part of it")]

use std::path::{Path, PathBuf};

pub mod placed;
pub mod render;
pub mod synthetic;
#[cfg(feature = "iostore")]
pub mod ce;

/// A diagnostic example's `main`: runs each probe named on the command line
/// (`cargo run --release --example <file> -- <probe>…`), or every probe when
/// none is named. A name that is not a probe is refused with the list.
///
/// The examples are the investigations that print what they measure rather
/// than assert it; kept out of the test targets so `cargo test -- --ignored`
/// runs only gated tests. They share this module through `#[path]`.
pub fn run_probes(probes: &[(&str, fn())]) {
    let wanted: Vec<String> = std::env::args().skip(1).collect();
    for name in &wanted {
        if !probes.iter().any(|(probe, _)| probe == name) {
            let names: Vec<&str> = probes.iter().map(|(probe, _)| *probe).collect();
            eprintln!("no probe named {name}; there are: {}", names.join(", "));
            std::process::exit(2);
        }
    }
    for (name, probe) in probes {
        if wanted.is_empty() || wanted.iter().any(|w| w == name) {
            eprintln!("== {name}");
            probe();
        }
    }
}

/// The `definitions/` submodule at the workspace root.
pub fn definitions_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions")
}

/// The Halo 3: ODST kit's variable. One spelling for every suite, so setting
/// it runs all of them rather than whichever half used the same name.
pub const ODST_KIT: &str = "BLAM_TEST_ODSTEK";

/// One game's definitions folder, e.g. `definitions("halo3_mcc")`.
pub fn definitions(game: &str) -> PathBuf {
    definitions_root().join(game)
}

/// An editing kit, located through a `BLAM_TEST_*` variable naming its
/// **root** (the folder holding `tags` and `data`), which is the engine's
/// convention for every kit-gated suite.
///
/// Kits are found through the environment only. Guessing install locations
/// made a suite's behaviour depend on which machine ran it, and the guesses
/// were never right on CI anyway.
#[derive(Debug, Clone)]
pub struct KitRoot {
    root: PathBuf,
}

impl KitRoot {
    pub fn tags(&self) -> PathBuf {
        self.root.join("tags")
    }

    pub fn data(&self) -> PathBuf {
        self.root.join("data")
    }
}

/// The kit named by `env`, or `None` after saying so on stderr.
///
/// A suite that finds no kit passes without testing anything, so the skip has
/// to be visible: `cargo test -- --nocapture` (or a failing run's output)
/// shows `skipped: no BLAM_TEST_H3EK` instead of an unexplained green. A
/// variable that is set but names something without a `tags` folder is a
/// misconfiguration rather than an absent kit, and fails the test.
pub fn kit(env: &str) -> Option<KitRoot> {
    let Some(value) = std::env::var_os(env) else {
        eprintln!("skipped: no {env}");
        return None;
    };
    let root = PathBuf::from(value);
    assert!(
        root.join("tags").is_dir(),
        "{env} is set to {} but that has no tags folder; it names the kit root",
        root.display()
    );
    Some(KitRoot { root })
}

/// A gen3+ tag from the kit named by `env`, or `None` only when the kit is
/// not configured.
///
/// Once the kit is there, a tag the suite names must be in it and must read:
/// returning `None` for those too made a read regression look exactly like
/// "no kit", and the suite passed having tested nothing.
pub fn kit_tag(env: &str, rel: &str) -> Option<blam_tags::tag_files::single_tag_file::TagFile> {
    let path = kit(env)?.tags().join(rel);
    Some(blam_tags::tag_files::single_tag_file::TagFile::read(&path).unwrap_or_else(|e| panic!("{env}: read {}: {e}", path.display())))
}

/// A classic (Halo CE / Halo 2) tag from the kit named by `env`, read against
/// `definitions/<game>/<group>.json`, on the same terms as [`kit_tag`].
pub fn kit_classic_tag(env: &str, game: &str, group: &str, rel: &str) -> Option<blam_tags::tag_files::single_tag_file::TagFile> {
    Some(read_classic(game, group, &kit(env)?.tags().join(rel)))
}

/// The classic (Halo CE / Halo 2) tag at `path`, read against
/// `definitions/<game>/<group>.json`. Panics, naming the file, when either
/// will not load: a classic tag carries no layout of its own.
pub fn read_classic(game: &str, group: &str, path: &Path) -> blam_tags::tag_files::single_tag_file::TagFile {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let definition = definitions(game).join(format!("{group}.json"));
    let layout = blam_tags::tag_files::tag_group_layout::TagLayout::from_json(&definition)
        .unwrap_or_else(|e| panic!("load {}: {e}", definition.display()));
    blam_tags::tag_files::tag_files_dx9::read_classic_tag_file(&bytes, layout)
        .unwrap_or_else(|e| panic!("decode {}: {e}", path.display()))
}

/// Every file under `root` whose name ends in `.ext`, compared without regard
/// to case (`.JMS` and `.jms` both ship), sorted so a run is repeatable.
/// Matched on the name rather than `Path::extension`, which reads the two
/// kit files named exactly `.JMS` as having none. A missing `root` yields
/// nothing. The engine's [`blam_tags::tag_files::files::walk_files`], so a symlinked folder
/// is not entered.
///
/// Our own converter's output inside a kit
/// ([`blam_tags_core::test_kits::is_converted_output`]) is not the kit's, and
/// is left out: these suites measure what the kit ships.
pub fn walk(root: &Path, ext: &str) -> Vec<PathBuf> {
    let mut files =
        blam_tags::tag_files::files::walk_files(root, &blam_tags::tag_files::files::WalkOptions { extensions: &[ext] });
    files.retain(|path| !blam_tags_core::test_kits::is_converted_output(path.strip_prefix(root).unwrap_or(path)));
    files
}

/// [`walk`] (without our converter's output, as it leaves it out), and a line
/// for every folder it could not read, for a suite to whom a skipped folder is
/// a count silently short.
pub fn walk_reporting(root: &Path, ext: &str) -> (Vec<PathBuf>, Vec<String>) {
    let (mut files, unreadable) =
        blam_tags::tag_files::files::walk_files_reporting(root, &blam_tags::tag_files::files::WalkOptions { extensions: &[ext] });
    files.retain(|path| !blam_tags_core::test_kits::is_converted_output(path.strip_prefix(root).unwrap_or(path)));
    let errors = unreadable
        .into_iter()
        .map(|(dir, error)| format!("{}: cannot be listed — {error}", dir.display()))
        .collect();
    (files, errors)
}

/// One real source file of a kit, as [`for_each_kit_source`] finds it.
pub struct KitSource {
    /// Where it came from: its path under `data/`, or `<tag path>: <source
    /// path>` for one a tag carries.
    pub name: String,
    /// The text of the file.
    pub text: String,
    /// The group of the tag that carries it (`render_model`, ...), or `None`
    /// for a file under `data/`, whose folder says what it is for.
    pub group: Option<&'static str>,
}

/// Call `each` with every source file named `*.ext` (`jms`, `ass`) the kit
/// has: the ones under `data/` when there are any, otherwise the ones the
/// first `limit` tags of each of `groups` carry in their import info.
///
/// The MCC kits for Halo 3, ODST, Reach and Halo 4 ship no source models
/// under `data/` (H3EK's holds only scripts and XML), so a suite that walked
/// only `data/` found nothing and passed having tested nothing. The sources
/// are in the tags instead, as tool recorded them. Returns how many files it
/// found, and a line for every folder it could not list.
pub fn for_each_kit_source(
    kit: &KitRoot,
    ext: &str,
    groups: &[&'static str],
    limit: usize,
    mut each: impl FnMut(KitSource),
) -> (usize, Vec<String>) {
    let data = kit.data();
    let (files, mut errors) = walk_reporting(&data, ext);
    let mut found = 0usize;
    for path in &files {
        let name = path.strip_prefix(&data).unwrap_or(path).display().to_string();
        let Ok(text) = std::fs::read_to_string(path) else {
            errors.push(format!("{name}: cannot be read"));
            continue;
        };
        found += 1;
        each(KitSource { name, text, group: None });
    }
    if found > 0 {
        return (found, errors);
    }
    let tags = kit.tags();
    let suffix = format!(".{}", ext.to_ascii_lowercase());
    for &group in groups {
        let (tag_paths, tag_errors) = walk_reporting(&tags, group);
        errors.extend(tag_errors);
        for tag_path in tag_paths.iter().take(limit) {
            let Ok(tag) = blam_tags::TagFile::read(tag_path) else { continue };
            let Some(info) = tag.import_info() else { continue };
            let Some(sources) = blam_tags::tag_files::tag_import_definitions::files(&info) else { continue };
            let rel = tag_path.strip_prefix(&tags).unwrap_or(tag_path).display().to_string();
            for file in sources.iter().filter(|file| file.path.to_ascii_lowercase().ends_with(&suffix)) {
                let Some(text) = file.decompress().ok().and_then(|bytes| String::from_utf8(bytes).ok()) else {
                    continue;
                };
                found += 1;
                each(KitSource { name: format!("{rel}: {}", file.path), text, group: Some(group) });
            }
        }
    }
    (found, errors)
}

/// The one `.jms` an MCC tag's `import_info` stream carries, inflated and
/// parsed: the source Tool built the tag from. `None` when the stream is
/// missing, holds no `.jms` or more than one, or the file does not parse.
pub fn source_jms(tag: &blam_tags::TagFile) -> Option<blam_tags::jms::JmsFile> {
    let info = tag.import_info()?;
    let mut found: Vec<Vec<u8>> = blam_tags::tag_files::tag_import_definitions::files(&info)?
        .iter()
        .filter(|file| file.path.to_ascii_lowercase().ends_with(".jms"))
        .filter_map(|file| file.decompress().ok())
        .collect();
    if found.len() != 1 {
        return None;
    }
    let text = String::from_utf8(found.remove(0)).ok()?;
    blam_tags::jms::JmsFile::parse(&text).ok().map(|(j, _)| j)
}

/// Whether `jms` is the source a render model was built from: its scaled
/// bounds match the tag's first compression bounds. A stale source (edited
/// after the import) is orders of magnitude out; a true match is within 1e-8.
pub fn source_matches_tag(tag: &blam_tags::TagFile, jms: &blam_tags::jms::JmsFile) -> bool {
    let root = tag.root();
    let Some(ci) = root.field_path("render geometry/compression info").and_then(|f| f.as_block())
    else {
        return false;
    };
    let Some(first) = ci.iter().next() else { return false };
    let p0 = first.read_point3d("position bounds 0");
    let p1 = first.read_point3d("position bounds 1");
    let pairs = [(p0.x, p0.y), (p0.z, p1.x), (p1.y, p1.z)];

    // An empty source matches nothing.
    let Some((lo, hi)) = blam_tags::render_import::world_bounds(jms, blam_tags::render_import::JMS_TO_WORLD) else {
        return false;
    };
    // Scaled by the extent so large models are not judged by absolutes.
    let extent = (0..3).fold(0.0f32, |m, a| m.max(hi[a] - lo[a])).max(1e-6);
    (0..3).all(|a| {
        let (p, q) = pairs[a];
        let (tlo, thi) = (p.min(q), p.max(q));
        ((tlo - lo[a]).abs().max((thi - hi[a]).abs()) / extent) < 1e-5
    })
}

/// A fresh directory under the system temp folder, removed when dropped.
/// Named `blam_tags_<label>_<pid>_<nanos>`, so overlapping runs (or two tests
/// in one run) never share one.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(label: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "blam_tags_{label}_{}_{:?}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
