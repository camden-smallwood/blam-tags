//! Pixel comparisons for the gates, recorded pictures, and counted skips.
//!
//! **Recorded pictures** are kept per adapter (`Gpu::adapter_key`: name and
//! backend), as Metal, WARP and lavapipe will never agree bit for bit:
//! `<adapter>.json` holds each shot's SHA-256, size and stages, and
//! `<adapter>/<name>.png` the picture. A shot whose hash matches passes; one
//! that doesn't is compared with the PNG under the gate's tolerance and
//! differing-pixel count, and a failure names the stages that changed. A shot
//! that was never recorded fails: `BLAM_RENDER_BLESS=1` records it, over an old
//! one too. `BLAM_RENDER_BLESS_ONLY=<file>` records only the pictures the file
//! names, one a line, by name or by the test that draws them (its whole path or
//! its last segment); the others are said and checked as in any run. A picture
//! drawn twice in one recording run must come out the same both times.
//!
//! Pictures of a kit's content never go into the repository:
//! [`check_kit_golden`] keeps them in the folder `BLAM_RENDER_GOLDENS_DIR`,
//! which must be an absolute path outside it.
//!
//! **Skips** are said and counted per game ([`skip`]).
//! `BLAM_TEST_REQUIRE_KITS=halo2amp_mcc,halo4_mcc` makes skips for those games
//! failures, including a missing adapter or golden directory.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use blam_tags::game::GameId;
use sha2::Digest as _;

use crate::harness::world_shot::Picture;
use crate::rasterizer::Gpu;

/// How two RGBA8 pictures differ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diff {
    /// Pixels compared.
    pub pixels: usize,
    /// Pixels with a channel off by more than the tolerance.
    pub differing: usize,
    /// The largest channel difference, in 0..1.
    pub max: f32,
    /// The first differing pixel's index.
    pub first: Option<usize>,
}

/// Compare RGBA8 pictures: a pixel differs when any channel is off by more
/// than `tol` (in 0..1, so `2.0 / 255.0` is two steps).
pub fn compare(a: &[u8], b: &[u8], tol: f32) -> Diff {
    assert_eq!(a.len(), b.len(), "pictures of different sizes");
    compare_by(a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).map(|(pa, pb)| {
        pa.iter().zip(pb).map(|(&x, &y)| f32::from(x.abs_diff(y)) / 255.0).fold(0.0, f32::max)
    }), tol)
}

/// Compare float pictures of `channels` channels the same way.
pub fn compare_f32(a: &[f32], b: &[f32], channels: usize, tol: f32) -> Diff {
    assert_eq!(a.len(), b.len(), "pictures of different sizes");
    compare_by(a.chunks_exact(channels).zip(b.chunks_exact(channels)).map(|(pa, pb)| {
        pa.iter().zip(pb).map(|(&x, &y)| if x.is_nan() || y.is_nan() { f32::INFINITY } else { (x - y).abs() }).fold(0.0, f32::max)
    }), tol)
}

fn compare_by(pixel_diffs: impl Iterator<Item = f32>, tol: f32) -> Diff {
    let mut diff = Diff { pixels: 0, differing: 0, max: 0.0, first: None };
    for (i, d) in pixel_diffs.enumerate() {
        diff.pixels += 1;
        diff.max = diff.max.max(d);
        if d > tol {
            diff.differing += 1;
            diff.first.get_or_insert(i);
        }
    }
    diff
}

/// Fail unless at most `max_diff_px` pixels of `a` and `b` differ by more
/// than `tol`.
pub fn assert_close(a: &[u8], b: &[u8], tol: f32, max_diff_px: usize) {
    let diff = compare(a, b, tol);
    assert!(
        diff.differing <= max_diff_px,
        "{} of {} pixels differ by more than {tol} (at most {max_diff_px} may); largest {}, first at pixel {:?}",
        diff.differing,
        diff.pixels,
        diff.max,
        diff.first
    );
}

/// A SHA-256 as hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    sha2::Sha256::digest(bytes).iter().fold(String::with_capacity(64), |mut hex, byte| {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
        hex
    })
}

/// What a golden check found.
#[derive(Debug, Clone, PartialEq)]
pub enum Golden {
    /// The hash matched.
    Matched,
    /// The hash differed, the picture is within tolerance.
    Close(Diff),
    /// This shot is now the golden, and nothing was compared.
    Recorded,
}

const GOLDENS_DIR: &str = "BLAM_RENDER_GOLDENS_DIR";
const BLESS: &str = "BLAM_RENDER_BLESS";

/// The folder holding the goldens: `BLAM_RENDER_GOLDENS_DIR` where set, else
/// this crate's `src/harness/goldens`.
pub fn goldens_dir() -> PathBuf {
    goldens_dir_from(std::env::var_os(GOLDENS_DIR))
}

/// An empty `BLAM_RENDER_GOLDENS_DIR` counts as unset, not as the working
/// folder.
fn goldens_dir_from(value: Option<std::ffi::OsString>) -> PathBuf {
    value.filter(|dir| !dir.is_empty()).map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("src/harness/goldens"), PathBuf::from)
}

fn blessing() -> bool {
    blessing_from(std::env::var_os(BLESS).as_deref())
}

/// Only the value `1` records.
fn blessing_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

const BLESS_ONLY: &str = "BLAM_RENDER_BLESS_ONLY";

/// Whether this run records the picture `name`: it blesses, and
/// `BLAM_RENDER_BLESS_ONLY`, where it names a file, lists the picture or the
/// test drawing it. One left out is said, and checked as in any run.
fn records(name: &str) -> bool {
    if !blessing() {
        return false;
    }
    let Some(only) = bless_only() else { return true };
    let test = std::thread::current().name().unwrap_or("").to_owned();
    let listed = listed(&only, &test, name);
    if !listed {
        eprintln!("{name}: not on {BLESS_ONLY}'s list (test {test}); checked, not recorded");
    }
    listed
}

/// The entries of `BLAM_RENDER_BLESS_ONLY`'s file, or none when it is unset;
/// panics when the file won't read.
fn bless_only() -> Option<Vec<String>> {
    let path = std::env::var_os(BLESS_ONLY).filter(|path| !path.is_empty())?;
    let text = std::fs::read_to_string(&path).unwrap_or_else(|why| panic!("{BLESS_ONLY} {}: {why}", Path::new(&path).display()));
    Some(parse_bless_only(&text))
}

/// One entry a line; blank lines and `#` comments left out.
fn parse_bless_only(text: &str) -> Vec<String> {
    text.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')).map(str::to_owned).collect()
}

/// Whether the picture `name`, drawn by `test` (its thread's name, the test's
/// whole path), is on the list `only`.
fn listed(only: &[String], test: &str, name: &str) -> bool {
    let last = test.rsplit("::").next().unwrap_or(test);
    only.iter().any(|entry| entry == name || (!test.is_empty() && (entry == test || entry == last)))
}

/// Panics unless `folder` is an absolute path without `..` and outside the
/// repository this crate is in (its nearest existing ancestor resolved): the
/// pictures of a kit are game art.
fn assert_outside_repository(folder: &Path) {
    assert!(
        folder.is_absolute() && !folder.components().any(|part| part == Component::ParentDir),
        "{GOLDENS_DIR} must be an absolute path without `..`, not {}",
        folder.display()
    );
    let repository = repository();
    let mut nearest = folder.to_path_buf();
    let mut rest = Vec::new();
    while !nearest.exists() {
        let Some(name) = nearest.file_name().map(ToOwned::to_owned) else { break };
        rest.push(name);
        nearest.pop();
    }
    let mut resolved = nearest.canonicalize().unwrap_or(nearest);
    resolved.extend(rest.iter().rev());
    assert!(
        !resolved.starts_with(&repository),
        "{GOLDENS_DIR} is inside the repository ({}): pictures of a kit are game art and never go in it",
        resolved.display()
    );
}

/// The repository: the nearest folder holding `.git` above this crate, else
/// the crate's own folder.
fn repository() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = manifest.canonicalize().unwrap_or_else(|_| manifest.to_path_buf());
    manifest.ancestors().find(|folder| folder.join(".git").exists()).unwrap_or(&manifest).to_path_buf()
}

/// One read-modify-write of a JSON file at a time across the test threads; it
/// holds the pictures recorded this run, by path, and their hashes.
static GOLDENS: Mutex<BTreeMap<PathBuf, String>> = Mutex::new(BTreeMap::new());

/// Check shot `name` (`width × height` RGBA8) against this adapter's golden;
/// panics when there is none, or when it is off by more than `tol` in more than
/// `max_diff_px` pixels.
pub fn check_golden(gpu: &Gpu, name: &str, size: [u32; 2], rgba: &[u8], tol: f32, max_diff_px: usize) -> Golden {
    check_golden_in(&goldens_dir(), &gpu.adapter_key(), records(name), &GoldenShot { name, size, rgba, stages: &[] }, tol, max_diff_px)
}

/// [`check_golden`] of a picture of `game`'s kit content, with its frame's
/// `stages` ([`WorldShot::stage_lines`]). `None`, counted: no folder for such
/// pictures is named.
///
/// [`WorldShot::stage_lines`]: crate::harness::world_shot::WorldShot::stage_lines
pub fn check_kit_golden(gpu: &Gpu, game: GameId, name: &str, picture: &Picture, stages: &[String], tol: f32, max_diff_px: usize) -> Option<Golden> {
    let Some(dir) = std::env::var_os(GOLDENS_DIR) else {
        assert!(!blessing(), "{name}: {BLESS}=1 requires {GOLDENS_DIR} for kit pictures");
        skip(game, &format!("{name} is not compared, {GOLDENS_DIR} names no folder of recorded pictures"));
        return None;
    };
    assert!(!dir.is_empty(), "{name}: {GOLDENS_DIR} must name a folder");
    assert_outside_repository(Path::new(&dir));
    let shot = GoldenShot { name, size: picture.size, rgba: &picture.ldr, stages };
    Some(check_golden_in(Path::new(&dir), &gpu.adapter_key(), records(name), &shot, tol, max_diff_px))
}

struct GoldenShot<'a> {
    name: &'a str,
    size: [u32; 2],
    rgba: &'a [u8],
    stages: &'a [String],
}

impl GoldenShot<'_> {
    fn save(&self, path: &Path) -> Result<(), String> {
        let picture = image::RgbaImage::from_raw(self.size[0], self.size[1], self.rgba.to_vec()).ok_or("not width x height x 4 bytes")?;
        picture.save(path).map_err(|why| format!("{}: {why}", path.display()))
    }
}

fn check_golden_in(dir: &Path, adapter: &str, bless: bool, shot: &GoldenShot<'_>, tol: f32, max_diff_px: usize) -> Golden {
    let &GoldenShot { name, size, rgba, stages } = shot;
    assert_eq!(rgba.len(), size[0] as usize * size[1] as usize * 4, "{name}: a picture of the wrong size");
    let mut recorded = GOLDENS.lock().unwrap_or_else(PoisonError::into_inner);
    let json_path = dir.join(format!("{adapter}.json"));
    let png_path = dir.join(adapter).join(format!("{name}.png"));
    let mut table = read_table(&json_path);
    let hash = sha256_hex(rgba);
    if bless {
        // A picture that changes between draws is no golden.
        if let Some(earlier) = recorded.get(&png_path) {
            assert_eq!(earlier, &hash, "{name}: drawn twice this run, differently; its picture is not the same from one draw to the next");
            return Golden::Recorded;
        }
        std::fs::create_dir_all(dir.join(adapter)).unwrap_or_else(|why| panic!("{}: {why}", dir.join(adapter).display()));
        shot.save(&png_path).unwrap_or_else(|why| panic!("{name}: {why}"));
        let mut entry = serde_json::json!({ "sha256": hash, "size": size });
        if !stages.is_empty() {
            entry["stages"] = serde_json::json!(stages);
        }
        table.insert(name.to_owned(), entry);
        let text = format!("{:#}\n", serde_json::Value::Object(table));
        std::fs::write(&json_path, text).unwrap_or_else(|why| panic!("{}: {why}", json_path.display()));
        eprintln!("{name}: recorded {}", png_path.display());
        recorded.insert(png_path, hash);
        return Golden::Recorded;
    }
    let Some(golden) = table.get(name) else {
        panic!("{name}: no golden for adapter {adapter} in {}; record one with {BLESS}=1", dir.display());
    };
    let recorded_size = serde_json::from_value::<[u32; 2]>(golden["size"].clone())
        .unwrap_or_else(|why| panic!("{name}: invalid golden size in {}: {why}", json_path.display()));
    assert_eq!(recorded_size, size, "{name}: the golden is another size");
    if golden["sha256"].as_str() == Some(hash.as_str()) {
        return Golden::Matched;
    }
    let reference = image::open(&png_path)
        .unwrap_or_else(|error| panic!("{name}: the hash differs and the golden picture won't load ({}): {error}", png_path.display()))
        .to_rgba8();
    assert_eq!([reference.width(), reference.height()], size, "{name}: the golden is another size");
    let diff = compare(reference.as_raw(), rgba, tol);
    let recorded: Vec<String> = golden["stages"].as_array().into_iter().flatten().filter_map(|line| Some(line.as_str()?.to_owned())).collect();
    let changed = changed_lines(&recorded, stages);
    let changed = if changed.is_empty() { String::new() } else { format!("\nstages, - recorded, + now:\n{}", changed.join("\n")) };
    if diff.differing > max_diff_px {
        let failed = std::env::temp_dir().join(format!("blam-render-{adapter}-{name}.png"));
        let failed = match shot.save(&failed) {
            Ok(()) => failed.display().to_string(),
            Err(why) => format!("not saved ({why})"),
        };
        panic!(
            "{name}: {} of {} pixels differ from the {adapter} golden by more than {tol} (at most {max_diff_px} may); largest {}, first at {:?}; this shot is at {failed}{changed}",
            diff.differing, diff.pixels, diff.max, diff.first,
        );
    }
    eprintln!("{name}: hash differs, {} of {} pixels beyond {tol} (allowed {max_diff_px}){changed}", diff.differing, diff.pixels);
    Golden::Close(diff)
}

/// The recorded shots of one adapter; none without the file.
fn read_table(path: &Path) -> serde_json::Map<String, serde_json::Value> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => return serde_json::Map::new(),
        Err(why) => panic!("{}: {why}", path.display()),
    };
    serde_json::from_slice(&bytes).unwrap_or_else(|why| panic!("{}: {why}", path.display()))
}

/// What only one of two lists of stages holds, a line as often as it is there.
fn changed_lines(recorded: &[String], now: &[String]) -> Vec<String> {
    fn only_in<'a>(list: &'a [String], other: &[String]) -> Vec<&'a String> {
        let mut rest: Vec<&String> = other.iter().collect();
        let mut only = Vec::new();
        for line in list {
            match rest.iter().position(|same| *same == line) {
                Some(at) => {
                    rest.swap_remove(at);
                }
                None => only.push(line),
            }
        }
        only
    }
    let gone = only_in(recorded, now).into_iter().map(|line| format!("- {line}"));
    gone.chain(only_in(now, recorded).into_iter().map(|line| format!("+ {line}"))).collect()
}

const REQUIRE_KITS: &str = "BLAM_TEST_REQUIRE_KITS";

static SKIPS: Mutex<BTreeMap<GameId, usize>> = Mutex::new(BTreeMap::new());

/// A test goes without what it needs of `game`: says so, with how many did so
/// far, or fails when `BLAM_TEST_REQUIRE_KITS` names the game.
pub fn skip(game: GameId, why: &str) {
    assert!(!kit_required(game), "{game}: {why}, and {REQUIRE_KITS} asks for it");
    count_skip(game, why);
}

/// Also called on successful kit loads so a misspelled required game fails
/// even when the run happens to have every requested resource.
pub(crate) fn kit_required(game: GameId) -> bool {
    let Some(list) = std::env::var_os(REQUIRE_KITS) else { return false };
    let list = list.to_str().unwrap_or_else(|| panic!("{REQUIRE_KITS}: expected a list of game ids"));
    required_kits(list).contains(&game)
}

fn count_skip(game: GameId, why: &str) {
    let count = {
        let mut skips = SKIPS.lock().unwrap_or_else(PoisonError::into_inner);
        let count = skips.entry(game).or_default();
        *count += 1;
        *count
    };
    let thread = std::thread::current();
    eprintln!("{}: skipped, {game}: {why} ({count} of this game so far)", thread.name().unwrap_or("a shot"));
}

/// The games of a comma-separated list of ids. One that names no game is a
/// mistake that would let a skip pass.
fn required_kits(list: &str) -> Vec<GameId> {
    let ids = list.split(',').map(str::trim).filter(|id| !id.is_empty());
    ids.map(|id| GameId::from_id(id).unwrap_or_else(|| panic!("{REQUIRE_KITS}: no game is called {id}"))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tolerance and pixel counts: one step under tolerance passes, three
    /// steps over it count, and the count is per pixel, not per channel.
    #[test]
    fn differences_count_pixels_beyond_tolerance() {
        let a = vec![100u8; 16];
        let mut b = a.clone();
        b[0] = 101; // pixel 0, one step
        b[5] = 103; // pixel 1, three steps
        b[6] = 90; // pixel 1 again
        let diff = compare(&a, &b, 2.0 / 255.0);
        assert_eq!((diff.pixels, diff.differing, diff.first), (4, 1, Some(1)));
        assert!((diff.max - 10.0 / 255.0).abs() < 1e-6);
        assert_close(&a, &b, 2.0 / 255.0, 1);
        assert!(std::panic::catch_unwind(|| assert_close(&a, &b, 2.0 / 255.0, 0)).is_err());
    }

    /// A golden has to be recorded on purpose; then it matches by hash, is
    /// accepted within tolerance, and refused beyond it with the stages that
    /// changed.
    #[test]
    fn goldens_record_match_and_refuse() {
        let dir = std::env::temp_dir().join(format!("blam-render-goldens-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lines = |list: &[&str]| -> Vec<String> { list.iter().map(|line| (*line).to_owned()).collect() };
        let recorded = lines(&["Albedo 3 Albedo+Depth", "Shadow 1 Hdr", "Water 1 Hdr"]);
        let check = |bless: bool, rgba: &[u8], stages: &[String]| {
            check_golden_in(&dir, "test-adapter", bless, &GoldenShot { name: "shot", size: [2, 2], rgba, stages }, 1.5 / 255.0, 0)
        };
        let refused = |rgba: &[u8], stages: &[String]| {
            let refused = std::panic::catch_unwind(|| check(false, rgba, stages)).expect_err("the gate holds");
            refused.downcast_ref::<String>().expect("a text").clone()
        };

        let picture = vec![50u8; 2 * 2 * 4];
        assert!(refused(&picture, &recorded).contains("no golden"));
        assert_eq!(check(true, &picture, &recorded), Golden::Recorded);
        assert_eq!(check(false, &picture, &recorded), Golden::Matched);
        let mut near = picture.clone();
        near[0] = 51;
        assert!(matches!(check(false, &near, &recorded), Golden::Close(_)));
        let mut far = picture;
        far[0] = 90;
        let why = refused(&far, &lines(&["Albedo 3 Albedo+Depth", "Water 2 Hdr"]));
        assert!(why.ends_with("- Shadow 1 Hdr\n- Water 1 Hdr\n+ Water 2 Hdr"), "{why}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn required_kits_are_named_by_id() {
        assert!(required_kits("").is_empty());
        assert_eq!(required_kits("halo2amp_mcc, halo3_mcc"), [GameId::Halo2Amp, GameId::Halo3]);
        assert!(std::panic::catch_unwind(|| required_kits("halo2a")).is_err(), "a wrong id passes for none");
    }

    /// A picture drawn twice in one recording run must come out the same: the
    /// same picture again is taken, another one is refused.
    #[test]
    fn a_picture_recorded_differently_twice_is_refused() {
        let dir = std::env::temp_dir().join(format!("blam-render-goldens-twice-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let record = |rgba: &[u8]| check_golden_in(&dir, "test-adapter", true, &GoldenShot { name: "twice", size: [1, 1], rgba, stages: &[] }, 0.0, 0);
        assert_eq!(record(&[1, 2, 3, 4]), Golden::Recorded);
        assert_eq!(record(&[1, 2, 3, 4]), Golden::Recorded, "the same picture again");
        let refused = std::panic::catch_unwind(|| record(&[9, 2, 3, 4]));
        assert!(refused.is_err(), "a picture drawn two ways was recorded");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The list takes a picture by its name, or a test by its whole path or
    /// its last segment; anything else, and every picture of a test it does
    /// not name, is left out.
    #[test]
    fn the_bless_list_takes_named_pictures_and_tests_only() {
        let only = parse_bless_only("# passing on the checkpoint\n\nhalo3_mcc-level\n  object_goldens_match  \n");
        assert_eq!(only, ["halo3_mcc-level", "object_goldens_match"]);
        assert!(listed(&only, "", "halo3_mcc-level"));
        assert!(listed(&only, "render::render_level_tests::object_goldens_match", "halo4_mcc-object-warthog"));
        assert!(listed(&only, "object_goldens_match", "reach_mcc-object-warthog"));
        assert!(!listed(&only, "render::render_level_tests::basic_object_goldens", "halo4_mcc-object-warthog"));
        assert!(!listed(&only, "", "halo3_mcc-level-2"));
    }

    /// Pictures of a kit never go in the repository: a folder inside it, even
    /// one not made yet, is refused, as are the repository itself, a relative
    /// folder and one with `..`; the temporary folder is taken.
    #[test]
    fn kit_pictures_inside_the_repository_are_refused() {
        let repository = repository();
        assert!(repository.join(".git").exists() || repository.ends_with("blam-render"));
        let refused = |folder: PathBuf| std::panic::catch_unwind(|| assert_outside_repository(&folder)).is_err();
        assert!(refused(Path::new(env!("CARGO_MANIFEST_DIR")).join("not-made-yet").join("goldens")), "a folder in the repository was taken");
        assert!(refused(repository), "the repository itself was taken");
        assert!(refused(PathBuf::from("relative")), "a relative folder was taken");
        assert!(refused(std::env::temp_dir().join("..").join("goldens")), "a folder with `..` was taken");
        assert_outside_repository(&std::env::temp_dir().join("blam-render-kit-goldens-outside"));
    }

    #[test]
    fn an_empty_gate_folder_variable_counts_as_unset() {
        let crate_goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/harness/goldens");
        assert_eq!(goldens_dir_from(Some("".into())), crate_goldens);
        assert_eq!(goldens_dir_from(None), crate_goldens);
        assert_eq!(goldens_dir_from(Some("/gates".into())), PathBuf::from("/gates"));
    }

    #[test]
    fn preview_baseline_writes_require_an_explicit_one() {
        assert!(!blessing_from(None));
        for value in ["", "0", "false", "true", "01", "1 "] {
            assert!(!blessing_from(Some(value.as_ref())), "{value:?}");
        }
        assert!(blessing_from(Some("1".as_ref())));
    }

    /// A line recorded twice and now once is named; a line now there three
    /// times where once was recorded is named twice.
    #[test]
    fn a_dropped_repeat_line_is_named_not_called_a_reordering() {
        let lines = |list: &[&str]| -> Vec<String> { list.iter().map(|line| (*line).to_owned()).collect() };
        assert_eq!(changed_lines(&lines(&["a", "b", "b"]), &lines(&["b", "a"])), ["- b"]);
        assert!(changed_lines(&lines(&["a", "b"]), &lines(&["b", "a"])).is_empty());
        assert_eq!(changed_lines(&lines(&["a"]), &lines(&["a", "a", "a"])), ["+ a", "+ a"]);
    }
}
