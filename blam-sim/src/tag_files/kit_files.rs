//! A kit's files beside its tags (compiled fonts, rasterizer shaders), found
//! whatever their case: kits are made on Windows, where a folder named
//! `Rasterizer` answers to `rasterizer`.
//!
//! What a picture is made from is read with [`Tags::kit_file`], which puts the
//! file on the job's read list like a tag: who shows the picture then hears of a
//! change to it. [`kit_file`] only finds a path.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blam_tags::tag_files::tag_files_sync::TagFileStamp;
use blam_tags::{TagKey, TagLoadError, TagReadList, TagVersion};

use super::runtime_tag::concerns_job;
use super::{TagKit, Tags, lock};

/// What a note says of a surface whose shader the kit lacks, and that is drawn
/// without it as with Game Shaders off.
pub const DRAWN_PLAINLY: &str = "drawn plainly";

/// The file or folder under `root` that `names` lead to, a folder at a time,
/// each matched ignoring ASCII case where no entry has the very name. `None`
/// when one isn't there, or several differ only in case from it.
pub fn kit_file(root: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().try_fold(root.to_path_buf(), |folder, name| {
        let exact = folder.join(name);
        if exact.exists() {
            return Some(exact);
        }
        let mut alike = std::fs::read_dir(&folder)
            .ok()?
            .flatten()
            .filter(|entry| entry.file_name().to_string_lossy().eq_ignore_ascii_case(name))
            .map(|entry| entry.path());
        let found = alike.next()?;
        alike.next().is_none().then_some(found)
    })
}

/// A file of the kit that is not a tag, as one job sees it.
#[derive(Clone)]
pub struct KitFile {
    pub bytes: Arc<[u8]>,
    pub key: TagKey,
    pub version: TagVersion,
}

impl Tags {
    /// A file under the kit folder, letter case aside (kit sources name includes
    /// in any case), `/` or `\` between folders. Recorded in the read list like
    /// a tag, a missing one too, and pinned: asked twice in a job it is read
    /// once. Whatever a page's picture depends on is read this way and not with
    /// the free function: shader source.
    pub fn kit_file(&self, path: &str) -> Result<KitFile, TagLoadError> {
        // A path that leads out of the kit names none of its files, whatever is
        // on the disk.
        let path = path_in_kit(path).ok_or_else(|| TagLoadError::NotFound { file: path.to_owned() })?;
        let read = self.read_kit_file(&path);
        if let Some(build) = &self.build {
            if read.as_ref().is_err_and(concerns_job) {
                build.spoil();
            }
            let version = self.kit_file_version(&path);
            build.read_kit_file(path, version);
        }
        read
    }

    fn read_kit_file(&self, path: &str) -> Result<KitFile, TagLoadError> {
        if self.is_cancelled() {
            return Err(TagLoadError::Cancelled);
        }
        let key = TagKey::kit_file(self.kit().store().id(), path);
        let files = &self.job.kit_files.0;
        let known = lock(files).get(&key).and_then(Seen::answer);
        let (version, bytes) = match known {
            Some(known) => known,
            None => {
                let now = read_file(self.kit(), path);
                lock(files).entry(key.clone()).or_insert_with(|| Seen { version: now.0.clone(), bytes: None }).settle(path, now)
            }
        };
        Ok(KitFile { bytes: bytes?, key, version })
    }

    /// The version this job sees at the normalized kit-relative `path`,
    /// without reading the file. Recorded like a read.
    pub fn kit_file_version(&self, path: &str) -> TagVersion {
        let key = TagKey::kit_file(self.kit().store().id(), path);
        let files = &self.job.kit_files.0;
        if let Some(seen) = lock(files).get(&key) {
            return seen.version.clone();
        }
        let version = file_version(self.kit(), path);
        lock(files).entry(key).or_insert(Seen { version, bytes: None }).version.clone()
    }

    /// Keeps that the kit has no `file` (a file beside the tags, or an
    /// include that is a tag), for [`Self::one_note_a_file`].
    pub fn is_missing(&self, file: &str) {
        let mut missing = lock(&self.job.missing);
        if !missing.contains(file) {
            missing.insert(file.into());
        }
    }

    /// Whether a note about `shader` (it begins with that) names a missing file.
    pub fn is_missing_a_file(&self, shader: &str) -> bool {
        let missing = lock(&self.job.missing).clone();
        self.report.notes().iter().any(|note| {
            let of_shader = note.strip_prefix(shader).is_some_and(|rest| rest.starts_with(": "));
            of_shader && missing.iter().any(|file| names_file(note, file))
        })
    }

    /// `notes`, but one missing file is one note, whatever needed it, and so is
    /// a whole folder that is not beside the tags.
    pub fn one_note_a_file(&self, notes: impl IntoIterator<Item = Arc<str>>) -> Vec<Arc<str>> {
        let missing = lock(&self.job.missing).clone();
        let mut out: BTreeSet<Arc<str>> = BTreeSet::new();
        // A folder, or a file of one that is there: whether it is a folder, and
        // the notes that name it.
        let mut things: BTreeMap<&str, (bool, BTreeSet<Arc<str>>)> = BTreeMap::new();
        for note in notes {
            let mut named = false;
            for file in missing.iter().filter(|file| names_file(&note, file)) {
                let folder = self.kit().missing_folder(file);
                let (is_folder, notes) = things.entry(folder.unwrap_or(file)).or_default();
                *is_folder = folder.is_some();
                notes.insert(Arc::clone(&note));
                named = true;
            }
            if !named {
                out.insert(note);
            }
        }
        for (thing, (is_folder, notes)) in things {
            if !is_folder && notes.len() == 1 {
                out.extend(notes);
                continue;
            }
            let plainly = notes.iter().filter(|note| note.contains(DRAWN_PLAINLY)).count();
            let left_out = notes.len() - plainly;
            let surfaces = if plainly > 0 { format!("; level surfaces are {DRAWN_PLAINLY}") } else { String::new() };
            out.insert(if is_folder {
                format!("{thing} is not beside the tags: what the game draws with its shaders is left out{surfaces}").into()
            } else if left_out > 0 {
                format!("{thing} is missing: {left_out} parts of the picture that need it are left out{surfaces}").into()
            } else {
                format!("{thing} is missing{surfaces}").into()
            });
        }
        out.into_iter().collect()
    }
}

/// Whether `note` holds the path `file`, and not only the start or the end of
/// another one.
fn names_file(note: &str, file: &str) -> bool {
    let in_path = |c: char| c.is_alphanumeric() || matches!(c, '_' | '\\');
    note.match_indices(file).any(|(at, _)| {
        !note[..at].chars().next_back().is_some_and(in_path) && !note[at + file.len()..].chars().next().is_some_and(in_path)
    })
}

impl TagKit {
    /// The file or folder at `path` under the kit folder, `\` between folders,
    /// letter case aside. `None` where there is none.
    pub fn kit_path(&self, path: &str) -> Option<PathBuf> {
        #[cfg(any(test, feature = "test-support"))]
        if self.hides(path) {
            return None;
        }
        let names: Vec<&str> = path.split('\\').collect();
        kit_file(self.kit_folder()?, &names)
    }

    /// The outermost folder of the shader file `path` that is not beside the
    /// tags. `None` where only the file is missing, or `path` names a tag.
    fn missing_folder<'a>(&self, path: &'a str) -> Option<&'a str> {
        // A tag is named without its extension.
        let (_, name) = path.rsplit_once('\\')?;
        if !name.contains('.') {
            return None;
        }
        path.match_indices('\\').map(|(end, _)| &path[..end]).find(|folder| self.kit_path(folder).is_none())
    }
}

/// The kit files one job has asked for.
#[derive(Default)]
pub(super) struct KitFiles(Mutex<HashMap<TagKey, Seen>>);

impl KitFiles {
    pub(super) fn add_to(&self, list: &mut TagReadList) {
        for (key, seen) in lock(&self.0).iter() {
            list.set(key, seen.version.clone());
        }
    }
}

/// A file's bytes, or why there are none.
type Bytes = Result<Arc<[u8]>, TagLoadError>;

/// A kit file as the job first saw it.
struct Seen {
    version: TagVersion,
    /// `None` until somebody wants more than the version.
    bytes: Option<Bytes>,
}

impl Seen {
    fn answer(&self) -> Option<(TagVersion, Bytes)> {
        self.bytes.clone().map(|bytes| (self.version.clone(), bytes))
    }

    /// Takes what was just read of the file at `path`, if nobody was faster and
    /// it still is the version the job knows.
    fn settle(&mut self, path: &str, (version, bytes): (TagVersion, Bytes)) -> (TagVersion, Bytes) {
        if let Some(answer) = self.answer() {
            return answer;
        }
        // Not even the same as itself: the disk did not answer the first time.
        let unknown = !self.version.same(&self.version);
        let bytes = if unknown || self.version.same(&version) {
            self.version = version;
            bytes
        } else {
            Err(TagLoadError::Changed { file: path.to_owned() })
        };
        self.bytes = Some(bytes.clone());
        (self.version.clone(), bytes)
    }
}

/// The file of `kit` at `path`: its version, and its bytes.
fn read_file(kit: &TagKit, path: &str) -> (TagVersion, Bytes) {
    let missing = || (TagVersion::Missing, Err(TagLoadError::NotFound { file: path.to_owned() }));
    let Some(file) = find(kit, path) else {
        return missing();
    };
    // The metadata first: if the file is written in between, the bytes are the
    // newer ones, and the next question finds them under another time.
    match std::fs::metadata(&file).and_then(|metadata| Ok((metadata, std::fs::read(&file)?))) {
        Ok((metadata, bytes)) => (TagVersion::File(TagFileStamp::of(&metadata, &bytes)), Ok(bytes.into())),
        Err(error) if error.kind() == ErrorKind::NotFound => missing(),
        Err(error) => {
            let why = error.to_string().into();
            (TagVersion::File(TagFileStamp::unknown()), Err(TagLoadError::Unreadable { file: path.to_owned(), why }))
        }
    }
}

/// The version of the file of `kit` at `path`.
fn file_version(kit: &TagKit, path: &str) -> TagVersion {
    let Some(file) = find(kit, path) else {
        return TagVersion::Missing;
    };
    match TagFileStamp::of_file(&file) {
        Ok(stamp) => TagVersion::File(stamp),
        Err(error) if error.kind() == ErrorKind::NotFound => TagVersion::Missing,
        Err(_) => TagVersion::File(TagFileStamp::unknown()),
    }
}

fn find(kit: &TagKit, path: &str) -> Option<PathBuf> {
    kit.kit_path(path).filter(|file| file.is_file())
}

/// `path` with one `\` between its folders and without `.` and `..`. `None` for
/// one that leads out of the kit folder, or nowhere.
fn path_in_kit(path: &str) -> Option<String> {
    let mut names = Vec::new();
    for name in path.split(['/', '\\']) {
        match name {
            "" | "." => {}
            ".." => {
                names.pop()?;
            }
            // `C:` starts at another root.
            _ if name.contains(':') => return None,
            _ => names.push(name),
        }
    }
    (!names.is_empty()).then(|| names.join("\\"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::{definitions_root, kit_source_at};
    use blam_tags::game::GameId;

    #[test]
    fn a_kit_file_is_found_whatever_its_folders_case() {
        let root = std::env::temp_dir().join(format!("blam-sim-kit-files-{}", std::process::id()));
        std::fs::create_dir_all(root.join("Maps").join("Fonts")).unwrap();
        std::fs::write(root.join("Maps").join("Fonts").join("Font_Package.bin"), b"fonts").unwrap();
        let found = kit_file(&root, &["maps", "fonts", "font_package.bin"]).expect("found");
        assert_eq!(std::fs::read(found).unwrap(), b"fonts");
        assert_eq!(kit_file(&root, &["maps", "sounds"]), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Two passes that need one file are one note, a folder that is gone is one
    /// whatever it held, and the other notes stay as they are.
    #[test]
    fn a_missing_file_is_one_note() {
        let root = std::env::temp_dir().join(format!("blam-sim-kit-file-notes-{}", std::process::id()));
        std::fs::create_dir_all(root.join("tags")).unwrap();
        std::fs::create_dir_all(root.join("shaders").join("fx")).unwrap();
        let kit = TagKit::of_source(&kit_source_at(root.join("tags"), GameId::HaloCe), &definitions_root());
        let tags = kit.tags();
        for file in [r"shaders\fx\glow.psh", r"shaders\fx\alone.psh", r"shaders\vsh\a.vsh", r"shaders\vsh\b.vsh", r"shaders\apply_hlsl"] {
            tags.is_missing(file);
        }
        let notes = [
            r"mask: shaders\fx\glow.psh is missing", r"copy: shaders\fx\glow.psh is missing",
            r"one: shaders\fx\alone.psh is missing",
            r"decal: shaders\vsh\a.vsh is missing", r"flare: shaders\vsh\b.vsh is missing",
            r"levels\rock: drawn plainly: shaders\vsh\a.vsh is missing",
            r"no shadows: shaders\apply_hlsl is missing",
            r"not the same file: shaders\apply_hlsl_2",
        ];
        let told = tags.one_note_a_file(notes.map(Arc::from));
        let told: Vec<&str> = told.iter().map(|note| &**note).collect();
        assert_eq!(told, [
            r"no shadows: shaders\apply_hlsl is missing",
            r"not the same file: shaders\apply_hlsl_2",
            r"one: shaders\fx\alone.psh is missing",
            r"shaders\fx\glow.psh is missing: 2 parts of the picture that need it are left out",
            r"shaders\vsh is not beside the tags: what the game draws with its shaders is left out; level surfaces are drawn plainly",
        ]);
        tags.note(r"levels\rock.shader_model: shaders\fx\glow.psh is missing");
        tags.note(r"levels\sand.shader_model: no such entry");
        assert!(tags.is_missing_a_file(r"levels\rock.shader_model"));
        assert!(!tags.is_missing_a_file(r"levels\rock") && !tags.is_missing_a_file(r"levels\sand.shader_model"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_path_stays_in_the_kit() {
        assert_eq!(path_in_kit("a/./b//..\\c.fx").as_deref(), Some("a\\c.fx"));
        for outside in ["../a", "a/../../b", "C:/a", "", "."] {
            assert_eq!(path_in_kit(outside), None, "{outside}");
        }
    }

    /// Read once in a job, in any letter case, and on its list: also the file
    /// that is not there.
    #[test]
    fn a_job_reads_a_kit_file_once_and_lists_it() {
        let root = std::env::temp_dir().join(format!("blam-sim-kit-file-reads-{}", std::process::id()));
        std::fs::create_dir_all(root.join("tags")).unwrap();
        let configured = root.join("configured");
        let shader = configured.join("Shaders").join("Common.fx");
        std::fs::create_dir_all(configured.join("Shaders")).unwrap();
        std::fs::write(&shader, b"one").unwrap();
        let kit = TagKit::of_source(&kit_source_at(root.join("tags"), GameId::Halo3), &definitions_root());
        assert_eq!(kit.kit_folder(), Some(root.as_path()));
        let kit = kit.with_kit_folder(Some(Arc::from(configured.as_path())));

        let tags = kit.tags();
        let file = tags.kit_file("shaders/common.fx").unwrap();
        assert_eq!(&file.bytes[..], b"one");
        assert!(matches!(tags.kit_file("shaders/none.fx"), Err(TagLoadError::NotFound { .. })));
        let list = tags.finish();
        assert_eq!(list.len(), 2);
        assert!(list.get(&file.key).is_some_and(|version| version.same(&file.version)));
        assert!(list.stale(kit.store()).is_empty());
        assert!(list.stale(kit.saved_only().store()).is_empty());
        assert_eq!(list.stale(kit.clone().with_kit_folder(None).store()).as_slice(), std::slice::from_ref(&file.key));

        std::fs::write(&shader, b"longer").unwrap();
        assert!(Arc::ptr_eq(&file.bytes, &tags.kit_file("Shaders\\Common.fx").unwrap().bytes), "pinned");
        assert_eq!(list.stale(kit.store()).as_slice(), std::slice::from_ref(&file.key));

        // Known by its version, and another file by the time it is read.
        let later = kit.tags();
        assert!(!later.kit_file_version("shaders\\common.fx").same(&file.version));
        std::fs::write(&shader, b"the longest").unwrap();
        assert!(matches!(later.kit_file("shaders/common.fx"), Err(TagLoadError::Changed { .. })));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
