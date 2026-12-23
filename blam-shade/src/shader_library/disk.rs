//! The library on disk: packs of texts, lists of files and answers.
//!
//! Each run of a program that translates anything writes one pack of its own,
//! `shaders-<translator>-<run>.pack`, and beside it an `.index` with a record of
//! 64 bytes for each thing in the pack. Nothing written is ever changed. A
//! payload is written before its record, and each record carries its own check,
//! so a program that ends in the middle of a write leaves whole packs behind.
//!
//! - A **text** is there once, by its content: passes share their stages.
//! - A **list** is the files an answer was made from, by its content too.
//! - An **answer** belongs to a question and a list. It names its texts and has
//!   the rest of the pass, or the fault, as JSON.
//! - A **use** says that an answer was taken on another day than it was made.
//!
//! One thread writes, and tidies up when a program starts: packs of other
//! translators go when they are old or the folder is full, then the answers used
//! least recently.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use super::{
    ConstantBinding, ConstantFamily, ContentHash, FileList, FileSeen, PassResult, PassScope, RESULTS_PER_REQUEST, SamplerBinding,
    ShaderFault, ShaderFaultKind, ShaderFile, TechniquesResult, TranslatedPass, lock, word,
};
use crate::interface::WgpuInterface;
use crate::stage::ShaderStage;

/// How many packs a folder has before they are made into one.
const PACKS: usize = 64;

/// How long the packs of another translator stay. Whoever builds the program
/// goes back and forth between a few.
const OTHERS_STAY: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// A use is written down once in this many seconds.
const DAY: u64 = 24 * 60 * 60;

const RECORD: usize = 64;
const RECORDS_KEPT: usize = 256 * 1024;
const MAX_RECORD_BYTES: usize = 8 << 20;
const MAX_PACKED_BYTES: usize = MAX_RECORD_BYTES + (64 << 10);
const QUEUED_BYTES: usize = 32 << 20;

/// How many dead names of lists and stages are kept before they go.
const NAMES: usize = 1024;

/// Bound the stage text held for compression when a large load translates
/// faster than the pack writer can persist its results.
const QUEUED_ORDERS: usize = 64;

/// What an answer keeps beside its list of files.
pub(super) struct Body {
    texts: Vec<Arc<str>>,
    json: Vec<u8>,
}

/// An answer as read back.
pub(super) struct Kept<'a> {
    packs: &'a DiskPacks,
    texts: Vec<ContentHash>,
    json: Vec<u8>,
}

/// The packs of a folder, for one library.
pub(super) struct DiskPacks {
    shelf: Arc<Shelf>,
    queue: Option<SyncSender<Order>>,
    queued_bytes: Arc<AtomicUsize>,
    writer: Option<JoinHandle<()>>,
    /// The stages made of the packs' texts (`true`: fragment), and the lists,
    /// for as long as somebody holds them: the next pass with the same one
    /// reads no file.
    stages: Mutex<HashMap<(ContentHash, bool), Weak<ShaderStage>>>,
    lists: Mutex<HashMap<ContentHash, Weak<[FileSeen]>>>,
}

/// What the writing thread is told.
enum Order {
    Answer { question: ContentHash, files: FileList, body: Body, bytes: usize },
    Used { question: ContentHash, list: ContentHash },
}

impl DiskPacks {
    /// `None`: no thread to write with, so nothing is kept. The packs are read
    /// by that thread, or by who asks first.
    pub(super) fn open(folder: PathBuf, disk_bytes: u64) -> Option<Self> {
        if disk_bytes == 0 {
            return None;
        }
        let shelf = Arc::new(Shelf { folder, disk_bytes, index: OnceLock::new() });
        let (queue, orders) = sync_channel(QUEUED_ORDERS);
        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let pending = Arc::clone(&queued_bytes);
        let writer = Writer { shelf: Arc::clone(&shelf), output: None, bytes: 0, other_bytes: 0, records: 0, ended: false };
        let writer = std::thread::Builder::new().name("shader packs".to_owned()).spawn(move || writer.run(&orders, &pending)).ok()?;
        Some(Self { shelf, queue: Some(queue), queued_bytes, writer: Some(writer), stages: Mutex::default(), lists: Mutex::default() })
    }

    /// The answer to `question` whose files are all `unchanged`, and that
    /// `read` can read; the one used last is asked first.
    pub(super) fn find<T>(
        &self,
        question: ContentHash,
        unchanged: &dyn Fn(&FileList) -> bool,
        read: &dyn Fn(&Kept<'_>) -> Option<T>,
    ) -> Option<(FileList, T)> {
        let mut answers = self.shelf.index().answers.get(&question).cloned().unwrap_or_default();
        answers.sort_by_key(|answer| std::cmp::Reverse(answer.used));
        for answer in answers {
            let Some(files) = self.list(answer.list) else { continue };
            if !unchanged(&files) {
                continue;
            }
            let kept = answer.place.read().and_then(|payload| {
                let (texts, json) = texts_of(&payload)?;
                Some(Kept { packs: self, texts, json: inflated(json)? })
            });
            if let Some(found) = kept.and_then(|kept| read(&kept)) {
                self.used(question, &answer);
                return Some((files, found));
            }
            // The pack is damaged: the answer is made and written anew.
            self.shelf.index().forget(question, answer.list);
        }
        None
    }

    /// Writes an answer down, some time after this call. `None`: it cannot be
    /// written.
    pub(super) fn keep(&self, question: ContentHash, files: &FileList, body: Option<Body>) {
        let Some(body) = body else { return };
        let bytes = files.iter().fold(body.bytes(), |bytes, seen| {
            let names = match &seen.file {
                ShaderFile::Include(name) | ShaderFile::Kit(name) | ShaderFile::Tag { name, .. } => name.len(),
                ShaderFile::Embedded { shader, file } => shader.len().saturating_add(file.len()),
            };
            bytes.saturating_add(names).saturating_add(std::mem::size_of::<FileSeen>())
        });
        if bytes <= MAX_RECORD_BYTES && self.queued_bytes.try_update(Ordering::Relaxed, Ordering::Relaxed, |pending| {
            (pending + bytes <= QUEUED_BYTES).then_some(pending + bytes)
        }).is_ok() && !self.order(Order::Answer { question, files: Arc::clone(files), body, bytes }) {
            self.queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    fn order(&self, order: Order) -> bool {
        // Cache writes are optional. Don't make the translation or a warm
        // cache hit wait when the writer is busy or the folder is read-only.
        self.queue.as_ref().is_some_and(|queue| queue.try_send(order).is_ok())
    }

    fn used(&self, question: ContentHash, answer: &Answer) {
        let now = seconds();
        if now < answer.used.saturating_add(DAY) {
            return;
        }
        let mut index = self.shelf.index();
        let known = index.answers.get_mut(&question).and_then(|answers| answers.iter_mut().find(|known| known.list == answer.list));
        if let Some(known) = known {
            known.used = now;
            drop(index);
            self.order(Order::Used { question, list: answer.list });
        }
    }

    fn list(&self, hash: ContentHash) -> Option<FileList> {
        if let Some(list) = lock(&self.lists).get(&hash).and_then(Weak::upgrade) {
            return Some(list);
        }
        let place = self.shelf.index().lists.get(&hash).cloned()?;
        let list: Option<Vec<FileSeen>> = place.read().and_then(|bytes| {
            let json = inflated(&bytes)?;
            (ContentHash::of(&json) == hash).then(|| serde_json::from_slice(&json).ok()).flatten()
        });
        let Some(list) = list else {
            // Damaged: the next answer with this list writes it again.
            self.shelf.index().lists.remove(&hash);
            return None;
        };
        let list: FileList = list.into();
        let mut lists = lock(&self.lists);
        if lists.len() >= NAMES {
            lists.retain(|_, list| list.strong_count() > 0);
        }
        lists.insert(hash, Arc::downgrade(&list));
        Some(list)
    }
}

impl Drop for DiskPacks {
    /// What was asked for is written before the library is gone.
    fn drop(&mut self) {
        self.queue = None;
        if let Some(writer) = self.writer.take() {
            // A panic of the writer has cost the packs, and nothing else.
            let _ = writer.join();
        }
    }
}

impl Kept<'_> {
    /// Text `at` as a stage.
    fn stage(&self, at: usize, fragment: bool, make: &dyn Fn(Arc<str>, bool) -> Arc<ShaderStage>) -> Option<Arc<ShaderStage>> {
        let hash = *self.texts.get(at)?;
        if let Some(stage) = lock(&self.packs.stages).get(&(hash, fragment)).and_then(Weak::upgrade) {
            return Some(stage);
        }
        let place = self.packs.shelf.index().texts.get(&hash).cloned()?;
        let text = place.read().and_then(|bytes| String::from_utf8(inflated(&bytes)?).ok());
        let Some(text) = text.filter(|text| ContentHash::of(text.as_bytes()) == hash) else {
            self.packs.shelf.index().texts.remove(&hash);
            return None;
        };
        let stage = make(text.into(), fragment);
        let mut stages = lock(&self.packs.stages);
        if stages.len() >= NAMES {
            stages.retain(|_, stage| stage.strong_count() > 0);
        }
        stages.insert((hash, fragment), Arc::downgrade(&stage));
        Some(stage)
    }
}

/// The folder and what is in it, for the readers and the writer.
struct Shelf {
    folder: PathBuf,
    disk_bytes: u64,
    index: OnceLock<Mutex<Index>>,
}

impl Shelf {
    fn index(&self) -> MutexGuard<'_, Index> {
        lock(self.index.get_or_init(|| Mutex::new(Index::load(&self.folder))))
    }
}

/// Everything in the packs of this translator.
#[derive(Default)]
struct Index {
    packs: Vec<Arc<Pack>>,
    texts: HashMap<ContentHash, Place>,
    lists: HashMap<ContentHash, Place>,
    /// By question; one for each list of files.
    answers: HashMap<ContentHash, Vec<Answer>>,
}

#[derive(Clone)]
struct Answer {
    list: ContentHash,
    place: Place,
    /// In seconds since 1970.
    used: u64,
}

/// Where a payload is.
#[derive(Clone)]
struct Place {
    pack: Arc<Pack>,
    offset: u64,
    length: u32,
}

/// One open pack. It can still be read when its files are gone from the
/// folder.
struct Pack {
    /// The name both files share.
    stem: String,
    file: Mutex<File>,
}

impl Place {
    fn read(&self) -> Option<Vec<u8>> {
        if self.length as usize > MAX_PACKED_BYTES {
            return None;
        }
        let mut payload = vec![0; self.length as usize];
        let mut file = lock(&self.pack.file);
        file.seek(SeekFrom::Start(self.offset)).ok()?;
        file.read_exact(&mut payload).ok()?;
        Some(payload)
    }
}

impl Index {
    fn load(folder: &Path) -> Self {
        let mut index = Self::default();
        let mut uses = Vec::new();
        let ours = translator_prefix();
        let mut packs: Vec<_> = stems(folder).into_iter().filter(|(stem, _)| stem.starts_with(&ours)).collect();
        packs.sort_unstable_by_key(|(_, found)| std::cmp::Reverse(found.modified));
        let mut remaining = RECORDS_KEPT;
        for (stem, _) in packs.into_iter().take(PACKS) {
            if remaining == 0 {
                break;
            }
            index.load_pack(folder, stem, &mut uses, &mut remaining);
        }
        // An answer and its uses may be in different packs.
        for record in uses {
            let known = index.answers.get_mut(&record.key).and_then(|answers| answers.iter_mut().find(|known| known.list == record.list));
            if let Some(known) = known {
                known.used = known.used.max(record.time);
            }
        }
        index
    }

    /// `None`: a pack without one of its files, or one that cannot be read.
    fn load_pack(&mut self, folder: &Path, stem: String, uses: &mut Vec<Record>, remaining: &mut usize) -> Option<()> {
        let mut records = BufReader::new(File::open(folder.join(format!("{stem}.index"))).ok()?);
        let file = File::open(folder.join(format!("{stem}.pack"))).ok()?;
        let length = file.metadata().ok()?.len();
        let pack = Arc::new(Pack { stem, file: Mutex::new(file) });
        self.packs.push(Arc::clone(&pack));
        let mut bytes = [0; RECORD];
        while *remaining > 0 && records.read_exact(&mut bytes).is_ok() {
            *remaining -= 1;
            // The end of a pack whose program ended while it wrote.
            let record = Record::read(&bytes).filter(|record| record.fits(length))?;
            if record.kind == Kind::Used {
                uses.push(record);
            } else {
                self.add(&record, &pack);
            }
        }
        Some(())
    }

    fn add(&mut self, record: &Record, pack: &Arc<Pack>) {
        let place = Place { pack: Arc::clone(pack), offset: record.offset, length: record.length };
        match record.kind {
            Kind::Text => {
                self.texts.entry(record.key).or_insert(place);
            }
            Kind::List => {
                self.lists.entry(record.key).or_insert(place);
            }
            Kind::Answer => {
                let answers = self.answers.entry(record.key).or_default();
                if let Some(known) = answers.iter_mut().find(|answer| answer.list == record.list) {
                    if record.time > known.used {
                        *known = Answer { list: record.list, place, used: record.time };
                    }
                } else {
                    answers.push(Answer { list: record.list, place, used: record.time });
                    if answers.len() > RESULTS_PER_REQUEST {
                        let oldest = answers.iter().enumerate().min_by_key(|(_, answer)| answer.used).map(|(index, _)| index);
                        if let Some(oldest) = oldest {
                            answers.swap_remove(oldest);
                        }
                    }
                }
            }
            Kind::Used => {}
        }
    }

    fn forget(&mut self, question: ContentHash, list: ContentHash) {
        if let Some(answers) = self.answers.get_mut(&question) {
            answers.retain(|answer| answer.list != list);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text = 1,
    List = 2,
    Answer = 3,
    Used = 4,
}

/// One line of an index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Record {
    kind: Kind,
    length: u32,
    offset: u64,
    /// The hash of a text or a list; the question of an answer or a use.
    key: ContentHash,
    /// The list of files of an answer or a use.
    list: ContentHash,
    time: u64,
}

impl Record {
    fn fits(&self, pack_length: u64) -> bool {
        self.length as usize <= MAX_PACKED_BYTES
            && self.offset.checked_add(u64::from(self.length)).is_some_and(|end| end <= pack_length)
    }

    fn bytes(&self) -> [u8; RECORD] {
        let mut bytes = [0; RECORD];
        bytes[..4].copy_from_slice(&(self.kind as u32).to_le_bytes());
        bytes[4..8].copy_from_slice(&self.length.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.offset.to_le_bytes());
        bytes[16..32].copy_from_slice(&self.key.0);
        bytes[32..48].copy_from_slice(&self.list.0);
        bytes[48..56].copy_from_slice(&self.time.to_le_bytes());
        let check = ContentHash::of(&bytes[..56]);
        bytes[56..].copy_from_slice(&check.0[..8]);
        bytes
    }

    fn read(bytes: &[u8]) -> Option<Self> {
        let kind = match word(&bytes[..4]) {
            1 => Kind::Text,
            2 => Kind::List,
            3 => Kind::Answer,
            4 => Kind::Used,
            _ => return None,
        };
        let hash = |at: usize| ContentHash::from((word(&bytes[at..at + 8]), word(&bytes[at + 8..at + 16])));
        let record =
            Self { kind, length: word(&bytes[4..8]) as u32, offset: word(&bytes[8..16]), key: hash(16), list: hash(32), time: word(&bytes[48..56]) };
        (record.bytes() == bytes).then_some(record)
    }
}

/// The thread that writes.
struct Writer {
    shelf: Arc<Shelf>,
    /// This run's pack, once there is something to write.
    output: Option<Output>,
    /// What the packs of this translator take on disk.
    bytes: u64,
    other_bytes: u64,
    records: usize,
    /// A write failed: the disk is full or the folder is not ours. Nothing is
    /// written any more; the library works on without.
    ended: bool,
}

struct Output {
    pack: Arc<Pack>,
    index: File,
    end: u64,
}

impl Writer {
    fn run(mut self, orders: &Receiver<Order>, queued_bytes: &AtomicUsize) {
        // Only one process can append or compact in this folder. Readers in
        // other processes can still use committed records without the lock.
        let Ok(_directory_lock) = lock_folder(&self.shelf.folder) else { return };
        self.tidy();
        while !self.ended && let Ok(order) = orders.recv() {
            match order {
                Order::Answer { question, files, body, bytes } => {
                    self.ended = self.answer(question, &files, &body).is_err();
                    queued_bytes.fetch_sub(bytes, Ordering::Relaxed);
                }
                Order::Used { question, list } => {
                    self.ended = self.append(Record { kind: Kind::Used, length: 0, offset: 0, key: question, list, time: seconds() }, &[]).is_err();
                }
            }
            if self.bytes.saturating_add(self.other_bytes) > self.shelf.disk_bytes {
                self.remove_other_packs();
            }
            if self.bytes > self.shelf.disk_bytes || self.records >= RECORDS_KEPT {
                self.rewrite();
            }
        }
    }

    fn answer(&mut self, question: ContentHash, files: &FileList, body: &Body) -> io::Result<()> {
        let time = seconds();
        let Some(list_json) = encoded(&**files) else { return Ok(()) };
        if body.bytes() > MAX_RECORD_BYTES {
            return Ok(());
        }
        let list = ContentHash::of(&list_json);
        let nothing = ContentHash([0; 16]);
        let mut payload = (body.texts.len() as u32).to_le_bytes().to_vec();
        for text in &body.texts {
            let key = ContentHash::of(text.as_bytes());
            payload.extend_from_slice(&key.0);
            if !self.shelf.index().texts.contains_key(&key) {
                self.add(Record { kind: Kind::Text, length: 0, offset: 0, key, list: nothing, time }, &deflated(text.as_bytes())?)?;
            }
        }
        if !self.shelf.index().lists.contains_key(&list) {
            self.add(Record { kind: Kind::List, length: 0, offset: 0, key: list, list: nothing, time }, &deflated(&list_json)?)?;
        }
        payload.extend_from_slice(&deflated(&body.json)?);
        if payload.len() > MAX_PACKED_BYTES {
            return Ok(());
        }
        self.add(Record { kind: Kind::Answer, length: 0, offset: 0, key: question, list, time }, &payload)
    }

    /// Writes a payload and lets the readers know.
    fn add(&mut self, record: Record, payload: &[u8]) -> io::Result<()> {
        let (record, pack) = self.append(record, payload)?;
        self.shelf.index().add(&record, &pack);
        Ok(())
    }

    /// Writes a payload, then its record; gives the record with its place.
    fn append(&mut self, record: Record, payload: &[u8]) -> io::Result<(Record, Arc<Pack>)> {
        if self.output.is_none() {
            let output = Output::create(&self.shelf.folder)?;
            self.shelf.index().packs.push(Arc::clone(&output.pack));
            self.output = Some(output);
        }
        let Some(output) = &mut self.output else { return Err(io::ErrorKind::NotFound.into()) };
        let length = u32::try_from(payload.len()).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let record = Record { length, offset: output.end, ..record };
        {
            let mut file = lock(&output.pack.file);
            file.seek(SeekFrom::Start(output.end))?;
            file.write_all(payload)?;
        }
        output.index.write_all(&record.bytes())?;
        output.end += u64::from(length);
        self.bytes += u64::from(length) + RECORD as u64;
        self.records += 1;
        Ok((record, Arc::clone(&output.pack)))
    }

    /// Brings the folder under its limit: what a former version of the library
    /// left goes, then packs of other translators, then answers of ours.
    fn tidy(&mut self) {
        remove_former_files(&self.shelf.folder);
        self.remove_other_packs();
        if self.bytes > self.shelf.disk_bytes || self.records >= RECORDS_KEPT || self.shelf.index().packs.len() >= PACKS {
            self.rewrite();
        }
    }

    fn remove_other_packs(&mut self) {
        let ours: HashSet<String> = self.shelf.index().packs.iter().map(|pack| pack.stem.clone()).collect();
        self.bytes = 0;
        self.records = 0;
        let now = SystemTime::now();
        let mut others = Vec::new();
        for (stem, found) in stems(&self.shelf.folder) {
            if ours.contains(&stem) {
                self.bytes = self.bytes.saturating_add(found.bytes);
                self.records = self.records.saturating_add(found.records);
            } else {
                others.push((found.modified, stem, found.bytes));
            }
        }
        others.sort_unstable();
        self.other_bytes = others.iter().fold(0u64, |total, (_, _, bytes)| total.saturating_add(*bytes));
        for (modified, stem, bytes) in others {
            let old = now.duration_since(modified).is_ok_and(|age| age > OTHERS_STAY);
            if (old || self.bytes.saturating_add(self.other_bytes) > self.shelf.disk_bytes)
                && remove_pack(&self.shelf.folder, &stem)
            {
                self.other_bytes -= bytes;
            }
        }
    }

    /// Makes one pack of all of this translator's, without the answers used
    /// least recently: it takes at most three quarters of the limit, so that
    /// the next is not due at once.
    fn rewrite(&mut self) {
        let (old_packs, texts, lists, mut answers) = {
            let index = self.shelf.index();
            let answers: Vec<(ContentHash, Answer)> =
                index.answers.iter().flat_map(|(question, answers)| answers.iter().map(|answer| (*question, answer.clone()))).collect();
            (index.packs.clone(), index.texts.clone(), index.lists.clone(), answers)
        };
        answers.sort_unstable_by_key(|(question, answer)| (std::cmp::Reverse(answer.used), question.0, answer.list.0));
        let old = Index { packs: old_packs, texts, lists, answers: HashMap::new() };
        (self.output, self.bytes, self.records) = (None, 0, 0);
        match self.rewritten(&old, &answers) {
            Ok(new) => {
                *self.shelf.index() = new;
                for pack in &old.packs {
                    remove_pack(&self.shelf.folder, &pack.stem);
                }
            }
            Err(_) => self.ended = true,
        }
    }

    /// The best of `answers`, in this order, copied with what they need from
    /// `old` into a new pack.
    fn rewritten(&mut self, old: &Index, answers: &[(ContentHash, Answer)]) -> io::Result<Index> {
        let most = self.shelf.disk_bytes / 4 * 3;
        let nothing = ContentHash([0; 16]);
        let mut new = Index::default();
        for (question, answer) in answers {
            if new.answers.get(question).is_some_and(|answers| answers.len() >= RESULTS_PER_REQUEST) {
                continue;
            }
            let Some(payload) = answer.place.read() else { continue };
            let Some((needed, _)) = texts_of(&payload) else { continue };
            let mut parts = Vec::new();
            for (kind, key) in needed.into_iter().map(|key| (Kind::Text, key)).chain([(Kind::List, answer.list)]) {
                let (known, place) = match kind {
                    Kind::Text => (new.texts.contains_key(&key), old.texts.get(&key)),
                    Kind::List | Kind::Answer | Kind::Used => (new.lists.contains_key(&key), old.lists.get(&key)),
                };
                if !known {
                    parts.push(place.and_then(Place::read).map(|payload| (kind, key, payload)));
                }
            }
            // Without one of its parts an answer is worth nothing.
            let Some(parts) = parts.into_iter().collect::<Option<Vec<_>>>() else { continue };
            let bytes = parts.iter().map(|(_, _, payload)| payload.len() + RECORD).sum::<usize>() + payload.len() + RECORD;
            if self.bytes + bytes as u64 > most || self.records + parts.len() + 1 > RECORDS_KEPT / 4 * 3 {
                continue;
            }
            for (kind, key, payload) in parts {
                let (record, pack) = self.append(Record { kind, length: 0, offset: 0, key, list: nothing, time: answer.used }, &payload)?;
                new.add(&record, &pack);
            }
            let record = Record { kind: Kind::Answer, length: 0, offset: 0, key: *question, list: answer.list, time: answer.used };
            let (record, pack) = self.append(record, &payload)?;
            new.add(&record, &pack);
        }
        new.packs.extend(self.output.as_ref().map(|output| Arc::clone(&output.pack)));
        Ok(new)
    }
}

fn lock_folder(folder: &Path) -> io::Result<File> {
    std::fs::create_dir_all(folder)?;
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(folder.join(".shader-packs.lock"))?;
    file.try_lock().map_err(io::Error::from)?;
    Ok(file)
}

impl Output {
    /// Two new files. The pack first: an index without one is not read.
    fn create(folder: &Path) -> io::Result<Self> {
        std::fs::create_dir_all(folder)?;
        let started = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_nanos());
        let mut run = (u128::from(std::process::id()) << 64) ^ started;
        loop {
            let hash = ContentHash::of(&run.to_le_bytes());
            let stem = format!("{}{:016x}", translator_prefix(), word(&hash.0[..8]));
            match OpenOptions::new().read(true).write(true).create_new(true).open(folder.join(format!("{stem}.pack"))) {
                Ok(file) => {
                    let index = OpenOptions::new().write(true).create_new(true).open(folder.join(format!("{stem}.index")))?;
                    return Ok(Self { pack: Arc::new(Pack { stem, file: Mutex::new(file) }), index, end: 0 });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => run += 1,
                Err(error) => return Err(error),
            }
        }
    }
}

/// How the names of this translator's packs start.
fn translator_prefix() -> String {
    format!("shaders-{:016x}-", crate::TRANSLATOR_VERSION)
}

/// Both files of a pack.
struct Found {
    modified: SystemTime,
    bytes: u64,
    records: usize,
}

/// Every pack in `folder`, of any translator, by the name its files share.
fn stems(folder: &Path) -> BTreeMap<String, Found> {
    let mut stems: BTreeMap<String, Found> = BTreeMap::new();
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(stem) = name.strip_suffix(".pack").or_else(|| name.strip_suffix(".index")) else { continue };
        let Ok(data) = entry.metadata() else { continue };
        if !stem.starts_with("shaders-") {
            continue;
        }
        let found = stems.entry(stem.to_owned()).or_insert(Found { modified: UNIX_EPOCH, bytes: 0, records: 0 });
        found.modified = found.modified.max(data.modified().unwrap_or(UNIX_EPOCH));
        found.bytes = found.bytes.saturating_add(data.len());
        if name.ends_with(".index") {
            found.records = usize::try_from(data.len() / RECORD as u64).unwrap_or(usize::MAX);
        }
    }
    stems
}

/// Another program may have it open or have removed it: it is gone, or it is
/// there at the next start.
fn remove_pack(folder: &Path, stem: &str) -> bool {
    let removed = ["index", "pack"].map(|extension| {
        match std::fs::remove_file(folder.join(format!("{stem}.{extension}"))) {
            Ok(()) => true,
            Err(error) => error.kind() == io::ErrorKind::NotFound,
        }
    });
    removed.into_iter().all(|removed| removed)
}

/// The library once kept a file for each stage, `<hash>.json.gz`, written as
/// `.<process>-<number>.tmp`. Nothing reads them now.
fn remove_former_files(folder: &Path) {
    let all = |text: &str, accepted: fn(&char) -> bool| !text.is_empty() && text.chars().all(|character| accepted(&character));
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let stage = name.strip_suffix(".json.gz").is_some_and(|hash| hash.len() == 16 && all(hash, char::is_ascii_hexdigit));
        let unfinished = name
            .strip_prefix('.')
            .and_then(|name| name.strip_suffix(".tmp")?.split_once('-'))
            .is_some_and(|(process, number)| all(process, char::is_ascii_digit) && all(number, char::is_ascii_digit));
        if stage || unfinished {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Since 1970.
fn seconds() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_secs())
}

/// The texts an answer's payload names, and the rest of it.
fn texts_of(payload: &[u8]) -> Option<(Vec<ContentHash>, &[u8])> {
    let (count, rest) = payload.split_at_checked(4)?;
    let count = usize::try_from(word(count)).ok()?;
    if count > 2 {
        return None;
    }
    let (texts, json) = rest.split_at_checked(count * 16)?;
    let (texts, _) = texts.as_chunks::<16>();
    let texts = texts.iter().map(|hash| ContentHash::from((word(&hash[..8]), word(&hash[8..]))));
    Some((texts.collect(), json))
}

fn deflated(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(bytes)?;
    encoder.finish()
}

fn inflated(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut whole = Vec::new();
    ZlibDecoder::new(bytes).take(MAX_RECORD_BYTES as u64 + 1).read_to_end(&mut whole).ok()?;
    (whole.len() <= MAX_RECORD_BYTES).then_some(whole)
}

fn encoded<T: serde::Serialize + ?Sized>(value: &T) -> Option<Vec<u8>> {
    struct Bounded(Vec<u8>);

    impl Write for Bounded {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() > MAX_RECORD_BYTES - self.0.len() {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut out = Bounded(Vec::new());
    serde_json::to_writer(&mut out, value).ok()?;
    Some(out.0)
}

impl Body {
    fn bytes(&self) -> usize {
        self.texts.iter().fold(self.json.len(), |bytes, text| bytes.saturating_add(text.len()))
    }
}

/// A [`TranslatedPass`] without its texts, or its fault.
#[derive(serde::Serialize, serde::Deserialize)]
enum KeptPass {
    Pass {
        fragment: bool,
        interface: Box<WgpuInterface>,
        family: ConstantFamily,
        scope: PassScope,
        unknown: Box<[Box<str>]>,
        registers: Box<[ConstantBinding]>,
        samplers: Box<[SamplerBinding]>,
    },
    Fault(KeptFault),
}

#[derive(serde::Serialize, serde::Deserialize)]
struct KeptFault {
    what: String,
    why: KeptWhy,
}

#[derive(serde::Serialize, serde::Deserialize)]
enum KeptWhy {
    MissingFile(ShaderFile),
    Translate(String),
    Link(String),
    NoSuchEntry,
    TooManySamplers(Box<WgpuInterface>),
}

impl From<&ShaderFault> for KeptFault {
    fn from(fault: &ShaderFault) -> Self {
        let why = match &fault.why {
            ShaderFaultKind::MissingFile(file) => KeptWhy::MissingFile(file.clone()),
            ShaderFaultKind::Translate(why) => KeptWhy::Translate(why.clone()),
            ShaderFaultKind::Link(why) => KeptWhy::Link(why.clone()),
            ShaderFaultKind::NoSuchEntry => KeptWhy::NoSuchEntry,
            ShaderFaultKind::TooManySamplers { interface } => KeptWhy::TooManySamplers(Box::new((**interface).clone())),
        };
        Self { what: fault.what.clone(), why }
    }
}

impl From<KeptFault> for ShaderFault {
    fn from(kept: KeptFault) -> Self {
        let why = match kept.why {
            KeptWhy::MissingFile(file) => ShaderFaultKind::MissingFile(file),
            KeptWhy::Translate(why) => ShaderFaultKind::Translate(why),
            KeptWhy::Link(why) => ShaderFaultKind::Link(why),
            KeptWhy::NoSuchEntry => ShaderFaultKind::NoSuchEntry,
            KeptWhy::TooManySamplers(interface) => ShaderFaultKind::TooManySamplers { interface: Arc::from(interface) },
        };
        Self { what: kept.what, why }
    }
}

pub(super) fn write_pass(answer: &PassResult) -> Option<Body> {
    let (texts, kept) = match answer {
        Ok(pass) => {
            let kept = KeptPass::Pass {
                fragment: pass.fragment.is_some(),
                interface: Box::new((*pass.interface).clone()),
                family: pass.family,
                scope: pass.scope,
                unknown: pass.unknown.clone(),
                registers: pass.registers.clone(),
                samplers: pass.samplers.clone(),
            };
            (pass.stages().map(|stage| Arc::clone(stage.source().text())).collect(), kept)
        }
        Err(fault) => (Vec::new(), KeptPass::Fault(KeptFault::from(&**fault))),
    };
    Some(Body { texts, json: encoded(&kept)? })
}

pub(super) fn read_pass(kept: &Kept<'_>, stage: &dyn Fn(Arc<str>, bool) -> Arc<ShaderStage>) -> Option<PassResult> {
    match serde_json::from_slice(&kept.json).ok()? {
        KeptPass::Pass { fragment, interface, family, scope, unknown, registers, samplers } => Some(Ok(Arc::new(TranslatedPass {
            vertex: kept.stage(0, false, stage)?,
            fragment: if fragment { Some(kept.stage(1, true, stage)?) } else { None },
            interface: Arc::from(interface),
            family,
            scope,
            unknown,
            registers,
            samplers,
        }))),
        KeptPass::Fault(fault) => Some(Err(Arc::new(fault.into()))),
    }
}

pub(super) fn write_techniques(answer: &TechniquesResult) -> Option<Body> {
    let kept: Result<&[Box<str>], KeptFault> = match answer {
        Ok(names) => Ok(names),
        Err(fault) => Err(KeptFault::from(&**fault)),
    };
    Some(Body { texts: Vec::new(), json: encoded(&kept)? })
}

pub(super) fn read_techniques(kept: &Kept<'_>) -> Option<TechniquesResult> {
    let kept: Result<Vec<Box<str>>, KeptFault> = serde_json::from_slice(&kept.json).ok()?;
    Some(kept.map(Arc::from).map_err(|fault| Arc::new(fault.into())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::test_kits::TempDir;

    fn record() -> Record {
        let hash = |byte| ContentHash([byte; 16]);
        Record { kind: Kind::Answer, length: 77, offset: 1 << 40, key: hash(3), list: hash(200), time: 1_800_000_000 }
    }

    #[test]
    fn a_record_that_was_cut_off_or_changed_is_none() {
        let bytes = record().bytes();
        assert_eq!(Record::read(&bytes), Some(record()));
        let mut changed = bytes;
        changed[10] ^= 1;
        assert_eq!(Record::read(&changed), None);
        assert_eq!(Record::read(&[0; RECORD]), None, "a file made longer, but not written");
    }

    #[test]
    fn records_must_fit_both_the_pack_and_the_payload_budget() {
        let record = record();
        assert!(record.fits(record.offset + 77));
        assert!(!record.fits(record.offset + 76));
        assert!(!(Record { offset: u64::MAX, ..record }).fits(u64::MAX));
        assert!(!(Record { length: MAX_PACKED_BYTES as u32 + 1, ..record }).fits(u64::MAX));
    }

    #[test]
    fn a_small_compressed_record_cannot_expand_past_the_budget() {
        let bytes = vec![0; MAX_RECORD_BYTES + 1];
        let packed = deflated(&bytes).unwrap();
        assert!(packed.len() < MAX_RECORD_BYTES);
        assert!(inflated(&packed).is_none());
    }

    #[test]
    fn only_one_writer_can_own_the_folder() {
        let folder = TempDir::new("shader_packs_writer");
        let first = lock_folder(&folder).unwrap();
        assert!(lock_folder(&folder).is_err());
        drop(first);
        assert!(lock_folder(&folder).is_ok());
    }

    #[test]
    fn an_answers_payload_names_its_texts() {
        let mut payload = 2_u32.to_le_bytes().to_vec();
        payload.extend_from_slice(&[1; 16]);
        payload.extend_from_slice(&[2; 16]);
        payload.extend_from_slice(b"rest");
        let (texts, rest) = texts_of(&payload).unwrap();
        assert_eq!((texts, rest), (vec![ContentHash([1; 16]), ContentHash([2; 16])], &b"rest"[..]));
        assert!(texts_of(&payload[..20]).is_none());
        assert!(texts_of(&[255; 4]).is_none());
    }

    fn shelf(folder: &Path, disk_bytes: u64) -> Arc<Shelf> {
        Arc::new(Shelf { folder: folder.to_owned(), disk_bytes, index: OnceLock::new() })
    }

    fn writer(shelf: &Arc<Shelf>) -> Writer {
        Writer { shelf: Arc::clone(shelf), output: None, bytes: 0, other_bytes: 0, records: 0, ended: false }
    }

    /// Three answers with a text and a list each, and one text they share.
    fn write_three(folder: &Path) -> [ContentHash; 3] {
        let shelf = shelf(folder, u64::MAX);
        let mut writer = writer(&shelf);
        ["one", "two", "six"].map(|name| {
            let question = ContentHash::of(name.as_bytes());
            let files: FileList = Arc::from([FileSeen { file: ShaderFile::Kit(name.to_owned()), hash: Some(question) }]);
            let body = Body { texts: vec![Arc::from("shared"), Arc::from(format!("text {name}"))], json: name.as_bytes().to_vec() };
            writer.answer(question, &files, &body).unwrap();
            question
        })
    }

    #[test]
    fn a_full_folder_keeps_what_was_used_last() {
        let folder = TempDir::new("shader_packs_full");
        let folder: &Path = &folder;
        let [one, two, six] = write_three(folder);
        let bytes: u64 = stems(folder).values().map(|found| found.bytes).sum();
        let old: Vec<String> = stems(folder).into_keys().collect();

        let shelf = shelf(folder, bytes - 1);
        for (question, used) in [(one, 30), (two, 10), (six, 20)] {
            shelf.index().answers.get_mut(&question).unwrap()[0].used = used;
        }
        writer(&shelf).tidy();
        let index = Index::load(folder);
        assert!(index.answers.get(&two).is_none_or(Vec::is_empty), "used longest ago");
        for (question, used) in [(one, 30), (six, 20)] {
            let answer = &index.answers[&question][0];
            assert_eq!(answer.used, used, "a new pack does not make an answer young");
            let payload = answer.place.read().unwrap();
            let (texts, _) = texts_of(&payload).unwrap();
            assert!(texts.iter().all(|text| index.texts.contains_key(text)) && index.lists.contains_key(&answer.list));
        }
        assert_eq!(index.texts.len(), 3);
        assert!(old.iter().all(|stem| !stems(folder).contains_key(stem)));
    }

    #[test]
    fn a_pack_that_was_cut_off_is_read_up_to_there() {
        let folder = TempDir::new("shader_packs_cut");
        let folder: &Path = &folder;
        let [one, two, six] = write_three(folder);
        let stem = stems(folder).into_keys().next().unwrap();
        let path = folder.join(format!("{stem}.index"));
        let records = std::fs::read(&path).unwrap();
        std::fs::write(&path, &records[..records.len() - RECORD / 2]).unwrap();
        let index = Index::load(folder);
        assert!(index.answers.contains_key(&one) && index.answers.contains_key(&two));
        assert!(!index.answers.contains_key(&six));
    }

    #[test]
    fn only_the_files_of_the_former_cache_are_removed() {
        let folder = TempDir::new("former_shader_cache");
        let folder: &Path = &folder;
        let theirs = ["0123456789abcdef.json.gz", ".411-7.tmp"];
        let others = ["shaders-1-2.pack", "notes.json.gz", ".hidden.tmp", "0123456789abcdef.json"];
        for name in theirs.iter().chain(&others) {
            std::fs::write(folder.join(name), "x").unwrap();
        }
        remove_former_files(folder);
        assert!(theirs.iter().all(|name| !folder.join(name).exists()));
        assert!(others.iter().all(|name| folder.join(name).exists()));
    }
}
