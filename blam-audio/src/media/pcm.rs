//! Private PCM storage. Only decode, analysis and scene-render workers may
//! read files. Device sources use `PcmCursor` and never wait for a page.
use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread;

use arc_swap::ArcSwapOption;
use crossbeam_queue::ArrayQueue;

// Units are interleaved samples. One page is ~683 ms at 48 kHz stereo.
const PAGE: usize = 65536;
const PAGES: usize = 8;
pub(super) const INLINE: usize = 2 * 1024 * 1024;

#[derive(Default)]
pub(super) struct PcmWriter {
    inline: Vec<i16>,
    file: Option<BufWriter<File>>,
    len: usize,
    first_nonzero: Option<usize>,
}

impl PcmWriter {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn reserve(&mut self, count: usize) -> Result<(), String> {
        if self.file.is_none() && count > INLINE && self.len == 0 {
            self.spill()?;
        } else if self.file.is_none() && count <= INLINE {
            self.inline.try_reserve_exact(count).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn spill(&mut self) -> Result<(), String> {
        let mut file = BufWriter::with_capacity(PAGE * 2, tempfile::tempfile().map_err(|e| format!("PCM storage: {e}"))?);
        file.write_all(bytemuck::cast_slice(&self.inline)).map_err(|e| e.to_string())?;
        self.file = Some(file);
        self.inline = Vec::new();
        Ok(())
    }

    pub fn extend(&mut self, samples: &[i16]) -> Result<(), String> {
        let end = self.len.checked_add(samples.len()).ok_or("PCM length overflow")?;
        if end > INLINE && self.file.is_none() {
            self.spill()?;
        }
        if let Some(file) = &mut self.file {
            file.write_all(bytemuck::cast_slice(samples)).map_err(|e| format!("PCM write: {e}"))?;
        } else {
            self.inline.try_reserve(samples.len()).map_err(|e| e.to_string())?;
            self.inline.extend_from_slice(samples);
        }
        if self.first_nonzero.is_none() {
            self.first_nonzero = samples.iter().position(|&s| s != 0).map(|i| self.len + i);
        }
        self.len = end;
        Ok(())
    }

    pub fn resize(&mut self, len: usize) -> Result<(), String> {
        if len > self.len {
            const ZERO: [i16; 8192] = [0; 8192];
            while self.len < len {
                self.extend(&ZERO[..(len - self.len).min(ZERO.len())])?;
            }
        } else if len < self.len {
            if let Some(file) = &mut self.file {
                let bytes = len as u64 * 2;
                file.seek(SeekFrom::Start(bytes)).map_err(|e| e.to_string())?;
                file.get_ref().set_len(bytes).map_err(|e| e.to_string())?;
            } else {
                self.inline.truncate(len);
            }
            self.len = len;
            self.first_nonzero = self.first_nonzero.filter(|&i| i < len);
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.resize(0)
    }

    pub fn finish(mut self) -> Result<Pcm, String> {
        let Some(file) = self.file else {
            self.inline.shrink_to_fit();
            return Ok(self.inline.into());
        };
        let mut file = file.into_inner().map_err(|e| format!("PCM flush: {e}"))?;
        if self.len <= INLINE {
            let mut samples = vec![0; self.len];
            file.rewind().and_then(|()| file.read_exact(bytemuck::cast_slice_mut(&mut samples))).map_err(|e| e.to_string())?;
            return Ok(samples.into());
        }
        let storage = Arc::new(Storage {
            file: Mutex::new(file),
            pages: (0..self.len.div_ceil(PAGE)).map(|_| Slot::default()).collect(),
            order: Mutex::new(VecDeque::with_capacity(PAGES)),
            len: self.len,
            reader: reader()?,
            failed: AtomicBool::new(false),
        });
        // Prime the beginning on the decode thread before publication.
        for index in 0..storage.pages.len().min(2) {
            storage.load(index).map_err(|e| format!("PCM prime: {e}"))?;
        }
        Ok(Pcm { inline: Vec::new(), storage: Some(storage), silent: self.first_nonzero.is_none() })
    }
}

struct Page {
    start: usize,
    data: Vec<i16>,
}

impl Page {
    #[inline]
    fn get(&self, i: usize) -> Option<i16> {
        self.data.get(i.wrapping_sub(self.start)).copied()
    }
}

#[derive(Default)]
struct Slot {
    data: ArcSwapOption<Page>,
    queued: AtomicBool,
}

struct Storage {
    file: Mutex<File>,
    pages: Vec<Slot>,
    order: Mutex<VecDeque<usize>>,
    len: usize,
    reader: &'static Reader,
    failed: AtomicBool,
}

type Request = (Weak<Storage>, usize);
struct Reader {
    queue: Arc<ArrayQueue<Request>>,
    worker: thread::Thread,
}

// A single bounded queue for all recordings. A pending request never keeps
// the backing file or cache alive after the last owner goes away.
fn reader() -> Result<&'static Reader, String> {
    static READER: OnceLock<Result<Reader, String>> = OnceLock::new();
    READER.get_or_init(|| {
        let queue = Arc::new(ArrayQueue::<Request>::new(128));
        let work = queue.clone();
        let handle = thread::Builder::new().name("PCM read-ahead".into()).spawn(move || loop {
            if let Some((weak, index)) = work.pop() {
                if let Some(storage) = weak.upgrade() {
                    if storage.load(index).is_err() {
                        storage.failed.store(true, Ordering::Release);
                    }
                    storage.pages[index].queued.store(false, Ordering::Release);
                }
            } else {
                thread::park();
            }
        }).map_err(|e| e.to_string())?;
        Ok(Reader { queue, worker: handle.thread().clone() })
    }).as_ref().map_err(Clone::clone)
}

impl Storage {
    fn read(&self, range: Range<usize>) -> io::Result<Vec<i16>> {
        let mut data = vec![0; range.len()];
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(range.start as u64 * 2))?;
        file.read_exact(bytemuck::cast_slice_mut(&mut data))?;
        Ok(data)
    }

    fn load(&self, index: usize) -> io::Result<Arc<Page>> {
        let slot = &self.pages[index];
        if let Some(page) = slot.data.load_full() {
            return Ok(page);
        }
        let mut order = self.order.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(page) = slot.data.load_full() {
            return Ok(page);
        }
        let start = index * PAGE;
        let page = Arc::new(Page { start, data: self.read(start..(start + PAGE).min(self.len))? });
        if order.len() == PAGES && let Some(old) = order.pop_front() {
            self.pages[old].data.store(None);
        }
        order.push_back(index);
        slot.data.store(Some(page.clone()));
        Ok(page)
    }

    fn request(self: &Arc<Self>, index: usize) {
        let Some(slot) = self.pages.get(index) else { return };
        if slot.data.load().is_some() || slot.queued.swap(true, Ordering::AcqRel) {
            return;
        }
        if self.reader.queue.push((Arc::downgrade(self), index)).is_ok() {
            self.reader.worker.unpark();
        } else {
            slot.queued.store(false, Ordering::Release);
        }
    }
}

/// Immutable interleaved PCM. Large clips have one shared private backing
/// file and a fixed page budget, regardless of their duration.
pub struct Pcm {
    inline: Vec<i16>,
    storage: Option<Arc<Storage>>,
    silent: bool,
}

impl std::fmt::Debug for Pcm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pcm").field("samples", &self.len()).field("backing_bytes", &self.backing_bytes()).finish()
    }
}

impl From<Vec<i16>> for Pcm {
    fn from(inline: Vec<i16>) -> Self {
        let silent = inline.iter().all(|&s| s == 0);
        Self { inline, storage: None, silent }
    }
}

impl Pcm {
    pub fn len(&self) -> usize {
        self.storage.as_ref().map_or(self.inline.len(), |s| s.len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_silent(&self) -> bool {
        self.silent
    }

    /// Charge the full shared page reservation even before read-ahead.
    pub fn capacity(&self) -> usize {
        self.storage.as_ref().map_or(self.inline.capacity(), |s| s.len.min(PAGE * PAGES))
    }

    pub fn backing_bytes(&self) -> usize {
        self.storage.as_ref().map_or(0, |s| s.len * 2)
    }

    pub fn failed(&self) -> bool {
        self.storage.as_ref().is_some_and(|s| s.failed.load(Ordering::Acquire))
    }

    /// Worker-only sequential reads bypass playback pages, so summarizing a
    /// waveform cannot evict a voice's current audio.
    pub fn try_read(&self, range: Range<usize>) -> io::Result<Cow<'_, [i16]>> {
        if range.start > range.end || range.end > self.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid PCM range"));
        }
        match &self.storage {
            Some(s) => s.read(range).map(Cow::Owned),
            None => Ok(Cow::Borrowed(&self.inline[range])),
        }
    }

    pub fn read(&self, range: Range<usize>) -> Cow<'_, [i16]> {
        let count = range.len();
        self.try_read(range).unwrap_or_else(|_| {
            if let Some(s) = &self.storage {
                s.failed.store(true, Ordering::Release);
            }
            Cow::Owned(vec![0; count.min(self.len())])
        })
    }

    pub fn prefetch(&self, i: usize) {
        if let Some(s) = &self.storage {
            s.request(i / PAGE);
            s.request(i / PAGE + 1);
        }
    }

    /// Scene render worker only. Random seeks may require a cold page.
    pub fn window(&self, i: usize) -> PcmWindow<'_> {
        let page = self.storage.as_ref().and_then(|s| {
            if i >= s.len {
                return None;
            }
            let index = i / PAGE;
            s.request(index + 1);
            s.load(index).inspect_err(|_| s.failed.store(true, Ordering::Release)).ok()
        });
        PcmWindow { inline: &self.inline, page }
    }

    #[inline]
    pub fn sample(&self, i: usize) -> Option<i16> {
        if self.storage.is_none() {
            return self.inline.get(i).copied();
        }
        self.window(i).sample(i)
    }

    /// Build a wider recording's stereo audition on the worker, subject to
    /// the same spill rule as the original channels.
    pub fn stereo(&self, frames: usize, channels: usize) -> Result<Self, String> {
        let mut out = PcmWriter::default();
        let block = (PAGE / channels.max(1)).max(1);
        for start in (0..frames).step_by(block) {
            let samples = self.try_read(start * channels..(start + block).min(frames) * channels).map_err(|e| e.to_string())?;
            out.extend(&blam_tags::audio::downmix_to_stereo(&samples, channels))?;
        }
        out.finish()
    }
}

pub struct PcmWindow<'a> {
    inline: &'a [i16],
    page: Option<Arc<Page>>,
}

impl PcmWindow<'_> {
    #[inline]
    pub fn sample(&self, i: usize) -> Option<i16> {
        match &self.page {
            Some(page) => page.get(i),
            None => self.inline.get(i).copied(),
        }
    }
}

/// A device reader pins the current page, the interpolation neighbor and
/// the loop head. No read, allocation of PCM or file lock on a cache miss.
pub struct PcmCursor {
    pcm: Arc<Pcm>,
    current: Option<Arc<Page>>,
    previous: Option<Arc<Page>>,
    head: Option<Arc<Page>>,
    after_head: Option<Arc<Page>>,
}

impl PcmCursor {
    pub fn new(pcm: Arc<Pcm>) -> Self {
        Self { pcm, current: None, previous: None, head: None, after_head: None }
    }

    pub fn failed(&self) -> bool {
        self.pcm.failed()
    }

    pub fn prepare_loop(&mut self, i: usize) {
        let Some(s) = &self.pcm.storage else { return };
        let index = i / PAGE;
        if self.head.as_ref().is_some_and(|page| page.get(i).is_some())
            && (self.after_head.is_some() || index + 1 >= s.pages.len()) {
            return;
        }
        self.pcm.prefetch(i);
        self.head = s.pages.get(index).and_then(|slot| slot.data.load_full());
        self.after_head = s.pages.get(index + 1).and_then(|slot| slot.data.load_full());
    }

    #[inline]
    pub fn sample(&mut self, i: usize) -> Option<i16> {
        let Some(s) = &self.pcm.storage else { return self.pcm.inline.get(i).copied() };
        if let Some(sample) = self.current.as_ref().and_then(|p| p.get(i)) {
            return Some(sample);
        }
        if let Some(sample) = self.previous.as_ref().and_then(|p| p.get(i)) {
            return Some(sample);
        }
        let index = i / PAGE;
        let page = self.head.as_ref().filter(|p| p.get(i).is_some()).cloned()
            .or_else(|| self.after_head.as_ref().filter(|p| p.get(i).is_some()).cloned())
            .or_else(|| s.pages.get(index)?.data.load_full());
        let Some(page) = page else {
            self.pcm.prefetch(i);
            return None;
        };
        s.request(index + 1);
        s.request(index + 2);
        let sample = page.get(i);
        self.previous = self.current.replace(page);
        sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recording() -> Pcm {
        let mut writer = PcmWriter::default();
        for n in 0..40 {
            writer.extend(&vec![n; PAGE]).unwrap();
        }
        writer.finish().unwrap()
    }

    #[test]
    fn spill_reset_truncate_and_padding_keep_the_valid_extent() {
        let mut writer = PcmWriter::default();
        writer.extend(&vec![7; INLINE + 1]).unwrap();
        writer.reset().unwrap();
        writer.resize(INLINE + 17).unwrap();
        writer.extend(&[1, 2, 3]).unwrap();
        writer.resize(INLINE + 17).unwrap();
        let pcm = writer.finish().unwrap();
        assert!(pcm.is_silent());
        assert_eq!(pcm.backing_bytes(), 2 * (INLINE + 17));
        assert_eq!(pcm.sample(INLINE + 16), Some(0));
        assert_eq!(pcm.sample(INLINE + 17), None);
        assert!(pcm.try_read(0..pcm.len() + 1).is_err());
    }

    #[test]
    fn cold_callback_never_waits_on_file_and_loop_survives_eviction() {
        let pcm = Arc::new(recording());
        let storage = pcm.storage.as_ref().unwrap();
        let mut cursor = PcmCursor::new(pcm.clone());
        cursor.prepare_loop(PAGE - 1);
        let lock = storage.file.lock().unwrap();
        assert_eq!(cursor.sample(23 * PAGE), None);
        drop(lock);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cursor.sample(23 * PAGE) != Some(23) {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        for n in 0..40 {
            assert_eq!(pcm.sample(n * PAGE), Some(n as i16));
        }
        assert!(storage.pages.iter().filter(|slot| slot.data.load().is_some()).count() <= PAGES);
        assert_eq!(cursor.sample(PAGE - 1), Some(0));
        assert_eq!(cursor.sample(PAGE), Some(1));
        assert_eq!(pcm.capacity(), PAGE * PAGES);
    }

    #[test]
    fn queued_reads_do_not_own_the_recording() {
        let pcm = Arc::new(recording());
        let weak = Arc::downgrade(pcm.storage.as_ref().unwrap());
        let owner = pcm.clone();
        for n in 2..40 {
            pcm.prefetch(n * PAGE);
        }
        drop(pcm);
        assert_eq!(owner.sample(19 * PAGE + 1), Some(19));
        drop(owner);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while weak.strong_count() != 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
    }
}
