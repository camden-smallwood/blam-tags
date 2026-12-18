//! Decoded texels: an RGBA8 image, made on its first read, and the flat map
//! that holds one.

use std::sync::Arc;

/// One decoded texture, ready to become a GL texture.
#[derive(Debug, Clone)]
pub struct TextureImage {
    /// Shared: every material binding a map holds the one decode, so a
    /// renderer uploads it once.
    /// Decoded when first read ([`Texels`]): a game bitmap that goes to the
    /// GPU as its stored blocks never makes this copy.
    pub rgba: std::sync::Arc<Texels>,
    pub width: usize,
    pub height: usize,
    /// Whether the sampler should repeat rather than clamp, per axis. Halo
    /// authors detail maps to tile many times over a surface, so getting this
    /// wrong smears one texel across the whole model.
    pub repeat_x: bool,
    pub repeat_y: bool,
    /// UV multiplier for this slot, per axis: 329 of the 2,468 Halo 2
    /// parameters that author an x/y scale pair tile the two differently, and
    /// Halo CE's `map u/v scale` and `detail map v scale` are per axis too.
    pub scale: [f32; 2],
}

impl TextureImage {
    /// Whether its pixels fill its size, which is how much GL reads.
    pub fn whole(&self) -> bool {
        // A decode not made yet fills its size by construction
        // ([`Texels::lazy`] makes a failed decode that size too), so asking
        // makes no copy.
        !self.rgba.is_decoded() || rgba_fills(&self.rgba, &[self.width, self.height])
    }
}

/// A decode's RGBA8 texels, made on the first read (H4-WARTHOG: a game
/// bitmap the GPU takes as its stored blocks keeps no capped copy in
/// memory unless a CPU reader asks for its pixels). Reads through `Deref`
/// as the `Vec<u8>` it was before; built eagerly with `From<Vec<u8>>`.
pub struct Texels {
    cell: std::sync::OnceLock<Vec<u8>>,
    decode: Option<Box<dyn Fn() -> Vec<u8> + Send + Sync>>,
    /// The bytes a decode makes, known before it is made.
    declared: usize,
    /// The census counting it ([`TexelCensus::counting`]): the one open on
    /// the thread that made it.
    census: Option<Arc<TexelCensus>>,
}

/// Bytes of decoded texels alive, and declared by the lazy decodes alive
/// (the copy an eager decode would hold), of the [`Texels`] made while it
/// was open on a thread ([`Self::counting`]), for the memory test. Its own,
/// not the process's: tests running alongside make and drop texels of
/// their own, which a process-wide count would mix in.
#[derive(Default)]
pub struct TexelCensus {
    resident: std::sync::atomic::AtomicUsize,
    declared: std::sync::atomic::AtomicUsize,
}

thread_local! {
    /// The census open on this thread.
    static OPEN_CENSUS: std::cell::RefCell<Option<Arc<TexelCensus>>> = const { std::cell::RefCell::new(None) };
}

impl TexelCensus {
    /// Run `f` with a new census open on this thread: every [`Texels`] it
    /// makes here is counted by it for as long as it lives (its decode, on
    /// whichever thread, and its drop included).
    pub fn counting<R>(f: impl FnOnce() -> R) -> (Arc<Self>, R) {
        let census = Arc::new(Self::default());
        let outer = OPEN_CENSUS.with(|open| open.replace(Some(Arc::clone(&census))));
        let result = f();
        OPEN_CENSUS.with(|open| open.replace(outer));
        (census, result)
    }

    /// Decoded texel bytes alive, and the bytes its lazy decodes alive
    /// declare.
    pub fn read(&self) -> (usize, usize) {
        (self.resident.load(std::sync::atomic::Ordering::Relaxed), self.declared.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn open() -> Option<Arc<Self>> {
        OPEN_CENSUS.with(|open| open.borrow().clone())
    }
}

fn census_add(census: Option<&Arc<TexelCensus>>, resident: usize, declared: usize) {
    if let Some(census) = census {
        census.resident.fetch_add(resident, std::sync::atomic::Ordering::Relaxed);
        census.declared.fetch_add(declared, std::sync::atomic::Ordering::Relaxed);
    }
}

fn census_sub(census: Option<&Arc<TexelCensus>>, resident: usize, declared: usize) {
    if let Some(census) = census {
        census.resident.fetch_sub(resident, std::sync::atomic::Ordering::Relaxed);
        census.declared.fetch_sub(declared, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Texels {
    /// Texels `decode` makes when first read: `width × height × 4` bytes. A
    /// decode that comes back short is filled out with zeros, so a reader
    /// indexing the size it was promised never reads past the end.
    pub fn lazy(width: usize, height: usize, decode: impl Fn() -> Vec<u8> + Send + Sync + 'static) -> Self {
        let declared = width.saturating_mul(height).saturating_mul(4);
        let census = TexelCensus::open();
        census_add(census.as_ref(), 0, declared);
        let decode = move || {
            let mut rgba = decode();
            if rgba.len() < declared {
                rgba.resize(declared, 0);
            }
            rgba
        };
        Self { cell: std::sync::OnceLock::new(), decode: Some(Box::new(decode)), declared, census }
    }

    /// Whether the texels are in memory.
    pub fn is_decoded(&self) -> bool {
        self.cell.get().is_some()
    }

    fn get(&self) -> &Vec<u8> {
        self.cell.get_or_init(|| {
            let rgba = self.decode.as_ref().map_or_else(Vec::new, |decode| decode());
            census_add(self.census.as_ref(), rgba.len(), 0);
            rgba
        })
    }
}

impl Default for Texels {
    fn default() -> Self {
        Self::from(Vec::new())
    }
}

impl Texels {
    /// `rgba`, decoded already, shared.
    pub fn shared(rgba: Vec<u8>) -> Arc<Self> {
        Arc::new(Self::from(rgba))
    }
}

impl From<Vec<u8>> for Texels {
    fn from(rgba: Vec<u8>) -> Self {
        let census = TexelCensus::open();
        census_add(census.as_ref(), rgba.len(), 0);
        let cell = std::sync::OnceLock::new();
        let _ = cell.set(rgba);
        Self { cell, decode: None, declared: 0, census }
    }
}

impl Drop for Texels {
    fn drop(&mut self) {
        census_sub(self.census.as_ref(), self.cell.get().map_or(0, Vec::len), self.declared);
    }
}

impl std::ops::Deref for Texels {
    type Target = Vec<u8>;
    fn deref(&self) -> &Vec<u8> {
        self.get()
    }
}

impl std::ops::DerefMut for Texels {
    fn deref_mut(&mut self) -> &mut Vec<u8> {
        self.get();
        self.cell.get_mut().expect("decoded above")
    }
}

impl Clone for Texels {
    /// A copy to change: the texels, decoded.
    fn clone(&self) -> Self {
        Self::from(self.get().clone())
    }
}

impl PartialEq for Texels {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

impl PartialEq<Vec<u8>> for Texels {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.get() == other
    }
}

impl std::fmt::Debug for Texels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.cell.get() {
            Some(rgba) => write!(f, "Texels({} bytes)", rgba.len()),
            None => write!(f, "Texels(not decoded, {} bytes)", self.declared),
        }
    }
}

/// Whether `rgba` holds four bytes for every texel of `dimensions`.
pub fn rgba_fills(rgba: &[u8], dimensions: &[usize]) -> bool {
    let texels = dimensions
        .iter()
        .try_fold(4usize, |bytes, side| bytes.checked_mul(*side));
    texels.is_some_and(|bytes| rgba.len() >= bytes)
}

