//! The bytes of drawn meshes: immutable, shared, and named by a number that
//! is never given twice.
//!
//! A [`GeometryBuffer`] is what one GPU buffer is made from. Several meshes
//! lie in one buffer, so a mesh holds ranges ([`VertexRange`],
//! [`IndexRange`]) and not vectors of its own. A renderer keeps its GPU
//! buffers by [`BufferId`] and never compares or hashes the bytes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Names one [`GeometryBuffer`] for the life of the program. Numbers are
/// never reused, so a cache keyed by one cannot serve the bytes of a buffer
/// that was dropped for those of a later one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(u64);

impl BufferId {
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Immutable bytes. A clone shares them and keeps the id.
#[derive(Clone)]
pub struct GeometryBuffer(Arc<BufferData>);

/// Monitors the lifetime of a buffer ID without keeping any bytes alive.
/// Once the last range is gone the ID can never be requested again.
pub struct BufferLifetime(std::sync::Weak<BufferData>);

impl BufferLifetime {
    pub fn expired(&self) -> bool {
        self.0.strong_count() == 0
    }
}

struct BufferData {
    id: BufferId,
    bytes: Bytes,
}

/// A vector is kept as it came: turning it into an `Arc<[u8]>` would copy it.
enum Bytes {
    Owned(Vec<u8>),
    Shared(Arc<[u8]>),
}

impl GeometryBuffer {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self::with(Bytes::Owned(bytes))
    }

    fn with(bytes: Bytes) -> Self {
        Self(Arc::new(BufferData { id: BufferId::next(), bytes }))
    }

    pub fn id(&self) -> BufferId {
        self.0.id
    }

    pub fn lifetime(&self) -> BufferLifetime {
        BufferLifetime(Arc::downgrade(&self.0))
    }

    pub fn bytes(&self) -> &[u8] {
        match &self.0.bytes {
            Bytes::Owned(bytes) => bytes,
            Bytes::Shared(bytes) => bytes,
        }
    }
}

impl std::fmt::Debug for GeometryBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeometryBuffer").field("id", &self.id().0).field("len", &self.bytes().len()).finish()
    }
}

impl From<Vec<u8>> for GeometryBuffer {
    fn from(bytes: Vec<u8>) -> Self {
        Self::new(bytes)
    }
}

impl From<Arc<[u8]>> for GeometryBuffer {
    fn from(bytes: Arc<[u8]>) -> Self {
        Self::with(Bytes::Shared(bytes))
    }
}

/// Vertices of one mesh inside a buffer. `offset` is a multiple of 4.
#[derive(Clone, Debug)]
pub struct VertexRange {
    pub buffer: GeometryBuffer,
    pub offset: u32,
    pub len: u32,
}

impl VertexRange {
    /// Empty when the range does not lie inside its buffer.
    pub fn bytes(&self) -> &[u8] {
        let start = self.offset as usize;
        self.buffer.bytes().get(start..start.saturating_add(self.len as usize)).unwrap_or_default()
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The whole buffer.
impl From<GeometryBuffer> for VertexRange {
    fn from(buffer: GeometryBuffer) -> Self {
        let len = u32::try_from(buffer.bytes().len()).unwrap_or(u32::MAX);
        Self { buffer, offset: 0, len }
    }
}

impl From<Vec<u8>> for VertexRange {
    fn from(bytes: Vec<u8>) -> Self {
        GeometryBuffer::from(bytes).into()
    }
}

impl From<Arc<[u8]>> for VertexRange {
    fn from(bytes: Arc<[u8]>) -> Self {
        GeometryBuffer::from(bytes).into()
    }
}

/// Width of a stored index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    U16,
    U32,
}

impl IndexFormat {
    const fn size(self) -> usize {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    /// Index number `at` of `bytes`.
    fn read(self, bytes: &[u8], at: usize) -> Option<u32> {
        let start = at.checked_mul(self.size())?;
        match self {
            Self::U16 => {
                let value = bytes.get(start..start.checked_add(2)?)?;
                Some(u32::from(u16::from_le_bytes(value.try_into().ok()?)))
            }
            Self::U32 => {
                let value = bytes.get(start..start.checked_add(4)?)?;
                Some(u32::from_le_bytes(value.try_into().ok()?))
            }
        }
    }
}

/// The value both index formats of a GPU may take as "start a new strip";
/// a 16-bit buffer never holds it.
const RESTART_16: u32 = 0xFFFF;

/// Triangle list. `first` counts indices from the start of the buffer.
#[derive(Clone, Debug)]
pub struct IndexRange {
    pub buffer: GeometryBuffer,
    pub format: IndexFormat,
    pub first: u32,
    pub count: u32,
    /// Halo 2 shader LOD scales, sorted by (part start, part count).
    /// These spans are relative to this mesh's indices.
    pub halo2_part_lod: Option<Arc<[(u32, u32, f32)]>>,
}

impl IndexRange {
    /// `U16` when every value is below 65,535 (0xFFFF stays free), padded to
    /// 4 bytes: GPU copies are whole words.
    pub fn new(indices: &[u32]) -> Self {
        let narrow = indices.iter().all(|index| *index < RESTART_16);
        let format = if narrow { IndexFormat::U16 } else { IndexFormat::U32 };
        let mut bytes = Vec::with_capacity((indices.len() * format.size()).next_multiple_of(4));
        for index in indices {
            match format {
                IndexFormat::U16 => bytes.extend_from_slice(&(*index as u16).to_le_bytes()),
                IndexFormat::U32 => bytes.extend_from_slice(&index.to_le_bytes()),
            }
        }
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        Self {
            buffer: GeometryBuffer::new(bytes),
            format,
            first: 0,
            count: u32::try_from(indices.len()).unwrap_or(u32::MAX),
            halo2_part_lod: None,
        }
    }

    pub fn halo2_part_lod_scale(&self, start: u32, count: u32) -> Option<f32> {
        let parts = self.halo2_part_lod.as_deref()?;
        let at = parts.binary_search_by_key(&(start, count), |&(start, count, _)| (start, count)).ok()?;
        Some(parts[at].2)
    }

    /// `None` past the range or past its buffer.
    pub fn get(&self, at: u32) -> Option<u32> {
        if at >= self.count {
            return None;
        }
        self.format.read(self.buffer.bytes(), self.first as usize + at as usize)
    }

    /// Every index in order; those that lie past the buffer are left out.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        let size = self.format.size();
        let bytes = self.buffer.bytes().get(self.first as usize * size..).unwrap_or_default();
        let count = (bytes.len() / size).min(self.count as usize);
        // `count` is at most a `u32`, and only a `u32` range has an exact size.
        (0..count as u32).map(move |at| self.format.read(bytes, at as usize).unwrap_or(0))
    }

    /// The three vertices of a triangle by number.
    pub fn triangle(&self, triangle: u32) -> Option<[u32; 3]> {
        let first = triangle.checked_mul(3)?;
        Some([self.get(first)?, self.get(first.checked_add(1)?)?, self.get(first.checked_add(2)?)?])
    }

    pub fn triangle_count(&self) -> u32 {
        self.count / 3
    }
}

impl From<&[u32]> for IndexRange {
    fn from(indices: &[u32]) -> Self {
        Self::new(indices)
    }
}

impl From<Vec<u32>> for IndexRange {
    fn from(indices: Vec<u32>) -> Self {
        Self::new(&indices)
    }
}

impl From<Arc<[u32]>> for IndexRange {
    fn from(indices: Arc<[u32]>) -> Self {
        Self::new(&indices)
    }
}

/// Values, not a strip: a 0xFFFF in here is vertex 65,535 and makes the
/// range 32 bits wide.
impl From<Vec<u16>> for IndexRange {
    fn from(indices: Vec<u16>) -> Self {
        Self::new(&indices.into_iter().map(u32::from).collect::<Vec<_>>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clone_keeps_the_id_and_equal_bytes_do_not_share_one() {
        let buffer = GeometryBuffer::new(vec![1, 2, 3, 4]);
        assert_eq!(buffer.clone().id(), buffer.id());
        assert_ne!(GeometryBuffer::new(vec![1, 2, 3, 4]).id(), buffer.id());
        assert_eq!(VertexRange::from(buffer).bytes(), [1, 2, 3, 4]);
    }

    #[test]
    fn a_range_outside_its_buffer_reads_as_empty() {
        let mut range = VertexRange::from(vec![0u8; 8]);
        range.offset = 4;
        assert!(range.bytes().is_empty());
        range.len = 4;
        assert_eq!(range.bytes().len(), 4);
    }

    /// 65,534 is the last vertex a 16-bit buffer may name.
    #[test]
    fn indices_are_16_bits_up_to_65534() {
        let narrow = IndexRange::new(&[0, 1, 65_534]);
        assert_eq!(narrow.format, IndexFormat::U16);
        // Three indices are six bytes, padded to whole words.
        assert_eq!(narrow.buffer.bytes().len(), 8);
        assert_eq!(narrow.iter().collect::<Vec<_>>(), [0, 1, 65_534]);

        let wide = IndexRange::new(&[0, 1, 65_535]);
        assert_eq!(wide.format, IndexFormat::U32);
        assert_eq!(wide.triangle(0), Some([0, 1, 65_535]));
        assert_eq!(IndexRange::from(vec![0u16, 1, 0xFFFF]).triangle(0), Some([0, 1, 65_535]));
    }

    #[test]
    fn a_range_reads_only_its_own_indices() {
        let mut range = IndexRange::new(&[9, 9, 9, 3, 4, 5, 6]);
        range.first = 3;
        range.count = 3;
        assert_eq!(range.iter().len(), 3);
        assert_eq!(range.iter().collect::<Vec<_>>(), [3, 4, 5]);
        assert_eq!(range.triangle(0), Some([3, 4, 5]));
        assert_eq!(range.triangle(1), None);
        assert_eq!(range.get(3), None);
        assert_eq!(range.triangle_count(), 1);
    }
}
