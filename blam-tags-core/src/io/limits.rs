//! The bounds every reader of untrusted bytes shares: how much to reserve for
//! a count read from the data, whether a count fits the bytes left, and how
//! deep a recursive reader may go.
//!
//! Each format still picks its own maxima (a cooked Unreal stream, a
//! monolithic cache and a tag layout nest to different depths), but checks
//! them through these, so "is this count plausible?", "is that much left?" and
//! "is this too deep?" have one answer each.

use super::slice::OutOfBounds;
use crate::error::TagReadError;

/// Cap on a speculative `Vec::with_capacity` sized from the data.
///
/// A count is validated before it is *used*, but reserving for it beforehand
/// would let a bogus one allocate gigabytes before the check runs. Reserving a
/// bounded amount and letting the vector grow costs nothing on real data,
/// where counts are small.
pub(crate) const PREALLOC_CAP: usize = 4096;

/// How many elements to reserve for a count read from the data: the count,
/// up to [`PREALLOC_CAP`].
#[inline]
pub fn prealloc(count: usize) -> usize {
    count.min(PREALLOC_CAP)
}

/// A count read from the data, if `count` entries of `stride` bytes fit in the
/// `remaining` bytes: a negative count, or one whose bytes run past what is
/// left, is out of bounds (reported as that many bytes at offset 0 of the
/// remainder).
pub fn count_within(count: i64, stride: usize, remaining: usize) -> Result<usize, OutOfBounds> {
    let out_of_bounds = |size| OutOfBounds { offset: 0, size, length: remaining };
    let Ok(count) = usize::try_from(count) else {
        return Err(out_of_bounds(usize::MAX));
    };
    match count.checked_mul(stride) {
        Some(size) if size <= remaining => Ok(count),
        Some(size) => Err(out_of_bounds(size)),
        None => Err(out_of_bounds(usize::MAX)),
    }
}

/// Fail unless `size` bytes of `chunk` fit in the `remaining` bytes of what
/// encloses it.
///
/// Every count and size of a tag file is checked before anything is allocated
/// for it: a tiny file can claim gigabytes, and an allocation that large ends
/// the process instead of giving an error.
#[inline]
pub(crate) fn check_available(remaining: usize, size: u64, chunk: &'static str) -> Result<(), TagReadError> {
    let available = remaining as u64;
    if size > available {
        return Err(TagReadError::SizeExceedsInput { chunk, size, available });
    }
    Ok(())
}

/// How much deeper a recursive reader may go. Start one with [`Depth::new`]
/// at the top of a walk and pass [`Depth::enter`]'s result to each nested
/// call: a walk may nest `limit` levels below its start, and the next level
/// is refused, so a cyclic or crafted input ends in an error rather than a
/// stack overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Depth {
    left: u32,
    limit: u32,
}

impl Depth {
    /// The top of a walk that may nest `limit` levels deep.
    pub const fn new(limit: u32) -> Self {
        Self { left: limit, limit }
    }

    /// One level deeper into `what`, or [`TooDeep`] past the limit.
    #[inline]
    pub fn enter(self, what: &'static str) -> Result<Self, TooDeep> {
        match self.left.checked_sub(1) {
            Some(left) => Ok(Self { left, ..self }),
            None => Err(TooDeep { what, limit: self.limit }),
        }
    }

    /// How many levels below the top of the walk this is. Only the iostore
    /// block dump reads it (and the tests).
    #[cfg(any(feature = "iostore", test))]
    pub fn level(self) -> u32 {
        self.limit - self.left
    }
}

/// A recursive read that went past its [`Depth`] limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TooDeep {
    /// What was nesting.
    pub what: &'static str,
    /// How many levels it may nest.
    pub limit: u32,
}

impl std::fmt::Display for TooDeep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} nested deeper than {}", self.what, self.limit)
    }
}

impl std::error::Error for TooDeep {}

impl From<TooDeep> for TagReadError {
    fn from(error: TooDeep) -> Self {
        TagReadError::NestingTooDeep { limit: error.limit }
    }
}

/// How many deep the chunk walkers follow container chunks. Real caches nest
/// them a few deep; each level costs only a 12-byte header, so without a limit
/// a crafted file nests them until the stack overflows.
pub const MAX_CHUNK_NESTING: u32 = 16;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prealloc_reserves_the_count_up_to_the_cap() {
        assert_eq!(prealloc(7), 7);
        assert_eq!(prealloc(PREALLOC_CAP), PREALLOC_CAP);
        assert_eq!(prealloc(usize::MAX), PREALLOC_CAP);
    }

    #[test]
    fn a_count_fits_only_if_its_bytes_are_left_and_it_is_not_negative() {
        assert_eq!(count_within(3, 4, 12), Ok(3));
        assert_eq!(count_within(0, 4, 0), Ok(0));
        assert_eq!(count_within(4, 4, 12), Err(OutOfBounds { offset: 0, size: 16, length: 12 }));
        assert!(count_within(-1, 4, 12).is_err());
        assert!(count_within(i64::MAX, 8, usize::MAX).is_err());
    }

    #[test]
    fn a_size_is_checked_against_what_is_left() {
        assert!(check_available(12, 12, "tgbl").is_ok());
        assert!(matches!(
            check_available(12, u64::from(u32::MAX) * 40, "tgbl"),
            Err(TagReadError::SizeExceedsInput { chunk: "tgbl", available: 12, .. })
        ));
    }

    #[test]
    fn a_walk_nests_to_its_limit_and_no_further() {
        let mut depth = Depth::new(2);
        depth = depth.enter("probe").expect("level 1");
        depth = depth.enter("probe").expect("level 2");
        assert_eq!(depth.level(), 2);
        assert_eq!(depth.enter("probe"), Err(TooDeep { what: "probe", limit: 2 }));
        assert_eq!(Depth::new(0).enter("probe").unwrap_err().to_string(), "probe nested deeper than 0");
        assert!(matches!(
            TagReadError::from(TooDeep { what: "probe", limit: 16 }),
            TagReadError::NestingTooDeep { limit: 16 }
        ));
    }
}
