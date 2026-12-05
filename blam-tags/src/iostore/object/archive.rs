//! The cursor an export's bytes pass through, in either direction, and the
//! context it resolves references against.
//!
//! [`Ar`] is the seam: a layout is described once, against a trait that either
//! reads into a value or writes out of it, which is how UE's own
//! `FArchive& operator<<` works. The alternative — a `read_x` and a `write_x`
//! per layout — is two descriptions of one fact, and they drift.
//!
//! Values are passed as `&mut`: on load the callee fills them in, on save it
//! reads them out. A body that only *writes* takes [`Put`] instead, which
//! borrows or copies each value in, so it never clones a name, string or
//! payload just to lend it out as `&mut`.

use anyhow::{bail, Context, Result};
use std::sync::OnceLock;

use super::usmap::UsmapProperty;
use crate::io::Endian;
use crate::io::slice::{self, OutOfBounds};
use super::value::{FName, FStr};

/// A bidirectional byte archive.
///
/// Implemented by [`Reader`] (loading) and `Writer` (saving). Every method
/// takes the value by `&mut` so one body serves both directions. There is
/// deliberately no `is_loading`: nothing yet needs to branch on direction, and
/// the note below records what would justify adding one.
pub trait Ar {
    fn u8(&mut self, v: &mut u8) -> Result<()>;
    fn u16(&mut self, v: &mut u16) -> Result<()>;
    fn i32(&mut self, v: &mut i32) -> Result<()>;
    fn u32(&mut self, v: &mut u32) -> Result<()>;
    fn u64(&mut self, v: &mut u64) -> Result<()>;
    fn f32(&mut self, v: &mut f32) -> Result<()>;
    fn f64(&mut self, v: &mut f64) -> Result<()>;
    /// An `FName` as the file stores it: name-map index then instance number.
    ///
    /// Note the writer needs no name map. The index travels with the value
    /// (see [`FName`]), which is the whole reason that type keeps the pair
    /// rather than the display string.
    fn fname(&mut self, v: &mut FName) -> Result<()>;
    /// An `FString`: a length then the characters, negative meaning UTF-16.
    fn fstring(&mut self, v: &mut FStr) -> Result<()>;
    /// Exactly `n` bytes, uninterpreted.
    fn raw(&mut self, v: &mut Vec<u8>, n: usize) -> Result<()>;
    /// Exactly `n` bytes from a borrowed slice: what a writer wants, since
    /// [`Self::raw`]'s `&mut Vec` made every payload write (mips, Nanite root
    /// data, shader bytecode, physics) clone the whole payload first. A
    /// reader consumes `n` bytes and refuses them unless they are `v`.
    fn put_bytes(&mut self, v: &[u8], n: usize) -> Result<()>;

    /// How to find a struct layout that is in no `.usmap`.
    ///
    /// A `UUserDefinedStruct` used as a property type has no schema under any
    /// name; its layout comes back out of the package that defines it. The
    /// reader has always had this — the writer needs it for the same reason,
    /// because regenerating a nested block's header needs the nested schema.
    /// `None` is the honest default for an archive with no package context.
    fn resolver(&self) -> Option<&dyn PackageResolver> {
        None
    }
}

/// The writing half of [`Ar`] on its own: values go in by value or by
/// reference, so a body that only writes never copies a field (a whole name,
/// string or payload) just to satisfy [`Ar`]'s `&mut`.
///
/// Implemented by `Writer` only. A body that only writes takes `impl Put`;
/// [`Ar`] stays for the symmetric layouts where one body serves both
/// directions, and is a supertrait so a writer can still hand itself to one.
/// Raw bytes go through [`Ar::put_bytes`], which already borrows. The scalars
/// cannot fail; they return a `Result` like every other write so a sequence of
/// them reads the same.
pub trait Put: Ar {
    fn put_u8(&mut self, v: u8) -> Result<()>;
    fn put_u16(&mut self, v: u16) -> Result<()>;
    fn put_i32(&mut self, v: i32) -> Result<()>;
    fn put_u32(&mut self, v: u32) -> Result<()>;
    fn put_u64(&mut self, v: u64) -> Result<()>;
    fn put_f32(&mut self, v: f32) -> Result<()>;
    fn put_f64(&mut self, v: f64) -> Result<()>;
    /// An `FName` as its name-map index and instance number (see [`Ar::fname`]).
    fn put_fname(&mut self, v: &FName) -> Result<()>;
    /// An `FString` in the encoding it was read with (see [`Ar::fstring`]).
    fn put_fstring(&mut self, v: &FStr) -> Result<()>;
}

// An `is_loading` / `pos` pair belongs on this trait the moment a *single* body
// serves both directions and has to size a container from a count that is read
// on load and derived on save. Nothing does yet — `write_value` is still a
// mirror of `read_value` rather than one shared description — so they are left
// out rather than added speculatively.

/// Little-endian byte-cursor over an export's serial data.
pub struct Reader<'a> {
    pub(super) b: &'a [u8],
    pub(super) o: usize,
    pub(super) names: &'a [String],
    /// The `FField` chain this export defined, if it is `UStruct`-derived.
    ///
    /// `UUserDefinedStruct` writes a default instance of *itself* after its
    /// `UStruct` body, so the schema its property block indexes by is not in
    /// the `.usmap` at all — it is the chain that was just parsed a few bytes
    /// earlier. Stashing it here is what lets a later class in the same chain
    /// walk that block.
    pub(super) struct_fields: Option<Vec<UsmapProperty>>,
    /// Resolves references out of this package (see [`ExportContext`]).
    pub(super) resolver: Option<&'a dyn PackageResolver>,
}

impl<'a> Reader<'a> {
    pub(super) fn new(b: &'a [u8], names: &'a [String]) -> Self {
        Reader { b, o: 0, names, struct_fields: None, resolver: None }
    }
    pub(super) fn with_ctx(b: &'a [u8], names: &'a [String], ctx: &ExportContext<'a>) -> Self {
        Reader { resolver: ctx.resolver, ..Reader::new(b, names) }
    }
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = slice::bytes(self.b, self.o, n)
            .ok()
            .with_context(|| format!("unversioned read past end (+{n} @ {})", self.o))?;
        self.o += n;
        Ok(s)
    }
    /// The next `N` bytes, as an array.
    pub(super) fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.scalar(N, |b, o, _| slice::bytes_at(b, o))
    }
    /// The `size`-byte little-endian scalar at the position, read by `read`.
    #[inline]
    fn scalar<T>(&mut self, size: usize, read: fn(&[u8], usize, Endian) -> Result<T, OutOfBounds>) -> Result<T> {
        let value = read(self.b, self.o, Endian::Le)
            .ok()
            .with_context(|| format!("unversioned read past end (+{size} @ {})", self.o))?;
        self.o += size;
        Ok(value)
    }
    pub(super) fn u8(&mut self) -> Result<u8> {
        self.scalar(1, |b, o, _| slice::u8_at(b, o))
    }
    pub(super) fn u16(&mut self) -> Result<u16> {
        self.scalar(2, slice::u16_at)
    }
    pub(super) fn i32(&mut self) -> Result<i32> {
        self.scalar(4, slice::i32_at)
    }
    pub(super) fn u32(&mut self) -> Result<u32> {
        self.scalar(4, slice::u32_at)
    }
    pub(super) fn u64(&mut self) -> Result<u64> {
        self.scalar(8, slice::u64_at)
    }
    pub(super) fn f32(&mut self) -> Result<f32> {
        self.scalar(4, slice::f32_at)
    }
    pub(super) fn f64(&mut self) -> Result<f64> {
        self.scalar(8, |b, o, e| slice::u64_at(b, o, e).map(f64::from_bits))
    }
    /// An `FName` with its identity intact: the `i32` name-map index and `i32`
    /// instance number, plus the text they resolve to. Use this wherever the
    /// value is kept; [`Reader::name`] is for callers that only compare or
    /// print it.
    pub(super) fn fname(&mut self) -> Result<FName> {
        let at = self.o;
        let idx = self.i32()?;
        let number = self.i32()?;
        let base = usize::try_from(idx)
            .ok()
            .and_then(|i| self.names.get(i))
            .with_context(|| format!("FName index {idx} out of range (@ {at})"))?;
        let text = if number > 0 { format!("{base}_{}", number - 1) } else { base.clone() };
        Ok(FName::new(idx as u32, number as u32, text))
    }

    /// An `FName` flattened to its display string. A non-zero number appends
    /// `_{number-1}`, per UE convention — which is lossy, hence [`Reader::fname`]
    /// for anything that is stored rather than merely inspected.
    pub(super) fn name(&mut self) -> Result<String> {
        let idx = self.i32()?;
        let number = self.i32()?;
        let base = usize::try_from(idx)
            .ok()
            .and_then(|i| self.names.get(i))
            .with_context(|| format!("FName index {idx} out of range (@ {})", self.o - 8))?;
        Ok(if number > 0 {
            format!("{base}_{}", number - 1)
        } else {
            base.clone()
        })
    }
    /// `FString`: `i32 len`; positive = UTF-8 (NUL-terminated), negative =
    /// UTF-16 (len is negated char count).
    /// The sign of the length is the encoding, and it is kept — see [`FStr`].
    pub(super) fn fstring(&mut self) -> Result<FStr> {
        let n = self.i32()?;
        if n == 0 {
            return Ok(FStr::default());
        }
        if n > 0 {
            let bytes = self.take(n as usize)?;
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            // A positive length means a terminator was written, which is what
            // distinguishes an empty string here from one stored as length 0.
            let text = &bytes[..end];
            let mut s = FStr::with_terminator(String::from_utf8_lossy(text).into_owned(), false, true);
            // Non-ASCII narrow bytes are ANSI to UE, not UTF-8: kept as read,
            // so they neither change under a lossy decoding nor go back out
            // as UTF-16 because the decoded text is not ASCII.
            if !text.is_ascii() {
                s.keep_raw_text(text.to_vec());
            }
            // Anything past the terminator. UE stops reading at the NUL, so this
            // never changes the text — but the bytes are in the field and a
            // writer that dropped them would shorten it.
            s.trailing = bytes.get(end + 1..).unwrap_or(&[]).to_vec();
            s.unterminated = end == bytes.len();
            Ok(s)
        } else {
            let chars = n.checked_neg().with_context(|| format!("FString length {n} (@ {})", self.o - 4))? as usize;
            let bytes = self.take(chars * 2)?;
            let units: Vec<u16> =
                bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let end = units.iter().position(|&c| c == 0).unwrap_or(units.len());
            let mut s = FStr::with_terminator(String::from_utf16_lossy(&units[..end]), true, true);
            if String::from_utf16(&units[..end]).is_err() {
                s.keep_raw_text(bytes[..end * 2].to_vec());
            }
            s.trailing = bytes.get((end + 1) * 2..).unwrap_or(&[]).to_vec();
            s.unterminated = end == units.len();
            Ok(s)
        }
    }
}

/// Whether to narrate *why* a class's native tail stopped (`BLAM_TAIL_WHY`).
///
/// Read once. It used to be probed from the environment on per-element paths,
/// which is a syscall inside a decode loop.
pub(super) fn tail_why() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BLAM_TAIL_WHY").is_ok())
}

/// Whether to narrate the walk to stderr (`BLAM_UNVERSIONED_TRACE=1`).
///
/// A desync in this reader is silent by construction — misread bytes still
/// decode as plausible values, and the failure only surfaces much later as an
/// implausible array count. The only reliable way to diagnose one is to watch
/// each property's byte range against the raw export, so that view is built in
/// rather than reconstructed by hand each time.
pub(super) fn trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BLAM_UNVERSIONED_TRACE").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Resolves the struct references a cooked export makes to things outside
/// itself.
///
/// Two kinds of reference need this. `UDataTable::RowStruct` is an
/// `FPackageIndex` naming the struct its rows are laid out by, and every
/// `FStructProperty` in a recovered `FField` chain stores only an
/// `FPackageIndex` for its type. Either may point at a native struct (a script
/// import, so the `.usmap` has it) or at a `UUserDefinedStruct` cooked into
/// another package entirely — and only the caller holds the import map and the
/// other containers.
///
/// Splitting it in two is what lets the two halves compose: [`struct_name`]
/// depends on the package currently being read, [`struct_layout`] does not, so
/// a struct that nests another user-defined struct resolves by recursion
/// instead of needing a schema table threaded through the reader.
///
/// [`struct_name`]: PackageResolver::struct_name
/// [`struct_layout`]: PackageResolver::struct_layout
pub trait PackageResolver {
    /// The name of the struct an `FPackageIndex` from *this* package points
    /// at. Native structs should come back under their `.usmap` name; anything
    /// else under a name `struct_layout` can find it by.
    fn struct_name(&self, package_index: i32) -> Option<String>;

    /// The property layout of a struct that is not in the `.usmap`, by the
    /// name [`struct_name`](PackageResolver::struct_name) returned. Called only
    /// after a `.usmap` lookup misses.
    fn struct_layout(&self, _name: &str) -> Option<Vec<UsmapProperty>> {
        None
    }

    /// Why [`struct_layout`](PackageResolver::struct_layout) found nothing for
    /// `name`, when the resolver knows: a decode that then misses the struct
    /// adds this to its error, so the cause is not lost.
    fn struct_layout_failure(&self, _name: &str) -> Option<String> {
        None
    }
}

/// Package-level context an export's native tail needs but its own bytes
/// cannot supply.
#[derive(Default, Clone, Copy)]
pub struct ExportContext<'a> {
    /// The package's bulk-data map as `(serial_offset, serial_size)`, so tails
    /// with an inline bulk payload can find it.
    pub bulk_data: &'a [(i64, i64)],
    /// Resolves references out of this package. Without one, `UDataTable` rows
    /// and struct-typed user-defined fields are reported as unmodeled tails
    /// rather than guessed at.
    pub resolver: Option<&'a dyn PackageResolver>,
}

impl<'a> ExportContext<'a> {
    /// Context carrying only a bulk-data map — enough for every class whose
    /// tail is self-describing.
    pub fn new(bulk_data: &'a [(i64, i64)]) -> Self {
        ExportContext { bulk_data, resolver: None }
    }
}

/// The saving half of [`Ar`]: appends to a byte buffer.
///
/// Deliberately has no name map. An `FName` carries its own index, so a block
/// can be re-emitted without interning anything; a writer that *introduces* new
/// names is a package-level concern (growing `FNameMap`), not an export-level
/// one.
pub(super) struct Writer<'a> {
    pub(super) b: Vec<u8>,
    pub(super) resolver: Option<&'a dyn PackageResolver>,
}

impl<'a> Writer<'a> {
    pub(super) fn new() -> Self {
        Writer { b: Vec::new(), resolver: None }
    }

    /// A writer that can resolve struct layouts the `.usmap` does not carry.
    pub(super) fn with_resolver(resolver: Option<&'a dyn PackageResolver>) -> Self {
        Writer { b: Vec::new(), resolver }
    }
    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.b
    }
}

impl Put for Writer<'_> {
    fn put_u8(&mut self, v: u8) -> Result<()> {
        self.b.push(v);
        Ok(())
    }
    fn put_u16(&mut self, v: u16) -> Result<()> {
        self.b.extend_from_slice(&v.to_le_bytes());
        Ok(())
    }
    fn put_i32(&mut self, v: i32) -> Result<()> {
        self.b.extend_from_slice(&v.to_le_bytes());
        Ok(())
    }
    fn put_u32(&mut self, v: u32) -> Result<()> {
        self.b.extend_from_slice(&v.to_le_bytes());
        Ok(())
    }
    fn put_u64(&mut self, v: u64) -> Result<()> {
        self.b.extend_from_slice(&v.to_le_bytes());
        Ok(())
    }
    fn put_f32(&mut self, v: f32) -> Result<()> {
        self.b.extend_from_slice(&v.to_le_bytes());
        Ok(())
    }
    fn put_f64(&mut self, v: f64) -> Result<()> {
        self.b.extend_from_slice(&v.to_le_bytes());
        Ok(())
    }
    fn put_fname(&mut self, v: &FName) -> Result<()> {
        self.b.extend_from_slice(&v.index.to_le_bytes());
        self.b.extend_from_slice(&v.number.to_le_bytes());
        Ok(())
    }
    fn put_fstring(&mut self, v: &FStr) -> Result<()> {
        // Mirrors `FString::operator<<`: empty is a bare zero length; bytes with
        // a NUL, or UTF-16 with a negated character count. Which one is *not*
        // re-derived from the content — it is whatever the file used, so a
        // UTF-16 string of ASCII goes back out as UTF-16.
        // An empty string is *not* automatically a bare zero length: an empty
        // UTF-16 one is a negated count of 1 plus its terminator, six bytes
        // rather than four. Checking emptiness before the encoding dropped that
        // and changed 825 exports across every text-bearing class — caught by
        // a since-removed corpus census (`ce_semantic_roundtrip`) reporting them
        // as value-stable but no longer byte-identical.
        // `trailing` is whatever ran past the terminator in the file. It counts
        // towards the declared length, so it has to be in the length as well as
        // in the payload.
        if v.is_empty() && !v.empty_has_terminator && v.trailing.is_empty() {
            self.b.extend_from_slice(&0i32.to_le_bytes());
        } else if !v.is_wide() {
            // A string read without a terminator goes back out without one,
            // so its declared length does not grow by the NUL.
            let terminator = i32::from(!v.unterminated);
            let extra = v.trailing.len() as i32;
            let text = v.raw_text().unwrap_or(v.as_bytes());
            self.b.extend_from_slice(&(text.len() as i32 + terminator + extra).to_le_bytes());
            self.b.extend_from_slice(text);
            if !v.unterminated {
                self.b.push(0);
            }
            self.b.extend_from_slice(&v.trailing);
        } else {
            let chars: Vec<u16> = match v.raw_text() {
                Some(raw) => raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect(),
                None => v.encode_utf16().collect(),
            };
            if !v.trailing.len().is_multiple_of(2) {
                bail!("a wide string's trailing bytes are not whole code units");
            }
            let terminator = i32::from(!v.unterminated);
            let extra = (v.trailing.len() / 2) as i32;
            self.b.extend_from_slice(&(-(chars.len() as i32 + terminator + extra)).to_le_bytes());
            for c in chars {
                self.b.extend_from_slice(&c.to_le_bytes());
            }
            if !v.unterminated {
                self.b.extend_from_slice(&0u16.to_le_bytes());
            }
            self.b.extend_from_slice(&v.trailing);
        }
        Ok(())
    }
}

impl Ar for Writer<'_> {
    fn resolver(&self) -> Option<&dyn PackageResolver> {
        self.resolver
    }

    fn u8(&mut self, v: &mut u8) -> Result<()> {
        self.put_u8(*v)
    }
    fn u16(&mut self, v: &mut u16) -> Result<()> {
        self.put_u16(*v)
    }
    fn i32(&mut self, v: &mut i32) -> Result<()> {
        self.put_i32(*v)
    }
    fn u32(&mut self, v: &mut u32) -> Result<()> {
        self.put_u32(*v)
    }
    fn u64(&mut self, v: &mut u64) -> Result<()> {
        self.put_u64(*v)
    }
    fn f32(&mut self, v: &mut f32) -> Result<()> {
        self.put_f32(*v)
    }
    fn f64(&mut self, v: &mut f64) -> Result<()> {
        self.put_f64(*v)
    }
    fn fname(&mut self, v: &mut FName) -> Result<()> {
        self.put_fname(v)
    }
    fn fstring(&mut self, v: &mut FStr) -> Result<()> {
        self.put_fstring(v)
    }
    fn raw(&mut self, v: &mut Vec<u8>, n: usize) -> Result<()> {
        self.put_bytes(v, n)
    }
    fn put_bytes(&mut self, v: &[u8], n: usize) -> Result<()> {
        if v.len() != n {
            bail!("writer given {} bytes for a {n}-byte field", v.len());
        }
        self.b.extend_from_slice(v);
        Ok(())
    }
}

impl Ar for Reader<'_> {
    fn resolver(&self) -> Option<&dyn PackageResolver> {
        self.resolver
    }

    fn u8(&mut self, v: &mut u8) -> Result<()> {
        *v = Reader::u8(self)?;
        Ok(())
    }
    fn u16(&mut self, v: &mut u16) -> Result<()> {
        *v = Reader::u16(self)?;
        Ok(())
    }
    fn i32(&mut self, v: &mut i32) -> Result<()> {
        *v = Reader::i32(self)?;
        Ok(())
    }
    fn u32(&mut self, v: &mut u32) -> Result<()> {
        *v = Reader::u32(self)?;
        Ok(())
    }
    fn u64(&mut self, v: &mut u64) -> Result<()> {
        *v = Reader::u64(self)?;
        Ok(())
    }
    fn f32(&mut self, v: &mut f32) -> Result<()> {
        *v = Reader::f32(self)?;
        Ok(())
    }
    fn f64(&mut self, v: &mut f64) -> Result<()> {
        *v = Reader::f64(self)?;
        Ok(())
    }
    fn fname(&mut self, v: &mut FName) -> Result<()> {
        *v = Reader::fname(self)?;
        Ok(())
    }
    fn fstring(&mut self, v: &mut FStr) -> Result<()> {
        *v = Reader::fstring(self)?;
        Ok(())
    }
    fn raw(&mut self, v: &mut Vec<u8>, n: usize) -> Result<()> {
        *v = Reader::take(self, n)?.to_vec();
        Ok(())
    }
    fn put_bytes(&mut self, v: &[u8], n: usize) -> Result<()> {
        let at = self.o;
        let read = Reader::take(self, n)?;
        if read != v {
            bail!("{n} bytes at {at} are not the bytes expected there");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `take` used to compute `self.o + n`, which wraps on a hostile count and
    /// can turn a read-past-end into an in-range slice. Only reachable from a
    /// malformed container, which is exactly what this module now reads.
    /// Every scalar and an `FString`, read in turn from bytes cut at any
    /// length, stop with the past-the-end error at the read the cut falls in.
    #[test]
    fn a_run_of_reads_cut_at_any_length_is_refused() {
        let mut bytes = vec![7u8];
        bytes.extend_from_slice(&0x1234u16.to_le_bytes());
        bytes.extend_from_slice(&(-5i32).to_le_bytes());
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.25f64).to_le_bytes());
        bytes.extend_from_slice(&3i32.to_le_bytes());
        bytes.extend_from_slice(b"ab\0");
        type Run = (u8, u16, i32, u32, u64, f32, f64, String);
        let names: Vec<String> = Vec::new();
        let read = |b: &[u8]| -> Result<Run> {
            let mut r = Reader::new(b, &names);
            Ok((r.u8()?, r.u16()?, r.i32()?, r.u32()?, r.u64()?, r.f32()?, r.f64()?, r.fstring()?.to_string()))
        };
        assert_eq!(read(&bytes).unwrap(), (7, 0x1234, -5, 9, u64::MAX, 1.5, -2.25, "ab".to_owned()));
        for length in 0..bytes.len() {
            let error = read(&bytes[..length]).unwrap_err().to_string();
            assert!(error.starts_with("unversioned read past end"), "cut to {length}: {error}");
        }
    }

    #[test]
    fn a_huge_take_errors_instead_of_wrapping() {
        let bytes = [0u8; 8];
        let mut r = Reader::new(&bytes, &[]);
        r.o = 4;
        assert!(r.take(usize::MAX).is_err(), "an overflowing take must not succeed");
        assert!(r.take(usize::MAX - 3).is_err());
        assert!(r.take(4).is_ok(), "a legitimate read still works");
    }

    /// An FString length of i32::MIN has no negation (UTF-16 lengths are
    /// stored negated).
    #[test]
    fn an_fstring_of_minimum_length_is_an_error() {
        let mut bytes = i32::MIN.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0; 16]);
        assert!(Reader::new(&bytes, &[]).fstring().is_err());
        let mut bytes = (-2i32).to_le_bytes().to_vec();
        bytes.extend_from_slice(&[b'a', 0, 0, 0]);
        assert_eq!(Reader::new(&bytes, &[]).fstring().expect("UTF-16 \"a\"").to_string(), "a");
    }

    #[test]
    fn an_fstring_without_a_terminator_writes_back_the_same_bytes() {
        let mut narrow = 3i32.to_le_bytes().to_vec();
        narrow.extend_from_slice(b"abc");
        let mut wide = (-2i32).to_le_bytes().to_vec();
        wide.extend_from_slice(&[b'h', 0, b'i', 0]);
        for bytes in [narrow, wide] {
            let mut value = Reader::new(&bytes, &[]).fstring().expect("reads");
            assert!(value.unterminated);
            let mut w = Writer::new();
            w.fstring(&mut value).unwrap();
            assert_eq!(w.into_bytes(), bytes);
        }
    }

    /// Every primitive must survive write→read unchanged. This is the floor the
    /// whole write path stands on: if a scalar or a name cannot round-trip,
    /// nothing built above it can either.
    #[test]
    fn primitives_round_trip() {
        let mut w = Writer::new();
        w.u8(&mut 0xA5).unwrap();
        w.u16(&mut 0xBEEF).unwrap();
        w.i32(&mut -123_456).unwrap();
        w.u32(&mut 0xDEAD_BEEF).unwrap();
        w.u64(&mut 0x0123_4567_89AB_CDEF).unwrap();
        w.f32(&mut 0.5).unwrap();
        w.f64(&mut -2.25).unwrap();
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), 1 + 2 + 4 + 4 + 8 + 4 + 8);

        let mut r = Reader::new(&bytes, &[]);
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g) = (0u8, 0u16, 0i32, 0u32, 0u64, 0f32, 0f64);
        Ar::u8(&mut r, &mut a).unwrap();
        Ar::u16(&mut r, &mut b).unwrap();
        Ar::i32(&mut r, &mut c).unwrap();
        Ar::u32(&mut r, &mut d).unwrap();
        Ar::u64(&mut r, &mut e).unwrap();
        Ar::f32(&mut r, &mut f).unwrap();
        Ar::f64(&mut r, &mut g).unwrap();
        assert_eq!(
            (a, b, c, d, e, f, g),
            (0xA5, 0xBEEF, -123_456, 0xDEAD_BEEF, 0x0123_4567_89AB_CDEF, 0.5, -2.25)
        );
        assert_eq!(r.o, bytes.len(), "reader did not consume exactly what was written");
    }

    /// The writer needs no name map: an `FName` carries its own index, so the
    /// bytes come straight back even though the reader resolves them against a
    /// name table the writer never saw.
    #[test]
    fn fname_round_trips_without_a_name_map() {
        let mut w = Writer::new();
        w.fname(&mut FName::new(7, 5, "Rocket_4")).unwrap();
        let bytes = w.into_bytes();
        assert_eq!(bytes, [7, 0, 0, 0, 5, 0, 0, 0]);

        // Resolved against a table where index 7 is "Rocket": number 5 renders
        // as `_4`, and the identity is preserved regardless.
        let names: Vec<String> = (0..8).map(|i| format!("n{i}")).collect();
        let mut names = names;
        names[7] = "Rocket".to_string();
        let mut r = Reader::new(&bytes, &names);
        let mut back = FName::default();
        Ar::fname(&mut r, &mut back).unwrap();
        assert_eq!((back.index, back.number), (7, 5));
        assert_eq!(back.as_str(), "Rocket_4");
    }

    /// ASCII, empty and non-ASCII strings each take a different encoding path.
    #[test]
    fn fstring_round_trips() {
        for s in ["", "SK_Marine_Torso_01", "naïve", "日本語"] {
            let mut w = Writer::new();
            w.fstring(&mut FStr::from(s)).unwrap();
            let bytes = w.into_bytes();
            let mut r = Reader::new(&bytes, &[]);
            let mut back = FStr::default();
            Ar::fstring(&mut r, &mut back).unwrap();
            assert_eq!(back, s, "string did not survive a round trip");
            assert_eq!(r.o, bytes.len(), "wrong length consumed for {s:?}");
        }
    }

    /// Narrow bytes that are not ASCII (Latin-1 here, not valid UTF-8) and a
    /// UTF-16 string with an unpaired surrogate both decode lossily, and both
    /// must still go back out as the bytes that were read, in their own
    /// encoding. Replacing the text drops the kept bytes.
    #[test]
    fn an_undecodable_string_goes_back_out_as_read() {
        let mut narrow = Vec::new();
        narrow.extend_from_slice(&6i32.to_le_bytes());
        narrow.extend_from_slice(b"caf\xe9!\0");
        let mut wide = Vec::new();
        wide.extend_from_slice(&(-3i32).to_le_bytes());
        for unit in [0x0041u16, 0xD800, 0] {
            wide.extend_from_slice(&unit.to_le_bytes());
        }
        for bytes in [narrow, wide] {
            let mut r = Reader::new(&bytes, &[]);
            let mut back = FStr::default();
            Ar::fstring(&mut r, &mut back).unwrap();
            assert!(back.contains('\u{FFFD}'), "the decoding should be lossy");
            let mut w = Writer::new();
            w.fstring(&mut back.clone()).unwrap();
            assert_eq!(w.into_bytes(), bytes, "the string's bytes changed");

            back.set_text("plain");
            let mut w = Writer::new();
            w.fstring(&mut back).unwrap();
            let mut r = Reader::new(&w.b, &[]);
            let mut edited = FStr::default();
            Ar::fstring(&mut r, &mut edited).unwrap();
            assert_eq!(edited.as_str(), "plain");
        }
    }

    /// A UTF-16 string whose content is pure ASCII must go back out as UTF-16.
    ///
    /// This is the case the old `is_ascii()` guess got wrong: same text, half
    /// the bytes, and a round trip that silently rewrites the file. It never
    /// happens in Campaign Evolved — which is why the corpus gate was already
    /// 100% — so only a hand-built case can catch it.
    #[test]
    fn a_wide_string_of_ascii_stays_wide() {
        let mut wide = FStr::new("Rocket", true);
        let mut w = Writer::new();
        w.fstring(&mut wide).unwrap();
        let bytes = w.into_bytes();
        // Negative length = UTF-16: 7 characters including the terminator.
        assert_eq!(&bytes[..4], (-7i32).to_le_bytes());
        assert_eq!(bytes.len(), 4 + 7 * 2);

        let mut r = Reader::new(&bytes, &[]);
        let mut back = FStr::default();
        Ar::fstring(&mut r, &mut back).unwrap();
        assert_eq!(back.as_str(), "Rocket");
        assert!(back.wide, "the encoding was not preserved");
        assert_eq!(r.o, bytes.len());

        // And the narrow form of the same text is genuinely different bytes.
        let mut w2 = Writer::new();
        w2.fstring(&mut FStr::new("Rocket", false)).unwrap();
        assert_ne!(w2.into_bytes(), bytes);
    }

    /// An authored non-ASCII string still gets UTF-16, because
    /// `FString::operator<<` chooses on exactly that condition — so a string
    /// built in code rather than read from a file is encoded the way the engine
    /// would have encoded it.
    #[test]
    fn an_authored_non_ascii_string_becomes_wide() {
        let mut s = FStr::from("naïve");
        assert!(!s.wide, "not read from a file, so no recorded encoding");
        assert!(s.is_wide(), "but it cannot be written as bytes");
        let mut w = Writer::new();
        w.fstring(&mut s).unwrap();
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes, &[]);
        let mut back = FStr::default();
        Ar::fstring(&mut r, &mut back).unwrap();
        assert_eq!(back.as_str(), "naïve");
    }

    /// A writer handed the wrong number of bytes for a fixed-size field is a
    /// caller bug, and must not silently emit a differently-sized record.
    #[test]
    fn raw_length_mismatch_is_an_error() {
        let mut w = Writer::new();
        assert!(w.raw(&mut vec![1, 2, 3], 4).is_err());
        assert!(w.raw(&mut vec![1, 2, 3, 4], 4).is_ok());
    }

    /// A borrowed payload writes the same bytes `raw` did, with the same
    /// length check, and a reader holds it to them.
    #[test]
    fn put_bytes_writes_a_borrowed_payload_with_the_length_check() {
        let payload = [9u8, 8, 7, 6];
        let mut w = Writer::new();
        assert!(w.put_bytes(&payload, 3).is_err());
        w.put_bytes(&payload, 4).unwrap();
        let bytes = w.into_bytes();
        assert_eq!(bytes, payload);
        let names: Vec<String> = Vec::new();
        let mut r = Reader::new(&bytes, &names);
        assert!(r.put_bytes(&[9, 8, 7, 5], 4).is_err(), "a reader refuses other bytes");
        let mut r = Reader::new(&bytes, &names);
        r.put_bytes(&payload, 4).unwrap();
    }
}
