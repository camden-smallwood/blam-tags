//! CityHash64 (Google CityHash v1.1, the variant UE uses) and the container
//! id built on it.

// The hash helpers slice at fixed distances from either end of their input,
// for exactly the lengths `cityhash64`'s switch hands each one (see below).
#![allow(clippy::indexing_slicing, reason = "each CityHash helper runs only for the input lengths cityhash64's length switch guarantees it")]

use super::ue_types::FIoContainerId;

/// `FIoContainerId::from_name`: CityHash64 of the lowercased container name
/// encoded as UTF-16LE.
///
/// A thin alias of [`FIoContainerId::from_name`], kept for its callers. It
/// lowered with Unicode `to_lowercase` while every other id in this crate
/// lowers ASCII only, as UE does (`TChar::ToLower` touches `A`-`Z` alone), so
/// a non-ASCII name hashed differently here than anywhere else.
pub fn container_id_from_name(name: &str) -> u64 {
    FIoContainerId::from_name(name).0
}

/// CityHash64 of `s` encoded as UTF-16LE, with no case folding: what UE
/// hashes for an `FPackageObjectIndex` import path and a wide `FName`.
pub(crate) fn utf16_cityhash(s: &str) -> u64 {
    let bytes = s.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
    cityhash64(&bytes)
}

/// CityHash64 of the lowercased string encoded as UTF-16LE: `FPackageId` and
/// `FIoContainerId::FromName`.
///
/// Lowercases ASCII only. UE 5's `TChar::ToLower` folds `A`-`Z` alone, so a
/// non-ASCII letter keeps its case and hashes as written; a Unicode fold here
/// would give a non-ASCII package or container name an id the game never
/// computes.
pub(crate) fn lower_utf16_cityhash(s: &str) -> u64 {
    utf16_cityhash(&s.to_ascii_lowercase())
}

// --- CityHash64 (Google CityHash v1.1, the variant UE uses) ---
//
// The helpers below slice at fixed distances from either end of `s`. Each runs
// only for the lengths `cityhash64`'s switch hands it (0-16, 17-32, 33-64, and
// 65+ bytes), which is the precondition the reference code states for them, so
// no input reaches a slice past the end.

const K0: u64 = 0xc3a5c85c97cb3127;
const K1: u64 = 0xb492b66fbe98f273;
const K2: u64 = 0x9ae16a3b2f90404f;

fn fetch64(p: &[u8]) -> u64 {
    p.first_chunk::<8>().map_or(0, |bytes| u64::from_le_bytes(*bytes))
}
fn fetch32(p: &[u8]) -> u64 {
    p.first_chunk::<4>().map_or(0, |bytes| u64::from(u32::from_le_bytes(*bytes)))
}
fn rotate(val: u64, shift: u32) -> u64 {
    if shift == 0 {
        val
    } else {
        val.rotate_right(shift)
    }
}
fn shift_mix(val: u64) -> u64 {
    val ^ (val >> 47)
}
fn hash_len16_mul(u: u64, v: u64, mul: u64) -> u64 {
    let mut a = (u ^ v).wrapping_mul(mul);
    a ^= a >> 47;
    let mut b = (v ^ a).wrapping_mul(mul);
    b ^= b >> 47;
    b = b.wrapping_mul(mul);
    b
}
fn hash_len16(u: u64, v: u64) -> u64 {
    // Hash128to64 with kMul.
    const KMUL: u64 = 0x9ddfea08eb382d69;
    let mut a = (u ^ v).wrapping_mul(KMUL);
    a ^= a >> 47;
    let mut b = (v ^ a).wrapping_mul(KMUL);
    b ^= b >> 47;
    b = b.wrapping_mul(KMUL);
    b
}

fn hash_len0to16(s: &[u8]) -> u64 {
    let len = s.len();
    if len >= 8 {
        let mul = K2.wrapping_add((len as u64).wrapping_mul(2));
        let a = fetch64(s).wrapping_add(K2);
        let b = fetch64(&s[len - 8..]);
        let c = rotate(b, 37).wrapping_mul(mul).wrapping_add(a);
        let d = rotate(a, 25).wrapping_add(b).wrapping_mul(mul);
        return hash_len16_mul(c, d, mul);
    }
    if len >= 4 {
        let mul = K2.wrapping_add((len as u64).wrapping_mul(2));
        let a = fetch32(s);
        return hash_len16_mul(
            (len as u64).wrapping_add(a << 3),
            fetch32(&s[len - 4..]),
            mul,
        );
    }
    if len > 0 {
        let a = s[0] as u64;
        let b = s[len >> 1] as u64;
        let c = s[len - 1] as u64;
        let y = a.wrapping_add(b << 8);
        let z = (len as u64).wrapping_add(c << 2);
        return shift_mix(y.wrapping_mul(K2) ^ z.wrapping_mul(K0)).wrapping_mul(K2);
    }
    K2
}

fn hash_len17to32(s: &[u8]) -> u64 {
    let len = s.len();
    let mul = K2.wrapping_add((len as u64).wrapping_mul(2));
    let a = fetch64(s).wrapping_mul(K1);
    let b = fetch64(&s[8..]);
    let c = fetch64(&s[len - 8..]).wrapping_mul(mul);
    let d = fetch64(&s[len - 16..]).wrapping_mul(K2);
    hash_len16_mul(
        rotate(a.wrapping_add(b), 43)
            .wrapping_add(rotate(c, 30))
            .wrapping_add(d),
        a.wrapping_add(rotate(b.wrapping_add(K2), 18))
            .wrapping_add(c),
        mul,
    )
}

fn hash_len33to64(s: &[u8]) -> u64 {
    let len = s.len();
    let mul = K2.wrapping_add((len as u64).wrapping_mul(2));
    let mut a = fetch64(s).wrapping_mul(K2);
    let mut b = fetch64(&s[8..]);
    let c = fetch64(&s[len - 24..]);
    let d = fetch64(&s[len - 32..]);
    let e = fetch64(&s[16..]).wrapping_mul(K2);
    let f = fetch64(&s[24..]).wrapping_mul(9);
    let g = fetch64(&s[len - 8..]);
    let h = fetch64(&s[len - 16..]).wrapping_mul(mul);
    let u =
        rotate(a.wrapping_add(g), 43).wrapping_add(rotate(b, 30).wrapping_add(c).wrapping_mul(9));
    let v = ((a.wrapping_add(g)) ^ d).wrapping_add(f).wrapping_add(1);
    let w = (u.wrapping_add(v).wrapping_mul(mul))
        .swap_bytes()
        .wrapping_add(h);
    let x = rotate(e.wrapping_add(f), 42).wrapping_add(c);
    let y = (w.wrapping_add(v).wrapping_mul(mul))
        .swap_bytes()
        .wrapping_add(g)
        .wrapping_mul(mul);
    let z = e.wrapping_add(f).wrapping_add(c);
    a = ((x.wrapping_add(z)).wrapping_mul(mul).wrapping_add(y))
        .swap_bytes()
        .wrapping_add(b);
    b = shift_mix(
        (z.wrapping_add(a).wrapping_mul(mul))
            .wrapping_add(d)
            .wrapping_add(h),
    )
    .wrapping_mul(mul);
    b.wrapping_add(x)
}

fn weak_hash_len32_with_seeds(s: &[u8], a: u64, b: u64) -> (u64, u64) {
    weak_hash(
        fetch64(s),
        fetch64(&s[8..]),
        fetch64(&s[16..]),
        fetch64(&s[24..]),
        a,
        b,
    )
}
fn weak_hash(w: u64, x: u64, y: u64, z: u64, mut a: u64, mut b: u64) -> (u64, u64) {
    a = a.wrapping_add(w);
    b = rotate(b.wrapping_add(a).wrapping_add(z), 21);
    let c = a;
    a = a.wrapping_add(x);
    a = a.wrapping_add(y);
    b = b.wrapping_add(rotate(a, 44));
    (a.wrapping_add(z), b.wrapping_add(c))
}

pub fn cityhash64(s: &[u8]) -> u64 {
    let len = s.len();
    if len <= 32 {
        if len <= 16 {
            return hash_len0to16(s);
        }
        return hash_len17to32(s);
    }
    if len <= 64 {
        return hash_len33to64(s);
    }

    let mut x = fetch64(&s[len - 40..]);
    let mut y = fetch64(&s[len - 16..]).wrapping_add(fetch64(&s[len - 56..]));
    let mut z = hash_len16(
        fetch64(&s[len - 48..]).wrapping_add(len as u64),
        fetch64(&s[len - 24..]),
    );
    let mut v = weak_hash_len32_with_seeds(&s[len - 64..], len as u64, z);
    let mut w = weak_hash_len32_with_seeds(&s[len - 32..], y.wrapping_add(K1), x);
    x = x.wrapping_mul(K1).wrapping_add(fetch64(s));

    let mut off = 0usize;
    let mut remaining = (len - 1) & !63;
    loop {
        x = rotate(
            x.wrapping_add(y)
                .wrapping_add(v.0)
                .wrapping_add(fetch64(&s[off + 8..])),
            37,
        )
        .wrapping_mul(K1);
        y = rotate(
            y.wrapping_add(v.1).wrapping_add(fetch64(&s[off + 48..])),
            42,
        )
        .wrapping_mul(K1);
        x ^= w.1;
        y = y.wrapping_add(v.0).wrapping_add(fetch64(&s[off + 40..]));
        z = rotate(z.wrapping_add(w.0), 33).wrapping_mul(K1);
        v = weak_hash_len32_with_seeds(&s[off..], v.1.wrapping_mul(K1), x.wrapping_add(w.0));
        w = weak_hash_len32_with_seeds(
            &s[off + 32..],
            z.wrapping_add(w.1),
            y.wrapping_add(fetch64(&s[off + 16..])),
        );
        std::mem::swap(&mut z, &mut x);
        off += 64;
        remaining -= 64;
        if remaining == 0 {
            break;
        }
    }
    hash_len16(
        hash_len16(v.0, w.0)
            .wrapping_add(shift_mix(y).wrapping_mul(K1))
            .wrapping_add(z),
        hash_len16(v.1, w.1).wrapping_add(x),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iostore::package::ue_types::FPackageId;

    #[test]
    fn cityhash_matches_real_container_id() {
        // Ground truth: pakchunk0-WinGDK's TOC header container_id.
        assert_eq!(
            container_id_from_name("pakchunk0-WinGDK"),
            0xfbb7216c3fc8ce45
        );
    }

    /// Container ids, package ids and export hashes are one hash, lowering
    /// ASCII only as UE's `TChar::ToLower` does, so a non-ASCII name gives the
    /// same id whichever of them computes it.
    #[test]
    fn every_name_hash_lowers_ascii_only_and_agrees() {
        use crate::iostore::package::imports::public_export_hash;
        use crate::iostore::package::ue_types::FIoContainerId;
        let name = "/Game/Tags/Caf\u{c9}/Thing-weapon";
        let id = FPackageId::from_name(name).0;
        assert_eq!(container_id_from_name(name), id);
        assert_eq!(FIoContainerId::from_name(name).0, id);
        assert_eq!(public_export_hash(name), id);
        // ASCII folds; `É` does not become `é`.
        assert_eq!(id, FPackageId::from_name("/GAME/TAGS/Caf\u{c9}/THING-WEAPON").0);
        assert_ne!(id, FPackageId::from_name("/Game/Tags/Caf\u{e9}/Thing-weapon").0);
    }

    #[test]
    fn public_export_hash_is_cityhash_of_name() {
        // A tag export's public_export_hash = CityHash64(lowercased UTF-16 of
        // the object name). Validated against real tag export hashes read from
        // pak0. The names hash 24 bytes (the 17..32-byte CityHash path) and 40
        // and 44 bytes (the 33..64-byte path); the >64-byte path is pinned by
        // the script-import test below. If these hold, tag reference
        // resolution ids are fully computable from names.
        assert_eq!(container_id_from_name("jackal-model"), 0x9595babddd1ed22f); // 24 B
        assert_eq!(
            container_id_from_name("plasma_pistol-weapon"),
            0x368e3d0b13dcbb23
        ); // 40 B
        assert_eq!(
            container_id_from_name("default-sound_combiner"),
            0xb7a53f4d676890ac
        ); // 44 B
    }

    /// CityHash64 against the reference implementation's own vectors
    /// (google/cityhash `src/city-test.cc`, `testdata[i][0]` =
    /// `CityHash64(data + i * i, i)`), over the input that file's `setup()`
    /// generates. Rows 0 to 16 cover every length of the 0..16-byte path,
    /// which no tag name or package path reaches; one row each pins the
    /// longer paths too.
    #[test]
    fn cityhash64_matches_the_reference_vectors_at_every_short_length() {
        const K0: u64 = 0xc3a5c85c97cb3127;
        let (mut a, mut b) = (9u64, 777u64);
        let data: Vec<u8> = (0..80 * 80 + 80u64)
            .map(|i| {
                a = a.wrapping_add(b);
                b = b.wrapping_add(a);
                a = (a ^ (a >> 41)).wrapping_mul(K0);
                b = (b ^ (b >> 41)).wrapping_mul(K0).wrapping_add(i);
                (b >> 37) as u8
            })
            .collect();
        let expected: [(usize, u64); 20] = [
            (0, 0x9ae16a3b2f90404f),
            (1, 0x541150e87f415e96),
            (2, 0x0f3786a4b25827c1),
            (3, 0xef923a7a1af78eab),
            (4, 0x11df592596f41d88),
            (5, 0x831f448bdc5600b3),
            (6, 0x3eca803e70304894),
            (7, 0x1b5a063fb4c7f9f1),
            (8, 0xa0f10149a0e538d6),
            (9, 0xfb8d9c70660b910b),
            (10, 0x236827beae282a46),
            (11, 0xc385e435136ecf7c),
            (12, 0xe3f6828b6017086d),
            (13, 0x851fff285561dca0),
            (14, 0x61152a63595a96d9),
            (15, 0x44473e03be306c88),
            (16, 0x03ead5f21d344056),
            (20, 0x4182832b52d63735),
            (40, 0x4ec0b54cf1566aff),
            (80, 0x58d943503bb6748f),
        ];
        for (len, want) in expected {
            let start = len * len;
            assert_eq!(cityhash64(&data[start..start + len]), want, "{len} bytes");
        }
    }

    /// Script-import class ids are CityHash64 of the lowercased UTF-16 object
    /// path with `.` and `:` as `/`, masked to 62 bits. The expected values are
    /// the cooker's own, read from Campaign Evolved's global container and
    /// recorded in `tests/fixtures/ce/classes.tsv`, and the paths are long
    /// enough to reach CityHash's >64-byte path, which no tag name does.
    #[test]
    fn script_import_hashes_match_the_cookers_class_ids() {
        use crate::iostore::package::ue_types::FPackageObjectIndex;
        for (path, expected) in [
            ("/Script/UMG.Border", 763687228353401242u64), // 36 B
            ("/Script/UMG.WidgetBlueprintGeneratedClass", 4288014842187488114), // 82 B
            ("/Script/BlamSynchronization.BlamStyleTagDataAsset", 2031580248105896752), // 98 B
            (
                "/Script/BlamSynchronization.BlamMeshSynchronizationComponent",
                1315917789421624909,
            ), // 120 B
        ] {
            assert_eq!(
                FPackageObjectIndex::create_script_import(path).raw_index(),
                expected,
                "{path}"
            );
        }
    }
}
