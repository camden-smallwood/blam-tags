# blam-tags performance and duplication review

A tracking list for the 2026-09-25 review of the `blam-tags` library: every
performance problem and duplication family found, with where it is, what it
costs, and how to fix it. Tick an item when its fix lands, and record the
commit and the re-measured number next to it.

**Verified** means the claim was checked against the code, and the cost against
a benchmark or profile where one is given. **Reported** means it came from the
review pass and has not been independently confirmed yet — confirm before
acting on it.

Every fix must keep the byte-exact roundtrip gates green (MCC read → write,
classic CE / H2 decode → encode).

---

## Outcome (2026-09-25 → 2026-09-26)

29 commits, `be3634d` … `69b750b`. Every change was checked against real
tags: byte-exact roundtrips, or digests of an output compared before and
after. Where a corpus could not reach the code, a test or an equivalence
argument stands in, and the commit and the item below say which.

### Speed

| Workload | Before | After |
|---|---|---|
| H3 `TagFile::read(path)`, 15,554 tags | 4.24 s | ~1.1 s |
| H3 write, 15,554 tags | 1.24 s | ~0.5–0.7 s |
| H2 classic read / write, 28,177 tags | 11.7 s / 26.6 s | 3.06 s / 4.05 s |
| CE classic read / write, 11,539 tags | 6.9 s / 3.7 s | 0.58 s / 0.65 s |
| Building every definition's layout (1,492) | 2.27 s | 0.66 s (then cached per process) |
| Field lookup by name | ~116 ns | ~23 ns |
| H2 → Halo 3 conversion: mixed set / per scenario | 870 ms / 847 ms | 301 ms / 116 ms |
| JMS export, 1,614 H3 render models | ~10 s | ~7 s |
| `Bitmap::new`, 3,210 H3 bitmaps | 113 ms | 6.8 ms |
| Colour-plate inflate, H2 / CE | 4.1 s / 5.4 s | 2.8 s / ~2.0 s |
| Render-model import, PRT off, 1,614 models | 13.9 s | 9.58 s |
| Render-model import, PRT on, 300 models | 95.1 s | 84.3 s; 22.2 s with `prt_threads = 0` |
| `cargo test --lib` (dev) / `target/debug` | 14.6 s / 66 GB | ~9 s / ~1 GB |

Measured and turned down: fat LTO (no runtime gain, C2); a cursor over classic
sub-chunks (made writes slower, P14); indexing sub-chunk lookups (~6 ns per
field already, P9).

### Duplication

About 1,000 lines gone, among them: one block-codec walk for 12 bitmap
decoders; one path-descent planner for the shared and mutable walks; one
chunk-header validator and leaf-chunk table; one mesh-index reader; one
tag-name helper; the importers' tag-writing helpers, vector math and
quaternion math; the ASS BSP builders' placements; the converter's mutable
walk and integer accessors; one LCS aligner, CRC, half-float, clamp,
`write_floats`, edge-row read and yaw quaternion. Merges looked at and
declined, with reasons, are marked **Decided against** below.

### Bugs

Found while measuring or merging copies — usually two copies that
disagreed:

- **Fixed:**
  - B1 — JMS triangle indices corrupted after a missing vertex.
  - B3 — JMS material cells matched by suffix, so `active shield` went out
    as `inactive shield` on instantcover.
  - B6 — conversion report order changed every run.
  - B7 — 13 messages with lost line continuations.
  - B9 — ASS sign-extended mesh indices past 32,767.
  - B10 — `field_path_mut` could panic on truncated elements.
  - B11, B12 — BSP and render-model imports not reproducible.
  - B13 — H3 BSP ASS dropped every environment object (2,021 placements).
  - B14 — H3 BSP ASS renamed 109 markers `marker_N`.
- **Open:**
  - B8 — `A4r4g4b4Font` decode panics on every image; needs format research.
  - B2, B4 — reported by the review, not yet confirmed.
  - B5 — four H2 roundtrip mismatches, unexplained; they predate the review
    and are unchanged by it.

### Open

- **Needs Campaign Evolved content** to measure: P13, D1.
- **Needs a decision:** the 56 `#[ignore] scratch_*` diagnostics in
  `convert/mod.rs` (~4k lines). They use private converter internals, so
  moving them to `examples/` would mean making those public.
- **Smaller:**
  - the rest of P15 (weld vertex clone, per-triangle section keys,
    per-surface material lookup);
  - P10's flag/enum allocations;
  - D3's name normalizers and catalog;
  - C4 (mimalloc, unmeasured).

The benchmark harness (`vbench`: read/write, path, lookup, bitmap, export,
import and conversion digests) lived in a session scratch directory and is
not in the repo; each item below says what it measured, so it can be rebuilt
from that.

---

## Baseline

Measured with `scratchpad/vbench` (standalone crate, path dependency, release +
line tables), per file: `fs::read`, then parse, then `write_to_bytes`, then
drop. Warm page cache.

| Corpus | Tags | Read | Write | Drop |
|---|---|---|---|---|
| H3 MCC (`tags/objects/` from H3EK) | 15,554 / 4.2 GB | 0.78 s (`read_from_bytes`) / **4.24 s** (`TagFile::read(path)`) | 1.24 s | 0.29 s |
| H2 MCC classic | 28,177 / 12 GB | 11.7 s, of which **8.1 s** `TagLayout::from_json` | **26.6 s** | 0.88 s |
| CE MCC classic | 11,539 / 1.8 GB | 6.9 s, of which **6.3 s** `TagLayout::from_json` | 3.7 s | 0.05 s |

Top of the read profile (H3): `TagStructData::new_default`, then syscalls,
then malloc/free. Top of the write profile: `_platform_memmove`. Top of the H2
classic write profile: `write_classic_tag` self-time (the inlined CRC).

Re-measure after each fix and add a row to the log at the bottom.

---

## Tier 1 — small, local, measured

- [x] **P1. `TagFile::read(path)` is 5× slower than parsing the same bytes** — Verified
  - Where: `file.rs:261` — `BufReader::with_capacity(64 * 1024, File::open(path)?)`.
  - Why: on a file-backed `BufReader`, every `stream_position()` is an `lseek`
    syscall (~3 per `tgst`/`tgbl`), and the placeholder rewind at
    `data.rs:864` discards the buffer. `__lseek` is 88% of samples.
  - Fix: `Self::read_from_bytes(&std::fs::read(path)?)`. Also drop the
    `BufReader` around the `Cursor` in `read_from_bytes` (a redundant copy),
    and use `seek_relative` for the rewind.
  - Also speeds up: the MCC verify step in `write_atomic`, which goes through
    `Self::read(&temp_path)`.
  - Measured: 4.24 s → expected ≈ 1.3 s (0.78 s parse + 0.5 s `fs::read`).
  - **Done** (uncommitted): `read` is now `read_from_bytes(&fs::read(path)?)`.
    H3 `read(path)` 4.24 s → **1.05 s**, file read included. Still open: the
    parser signatures take `BufReader<R>`, so `read_from_bytes` still copies
    through a `BufReader<Cursor>`; dropping that is a wider signature change.
    `read_dependency_references` keeps its file reader on purpose — it seeks
    past the tag stream without reading it.

- [x] **P2. `EngineOrderBuilder::add_string` is O(n²)** — Verified
  - Where: `schema.rs:1717` — `self.strings.windows(needle.len()).position(..)`.
  - Cost: ≈93% of `TagLayout::from_json` (CE `scenario.json`: 7.3 ms per call).
  - Fix: keep a `HashMap<Box<[u8]>, u32>` of every suffix of every stored
    string (a match must end at a terminator and can't span one, so matches
    are exactly suffixes of stored strings). Insert each string's suffixes in
    blob order with `entry().or_insert` so the lowest offset wins — identical
    to today's first-match scan, so offsets stay byte-exact.
  - **Done** (uncommitted): suffix index, built per terminated piece; a string
    with an embedded NUL falls back to the scan. Every one of the 1,492
    definitions across all 8 games builds identical layout tables before and
    after (hashed Debug dump of every table); building them all went
    2.27 s → **0.66 s**. H2 layout time fell only 8.1 → 6.5 s — the rest of
    H2's JSON cost is P4's re-parsing.

- [x] **P3. Byte- and bit-at-a-time CRC32** — Verified
  - Where: `classic.rs:590` `classic_checksum` (table, byte at a time — the
    dominant self-time of classic writes); `file.rs:~837`
    `reflected_crc32_no_final_xor` (bit at a time — 72 ms on 12.7 MB).
  - Fix: both are `!crc32fast::hash(body)`. `crc32fast` 1.5.0 is already in
    `Cargo.lock` through flate2; make it a direct dependency. Checked
    `zlib.crc32(body) ^ 0xFFFFFFFF == header@40` on 300 real H2 tags: 300/300.
  - Duplication: this also collapses the two CRC implementations into one.
  - **Done** (uncommitted): `classic_checksum` is `!crc32fast::hash(body)`;
    the MCC live-reload checksum calls it, and the bitwise copy and the table
    are gone. `crc32fast` is a direct dependency. Unit tests (`123456789`,
    empty) pass. H2 write 26.6 s → **4.1 s**, CE write 3.7 s → **0.59 s**,
    mismatch counts unchanged.

- [x] **P4. Classic reads rebuild the layout from JSON for every tag** — Verified
  - Where: `blam-tag-shell/src/context.rs:146`, `convert/mod.rs:103`,
    `:1783`, the classic template scan (`convert/mod.rs:3786`), every test that
    reads a classic tag.
  - Cost: 69% of H2 read time, 92% of CE read time.
  - Fix: `#[derive(Clone)]` on `TagLayout`; a layout cache keyed by
    (definition path, engine), since `read_classic_tag_file` mutates the
    layout through `adjust_layout_for_engine`. Inside `from_json`, parse
    `_meta.json` once instead of in `merge_parent_schemas` (444),
    `group_root_struct_size` (636), `template_ancestor_schemas` (651),
    `tmpl_expansion_size` (896, per `tmpl` field) and
    `persist_layout_version` (1328), plus `file.rs:822`.
  - Also: `schema.rs:406` uses `serde_json::from_reader(BufReader)`; use
    `fs::read` + `from_slice` (serde_json documents `from_reader` as slower).
  - **Done** (uncommitted): `from_json_with_meta` keeps a process-wide cache
    of built layouts keyed by canonical path, validated against the size and
    mtime of the definition and its `_meta.json`; a hit is a clone re-stamped
    with a fresh layout guid, since every build gets its own. `TagLayout` and
    `TagLayoutHeader` derive `Clone`. JSON is read with `fs::read` +
    `from_slice`. Every caller benefits unchanged (shell, converter, Python,
    tests). Classic read: H2 9.9 s → **3.8 s** (layouts 6.5 → 0.43 s),
    CE 3.4 s → **0.77 s**. Test: `an_edited_definition_is_not_served_from_the_layout_cache`.
    Not done: an edit to an *ancestor* or template sibling JSON isn't seen by
    a warm cache — only the definition itself and `_meta.json` are checked.

- [x] **P5. Simple-block elements rebuild their default scaffolding one at a time** — Verified
  - Where: `data.rs:1255-1261` calls `TagStructData::new_default` for every
    element of a simple block, walking every field each time.
  - Cost: top CPU symbol of the H3 read profile (~35% of in-memory read time
    on a large BSP, per the review's measurement).
  - Fix: build the default once per block and clone it; precompute a
    per-struct "has container fields" flag and push an empty element directly
    when it is false. Related: `get_struct_expected_children`
    (`layout.rs:146`) re-walks the child struct for every nested struct read —
    cache it per struct on the layout.
  - **Done, partly** (uncommitted): simple blocks build the scaffold once and
    `resize` with clones. A/B, 3 reps of H3 read-only: 2.27 s → **2.21 s**
    (~3%) — the review's "35%" was one BSP, not the corpus. Not done: complex
    elements with an empty `tgst` (`data.rs:~499`) still walk per element
    (~4% of read samples); a per-struct flag on `TagLayout` would fix it, but
    the layout is mutable and the flag could go stale — not worth 3%.
    `get_struct_expected_children` didn't show in the profile; left alone.

- [x] **P6. `write_atomic` serializes the tag stream twice** — Verified
  - Where: `file.rs:494` `write_atomic_bytes` — `write_to_bytes()` and then
    `tag_stream.write(..)` into `main_stream` just for the checksum.
  - Fix: compute the CRC over `bytes[64..64 + 12 + stream_size]` of the
    already-serialized output (after P3); verify with `read_from_bytes(&bytes)`
    instead of re-reading the temp file from disk.
  - **Done** (uncommitted): `write_atomic_bytes` writes header, `tag!` and
    the optional streams once (shared `write_optional_streams` with
    `write_to`) and checksums the `tag!` range in place. Output byte-identical
    to before on 2,223 H3 tags. Wall-clock gain is small — `write_atomic` is
    dominated by `sync_all` and the file I/O. The verify step still re-reads
    the temp file from disk on purpose (it checks what landed), and is fast now
    after P1.

---

## Tier 2 — structural

- [x] **P7. Each chunk level is written to its own buffer, then copied into its parent** — Verified
  - Where: `stream.rs:134-144`, `data.rs:517-521` (tgst), `1284-1297` (tgbl),
    `1148-1151` (tgrc), `layout.rs:584-591`.
  - Cost: `_platform_memmove` tops the write profile; write is 1.6× read.
    Copying grows with nesting depth × tag size.
  - Fix: one output `Vec<u8>`; push a 12-byte placeholder header, write the
    body, patch the size in place. Or a size pre-pass.
  - **Done** (uncommitted): `io::begin_tag_chunk` / `end_tag_chunk` open a
    chunk with a zero size and patch it once its payload is written; tgst
    (size also in the version slot), tgbl, tgrc, bdat and the stream chunk all
    write into the one buffer. `TagStream::write` takes `&mut Vec<u8>`, and
    `TagFile::write_mcc_into` is the single MCC write path behind
    `write_to_bytes`, `write` and `write_atomic`. H3 write, A/B over 3 runs:
    1.31 s → **0.49–0.73 s**, 0 mismatches on 15,554 tags; `write_atomic`
    output byte-identical on 2,223. What `memmove` remains is the one
    unavoidable copy of leaf data blobs (578 samples) — regrowth is 94.
    Not done: `TagLayout::write` still buffers its body (small).

- [ ] **P8. Field lookup by name re-cleans both names on every comparison** — Verified
  - Where: `data.rs:700` `find_field_by_name` → `field_name_matches`
    (`data.rs:285`) → `clean_field_name` on the stored name *and* the query,
    per candidate; `layout.rs:291` `get_string` byte-loops to the terminator
    and re-validates UTF-8; `field_name.rs:178` searches markers with a
    `&[char]` pattern.
  - Cost: a `field(name)` walk is 5.5× a `value()` walk (review's
    measurement); ~1,387 name-lookup call sites, many inside per-element and
    per-vertex loops.
  - Fix, in increasing effort: (a) clean the query once before the loop;
    (b) ASCII byte scan for markers; (c) precompute each field's clean-name
    range when the layout is built, making the compare a slice `==`;
    (d) a resolved-key API (`TagBlock::resolve(name) -> FieldKey`,
    `TagStruct::field_at(key)`) for hot loops.
  - **(a) + (b) done** (uncommitted), plus a first-byte pre-filter:
    `find_field_by_name` and the `path.rs` walk clean the query once; markers
    are found with a byte scan; `layout_field_name_matches` rules a field out
    on the first byte of its stored name in `string_data` — exact, because a
    clean name starts with the stored name's first byte (`/` → `\`) — before
    the name is UTF-8-validated or cleaned. Benchmark (`vbench` `walk`: every
    field of 3,252 H3 character tags looked up by name, 28.1M lookups, same
    hit count before and after): 3.93 s → **1.70 s**; with the 0.67 s
    traversal taken out, lookups are **~3.2× faster** (~37 ns each). Edge
    cases pinned in `matches_are_markup_insensitive_on_both_sides`.
    Open: (c) and (d) — both hang state off the mutable layout or add API;
    revisit when the geometry per-vertex loops (P11, P15) are worked on.
  - **Byte-level match done** (instead of (c), with no cached state):
    `stored_name_bytes_match` decides most candidates on the stored name's
    raw bytes — the name starts with the query and continues with only
    whitespace up to a marker or the end — skipping the UTF-8 check and the
    clean, and hands anything with a `/` or non-ASCII after the prefix to
    the slow path. Agrees with the slow path on 4,055,796 (name, query)
    pairs from every schema plus edge cases (`\x0B`, invalid UTF-8 after a
    marker). Lookup benchmark: 1.03 s → **0.64 s** net of the walk (~23 ns
    per lookup, ~5× the review's starting point); render import (PRT off)
    10.8 s → 10.0 s; paths, exports, imports and conversions identical.

- [x] **P9. Sub-chunk lookups are linear scans** — Measured: not worth it
  - Where: `api.rs:979` `sub_chunk`, `data.rs:540`, `564`, `756`, `793`, the
    10 `descend_*` helpers in `path.rs:459-560` — each
    `sub_chunks.iter().find(|e| e.field_index == Some(i))`. Walking a struct
    is O(k²).
  - Fix: route all through one `TagStructData::sub_chunk(i)`/`_mut`, then
    precompute each field's position among its struct's sub-chunk fields and
    search forward from there.
  - **Won't fix** (measured): a full traversal of 3,252 H3 character tags —
    `as_struct` + `as_block` + `as_array` on every one of 28.1M fields, each
    scanning `sub_chunks` — takes **171 ms, ~6 ns per field**. The review's
    "40% of the walk" was the walk's name cleaning, not the scans. A faster
    search would also need `Some(..)` entries kept in field order, which the
    retarget path (`data.rs:~182`) maps through another layout and can't
    promise. The duplication half (one `sub_chunk(i)` accessor instead of ~20
    inline `find`s) still belongs to D4.

- [ ] **P10. `deserialize_field` allocates even when the caller only needs a type check** — Reported
  - Where: `fields.rs:628-636` (enum name `String`), `724-747` (flag names
    `Vec<(u32, String)>`), `1025` (`Data` clones the whole payload), `981`.
  - Worst case: `collect_from_field` (`file.rs:~733`, used by
    `rebuild_dependency_list` / `read_dependency_references`) calls `value()`
    on every leaf, cloning every data blob to check for a tag reference.
  - Fix: check `field_type()` before `value()`; add a raw-bits accessor for
    flag tests; resolve names lazily.
  - **`collect_from_field` done** (uncommitted): it checks for
    `TagReference` before decoding. `rebuild_dependency_list` over 3,252 H3
    character tags: 288 ms → **~150 ms**, identical output (digest with the
    new stream's fresh layout guid masked). Open: the flag-test and enum-name
    allocations — they need a raw-bits accessor (new API).

- [x] **P11. `jms.rs` decodes the same raw vertex once per triangle corner** — Verified
  - Where: `jms.rs:3139-3150` (`build_geometry`), `jms.rs:~3298`
    (`append_instance_geometry`).
  - Fix: decode `raw_v` into a `Vec<JmsVertex>` once per mesh, clone per corner.
  - See also **B1** — the `continue` on this path is an index-corruption bug.
  - **Done** (uncommitted): `DecodedVertices` decodes each raw vertex on
    first use and hands out clones, in both `build_geometry` and
    `append_instance_geometry`. JMS export of all 1,614 H3 render_models:
    ~9.4–10.7 s → **6.4–7.7 s**, output byte-identical for every one. What's
    left is float formatting in the JMS text writer (`{:.N}` through
    `grisu::format_exact`) — inherent to the format.

- [x] **P12. Converter hot spots** — Reported (measured by the review: 11 ms/effect … 278 ms/scenario)
  - `build_target_from_definitions` (`convert/mod.rs:2733`) runs
    `TagLayout::from_json` and then `TagFile::new` (a second full build), and
    the result is discarded when a kit template exists (`2030`). Build once,
    lazily.
  - `ConversionMappingCatalog::load()` parses and validates the embedded JSON
    every call → `static LazyLock`.
  - `SchemaFieldAliases::load` ×2 per conversion; `ancestor_schemas` re-reads
    the group file it was just handed.
  - `validate_reference_fidelity` (`4124`) is O(missing × issues), re-parsing
    both paths each time (31.6% of scenario conversion). Pre-parse issue
    paths once; hoist `field_path`.
  - `convert_struct` (`4517-4606`) re-matches fields for every element:
    memoize a plan per (source struct, target struct).
  - `clean_field_key` (`35`) costs 5–7 allocations per call and is called on
    layout-constant names in loops; cache per (layout, field index), add a
    fast path for names without `/[#:`.
  - Per-field path `String`s built even when nothing is reported (`4607`,
    `5678`, `5713`): use a push/truncate buffer.
  - `template_option_counts` (`2069`) re-reads and re-parses the chosen
    template every conversion.
  - **Done** (uncommitted). Measured with `vbench` `conv` — H2 → halo3_mcc,
    every output digested (converted tag and companions with layout guids
    masked, report counts, sorted issues, route); identical to pre-P12 code
    apart from B7's message whitespace, on 224 tags:
    | | before P12 | after |
    |---|---|---|
    | mixed set (60 effect, 30 weapon, 40 projectile, 10 biped, 4 scenario, 20 model) | 870 ms | **301 ms** |
    | 60 scenarios | 847 ms/tag | **116 ms/tag** |
    | 963 effects | 2.64 ms/tag | **1.52 ms/tag** |
    (The review's 278 ms/scenario was before P2/P4; those already halved it.)
    - `validate_reference_fidelity`: issue paths parsed once (appended as
      warnings are pushed, so it answers what the old scan did); `expected`
      iterated in source order (B6).
    - `clean_field_key` fast path for plain names (one allocation instead of
      ~7); `clean_field_key_is_the_round_trip_for_every_schema_name` checks it
      against the round trip on all 189,760 schema field names.
    - `collect_reference_values` skips non-reference, non-container fields
      before keying or decoding them.
    - `MatchPlan`: field matching memoized per struct-pair *shape* (content
      hash of both structs' guids, names, field names and types), reused for
      every element and every same-shaped struct. Keyed by content, not
      layout address, because companion tags are built on the stack and
      moved. `ConversionOptions::trace_field` bypasses it.
    - `normalize_option_name` in one pass; checked against the old chain on
      301,610 schema option and field names.
    - `SchemaFieldAliases::load_cached` (process-wide, same stamp check as the
      layout cache) and `ConversionMappingCatalog::load` parsed once
      (`LazyLock`).
    - Still open: `build_target_from_definitions` building twice (2.7% of an
      effect now), `template_option_counts`, per-field path `String`s, and
      the walker/value-match duplication (D3).

- [ ] **P13. iostore hot spots** — Verified (code) / unmeasured
  - Oodle: `container/oodle.rs:61` builds a new `oozextract::Extractor` per
    64 KiB block — 3 × 256 KiB zero-filled buffers each time. Reuse one per
    thread; first confirm `read_sync` fully resets state between calls.
  - `read_chunk` / `read_prefix` (`mod.rs:667-716`): zeroed temp buffer per
    block, `extend_from_slice`, then a final `.to_vec()` of the whole chunk.
    Decompress straight into `out`; merge the two ~30-line copies into one
    `read_range`.
  - `flattened_schema` (`object/block.rs:420` → `usmap.rs:197`) re-walks and
    re-sorts the super chain for every struct value. Memoize per struct.
  - `object/block.rs:629` `Arc::from(prop.name.as_str())` allocates per
    property; make `UsmapProperty.name` an `Arc<str>` and clone the `Arc`.
  - `find_chunk` (`mod.rs:616`) scans the TOC linearly; lazy
    `HashMap<[u8; 12], u32>` (keep the perfect-hash validation).
  - Reported, lower: user-struct layout cache dropped per package
    (`world.rs:719`); `register_generated_classes` fully decompresses every
    package (`world.rs:616`); 27 `ar.raw(&mut X.clone(), n)` write sites
    (add `raw_from(&[u8])`); `Usmap::meteorite()` re-parsed per fuzz input
    and in ~20 tests (add a shared `OnceLock`); name map cloned and SipHashed
    per package (`name_map.rs:146`).

- [x] **P14. Bitmap / audio / classic copies** — Verified (code) / unmeasured
  - `bitmap/mod.rs:553` `resolve_image_pixels`: `shared_pixels[offset..].to_vec()`
    copies from each image's offset to the **end** of the blob — quadratic in
    image count, done eagerly in `Bitmap::new`. Borrow instead (`Cow`).
  - `audio/wwise/ww_vorbis.rs:97-112` + `715-721`: every payload byte goes
    through 8 `put_bit` calls. Add a byte-level `write_bytes` (keep any
    page-flush behaviour in `flush_bits` intact).
  - `classic.rs:724`, `1014`: `raw_data[..].to_vec()` per block element;
    pass the slice. `encode_block` (`~1392`) clones `raw_data`.
    `sync_fixed_counts` / `encode_struct_trailing` do a linear `find` per
    field (both visible in the H2 write profile).
  - Reported, lower: decoded bitmap output allocated per mip then appended
    (`bitmap/mod.rs:981`); X360 `level_data` goes through 4 buffers
    (`xbox360.rs:498`); Xbox ADPCM allocates 2 `Vec`s per 36-byte block
    (`audio/classic.rs:98`); keyframe bracket search restarts at 0 each frame
    (`animation/codec.rs:855`); per-frame cbuffer rebuild clones names and
    string-matches (`render_method/cbuffer.rs:128`); object-space corrections
    redo FK with fresh allocations per frame (`animation/pose.rs:190`);
    `CodebookLibrary::load()` per `.wem` (`ww_vorbis.rs:453`).
  - **Headline items done:**
    - `Bitmap` keeps `Cow<'a, [u8]>` per image: borrowed from the shared blob
      for PC tags (same bytes as before — each image still sees the blob's
      tail from its offset), owned for X360. `Bitmap::new` over 3,210 H3
      bitmaps: 113 ms → **6.8 ms**; DDS output identical for every tag.
    - Classic: element slices are borrowed instead of `to_vec`'d, and
      `classic_field_size`'s leaf path is inlined (its struct/array arms move
      to an out-of-line `classic_container_size`). H2 corpus read
      4.25 s → **3.06 s**, write 4.29 s → **4.05 s**; same 4 mismatches with
      the same re-encoded bytes, CE 0. Tried and reverted: a forward cursor for
      the per-field `sub_chunks.find` in `sync_fixed_counts` /
      `encode_struct_trailing` — classic structs carry few entries and its
      per-element ordering check made writes ~5% *slower*.
    - Wwise Ogg writer: `write` fills whole bytes per step instead of a call
      per bit, and `write_bytes` copies a byte-aligned packet payload as is.
      No `.wem` on this machine to time; `chunked_writes_match_bit_at_a_time`
      checks it against the old bit-at-a-time writer over every alignment.
    - Still open: the "Reported, lower" items above, and `encode_block`'s
      `raw_data.clone()`.

- [ ] **P15. Geometry allocation churn** — Reported
  - Two heap `Vec`s per vertex in `JmsVertex` / `AssVertex` / `AuthorVertex`
    (`node_sets`, `uvs`); ≤4 influences fits a `SmallVec`/`ArrayVec`
    (public API change).
  - `render_model.rs:2340` `read_raw_vertex` collects two `Vec`s per vertex.
  - `render_import.rs:280` builds 3 lowercase `String`s per triangle for a
    section key, then linear-searches.
  - `jms.rs:1376` / `ass.rs:1951` re-resolve the material per collision
    surface (allocation + O(materials) scan).
  - **Weld grid done**: the cell grid hashes its `(i64, i64, i64)` keys
    with a small multiplicative hasher instead of SipHash (27 probes per
    point), and `skinning_compatible` checks each node straight off both
    influence lists instead of collecting, sorting and deduping them per
    candidate pair. The survivor's mean is still recomputed from all members
    — a running sum would change the float order and so the bits. Render
    import with PRT off, 1,614 H3 models: 13.9 s → **10.8 s**; all render,
    collision (1,218), physics (1,211) and BSP (26) re-imports identical.
    Then the stripifier (22% of render import): its edge maps use the same
    fast hash — now `crate::fast_hash::IntMap`, shared with the weld grid —
    and its per-strip `taken` set is a generation-stamped array (the set's
    `clear()` cost its capacity, three times per seed). 10.0 s → **9.58 s**;
    render, collision and physics re-imports identical.
  - `weld.rs:326` clones every vertex to normalize normals; `:349`
    `Vec<Vec<u32>>`; `:453` allocates per candidate comparison.
  - `prt.rs:209` allocates a ray stack per ray; the per-vertex loop is
    embarrassingly parallel.
    **Measured and partly done**: PRT is 84% of render-model import
    (`Bvh::occluded`), welding 11%. The BVH now holds its triangles in leaf
    order with their edges precomputed (same subtraction, same bits), and
    `occluded` reuses one traversal stack per mesh instead of allocating per
    ray. 300 H3 render-model imports: 95.1 s → **84.3 s**, output identical.
    **Opt-in threading done** (decided: opt-in, not default):
    `PrtOptions::threads` / `RenderOptions::prt_threads` (default 1; 0 =
    every core) spread vertices over `std::thread::scope` threads, each with
    its own stack, results joined in order — no new dependency. Shell:
    `--prt-threads` on `import` and `jms-to-render`. 300 H3 render-model
    imports: 86.3 s at 1 thread → **22.2 s** on all cores (welding and the
    rest stay serial), identical tags either way;
    `the_solve_is_the_same_on_any_number_of_threads`.

---

## Tier 3 — duplication

- [ ] **D1. iostore skip readers duplicate the typed tail models** — Reported
  - ~17 wire formats written twice: `tails.rs` "skip" readers vs
    `tail_models.rs` typed `read`s (static mesh buffers, LODs, skeletal
    sections, shader maps, reference skeleton, Nanite, …). Implement each skip
    as `Model::read(r).map(drop)`. ≈1,000–1,500 lines.
  - `roundtrip_tail_exact` (`tail_models.rs:6235-7212`): 48 boilerplate arms →
    a `TailModel` trait + one generic helper. ≈400 lines.
  - Nanite `FResources` parsed three ways, one a byte scan
    (`asset/nanite.rs:1198`).
  - `container/writer.rs`: duplicate / delete / rename each copy the same
    preflight + commit sequence (≈180 lines); TOC parse and directory-index
    code split between `mod.rs` and `writer.rs` (three fstring readers, `be40`
    encode/decode apart, `TOC_MAGIC` defined twice).
  - `BulkArray`, `WeightedRandomSampler`, `read_i32_array` duplicated between
    `hand_written.rs` and `tail_models.rs`; `count()` vs `native_count`.

- [ ] **D2. Geometry readers, walkers and math** — Reported
  - Mesh index walker ×7 (`raw indices`/`raw indices32`, strip check,
    `i16 as u16` start wrap, strip-or-list) across `jms.rs`, `ass.rs`,
    `particle_model.rs`, `render_model.rs` → `geometry::MeshIndices`.
  - Vertex readers ×8 feeding 6 near-identical vertex structs.
  - ≈250 lines of matrix/quaternion/vector math that `math.rs` already has
    (`gltf.rs:459-563`, `render_import.rs:706-735`,
    `physics_import.rs:543-567`, f32/f64 `v3` helpers in 5+ files,
    normalize-with-floor inlined 10+ times).
  - **Importer math done**: `render_import`'s quaternion `mul` is
    `RealQuaternion * RealQuaternion` (same formula, same order);
    its `rotate` and `physics_import`'s `place`/`quat_columns` are
    `RealQuaternion::rotate_point` / `to_basis_columns` — the rotation-matrix
    form, kept apart from `rotate` (cross-product form, rounds differently);
    `scaled` is `RealPoint3d::scaled` and the identity `q()` is gone.
    `collision_import`'s and `hull.rs`'s f64 `sub`/`cross`/`dot`/`norm` are
    one `math::v3`. Net −25 lines. Verified: all 4,069 re-imports identical.
    Open: `gltf.rs`'s column-major matrix helpers (no glTF corpus locally).
  - Importer tag-writing helpers (`with_block`/`try_set`/`string_id`) ×4;
    first-child/sibling derivation ×4; `JMS_TO_WORLD` defined ×4.
  - UE bake setup shared between `jms.rs:498` and `render_model.rs:918`;
    `jms.rs:392` `from_ue_skeletal_mesh` has no callers.
    **Done**: both bakes place their parts through `iostore::bake::bake_ue_parts`
    (with the one `UE_CM_TO_JMS`/`UE_CM_TO_WORLD` pair and the Unreal-to-JMS
    point and normal conversions), pinned by `tests/ue_bake_golden.rs`;
    `from_ue_skeletal_mesh` is deleted.
  - H3 vs H2 sbsp→ASS builders share 166 identical lines (`ass.rs:312-1095`).
    **Done**: `push_weather_polyhedra`, `push_markers`,
    `push_environment_objects` and `placed_instance` serve both builders.
    `ass.rs` −89 lines. Unifying them surfaced B13 and B14; with those, the
    only exports that changed are the 71 H3 BSPs they explain (4,714 other
    exports, all H2 BSPs among them, identical).
  - **Done**: `geometry::write_floats` (the JMS/ASS/JMA float line) and
    `geometry::read_edge_rows` (a BSP `edges` block as `EdgeRow`s) replace
    three copies each. Net −30 lines; 4,785 exports identical.
  - `write_floats` ×3, `EdgeRow` cache ×3, shader-basename extraction ×8
    with two different methods, material find-or-insert ×7.
  - Leave `collision_verify.rs`'s independent decode alone — it is the oracle.
  - **Decided against:** the "node readers ×4". `jms::read_nodes` builds a
    `JmsNode` (and accepts CE's field types); `render_model::read_nodes` a
    full `Node` with the shifted inverse-bind floats; they share three
    field reads, not logic. Material find-or-insert: the three `jms.rs`
    copies are one `material_slot` (B3); the others key differently (CE BSP
    by name, ASS by exact variant, special materials) and stay.
  - **Index walker done** (uncommitted): `geometry::read_mesh_indices`,
    `index_start` and `mesh_is_triangle_strip` replace the copies in
    `jms.rs` (×2), `ass.rs` (×2), `particle_model.rs` and `render_model.rs`
    (strip check and start normalization; its u16-only readers keep their
    shape). Net −61 lines. Verified identical: ASS for all 143 H3 BSPs, ASS
    and JMS for all 1,614 render_models, meshes of all 45 particle_models.
    Fixes B9 on the way.
  - **Importer helpers done**: `tag_writer` (crate-private) holds
    `with_block` (generic over each importer's error, which converts from
    `MissingField`; each importer keeps a 3-line typed wrapper so `?`
    infers), `try_set`, `string_id` and `node_links` (first-child /
    next-sibling from JMS parents), replacing four copies across
    `render_import`, `collision_import`, `physics_import` and `sbsp_import`.
    `geometry::JMS_TO_WORLD` (`1.0 / SCALE`) is the one constant; the
    importers' public `JMS_TO_WORLD` re-export it. Net −58 lines. Verified by
    exporting and re-importing every H3 render (1,614), collision (1,218) and
    physics (1,211) model and the 26 BSPs under 3 MB: 4,058 imports
    identical; the other 11 vary between runs of identical code (B11, B12).
  - **Shader/object names done**: `geometry::tag_path_basename` (last path
    segment, either separator; `None` when empty) replaces 13 copies — 10
    `Path::file_stem` and 3 `rsplit`, which disagreed: `file_stem` treats
    everything after a dot as an extension, but reference paths carry none,
    so a tag named `probe. multipurpose` became `probe`. Five shipped
    classic tags have such names (none a shader today). Each call site keeps
    its own empty-path fallback. Verified: 4,785 JMS/ASS exports (H3
    render/collision/BSP/particle, CE BSP + gbxmodel, H2 render + BSP)
    identical; `a_tag_name_keeps_its_dots`.

- [ ] **D3. Converter walkers, value matches and normalizers** — Reported
  - 14 hand-written recursive walkers (`convert/mod.rs` + `resources.rs`),
    many O(n²) via `fields().nth(i)` + `field_at_mut(i)` → one
    `visit_structs` / `visit_structs_mut` in `api.rs`. ≈250–300 lines.
    **Mutable half done**: `resources::for_each_struct_mut` (visit, then
    inline structs and block elements, optionally array elements, over
    `for_each_field_mut` — O(n) per struct instead of `field_at_mut(i)`'s
    O(n²)) carries `settle_geometry_in`, `swap_user_data_in`,
    `clear_all_resources` and `swap_curves_in`; each keeps only its own
    per-struct work. These run only on a byte-order upgrade (Xbox 360
    sources), which no local corpus reaches, so they were checked against
    verbatim copies of the old walkers in a throwaway test over all 15,554 H3
    object tags: identical bytes and counts for every tag, with each walker
    changing real tags (12 / 1,542 / 652 / 3,137). **Left as is:** the
    read-only walkers — each builds its path differently (raw vs cleaned
    names, with or without array indices), so one helper would need as many
    options as there are walkers.
  - `initialize_block_index_defaults` (`4307`) duplicates
    `api.rs:1440 default_new_element_block_indices` and runs twice per new
    element.
    **Done**: removed; the converter calls
    `api::default_new_element_block_indices` (now `pub(crate)`), and the six
    calls straight after `add_element` — which already applies it — are gone.
    224 conversions identical (whitespace-normalized messages). The two
    `companions.rs` sites are on the H3 → Reach damage-effect path, which
    those conversions don't reach; there the change only drops a repeat of
    what `add_element` just did.
  - Per-variant `TagFieldData` matches (`default_field_value`,
    `value_is_meaningful`, `integer_value`, `set_int_field`,
    `clear_flags_by_name`, `read_int_any`, …) → methods on `TagFieldData`
    generated from one variant list.
    **Integer part done**: `TagFieldData::integer` / `int_any` / `with_int`
    (`pub(crate)`) replace `convert::integer_value`, the body of
    `api::read_int_any` and the 25-arm `set_int_field`;
    `clear_flags_by_name` uses the existing `set_flag_bit`. Only two copies
    actually extracted integers (the shell/Python matches format or set, a
    different job). Verified: 214 conversions (incl. 80 bitmaps, 40 render
    models, 20 animation graphs), 4,785 exports and 3,210 bitmaps identical;
    H2 sources carry no pageable resources, so the resource paths that call
    `set_int_field` are pinned by `integer_accessors_keep_the_variant_and_its_width`
    rather than the corpus. `default_field_value` / `value_is_meaningful`
    keep their own matches — each variant's answer differs there.
  - 7 name normalizers (`clean_field_key`, `normalize_option_name`,
    `option_name_aliases`, `squashed_parameter_name`, the inline split in
    `field_names_match`, `typed_enums::fold`, `clean_field_name`); a
    documented bug came from mixing two of them.
  - Catalog: 9 near-identical validation loops and 9 lookup methods that
    re-normalize rule strings per query.
  - 56 `#[ignore] scratch_*` diagnostics (≈4k lines) in `convert/mod.rs` →
    `examples/`; `collect_files` duplicates `walk_files`.

- [ ] **D4. Core** — Reported
  - Path descent written 3 times (`path.rs:51-277`) plus the 10
    `descend_*`/`_mut` helpers and `data.rs:746-808`.
  - Element size computed twice (`api.rs:1072`, `data.rs:1301`).
  - Chunk header read + signature + version check inlined ~6 times;
    `read_tag_chunk_header` ≡ `read_chunk_header`; five near-identical leaf
    arms in `read_sub_chunks` / `write_sub_chunks`.
  - Top-level stream loop twice (`file.rs` `read_from` and
    `read_dependency_references`).
  - LCS alignment twice (`schema_compat.rs:1210`, `schema_compare.rs:192`).
  - `_meta.json` + parent-chain walk ×5 (see P4).
  - ~20 typed readers in `api.rs:323-686` share one shape.
  - **Partly done** (uncommitted), net −124 lines:
    - `io::read_expected_chunk_header` (signature as `u32`, any version)
      replaces the four inline check-signature/check-version blocks (outer
      stream chunk, `bdat`, `blay`, `tgly`); `read_validated_chunk_header`
      is it at version 0.
    - Leaf sub-chunks (`tgrf`, `tgsi` ×2, `tgda`, `ti][`) read through one
      `leaf_chunk` table and `io::read_leaf_chunk`, and write through one
      arm (`TagSubChunkContent::leaf_signature`), in place of five arms each.
    - Element size: `TagBlockData::element_size` only; `api::block_element_size`
      removed, its 11 callers call the method.
    - LCS: `schema_compare::lcs_align` serves `align_lcs` and
      `schema_compat::align_by_name`.
    - Verified: 0 mismatches over 15,885 H3 tags (objects + all BSPs), the
      same 4 H2 mismatch digests, CE 0, corruption tests (exact error
      variants), and the 164-tag conversion digests (which exercise the
      schema comparison).
    - Left as is: the two top-level stream loops in `file.rs` (one parses
      every stream, the other skips to `want` by inner chunk sizes — they share
      only a peek-and-dispatch skeleton).
    - **Path descent done** (uncommitted): `plan_step` works out each
      descent step (field, element, byte range) from shared references;
      `descend_segments` and `lookup_mut_from_struct` apply it with `&` and
      `&mut`, and `lookup_from_struct` is "descend the preceding segments,
      then find the final field". The six `descend_*` twins sit on one
      `sub_chunk`/`sub_chunk_mut` pair. `path.rs` −78 lines. Verified: what
      `field_path`, `field_path_mut` and `descend` resolve, for 1,375,940
      paths over 3,252 H3 character tags and 1,741,544 over H2 objects
      (including malformed paths), identical; lookup time unchanged
      (18.8 s both). Fixes B10.
    - **Decided against:** a macro for the 14 typed math readers
      (`read_quat` … `read_euler2d`). It would save ~60 lines but cost each
      its readable definition, go-to-definition, and doc comment in place.

- [ ] **D5. Bitmap and shared numeric helpers** — Reported
  - `decode_bc1/2/3/7` identical but for the block function
    (`bitmap/decode.rs:511`); 7 hand-copied BC4-style block loops.
  - `dds::decode_dxn_mono_alpha` + its `unpack_bc4_alpha_block` have no
    callers and duplicate `decode.rs`.
  - `half_to_f32` ×3 (`bitmap/decode.rs:451`, `iostore/asset/texture2d.rs:893`,
    `render_geometry/decode.rs:446`; the first two use `powi`); unit clamp ×2.
  - Endian slice readers repeated in `animation/classic.rs:505` vs
    `fields.rs:541`; `yaw_quat` ×2; `lut()` ×2 in `tag_function`.
  - `xbox360.rs:98` `swap_byte_pairs` has no callers.
  - **Mostly done** (uncommitted):
    - `decode_blocks` walks a block-compressed mip; each of the 12 block codecs
      (BC1/2/3/7 via `decode_bcdec_rgba`, BC4 family, BC5, DXN mono-alpha,
      DXT3A, DXT3A-1111, DXT5NM, CTX1, DXT5 single-channel) is now its
      per-block setup plus its per-texel formula. `decode.rs` −101 lines.
    - Removed `dds::decode_dxn_mono_alpha`, its private BC4 unpacker, and
      `xbox360::swap_byte_pairs` — public, no callers anywhere in the
      workspace; DDS export decodes those formats through `decode`, and
      `EndianSwap::In16` is the byte swap.
    - `crate::math::half_to_f32` (the bit-built, NaN-payload-keeping one from
      `render_geometry`) and `clamp_unit_to_u8` replace three and two copies.
      All three old converters equal `half::f16::to_f32` on all 65,536
      inputs apart from NaN identity, and both clamps send any NaN to 0.
    - Verified: every image of 3,210 H3, 4,184 H2 and 1,818 CE bitmaps (DDS
      and TIFF export digested) plus all 47 formats on seeded random input at
      8 sizes, identical before and after.
    - `yaw_quat` ×2 → `RealQuaternion::from_yaw`; `h2.rs` uses
      `tables::lut` (both bit-identical copies). **Decided against** merging
      `animation/classic.rs`'s endian readers into `fields.rs`'s: they return
      0 past the end of a (possibly truncated) blob, where the field readers
      index a layout-guaranteed slice — different contracts.

---

## Build configuration

- [x] **C1. Dev profile** — Verified (`target/debug` is 66 GB)
  - `[profile.dev] debug = "line-tables-only"`;
    `[profile.dev.package."*"] opt-level = 3` so corpus tests run the
    decoders (oozextract, miniz/zlib-rs, bcdec_rs, lewton, blake3, tiff)
    optimized; `[profile.dev.build-override] opt-level = 0`.
  - One-time `cargo clean` (27 GB of `target/debug/examples` is stale probes).
  - **Done**: the three profile sections in the workspace
    `Cargo.toml`. Measured before → after (dev):
    | | before | after |
    |---|---|---|
    | incremental rebuild of `blam-tags` after a real edit | 2.0–2.8 s | **1.0–1.35 s** |
    | from-scratch build of the `blam-tags` crate | 5.0 s (tests 6.7 s) | 5.0 s (tests 6.4 s) |
    | `cargo test --lib` run | 14.6 s | **8.8–10.0 s** |
    | one-time rebuild of all dependencies at opt-level 3 | — | ~30 s |
    `target/debug/examples` held **2,259,022 files** of builds for examples
    that no longer exist (`dedupe_definitions`, `*_sweep`, …) — `cargo clean
    -p blam-tags` can't reach them, since they belong to no current package.
    Cleaned with `cargo clean --profile dev` (release untouched): removed
    2,580,356 files, 82.3 GiB. After a full workspace rebuild (35.6 s) plus the
    lib tests, `target/debug` is **980 MB**. Trade-off:
    no local variables in lldb unless `CARGO_PROFILE_DEV_DEBUG=true`.

- [ ] **C2. Release / dist profiles** — Verified: **no runtime gain**
  - Fat LTO + `codegen-units = 1` measured on vbench: read 0.78 → 0.83 s,
    write unchanged. It only shrinks the shell binary 6.9 → 4.6 MB and roughly
    doubles a full release build (40 → 75 s).
  - If wanted for artifacts: a `[profile.dist]` inheriting release with
    `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`. **Never**
    `panic = "abort"` — `convert` uses `catch_unwind` and PyO3 needs unwinding.
  - A `[profile.profiling]` (release + `debug = true`) for samply / Instruments.

- [x] **C3. flate2 zlib-rs backend** — Measured
  - `flate2 = { version = "1.1", features = ["zlib-rs"] }` in
    `blam-tags/Cargo.toml` wins over tiff's default backend. Measure on
    info-stream unpacking before keeping.
  - **Done**: zlib is used for classic bitmap color plates (and by the
    shell's `extract-import-info`, and legacy paks); TIFF output is
    uncompressed. Decoding every color plate, digests identical:
    H2 4,067 plates / 1.87 GB **4.1 → 2.8 s**, CE 1,817 plates / 1.47 GB
    **5.4 → 1.9–2.1 s**. `cargo tree -i flate2 -e features` confirms the
    zlib-rs backend is the one compiled even though tiff still asks for the
    default.

- [ ] **C4. mimalloc for the CLI** — Reported, unmeasured
  - Only if a benchmark shows it; not in the PyO3 cdylib.

---

## Bugs found during the review

- [x] **B1. JMS render export corrupts triangle indices on a missing vertex** — Verified
  - `jms.rs:3142`: `let Some(v) = raw_v.element(vi as usize) else { continue; };`
    pushes fewer than 3 vertices, but the triangle still uses
    `[base, base + 1, base + 2]`. Same shape at `~3298`.
  - **Fixed** (uncommitted): a triangle with any out-of-range corner is
    skipped whole, at both sites. No shipped H3 render_model hits it (output
    unchanged on all 1,614), so there is no corpus fixture for it.
- [ ] **B2. `"PRT vertex type"` set twice** — Reported
  - `render_import.rs:~996` and `~1002`; the first write is dead.
- [x] **B3. JMS material slots matched cells by suffix** — Fixed (confirmed)
  - `jms.rs:~1400` / `ass.rs:~1951`: `ends_with(cell_label)` matches
    `"x perm region"` for `"perm region"`.
  - Not just collision: the render-model and instance paths used it too.
    Confirmed on `instantcover.render_model`: the `active shield` cell's
    `instantcover_mainglow` triangles (600) matched `(2) inactive shield` and
    went out under the inactive permutation's material. `jms::material_slot`
    (one helper for the three copies) compares the cell exactly; that
    render_model is the only one of 4,785 exports that changed.
- [ ] **B4. `.utoc` directory-index parser can panic or loop on malformed input** — Reported
  - `iostore/mod.rs:~785-830`: unchecked `di[o..o + 4]` indexing and no cycle
    guard on the sibling / next-file chains.
- [ ] **B5. 4 H2 roundtrip mismatches in the vbench run** — Unexplained
  - vbench maps file extension → `definitions/halo2_mcc/<ext>.json`, which may
    explain the 540 failures, but 4 tags decoded and re-encoded differently.
    Identify them against the 28,195 / 28,195 gate.
- [x] **B6. Conversion reports listed dropped references in a different order every run** — Fixed
  - `validate_reference_fidelity` iterated a `HashSet`, so the same tag's
    warnings came out in a different order per process. Now source-walk order,
    deduplicated. Found because the converter A/B digests weren't stable.
- [ ] **B8. `A4r4g4b4Font` decode panics on every image** — Verified, not fixed
  - `decode_a4r4g4b4_font` (`bitmap/decode.rs`) writes one output pixel per
    *input byte*, but the format table sizes it at 2 bytes per pixel
    (`format.rs:382`), so it writes twice as many pixels as `out` holds and
    indexes past the end — on any input, any size. Found by the synthetic
    all-format digest; no local H3/H2/CE bitmap uses the format. Which is
    right (1 or 2 bytes per pixel, and what the second byte means) needs
    research against the engine/TagTool before changing either side.
- [x] **B9. ASS export sign-extended 16-bit mesh indices past 32,767** — Fixed
  - `raw indices`' `word` is `short_integer` in every schema. JMS, particle
    and render_model readers masked or truncated it to 16 bits; `ass.rs`'s
    two copies didn't, so an index of 32,768+ became `0xFFFF8000`+ and
    looked up a vertex that isn't there. The shared reader masks. No H3 BSP
    or render_model hits it today (all outputs unchanged);
    `a_16_bit_index_past_32767_is_not_sign_extended` pins it.
- [x] **B10. `field_path_mut` could panic stepping into an inline struct of a truncated element** — Fixed (latent)
  - The mutable descent sliced `&mut raw[offset..offset + size]` unchecked,
    where the shared one returns `None` past the end and clamps a partial
    struct — and an element's raw bytes can be shorter than its struct
    (truncated classic elements). Found by diffing the descent's three
    copies; no path over 3.1M probed hit it. Now one step planner serves both.
- [x] **B11. BSP import assigned tied leaf regions to a random cluster** — Fixed
  - `sbsp_import` gives each connected leaf region to the cluster that seeded
    most of its cells, scanning a `HashMap` of votes; a tie went to whichever
    cluster the scan met first, which changed per run. 6 of 26 H3 BSPs came
    out different on every import. Votes are now scanned in key order (ties
    to the lowest cluster).
- [x] **B12. Render import built different triangle strips every run** — Fixed
  - `strip::build_strips` took each triangle's neighbour order from a
    `HashMap` of edges; on meshes with edges shared by three or more
    triangles that order decides which strips get built. 8 of 1,614 H3
    render_models imported with a different index buffer per run (all
    valid, none reproducible). Edges are now walked in order.
    `stripify_is_deterministic` fails on the old code, passes on the new.
- [x] **B13. H3 BSP → ASS export dropped every environment object** — Fixed
  - The H3 builder read the palette's `object`, the placement's `position`
    and `palette index`; the tags (and every schema from Halo 2 through
    Reach) name them `definition`, `translation` and `palette_index`. So no
    palette entry resolved and nothing was emitted: 45 H3 BSPs carry 2,021
    placements, and their ASS exports had 0 XREF objects (176 now). The
    Halo 2 builder had the right names, and the shared helper uses them,
    with the old spellings as fallbacks.
- [x] **B14. H3 BSP → ASS export renamed markers `marker_N`** — Fixed
  - The H3 builder read marker `name` only as a string_id; in 26 H3 BSPs it
    is an inline string, so 109 markers (e.g. `waste_door_small_03`) came
    out as `marker_0`, `marker_1`, …. The shared helper reads either, as the
    H2 builder did. Those 26 exports differ in marker names only.
- [x] **B7. Lost `\` line continuations left space runs inside messages** — Fixed
  - 13 string literals (converter warnings and errors, collision/sbsp import
    errors, collision-verify diagnostics, a shell error) read like `was
    <22 spaces> left empty`. Collapsed to one space; conversion output
    otherwise identical.

---

## Measurement log

| Date | Change | H3 read | H3 write | H2 read | H2 write | CE read | CE write |
|---|---|---|---|---|---|---|---|
| 2026-09-25 | baseline | 4.24 s (path) / 0.78 s (bytes) | 1.24 s | 11.7 s | 26.6 s | 6.9 s | 3.7 s |
| 2026-09-25 | P1 + P2 + P3 | 1.05 s (path) / 0.75 s (bytes) | 1.18 s | 9.9 s | 4.1 s | 3.4 s | 0.59 s |
| 2026-09-25 | + P4 + P5 + P6 | 1.12 s (path) / 0.79 s (bytes)¹ | 1.27 s¹ | 3.8 s | 4.2 s | 0.77 s | 0.60 s |
| 2026-09-25 | + P7 | — | 0.49–0.73 s | — | — | — | — |
| 2026-09-25 | + P14 (classic) | — | — | 3.06 s | 4.05 s | 0.58 s | 0.65 s |

Conversion (H2 → halo3_mcc), separate from the table: see P12.

¹ Single runs of H3 vary ±5%; the P5 A/B over 3 reps is the reliable number (−3% read).
