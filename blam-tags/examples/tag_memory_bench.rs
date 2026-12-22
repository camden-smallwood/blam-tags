//! What holding a parsed tag costs, against what serializing it costs: the
//! numbers an editor needs to choose between keeping undo steps as in-memory
//! tags (`TagFile::clone`) and keeping them as bytes.
//!
//!   cargo run -q --release -p blam-tags --example tag_memory_bench -- <tag>...
//!
//! For each MCC tag (read with `TagFile::read`) it prints the file size, the
//! heap the parsed tag holds (`TagFile::heap_size`: data, layouts, total), the
//! ratio of heap to file size, what one undo step costs, and the best of a few
//! timed runs of `read`, `write_to_bytes`, `read_from_vec` and `clone`.
//!
//! A clone shares its blocks, its big payloads and the file they lie in with
//! the original, so an undo step holds only what an edit copied: the step
//! column is what a clone holds beside the original
//! (`TagFile::heap_size_unseen`) once an element was added to its first block.
//! It also checks that the clone writes the same bytes as the original, before
//! the edit and, for the original, after it. A benchmark, not a test: nothing
//! is asserted beyond that check.

use std::time::{Duration, Instant};

use blam_tags::TagFile;
use blam_tags::tag_files::tag_heap_size::SeenBlocks;

/// Timed runs per operation; the fastest is reported, so a cold first read or
/// a scheduler hiccup does not count against the operation.
const RUNS: usize = 3;

fn best<T>(mut operation: impl FnMut() -> T) -> (Duration, T) {
    let mut fastest = Duration::MAX;
    let mut last = None;
    for _ in 0..RUNS {
        let start = Instant::now();
        let value = operation();
        fastest = fastest.min(start.elapsed());
        last = Some(value);
    }
    (fastest, last.expect("RUNS is not zero"))
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

/// Add an element to the first block field of the root.
fn edit(tag: &mut TagFile) {
    let block = tag.root().fields().find(|field| field.as_block().is_some()).map(|field| field.clean_name().to_string());
    if let Some(name) = block
        && let Some(mut field) = tag.root_mut().field_path_mut(&name)
        && let Some(mut block) = field.as_block_mut()
    {
        block.add_element();
    }
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: tag_memory_bench <tag>...");
        std::process::exit(2);
    }
    println!(
        "| tag | file MiB | data MiB | layouts MiB | heap MiB | heap/file | step KiB | read ms | write_to_bytes ms | read_from_vec ms | clone ms |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for path in paths {
        let file_size = match std::fs::metadata(&path) {
            Ok(metadata) => metadata.len() as usize,
            Err(error) => {
                eprintln!("{path}: {error}");
                continue;
            }
        };
        let (read, tag) = best(|| TagFile::read(&path));
        let tag = match tag {
            Ok(tag) => tag,
            Err(error) => {
                eprintln!("{path}: {error}");
                continue;
            }
        };
        let (write, bytes) = best(|| tag.write_to_bytes().expect("the tag writes"));
        // Each run gives its bytes away, so the copies are made before the clock runs.
        let mut copies: Vec<Vec<u8>> = (0..RUNS).map(|_| bytes.clone()).collect();
        let (reread, _) =
            best(|| TagFile::read_from_vec(copies.pop().expect("a copy per run")).expect("the written bytes read back"));
        let (clone, mut copy) = best(|| tag.clone());
        if copy.write_to_bytes().expect("the clone writes") != bytes {
            eprintln!("{path}: the clone wrote different bytes");
        }
        let heap = tag.heap_size();
        edit(&mut copy);
        let mut seen = SeenBlocks::default();
        tag.heap_size_unseen(&mut seen);
        let step = copy.heap_size_unseen(&mut seen).total();
        if tag.write_to_bytes().expect("the tag writes") != bytes {
            eprintln!("{path}: an edit to the clone reached the original");
        }
        let name = std::path::Path::new(&path).file_name().map_or(path.clone(), |name| name.to_string_lossy().into_owned());
        println!(
            "| {name} | {:.1} | {:.1} | {:.2} | {:.1} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
            mib(file_size),
            mib(heap.data),
            mib(heap.layouts),
            mib(heap.total()),
            heap.total() as f64 / file_size as f64,
            step as f64 / 1024.0,
            ms(read),
            ms(write),
            ms(reread),
            ms(clone),
        );
    }
}
