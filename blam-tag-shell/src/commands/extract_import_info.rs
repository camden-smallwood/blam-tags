//! `extract-import-info` — unzip and write out the source files
//! Bungie's authoring tool baked into a tag's `info` (import-info)
//! stream when the tag was built. For a `model_animation_graph` /
//! `render_model` / `collision_model` / etc., the `files[]` block
//! holds the original `.JMS` / `.JMA` / texture / etc. that were
//! consumed at import time, zlib-compressed inside the
//! `tag_import_file_block.zipped data` field.
//!
//! Layout: each `files[i]` row carries the on-disk path the tool saw
//! (`c:\mcc\release\h3\source\…\foo.JMS`) plus that file's bytes
//! compressed with zlib. [`blam_tags::tag_files::tag_import_definitions`] reads the rows; each path
//! goes through [`blam_tags::paths::contained_path`] — drive letter stripped,
//! separators normalized, anything that would climb out of `<output>`
//! refused — and the decompressed bytes are written to `<output>/<that path>`.
//! Default `<output>` is `./<tag_stem>/import_info/`.
//!
//! `--list` prints the manifest (path, original size, compressed size,
//! checksum) without writing anything — useful for verifying which source
//! files Bungie's importer recorded before deciding what to extract.
//!
//! Tag must have an `info` stream, or for a classic Halo 2 tag a root
//! `import info` block — `add-import-info` creates an empty stream but
//! you'd be unzipping nothing in that case. MCC-shipped tags routinely
//! carry these.
//!
//! `MAXIMUM_TAG_IMPORT_FILE_ZIPPED_DATA_SIZE_IN_BYTES` from the schema
//! is 160 MiB, so a single source file can be very large; the engine
//! streams the decompressor's output to disk rather than buffering it.
//!
//! Per the schema: `tag_import_file_zipped_data_definition` is the
//! data-block definition for the compressed payload. Field name is
//! literally `"zipped data"` with a space.

use std::fs;
use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};

use crate::context::CliContext;
use blam_tags::tag_files::tag_import_definitions::{import_info_struct, tag_files, ImportInfoHeader};
use blam_tags::paths::tag_stem;

pub fn run(
    ctx: &CliContext,
    output: Option<&str>,
    list_only: bool,
) -> Result<()> {
    let loaded = ctx.loaded("extract-import-info")?;

    // Gen3+ tags keep it in the `info` stream, classic Halo 2 tags in a root
    // `import info` block; the engine reads either.
    let import_info = import_info_struct(&loaded.tag)
        .ok_or_else(|| anyhow!(
            "tag has no `info` stream or `import info` block — nothing to \
             extract. Use `add-import-info` to attach an empty one if you \
             intended to author a tag from scratch."
        ))?;

    // The gen3 `info` stream's files are checked against their recorded
    // size and checksum as they extract.
    let files = tag_files(&loaded.tag)
        .ok_or_else(|| anyhow!("`info` stream is missing the `files` block"))?;

    if files.is_empty() {
        println!("import-info `files` block is empty");
        return Ok(());
    }

    // Print header metadata so the user can correlate with the source-
    // tree layout (build / culprit / import date).
    let header = ImportInfoHeader::read(&import_info);
    println!(
        "tag built {} {} by {} (build={:?})",
        header.version.as_deref().unwrap_or("?"),
        header.import_date.as_deref().unwrap_or(""),
        header.culprit.as_deref().unwrap_or("?"),
        header.build,
    );

    let dest_root: Option<PathBuf> = if list_only {
        None
    } else {
        let root = match output {
            Some(p) => PathBuf::from(p),
            None => {
                let stem = tag_stem(&loaded.path, "tag");
                PathBuf::from(stem).join("import_info")
            }
        };
        fs::create_dir_all(&root)
            .with_context(|| format!("create {}", root.display()))?;
        Some(root)
    };

    // Two entries can sanitize to one file (the same source imported twice,
    // or two drives once the drive is stripped). Refuse before writing
    // anything rather than let the last one overwrite the first.
    if let Some(root) = &dest_root {
        let targets: Vec<(usize, PathBuf)> = files
            .iter()
            .filter_map(|file| Some((file.index, root.join(file.relative_path().ok()?))))
            .collect();
        let paths: Vec<PathBuf> = targets.iter().map(|(_, p)| p.clone()).collect();
        if let Some((first, second)) = super::first_duplicate(&paths) {
            anyhow::bail!(
                "files [{}] and [{}] both extract to `{}`; nothing was written",
                targets[first].0,
                targets[second].0,
                paths[second].display(),
            );
        }
    }

    let mut total_compressed = 0u64;
    let mut total_decompressed = 0u64;
    let mut written = 0usize;
    let mut failed = 0usize;
    let mut refused = 0usize;
    let mut without_bytes = 0usize;
    let mut mismatched = 0usize;

    for file in &files {
        let (idx, path, zipped) = (file.index, &file.path, file.zipped);
        total_compressed += zipped.len() as u64;

        if list_only {
            println!(
                "  [{idx:>3}] {path} ({}/{} bytes, checksum={:08x})",
                zipped.len(),
                file.size,
                file.checksum,
            );
            continue;
        }

        // The tag names where its own bytes go, so the path is untrusted
        // data: `relative_path` makes it relative to `dest_root` or refuses
        // it. A refusal is reported and the other entries still extract.
        let rel = match file.relative_path() {
            Ok(rel) => rel,
            Err(why) => {
                refused += 1;
                eprintln!("  [{idx:>3}] {path}: refused — {why}");
                continue;
            }
        };
        let Some(root) = dest_root.as_ref() else { continue };
        let target = root.join(&rel);
        // Reach's shipped characters keep the path and size but strip the
        // data: there is nothing to extract, and zlib would only call it an
        // incomplete stream.
        if file.stores_no_bytes() {
            without_bytes += 1;
            eprintln!(
                "  [{idx:>3}] {path}: {} ({} bytes recorded)",
                blam_tags::tag_files::tag_import_definitions::NO_BYTES,
                file.size,
            );
            continue;
        }

        match file.write_to_checked(&target) {
            Ok(extracted) => {
                let decompressed_size = extracted.size;
                if let Some(mismatch) = extracted.mismatch {
                    mismatched += 1;
                    eprintln!("  {}: {mismatch}", target.display());
                }
                total_decompressed += decompressed_size;
                written += 1;
                println!(
                    "  {} ({} → {} bytes)",
                    target.display(),
                    zipped.len(),
                    decompressed_size,
                );
            }
            Err(e) => {
                failed += 1;
                eprintln!("  {}: decompress failed — {e}", target.display());
            }
        }
    }

    println!(
        "{} files: {} written ({} not matching their recorded size or checksum), {} failed, {} refused, {} stored no bytes; {} bytes compressed → {} bytes decompressed",
        files.len(),
        written,
        mismatched,
        failed,
        refused,
        without_bytes,
        total_compressed,
        total_decompressed,
    );

    if failed > 0 {
        anyhow::bail!("{failed} of {} files failed to decompress", files.len());
    }
    // A refused path means the tag asked to write outside the output folder.
    // Exiting non-zero keeps a scripted extraction from reporting success on a
    // partial tree.
    if refused > 0 {
        anyhow::bail!(
            "{refused} of {} files named a path outside the output folder",
            files.len()
        );
    }
    Ok(())
}
