//! Optional-stream management: `add-dependency-list`,
//! `remove-dependency-list`, `rebuild-dependency-list`,
//! `add-import-info`, `remove-import-info`,
//! `add-asset-depot-storage`, `remove-asset-depot-storage`.
//!
//! Load-modify-save mirroring `set` / `flag`. Stream schemas live at
//! `definitions/<game>/{tag_dependency_list,tag_import_information,
//! asset_depot_storage}.json`.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};

use crate::context::CliContext;

fn schema_path(game: &str, stem: &str) -> PathBuf {
    crate::context::CliContext::definitions_path(game, &format!("{stem}.json"))
}

fn require_schema(game: &str, stem: &str, kind: &str) -> Result<PathBuf> {
    let path = schema_path(game, stem);
    if !path.exists() {
        return Err(anyhow!(
            "{kind} schema not found at {} (check that definitions/{}/ is populated)",
            path.display(),
            game,
        ));
    }
    Ok(path)
}

/// The optional streams a tag file can carry.
#[derive(Clone, Copy)]
enum Stream {
    DependencyList,
    ImportInfo,
    AssetDepotStorage,
}

impl Stream {
    fn label(self) -> &'static str {
        match self {
            Stream::DependencyList => "dependency-list",
            Stream::ImportInfo => "import-info",
            Stream::AssetDepotStorage => "asset-depot-storage",
        }
    }

    fn schema_stem(self) -> &'static str {
        match self {
            Stream::DependencyList => "tag_dependency_list",
            Stream::ImportInfo => "tag_import_information",
            Stream::AssetDepotStorage => "asset_depot_storage",
        }
    }

    fn present(self, tag: &blam_tags::TagFile) -> bool {
        match self {
            Stream::DependencyList => tag.dependency_list().is_some(),
            Stream::ImportInfo => tag.import_info().is_some(),
            Stream::AssetDepotStorage => tag.asset_depot_storage().is_some(),
        }
    }
}

/// A classic (CE / H2) tag file holds only its tag stream, so an optional
/// stream added in memory would be dropped on save without a word.
fn refuse_classic(tag: &blam_tags::TagFile, command: &str) -> Result<()> {
    if tag.classic_engine().is_some() {
        return Err(anyhow!("`{command}`: classic tags have no optional streams"));
    }
    Ok(())
}

fn report_commit(commit: Option<crate::context::Commit>) {
    if let Some(commit) = commit.filter(|commit| commit.redirected) {
        println!("saved to {}", commit.target.display());
    }
}

/// Attach an empty stream, unless one is already there (left as it is,
/// and nothing is written).
fn add_stream(ctx: &mut CliContext, output: Option<&str>, stream: Stream, command: &str) -> Result<()> {
    let game = ctx.require_game(stream.label())?;
    let schema = require_schema(game, stream.schema_stem(), stream.label())?;
    let loaded = ctx.loaded_mut(command)?;
    refuse_classic(&loaded.tag, command)?;
    if stream.present(&loaded.tag) {
        println!("{} stream already present; left as it is", stream.label());
        return Ok(());
    }
    let added = match stream {
        Stream::DependencyList => loaded.tag.add_dependency_list(&schema),
        Stream::ImportInfo => loaded.tag.add_import_info(&schema),
        Stream::AssetDepotStorage => loaded.tag.add_asset_depot_storage(&schema),
    };
    added.map_err(|e| anyhow!("{command} failed: {e}"))?;
    let commit = loaded.persist(output.map(Path::new))?;
    println!("attached empty {} stream", stream.label());
    report_commit(commit);
    Ok(())
}

/// Drop a stream, or say there was none (and write nothing).
fn remove_stream(ctx: &mut CliContext, output: Option<&str>, stream: Stream, command: &str) -> Result<()> {
    let loaded = ctx.loaded_mut(command)?;
    if !stream.present(&loaded.tag) {
        println!("no {} stream to remove", stream.label());
        return Ok(());
    }
    match stream {
        Stream::DependencyList => loaded.tag.remove_dependency_list(),
        Stream::ImportInfo => loaded.tag.remove_import_info(),
        Stream::AssetDepotStorage => loaded.tag.remove_asset_depot_storage(),
    }
    let commit = loaded.persist(output.map(Path::new))?;
    println!("removed {} stream", stream.label());
    report_commit(commit);
    Ok(())
}

/// Attach an empty `want` (dependency-list) stream to the loaded
/// tag. No-op if one is already present.
pub fn add_dependency_list(ctx: &mut CliContext, output: Option<&str>) -> Result<()> {
    add_stream(ctx, output, Stream::DependencyList, "add-dependency-list")
}

/// Drop the `want` stream from the loaded tag if present.
pub fn remove_dependency_list(ctx: &mut CliContext, output: Option<&str>) -> Result<()> {
    remove_stream(ctx, output, Stream::DependencyList, "remove-dependency-list")
}

/// Walk the tag's data, collect every non-null non-`impo`
/// `tag_reference`, and write one entry per ref into `want`.
/// Creates the stream first if missing.
pub fn rebuild_dependency_list(ctx: &mut CliContext, output: Option<&str>) -> Result<()> {
    let game = ctx.require_game("dependency-list")?;
    let schema = require_schema(game, "tag_dependency_list", "dependency-list")?;
    let loaded = ctx.loaded_mut("rebuild-dependency-list")?;
    refuse_classic(&loaded.tag, "rebuild-dependency-list")?;
    loaded.tag
        .rebuild_dependency_list(&schema)
        .map_err(|e| anyhow!("rebuild-dependency-list failed: {e}"))?;
    let count = loaded
        .tag
        .dependency_list()
        .and_then(|r| r.field_path("dependencies"))
        .and_then(|f| f.as_block().map(|b| b.len()))
        .unwrap_or(0);
    let commit = loaded.persist(output.map(Path::new))?;
    println!("rebuilt dependency-list ({} entries)", count);
    report_commit(commit);
    Ok(())
}

/// Attach an empty `info` (import-info) stream. No-op if one is
/// already present. Caller populates build / version / culprit /
/// import-date / files / events fields via `set` afterward.
pub fn add_import_info(ctx: &mut CliContext, output: Option<&str>) -> Result<()> {
    add_stream(ctx, output, Stream::ImportInfo, "add-import-info")
}

/// Drop the `info` stream from the loaded tag if present.
pub fn remove_import_info(ctx: &mut CliContext, output: Option<&str>) -> Result<()> {
    remove_stream(ctx, output, Stream::ImportInfo, "remove-import-info")
}

/// Attach an empty `assd` (asset-depot-storage / tag-editor icon)
/// stream. Zero presence in the observed H3/Reach corpus, kept for
/// completeness.
pub fn add_asset_depot_storage(ctx: &mut CliContext, output: Option<&str>) -> Result<()> {
    add_stream(ctx, output, Stream::AssetDepotStorage, "add-asset-depot-storage")
}

/// Drop the `assd` stream from the loaded tag if present.
pub fn remove_asset_depot_storage(ctx: &mut CliContext, output: Option<&str>) -> Result<()> {
    remove_stream(ctx, output, Stream::AssetDepotStorage, "remove-asset-depot-storage")
}
