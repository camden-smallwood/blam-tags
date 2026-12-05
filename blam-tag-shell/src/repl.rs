//! Interactive shell.
//!
//! Wraps the same `Commands` dispatch that `main` uses for one-shot
//! mode, with two differences:
//!
//! 1. A [`CliContext`] persists across commands — one tag load, N
//!    edits, one save. Commands set [`crate::context::LoadedTag::dirty`]
//!    on mutation and the user decides when to `save`.
//! 2. Line preprocessing: tag-bound commands like `get` / `set` /
//!    `flag` don't need a file argument in REPL mode. The loop
//!    prepends [`CliContext::loaded`]'s path automatically before
//!    running the line through clap.
//!
//! REPL-only verbs (`open`, `close`, `save`, `revert`, `exit`, `help`,
//! and the others in [`REPL_VERBS`]) are handled directly without going
//! through clap.

use std::io::{self, BufRead, Write};

use anyhow::Result;
use clap::Parser;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;

use crate::context::CliContext;
use crate::{dispatch, Cli};

const BINARY_NAME: &str = "blam-tag-shell";

pub fn run(ctx: &mut CliContext, initial_tag: Option<&str>) -> Result<()> {
    // Edits wait for `save`: set before anything is loaded, so every tag the
    // session opens carries it.
    ctx.defer_saves = true;
    if let Some(path) = initial_tag {
        ctx.load(path)?;
    }

    let history_path = dirs::home_dir().map(|h| h.join(".blam-tag-shell-history"));

    let mut rl = DefaultEditor::new()?;
    if let Some(p) = &history_path {
        let _ = rl.load_history(p);
    }

    print_banner();

    loop {
        let line = match rl.readline(&prompt_for(ctx)) {
            Ok(line) => line,
            Err(ReadlineError::Eof) => {
                // Ctrl-D / pipe-close. No way to prompt; just warn
                // about unsaved changes and exit cleanly.
                if ctx.loaded.as_ref().is_some_and(|l| l.dirty) {
                    eprintln!("\nwarning: exiting with unsaved changes");
                } else {
                    println!();
                }
                break;
            }
            Err(ReadlineError::Interrupted) => {
                // ^C: clear the current line, keep the REPL running.
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(trimmed);

        match handle_line(ctx, trimmed) {
            LineOutcome::Continue => {}
            LineOutcome::Exit => break,
            LineOutcome::Error(e) => {
                // clap errors carry their own `error:` prefix; anyhow
                // errors from our code don't. The alternate form keeps
                // the cause chain ("failed to read x: No such file"),
                // as one-shot mode shows it.
                eprintln!("{e:#}");
            }
        }
    }

    if let Some(p) = &history_path {
        let _ = rl.save_history(p);
    }

    Ok(())
}

enum LineOutcome {
    Continue,
    Exit,
    Error(anyhow::Error),
}

/// A verb the REPL handles itself instead of passing to clap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplVerb {
    Exit,
    Help,
    Open,
    Close,
    Save,
    Revert,
    EditBlock,
    Back,
    ExitTo,
    Pwd,
    Repl,
}

/// Every word the REPL intercepts before clap sees the line, aliases
/// included. `parity.toml` lists each one; a test checks the two agree.
pub(crate) const REPL_VERBS: &[(&str, ReplVerb)] = &[
    ("exit", ReplVerb::Exit),
    ("quit", ReplVerb::Exit),
    ("help", ReplVerb::Help),
    ("?", ReplVerb::Help),
    ("open", ReplVerb::Open),
    ("close", ReplVerb::Close),
    ("save", ReplVerb::Save),
    ("revert", ReplVerb::Revert),
    ("edit-block", ReplVerb::EditBlock),
    ("cd", ReplVerb::EditBlock),
    ("back", ReplVerb::Back),
    ("exit-to", ReplVerb::ExitTo),
    ("pwd", ReplVerb::Pwd),
    ("repl", ReplVerb::Repl),
];

fn repl_verb(word: &str) -> Option<ReplVerb> {
    REPL_VERBS.iter().find(|(name, _)| *name == word).map(|(_, verb)| *verb)
}

/// Split a REPL line into words at unquoted whitespace. Single and double
/// quotes group a word and are removed; a backslash is always literal.
///
/// POSIX splitting (`shlex`) drops an unquoted backslash, but tag paths are
/// spelled with them, and `get` prints references that way: pasting
/// `objects\weapons\rifle\rifle.weapon` back stored `objectsweaponsriflerifle`,
/// and `open C:\tags\x.biped` opened `C:tagsx.biped`. `None` when a quote is
/// left open.
fn split_line(line: &str) -> Option<Vec<String>> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    for character in line.chars() {
        match quote {
            Some(open) if character == open => quote = None,
            Some(_) => word.push(character),
            None if character == '"' || character == '\'' => {
                quote = Some(character);
                in_word = true;
            }
            None if character.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut word));
                    in_word = false;
                }
            }
            None => {
                word.push(character);
                in_word = true;
            }
        }
    }
    if quote.is_some() {
        return None;
    }
    if in_word {
        words.push(word);
    }
    Some(words)
}

fn handle_line(ctx: &mut CliContext, line: &str) -> LineOutcome {
    let Some(words) = split_line(line) else {
        return LineOutcome::Error(anyhow::anyhow!("unbalanced quotes"));
    };
    if words.is_empty() {
        return LineOutcome::Continue;
    }

    let verb = words[0].as_str();
    let rest = &words[1..];

    let Some(verb) = repl_verb(verb) else {
        return match dispatch_via_clap(ctx, &words) {
            Ok(()) => LineOutcome::Continue,
            Err(e) => LineOutcome::Error(e),
        };
    };

    let result: Result<_, anyhow::Error> = match verb {
        ReplVerb::Exit => {
            return if rest.is_empty() || rest[0] != "--force" {
                if confirm_discard_dirty(ctx, "exit") { LineOutcome::Exit } else { LineOutcome::Continue }
            } else {
                LineOutcome::Exit
            };
        }
        ReplVerb::Help => { print_help(ctx); return LineOutcome::Continue; }
        ReplVerb::Open => repl_open(ctx, rest),
        ReplVerb::Close => repl_close(ctx),
        ReplVerb::Save => repl_save(ctx, rest),
        ReplVerb::Revert => repl_revert(ctx),
        ReplVerb::EditBlock => repl_edit_block(ctx, rest),
        ReplVerb::Back => repl_back(ctx),
        ReplVerb::ExitTo => repl_exit_to(ctx, rest),
        ReplVerb::Pwd => { print_pwd(ctx); Ok(()) }
        ReplVerb::Repl => Err(anyhow::anyhow!("already in a REPL")),
    };

    match result {
        Ok(()) => LineOutcome::Continue,
        Err(e) => LineOutcome::Error(e),
    }
}

fn dispatch_via_clap(ctx: &mut CliContext, words: &[String]) -> Result<()> {
    // REPL parsing has to disambiguate two flavors of verb without
    // hardcoding a list:
    //
    //  - Tag-bound verbs (`inspect`, `get`, `set`, `flag`, …) require
    //    a `<file>` positional. The REPL fills it in from the loaded
    //    tag so users don't retype the path on every command.
    //  - Corpus verbs (`list`, `find`, `layout-diff`, …) take a
    //    different first positional (`<dir>`/`<file_a>`/etc.) and
    //    don't accept the loaded path.
    //
    // When the user types `inspect materials[0]`, clap will *happily*
    // parse that as `file="materials[0]", path=None` — which silently
    // dumps the root instead of drilling into the element. To avoid
    // that trap we prefer the injected form when a tag is loaded:
    // try `<verb> <loaded-path> <user-args...>` first, and fall back
    // to the as-typed parse only if injection fails (which is what
    // happens for corpus verbs whose signature can't accept the
    // extra positional).
    let raw: Vec<String> = std::iter::once(BINARY_NAME.to_string())
        .chain(words.iter().cloned())
        .collect();

    // Only a verb whose first positional is the tag `file` gets the loaded
    // path; a corpus verb typed with an argument missing would otherwise
    // have the tag path filled into its own slot and run on it.
    if let Some(loaded) = ctx.loaded.as_ref()
        && takes_loaded_tag(&words[0])
    {
        let mut injected = raw.clone();
        injected.insert(2, loaded.path.to_string_lossy().into_owned());
        if let Ok(cli) = Cli::try_parse_from(&injected) {
            return dispatch_parsed(ctx, cli);
        }
    }

    match Cli::try_parse_from(&raw) {
        Ok(cli) => dispatch_parsed(ctx, cli),
        Err(e) => Err(e.into()),
    }
}

/// Whether `verb` (a subcommand name or alias) takes the tag file as its
/// first positional, read from clap's own definition so a new verb needs
/// no list kept by hand.
fn takes_loaded_tag(verb: &str) -> bool {
    use clap::CommandFactory;
    Cli::command()
        .find_subcommand(verb)
        .and_then(|sub| sub.get_positionals().next().map(|arg| arg.get_id() == "file"))
        .unwrap_or(false)
}

/// Run a parsed line. The session's game, index and cache were fixed at
/// startup, so a global `--game`/`--cache` on one line is refused rather
/// than parsed and ignored.
fn dispatch_parsed(ctx: &mut CliContext, cli: Cli) -> Result<()> {
    if cli.game.is_some() || cli.cache.is_some() {
        anyhow::bail!("--game and --cache apply to the whole session; restart the REPL to change them");
    }
    dispatch(ctx, cli.command, false)
}

fn repl_open(ctx: &mut CliContext, rest: &[String]) -> Result<()> {
    let path = rest.first().ok_or_else(|| anyhow::anyhow!("usage: open <tag-path>"))?;
    if !confirm_discard_dirty(ctx, "open") {
        return Ok(());
    }
    ctx.load(path)?;
    Ok(())
}

fn repl_close(ctx: &mut CliContext) -> Result<()> {
    if ctx.loaded.is_none() {
        anyhow::bail!("no tag loaded");
    }
    if !confirm_discard_dirty(ctx, "close") {
        return Ok(());
    }
    ctx.loaded = None;
    Ok(())
}

fn repl_save(ctx: &mut CliContext, rest: &[String]) -> Result<()> {
    let loaded = ctx.loaded_mut("save")?;
    let dest = rest.first().map(std::path::Path::new);
    let target = loaded.save(dest)?;
    println!("saved to {}", target.display());
    Ok(())
}

fn repl_revert(ctx: &mut CliContext) -> Result<()> {
    let path = {
        let loaded = ctx.loaded("revert")?;
        loaded.path.clone()
    };
    ctx.load(path)?;
    println!("reverted to on-disk contents");
    Ok(())
}

fn repl_edit_block(ctx: &mut CliContext, rest: &[String]) -> Result<()> {
    let target = rest.first().ok_or_else(|| anyhow::anyhow!("usage: edit-block <path>"))?;

    // Unix-cd semantics: leading `/` resets to absolute. The nav
    // stores one segment per `/`-separated component so `back`
    // always undoes exactly one step.
    let (absolute, body) = match target.strip_prefix('/') {
        Some(rest) => (true, rest),
        None => (false, target.as_str()),
    };
    let new_segments: Vec<String> = body.split('/').filter(|s| !s.is_empty()).map(String::from).collect();
    if new_segments.is_empty() {
        if absolute {
            // `cd /`: back to the tag's root.
            ctx.nav.clear();
            return Ok(());
        }
        anyhow::bail!("empty edit-block target");
    }

    // `..` steps up one level, as in a shell.
    let mut prospective: Vec<String> = if absolute { Vec::new() } else { ctx.nav.clone() };
    for segment in new_segments {
        if segment == ".." {
            if prospective.pop().is_none() {
                anyhow::bail!("already at the tag's root");
            }
        } else {
            prospective.push(segment);
        }
    }
    if prospective.is_empty() {
        ctx.nav.clear();
        return Ok(());
    }
    let prospective_path = prospective.join("/");

    let loaded = ctx.loaded("edit-block")?;
    let root = loaded.tag.root();
    let field = root
        .field_path(&prospective_path)
        .ok_or_else(|| anyhow::anyhow!("field '{}' not found", prospective_path))?;
    let navigable = field.as_struct().is_some()
        || field.as_block().is_some()
        || field.as_array().is_some()
        || field.as_resource().and_then(|r| r.as_struct()).is_some();
    if !navigable {
        if let Some(resource) = field.as_resource() {
            anyhow::bail!(
                "field '{}' is a {:?} pageable_resource — only Exploded resources can be navigated",
                prospective_path,
                resource.kind(),
            );
        }
        anyhow::bail!("field '{}' is not a navigable struct / block / array / pageable_resource", prospective_path);
    }
    // `field_path` ignores the last segment's `[i]`, and a bare block or
    // array segment would silently mean element 0, so the element is
    // named explicitly and checked by descending into it.
    let last = prospective.last().map_or("", String::as_str);
    if (field.as_block().is_some() || field.as_array().is_some()) && !last.ends_with(']') {
        anyhow::bail!("'{}' is a block or array: name an element, e.g. `{}[0]`", prospective_path, last);
    }
    if root.descend(&prospective_path).is_none() {
        anyhow::bail!("'{}' does not resolve (is the element index in range?)", prospective_path);
    }

    ctx.nav = prospective;
    Ok(())
}

fn repl_back(ctx: &mut CliContext) -> Result<()> {
    if ctx.nav.is_empty() {
        anyhow::bail!("already at the tag root");
    }
    ctx.nav.pop();
    Ok(())
}

fn repl_exit_to(ctx: &mut CliContext, rest: &[String]) -> Result<()> {
    let target = rest.first().ok_or_else(|| anyhow::anyhow!("usage: exit-to <segment|root|tag>"))?;

    if matches!(target.as_str(), "root" | "tag" | "/") {
        ctx.nav.clear();
        return Ok(());
    }

    // The deepest segment equal to `target` stays as the tail. Only with no
    // exact match does a segment containing it count, and then it must be
    // the only one, so a short name can't pick an arbitrary tail.
    if let Some(at) = ctx.nav.iter().rposition(|segment| segment == target) {
        ctx.nav.truncate(at + 1);
        return Ok(());
    }
    let containing: Vec<usize> = ctx.nav.iter().enumerate().filter(|(_, s)| s.contains(target.as_str())).map(|(i, _)| i).collect();
    if containing.len() > 1 {
        anyhow::bail!("`{target}` is part of {} segments in the nav path; name one exactly", containing.len());
    }
    let mut saved = ctx.nav.clone();
    while let Some(last) = saved.last() {
        if last.contains(target.as_str()) {
            ctx.nav = saved;
            return Ok(());
        }
        saved.pop();
    }
    anyhow::bail!("no nav segment matching '{target}'");
}

fn print_pwd(ctx: &CliContext) {
    if ctx.nav.is_empty() {
        println!("/");
    } else {
        println!("/{}", ctx.nav.join("/"));
    }
}

fn prompt_for(ctx: &CliContext) -> String {
    let game = ctx.game.as_deref().unwrap_or("blam");
    match &ctx.loaded {
        None => format!("{game}> "),
        Some(loaded) => {
            let name = loaded
                .path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("?");
            let dirty = if loaded.dirty { "*" } else { "" };
            if ctx.nav.is_empty() {
                format!("{game} :: {name}{dirty}> ")
            } else {
                format!("{game} :: {name}{dirty}/{nav}> ", nav = ctx.nav.join("/"))
            }
        }
    }
}

fn print_banner() {
    println!("blam-tag-shell REPL — type `help` for commands, Ctrl-D to exit");
}

fn print_help(ctx: &CliContext) {
    println!("Session verbs:");
    println!("  open <path>         load a tag");
    println!("  close               close the current tag");
    println!("  save [path]         write the current tag (to `path` or back to the source)");
    println!("  revert              reload the current tag from disk, discarding edits");
    println!("  help                show this message");
    println!("  exit / quit         leave the REPL");
    println!();
    println!("Navigation:");
    println!("  edit-block <path>   push a sub-struct / block-element / array-element onto nav");
    println!("                      (aliased `cd`; leading `/` resets to absolute)");
    println!("  back                pop one level");
    println!("  exit-to <name>      pop until the named segment is the tail; `exit-to root` clears");
    println!("  pwd                 show the current nav path");
    println!();
    println!("Tag commands (omit the file arg, interpreted relative to nav):");
    println!("  header, inspect, get, set, flag, options, block, deps, export, check");
    println!();
    println!("Directory / corpus commands:");
    println!("  list <dir> [...]        walk a directory for tags");
    println!("  find <dir> <value>      deep value search");
    println!("  layout-diff <a> <b>     compare two tags' schemas");
    println!("  data-diff <a> <b>       compare two tags' values");
    println!();
    if let Some(loaded) = &ctx.loaded {
        println!(
            "Loaded: {} ({})",
            loaded.path.display(),
            if loaded.dirty { "unsaved changes" } else { "clean" },
        );
        if !ctx.nav.is_empty() {
            println!("Nav:    /{}", ctx.nav.join("/"));
        }
    } else {
        println!("No tag loaded.");
    }
}

/// Return `true` if the caller should proceed with the discarding
/// operation (exit, open-new, close). Prompts the user if the loaded
/// tag is dirty; non-interactive stdin answers no, so piped scripts keep the
/// edits.
fn confirm_discard_dirty(ctx: &CliContext, action: &str) -> bool {
    let Some(loaded) = &ctx.loaded else { return true };
    if !loaded.dirty {
        return true;
    }
    print!(
        "`{}` has unsaved changes. {} anyway? [y/N] ",
        loaded.path.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
        action,
    );
    let _ = io::stdout().flush();

    let stdin = io::stdin();
    // With piped input the next line is the script's next command, not an
    // answer; keep the edits rather than eat it.
    if !std::io::IsTerminal::is_terminal(&stdin) {
        println!("no (input is not a terminal; save or revert first)");
        return false;
    }
    let mut line = String::new();
    if stdin.lock().read_line(&mut line).is_err() {
        return false;
    }
    matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

#[cfg(test)]
mod tests {
    use super::split_line;

    fn nav(segments: &[&str]) -> crate::context::CliContext {
        let mut ctx = crate::context::CliContext::new(None, None).unwrap();
        ctx.nav = segments.iter().map(|s| (*s).to_owned()).collect();
        ctx
    }

    #[test]
    fn exit_to_prefers_an_exact_segment_over_a_tail_that_contains_it() {
        let mut ctx = nav(&["unit", "seats[0]", "unit camera"]);
        super::repl_exit_to(&mut ctx, &["unit".to_owned()]).unwrap();
        assert_eq!(ctx.nav, ["unit"]);
        let mut ctx = nav(&["alpha", "beta", "gamma"]);
        assert!(super::repl_exit_to(&mut ctx, &["a".to_owned()]).is_err(), "a short name in several segments is ambiguous");
    }

    #[test]
    fn cd_slash_returns_to_the_root() {
        let mut ctx = nav(&["unit", "seats[0]"]);
        super::repl_edit_block(&mut ctx, &["/".to_owned()]).unwrap();
        assert!(ctx.nav.is_empty());
    }

    fn with_materials(elements: usize) -> crate::context::CliContext {
        let mut tag = blam_tags::TagFile::new("../definitions/halo3_mcc/collision_model.json").expect("a new tag");
        for _ in 0..elements {
            tag.root_mut()
                .field_path_mut("materials")
                .and_then(|mut field| field.as_block_mut().map(|mut block| block.add_element()))
                .expect("a materials block to add to");
        }
        let mut ctx = nav(&[]);
        ctx.loaded = Some(crate::context::LoadedTag {
            path: "tag.collision_model".into(),
            tag,
            dirty: false,
            defer: true,
        });
        ctx
    }

    #[test]
    fn cd_into_a_block_element_past_its_end_is_refused() {
        let mut ctx = with_materials(3);
        assert!(super::repl_edit_block(&mut ctx, &["materials[99]".to_owned()]).is_err());
        assert!(super::repl_edit_block(&mut ctx, &["materials".to_owned()]).is_err(), "a bare block means no element");
        assert!(ctx.nav.is_empty());
        super::repl_edit_block(&mut ctx, &["materials[2]".to_owned()]).unwrap();
        assert_eq!(ctx.nav, ["materials[2]"]);
    }

    #[test]
    fn get_and_inspect_refuse_an_element_past_the_end() {
        let mut ctx = with_materials(3);
        assert!(crate::commands::get::run(&mut ctx, "materials[99]", true, false, false).is_err());
        assert!(crate::commands::get::run(&mut ctx, "materials[1]", true, false, false).is_ok());
        let filters = crate::commands::inspect::InspectFilters { names: Vec::new(), excludes: Vec::new(), value: None };
        assert!(crate::commands::inspect::run(&mut ctx, Some("materials[99]"), false, false, false, &filters).is_err());
    }

    #[test]
    fn only_tag_bound_verbs_get_the_loaded_path() {
        for verb in ["inspect", "get", "set", "block", "export", "extract-bitmap"] {
            assert!(super::takes_loaded_tag(verb), "{verb}");
        }
        for verb in ["list", "find", "layout-diff", "data-diff", "new", "import", "no-such-verb"] {
            assert!(!super::takes_loaded_tag(verb), "{verb}");
        }
    }

    #[test]
    fn a_backslash_in_a_repl_line_is_kept() {
        assert_eq!(
            split_line(r"set weapon objects\weapons\rifle\rifle.weapon").unwrap(),
            ["set", "weapon", r"objects\weapons\rifle\rifle.weapon"]
        );
        assert_eq!(split_line(r"open C:\tags\x.biped").unwrap(), ["open", r"C:\tags\x.biped"]);
        assert_eq!(
            split_line(r#"set name "two words" 'a\b' """#).unwrap(),
            ["set", "name", "two words", r"a\b", ""]
        );
        assert_eq!(split_line("  ").unwrap(), Vec::<String>::new());
        assert!(split_line("set \"open").is_none());
    }
}
