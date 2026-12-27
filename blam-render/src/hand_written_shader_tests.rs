//! Every pass that a game has is drawn by that game's own shader. This test
//! counts the shader programs (vertex, pixel, compute) written by hand in this
//! crate and in `blam-shade`, and compares them with [`PROGRAMS`], which holds
//! a reason for each.
//!
//! It follows the `mod` lines from each crate's `lib.rs`, so it counts what is
//! compiled, tests and the shot harness left out. A source file that no `mod`
//! line reaches, or a shader file that no code names, fails it as well.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// The programs that no shader of a game can replace: the file, how many it
/// has, and why they are ours.
const PROGRAMS: &[(&str, usize, &str)] = &[
    // Views that no game has.
    ("blam-render/src/render/render_plain.rs", 21, "the look without game shaders: plain, wireframe, and the colors by cluster, instance and BSP"),
    ("blam-render/src/render/render_speartest.rs", 8, "the fixed functions that the 1999 Halo CE draws models and sprites with: it has no shaders; and the wireframe over its picture"),
    ("blam-render/src/render/render_debug.rs", 9, "the editor's lines, shapes and selection over the picture"),
    ("blam-render/src/render/render_debug_label_occlusion.rs", 2, "tests whether a label of the editor is hidden"),
    ("blam-render/src/render/studio_camouflage.rs", 2, "an object page's backdrop seen through camouflage"),
    // From the picture to the window or a file.
    ("blam-render/src/render/views/render_player_view.rs", 1, "a Halo 3 object page's depth between the planes that the game's soft fade has compiled in"),
    ("blam-render/src/render/screen_picture_end.rs", 2, "a page's coverage and sRGB after the game's composite, and the scaling of a zoomed picture"),
    ("blam-render/src/render/views/render_view.rs", 2, "puts the finished picture into its pane"),
    ("blam-render/src/main/screenshot.rs", 3, "a snapshot's transparency and its bloom"),
    // What wgpu makes a pass of and Direct3D does not.
    ("blam-render/src/rasterizer/rasterizer_occlusion_queries.rs", 6, "counts the pixels that a flare's test passes, in place of the hardware's queries"),
    ("blam-render/src/render/render_visibility_reach/query_gpu.rs", 2, "the boxes of Reach's visibility queries"),
    ("blam-render/src/rasterizer/rasterizer_wgsl.rs", 1, "the triangle over the whole target that our own passes share"),
    ("blam-render/src/render/render_screen_stages.rs", 3, "copies the depth and the stencil"),
    ("blam-render/src/render/screen_postprocess.rs", 4, "copies that turn, decode or encode the picture for a kit shader"),
    // What a game does in another way.
    ("blam-render/src/render/render_lightmap_shadows_dx9.rs", 2, "the shadow of a Halo 2 object page's own light"),
    // Mains around a kit's translated text. They shade nothing.
    ("blam-render/src/gpu_particle/stage_inputs.rs", 1, "no program: finds the main of a translated stage"),
    ("blam-render/src/interface/chud/chud_shader_definitions.rs", 3, "the look of bare bitmaps, and the main that calls the HUD's translated vertex stage and fits it to the picture"),
    ("blam-shade/src/hlsl/emit.rs", 1, "calls the translated HLSL function"),
    ("blam-shade/src/link_dx9.rs", 1, "calls the kit's vertex stage"),
    ("blam-shade/src/translate/blob_vertex_halo2.rs", 1, "calls the kit's vertex stage in front of a built-in pixel shader"),
    ("blam-shade/src/translate/decorator_vertex_shaders_halo2.rs", 2, "calls the kit's decorator stage, and finds the main it had"),
    ("blam-shade/src/translate/translate_halo1.rs", 1, "calls the translated Halo CE shader"),
    ("blam-shade/src/translate/translate_halo2.rs", 1, "calls the translated Halo 2 shader"),
    ("blam-shade/src/vertex_feed.rs", 1, "no program: finds the main of a translated stage"),
];

// ---------------------------------------------------------------------------
// Rust source

#[derive(Debug, PartialEq)]
enum Token {
    /// A name, a keyword or a number.
    Word(String),
    Mark(char),
    /// A string literal. Escapes are resolved as far as a shader's text needs.
    Text(String),
}

impl Token {
    fn is(&self, word: &str) -> bool {
        matches!(self, Self::Word(own) if own == word)
    }
}

fn in_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The tokens of `source` without comments and character literals.
fn tokens(source: &str) -> Vec<Token> {
    let chars: Vec<char> = source.chars().collect();
    let at = |index: usize| chars.get(index).copied().unwrap_or('\0');
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '/' if at(i + 1) == '/' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '/' if at(i + 1) == '*' => {
                let mut depth = 0;
                while i < chars.len() {
                    match (chars[i], at(i + 1)) {
                        ('/', '*') => (depth, i) = (depth + 1, i + 2),
                        ('*', '/') => (depth, i) = (depth - 1, i + 2),
                        _ => i += 1,
                    }
                    if depth == 0 {
                        break;
                    }
                }
            }
            '"' => {
                let mut text = String::new();
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' {
                        i += 1;
                        text.push(if at(i) == 'n' { '\n' } else { ' ' });
                    } else {
                        text.push(chars[i]);
                    }
                    i += 1;
                }
                i += 1;
                out.push(Token::Text(text));
            }
            // A character literal, or the quote of a lifetime.
            '\'' if at(i + 1) == '\\' => {
                i += 3;
                while i < chars.len() && chars[i] != '\'' {
                    i += 1;
                }
                i += 1;
            }
            '\'' if at(i + 2) == '\'' => i += 3,
            '\'' => i += 1,
            c if in_word(c) => {
                let start = i;
                while in_word(at(i)) {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                let hashes = chars[i..].iter().take_while(|&&c| c == '#').count();
                if matches!(word.as_str(), "r" | "br" | "cr") && at(i + hashes) == '"' {
                    let start = i + hashes + 1;
                    let ends = |end: usize| chars[end] == '"' && (1..=hashes).all(|hash| at(end + hash) == '#');
                    let end = (start..chars.len()).find(|&end| ends(end)).unwrap_or(chars.len());
                    out.push(Token::Text(chars[start..end].iter().collect()));
                    i = end + 1 + hashes;
                } else {
                    out.push(Token::Word(word));
                }
            }
            c if c.is_whitespace() => i += 1,
            c => {
                out.push(Token::Mark(c));
                i += 1;
            }
        }
    }
    out
}

/// The index after the bracket that closes the one at `open`.
fn after_group(tokens: &[Token], open: usize) -> usize {
    let mut depth = 0usize;
    for (index, token) in tokens.iter().enumerate().skip(open) {
        match token {
            Token::Mark('(' | '[' | '{') => depth += 1,
            Token::Mark(')' | ']' | '}') => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return index + 1;
                }
            }
            _ => {}
        }
    }
    tokens.len()
}

/// Whether what the attribute `body` stands on is there for tests alone, or for
/// the shot harness.
fn for_tests(body: &[Token]) -> bool {
    if !body.first().is_some_and(|word| word.is("cfg")) {
        return false;
    }
    let mut i = 1;
    while i < body.len() {
        match &body[i] {
            token if token.is("not") => i = after_group(body, i + 1),
            token if token.is("test") => return true,
            Token::Text(feature) if feature == "test-support" => return true,
            _ => i += 1,
        }
    }
    false
}

/// The index after the item, field or statement that starts at `at`.
fn after_item(tokens: &[Token], mut at: usize) -> usize {
    const ITEMS: [&str; 14] =
        ["async", "const", "enum", "extern", "fn", "impl", "macro_rules", "mod", "static", "struct", "trait", "type", "unsafe", "use"];
    while tokens.get(at) == Some(&Token::Mark('#')) {
        at = after_group(tokens, at + 1);
    }
    let mut first = at;
    if tokens.get(first).is_some_and(|word| word.is("pub")) {
        first += 1;
        if tokens.get(first) == Some(&Token::Mark('(')) {
            first = after_group(tokens, first);
        }
    }
    let item = tokens.get(first).is_some_and(|word| ITEMS.iter().any(|item| word.is(item)));
    while at < tokens.len() {
        match tokens[at] {
            Token::Mark('{') => return after_group(tokens, at),
            Token::Mark('(' | '[') => at = after_group(tokens, at),
            // The end of what holds a field or an argument.
            Token::Mark(')' | ']' | '}') => return at,
            Token::Mark(';') => return at + 1,
            Token::Mark(',') if !item => return at + 1,
            _ => at += 1,
        }
    }
    at
}

/// What a source file holds that matters here.
#[derive(Debug, Default)]
struct Source {
    /// Each string literal, and whether only tests have it.
    texts: Vec<(String, bool)>,
    modules: Vec<Module>,
}

/// A `mod name;`.
#[derive(Debug, PartialEq)]
struct Module {
    /// The modules of the same file round it.
    inside: Vec<String>,
    name: String,
    /// Its `#[path]`.
    path: Option<String>,
    test: bool,
}

fn read_source(text: &str) -> Source {
    let tokens = tokens(text);
    let mut out = Source::default();
    let mut scopes: Vec<Option<String>> = Vec::new();
    let mut path = None;
    // Up to here everything is for tests.
    let mut tests_end = 0;
    let mut i = 0;
    while i < tokens.len() {
        let test = i < tests_end;
        match &tokens[i] {
            Token::Mark('#') if tokens.get(i + 1) == Some(&Token::Mark('[')) => {
                let end = after_group(&tokens, i + 1);
                let body = &tokens[i + 2..end - 1];
                if !test && for_tests(body) {
                    tests_end = after_item(&tokens, end);
                }
                if let [name, Token::Mark('='), Token::Text(file)] = body
                    && name.is("path")
                {
                    path = Some(file.clone());
                }
                i = end;
                continue;
            }
            Token::Text(text) => out.texts.push((text.clone(), test)),
            Token::Mark('{') => scopes.push(None),
            Token::Mark('}') => {
                scopes.pop();
            }
            token if token.is("mod") => {
                let path = path.take();
                match (tokens.get(i + 1), tokens.get(i + 2)) {
                    (Some(Token::Word(name)), Some(Token::Mark(';'))) => {
                        let inside = scopes.iter().flatten().cloned().collect();
                        out.modules.push(Module { inside, name: name.clone(), path, test });
                    }
                    (Some(Token::Word(name)), Some(Token::Mark('{'))) => {
                        scopes.push(Some(name.clone()));
                        i += 3;
                        continue;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Shader text

fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('/') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = if rest.starts_with("//") {
            rest.find('\n')
        } else if rest.starts_with("/*") {
            rest.find("*/").map(|end| end + 2)
        } else {
            out.push('/');
            Some(1)
        };
        rest = end.map_or("", |end| &rest[end..]);
    }
    out + rest
}

/// How many entry points the shader text has: WGSL's `@vertex fn`, `@fragment
/// fn` and `@compute fn`, other attributes between them or not, and GLSL's
/// `void main() {`.
fn entry_points(text: &str) -> usize {
    let text = without_comments(text);
    let mut count = 0;
    for stage in ["@vertex", "@fragment", "@compute"] {
        count += text.match_indices(stage).filter(|&(at, _)| is_before_function(&text[at + stage.len()..])).count();
    }
    for (at, word) in text.match_indices("void") {
        count += usize::from(!text[..at].ends_with(in_word) && is_main(&text[at + word.len()..]));
    }
    count
}

fn is_before_function(mut rest: &str) -> bool {
    if rest.starts_with(in_word) {
        return false;
    }
    loop {
        rest = rest.trim_start();
        let Some(attribute) = rest.strip_prefix('@') else {
            return rest.strip_prefix("fn").is_some_and(|name| name.starts_with(char::is_whitespace));
        };
        rest = attribute.trim_start_matches(in_word).trim_start();
        if let Some(arguments) = rest.strip_prefix('(') {
            rest = arguments.split_once(')').map_or("", |(_, after)| after);
        }
    }
}

fn is_main(after_void: &str) -> bool {
    after_void.starts_with(char::is_whitespace)
        && after_void
            .trim_start()
            .strip_prefix("main")
            .and_then(|rest| rest.trim_start().strip_prefix('('))
            .and_then(|rest| rest.split_once(')'))
            .is_some_and(|(_, body)| body.trim_start().starts_with('{'))
}

// ---------------------------------------------------------------------------
// The crates

const SHADER_FILES: [&str; 6] = ["comp", "frag", "glsl", "hlsl", "vert", "wgsl"];

fn has_extension(path: &Path, of: &[&str]) -> bool {
    path.extension().and_then(|own| own.to_str()).is_some_and(|own| of.contains(&own))
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()))
}

/// What the `mod` lines of a crate reach.
#[derive(Default)]
struct Reached {
    /// Its source files, and the shader files that they name.
    files: BTreeSet<PathBuf>,
    /// Of the files that are compiled without tests.
    programs: BTreeMap<PathBuf, usize>,
}

impl Reached {
    /// `modules`: the folder that the file's own modules are in.
    fn visit(&mut self, file: &Path, modules: &Path, test: bool) {
        let source = read_source(&read(file));
        let folder = file.parent().expect("a source file is in a folder");
        self.files.insert(file.to_owned());
        for (text, for_tests) in &source.texts {
            let test = test || *for_tests;
            if !test {
                self.add(file, entry_points(text));
            }
            // A shader in a file of its own, for `include_str!`.
            if has_extension(Path::new(text), &SHADER_FILES) {
                let named = folder.join(text);
                if named.is_file() && self.files.insert(named.clone()) && !test {
                    self.add(&named, entry_points(&read(&named)));
                }
            }
        }
        for module in &source.modules {
            let test = test || module.test;
            let inner = module.inside.iter().fold(modules.to_owned(), |folder, name| folder.join(name));
            if let Some(path) = &module.path {
                let file = if module.inside.is_empty() { folder.join(path) } else { inner.join(path) };
                let modules = file.parent().expect("a source file is in a folder").to_owned();
                self.visit(&file, &modules, test);
            } else {
                let own = inner.join(&module.name);
                let flat = inner.join(format!("{}.rs", module.name));
                let file = if flat.is_file() { flat } else { own.join("mod.rs") };
                self.visit(&file, &own, test);
            }
        }
    }

    fn add(&mut self, file: &Path, count: usize) {
        if count > 0 {
            *self.programs.entry(file.to_owned()).or_default() += count;
        }
    }
}

/// Every file below `folder`.
fn files_below(folder: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(folder).unwrap_or_else(|why| panic!("{}: {why}", folder.display()));
    for entry in entries {
        let path = entry.unwrap_or_else(|why| panic!("{}: {why}", folder.display())).path();
        if path.is_dir() {
            files_below(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// What `found` and `listed` disagree about, a line for each file.
fn differences(found: &BTreeMap<String, usize>, listed: &[(&str, usize, &str)]) -> Vec<String> {
    let mut out = Vec::new();
    for (file, &count) in found {
        let known = listed.iter().find(|row| row.0 == file.as_str()).map_or(0, |row| row.1);
        if count > known {
            out.push(format!(
                "{file} has {count} hand-written shader programs and {known} are listed: draw the pass with the game's own shader (`ShaderPass::engine`, `link_dx9`, `H2BlobMaterial`), or, if no game has one, list it in PROGRAMS with the reason"
            ));
        } else if count < known {
            out.push(format!("{file} has {count} hand-written shader programs and {known} are listed: lower the count in PROGRAMS"));
        }
    }
    for (file, count, _) in listed {
        if !found.contains_key(*file) {
            out.push(format!("{file} has no hand-written shader program and {count} are listed: take it out of PROGRAMS"));
        }
    }
    out
}

/// The crates that hold shaders, each with its source folder and what its `mod`
/// lines reach.
fn crates() -> [(PathBuf, Reached); 2] {
    ["blam-render", "blam-shade"].map(|name| {
        let folder = workspace().join(name).join("src");
        let mut reached = Reached::default();
        reached.visit(&folder.join("lib.rs"), &folder, false);
        (folder, reached)
    })
}

fn workspace() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate is in the workspace")
}

/// `file` from the workspace's folder, with `/` on every system.
fn shown(file: &Path) -> String {
    let file = file.strip_prefix(workspace()).expect("a file of the workspace");
    file.components().map(|part| part.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/")
}

/// A pass that a game has is drawn by the game's shader. A new program of ours
/// needs a reason in [`PROGRAMS`].
#[test]
fn hand_written_shaders_are_listed_with_a_reason() {
    let found = crates().iter().flat_map(|(_, reached)| &reached.programs).map(|(file, &count)| (shown(file), count)).collect();
    let wrong = differences(&found, PROGRAMS);
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// A file that nothing compiles looks alive and is not.
#[test]
fn every_source_file_is_compiled() {
    let mut wrong = Vec::new();
    for (folder, reached) in crates() {
        let mut files = Vec::new();
        files_below(&folder, &mut files);
        files.sort();
        for file in files.iter().filter(|&file| !reached.files.contains(file)) {
            if has_extension(file, &["rs"]) {
                wrong.push(format!("{}: no `mod` line reaches it, so it is never compiled: delete it", shown(file)));
            } else if has_extension(file, &SHADER_FILES) {
                wrong.push(format!("{}: no code names this shader: delete it", shown(file)));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// Programs in comments and tests are not counted, those in strings are.
#[test]
fn only_shipped_strings_hold_programs() {
    let source = read_source(
        r####"
// "@vertex fn in_a_comment() {}"
/* "@vertex fn in_a_block() {}" /* nested */ "@vertex fn still() {}" */
const QUOTE: char = '"';
const ESCAPED: [char; 2] = ['\'', '\\'];
fn borrowed<'a>(text: &'a str) -> &'a str { text }
const PLAIN: &str = "\n@fragment\nfn fs() {}";
const RAW: &str = r##"
@vertex
fn vs() { "quoted"# }
"##;
#[cfg(test)]
const FIXTURE: &str = "@vertex fn fixture() {}";
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug)]
pub(crate) struct Harness<A, B> { text: [A; 2], more: B }
struct Mixed {
    #[cfg(test)]
    seen: Cell<u32>,
    text: &'static str,
}
#[cfg(not(test))]
const SHIPPED: &str = "void main() {}";
#[cfg(test)]
mod tests {
    const TEXT: &str = "@compute @workgroup_size(1) fn in_a_test() {}";
}
const LAST: &str = "@compute @workgroup_size(8, 8) fn last() {}";
"####,
    );
    let count = |test: bool| source.texts.iter().filter(|(_, own)| *own == test).map(|(text, _)| entry_points(text)).sum::<usize>();
    assert_eq!(count(false), 4, "{source:?}");
    assert_eq!(count(true), 2, "{source:?}");
}

#[test]
fn an_entry_point_is_a_stage_and_its_function() {
    for (text, count) in [
        ("@vertex fn vs() {}\n@fragment\nfn fs() {}", 2),
        ("@compute @workgroup_size(8, 8)\nfn a() {}", 1),
        ("@workgroup_size(8) @compute fn a() {}", 1),
        ("@fragment\nfn {name}(p: vec4<f32>) {{", 1),
        ("void main() {\n}", 1),
        ("void main()\n{{", 1),
        ("void main ( void ) {", 1),
        ("// @vertex fn vs() {}\n/* void main() {} */ let a = b / c;", 0),
        ("void main()", 0),
        ("void ce_main() {", 0),
        ("avoid main() {", 0),
        ("@fragment", 0),
        ("the @vertex stage", 0),
        ("@vertex_count fn a() {}", 0),
    ] {
        assert_eq!(entry_points(text), count, "{text}");
    }
}

#[test]
fn modules_are_followed_by_name_path_and_place() {
    let source = read_source(
        r##"
pub mod plain;
#[cfg(test)]
mod checks;
#[path = "main/mod.rs"]
pub mod main;
pub(crate) mod outer {
    pub mod inner;
}
fn after() { let mod_name = 1; }
#[cfg(any(test, feature = "test-support"))]
pub mod harness;
mod last;
"##,
    );
    let module = |inside: &[&str], name: &str, path: Option<&str>, test: bool| Module {
        inside: inside.iter().map(|&name| name.to_owned()).collect(),
        name: name.to_owned(),
        path: path.map(str::to_owned),
        test,
    };
    assert_eq!(
        source.modules,
        [
            module(&[], "plain", None, false),
            module(&[], "checks", None, true),
            module(&[], "main", Some("main/mod.rs"), false),
            module(&["outer"], "inner", None, false),
            module(&[], "harness", None, true),
            module(&[], "last", None, false),
        ]
    );
}

#[test]
fn a_program_without_a_reason_is_reported() {
    let listed = [("a.rs", 2, "ours"), ("b.rs", 1, "ours"), ("c.rs", 1, "ours")];
    let found = |files: &[(&str, usize)]| files.iter().map(|&(file, count)| (file.to_owned(), count)).collect::<BTreeMap<_, _>>();
    assert!(differences(&found(&[("a.rs", 2), ("b.rs", 1), ("c.rs", 1)]), &listed).is_empty());
    let wrong = differences(&found(&[("a.rs", 3), ("b.rs", 1), ("d.rs", 1)]), &listed);
    assert_eq!(wrong.len(), 3, "{wrong:?}");
    assert!(wrong[0].starts_with("a.rs has 3") && wrong[0].contains("the game's own shader") && wrong[0].contains("with the reason"));
    assert!(wrong[1].starts_with("d.rs has 1") && wrong[2].starts_with("c.rs has no"));
    assert!(differences(&found(&[("a.rs", 1), ("b.rs", 1), ("c.rs", 1)]), &listed)[0].ends_with("lower the count in PROGRAMS"));
}
