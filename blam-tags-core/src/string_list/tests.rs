use std::path::{Path, PathBuf};

use crate::tag_files::tag_files_dx9::{ClassicHeader, read_classic_tag_file};
use crate::game::GameId;
use crate::tag_files::tag_group_layout::TagLayout;
use crate::TagFile;

use super::*;

fn definitions() -> PathBuf {
    Path::new("../definitions").to_path_buf()
}

/// A game's string text syntax, from the definitions.
fn game_syntax(game: &str) -> TextSyntax {
    TextSyntax::load(definitions().join(game)).unwrap_or_else(|error| panic!("{game}: {error}"))
}

fn game_dir(game: GameId) -> &'static str {
    game.as_str()
}

fn new_tag(game: &str, group: &str) -> TagFile {
    let path = definitions().join(game).join(format!("{group}.json"));
    TagFile::new(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn a_tag_of_another_group_is_not_read_as_a_string_list() {
    for (game, group) in [("halo4_mcc", "user_interface_hud_globals_definition"), ("halo4_mcc", "cui_screen")] {
        let tag = new_tag(game, group);
        assert!(read_string_list(&tag).is_none(), "{game} {group} has string references but is not a string list");
    }
}

#[test]
fn a_batch_of_edits_reports_how_many_it_made() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    let first = read_string_list(&tag).unwrap().new_entry();
    let mut second = first.clone();
    second.id = Some("second".to_owned());
    let edits = [
        StringListEdit::Insert { at: 0, entries: vec![first] },
        StringListEdit::Insert { at: 1, entries: vec![second] },
    ];
    let summary = apply_string_list_edits(&mut tag, None, &edits).unwrap();
    assert_eq!(summary, "2 edits");
}

/// What [`parse_shown`] returns for text refused only at bytes `start..end`.
fn refused(start: usize, end: usize) -> Result<String, Vec<std::ops::Range<usize>>> {
    Err(vec![std::ops::Range { start, end }])
}

fn h3() -> TextSyntax {
    game_syntax("halo3_mcc")
}

fn reach() -> TextSyntax {
    game_syntax(game_dir(GameId::HaloReach))
}

#[test]
fn known_tables_have_their_tools_counts() {
    // Each tool's table, less the `&` entry `&&` uses.
    let counts = [
        (GameId::Halo2, 184),
        (GameId::Halo3, 167),
        (GameId::Halo3Odst, 187),
        (GameId::HaloReach, 157),
    ];
    for (game, count) in counts {
        assert_eq!(game_syntax(game_dir(game)).glyph_names().len(), count, "{game:?}");
    }
    assert!(game_syntax(game_dir(GameId::Halo4)).glyph_names().is_empty());
    assert!(!game_syntax(game_dir(GameId::HaloCe)).has_glyphs());
}

#[test]
fn escapes_and_glyphs_read_as_the_tool_reads_them() {
    let syntax = h3();
    assert_eq!(
        parse_shown(r#"Press &a_button to \"board\"\nthe &&Warthog\\"#, &syntax),
        Ok("Press \u{E100} to \"board\"\nthe &Warthog\\".to_owned())
    );
    assert_eq!(parse_shown("&U+E45B&U+0041", &syntax), Ok("\u{E45B}A".to_owned()));
    // The editor takes the longest name in every game; Halo 3's tool would
    // take the first (see `strings_files_follow_each_tools_rule`).
    assert_eq!(parse_shown("&stick_move_forward", &syntax), Ok("\u{E45B}".to_owned()));
    assert_eq!(parse_shown("&stick_move_forward", &reach()), Ok("\u{E468}".to_owned()));
}

#[test]
fn what_the_tool_refuses_is_marked() {
    let syntax = h3();
    assert_eq!(parse_shown("News & Updates", &syntax), refused(5, 6));
    assert_eq!(parse_shown("&bogus_name here", &syntax), refused(0, 11));
    // `\&` is not an escape: a literal `&` is `&&`.
    assert_eq!(parse_shown(r"a \& b", &syntax), refused(2, 4));
    assert_eq!(parse_shown("&u+E100", &syntax), refused(0, 2));
    assert_eq!(parse_shown("&U+E10", &syntax), refused(0, 2));
    assert_eq!(parse_shown("trailing \\", &syntax), refused(9, 10));
}

#[test]
fn surrogate_escapes_pair_into_one_character_or_are_refused_alone() {
    let syntax = h3();
    assert_eq!(parse_shown("&U+D83D&U+DE00", &syntax), Ok("\u{1F600}".to_owned()));
    assert_eq!(parse_shown("&U+D800", &syntax), refused(0, 7));
    assert_eq!(parse_shown("&U+DE00", &syntax), refused(0, 7));
}

#[test]
fn halo_ce_text_has_no_glyphs() {
    let syntax = game_syntax(game_dir(GameId::HaloCe));
    assert_eq!(parse_shown("Films & Clips &a_button", &syntax), Ok("Films & Clips &a_button".to_owned()));
    assert_eq!(format_shown("A & B\r\n", &syntax), "A & B\\r\\n");
}

#[test]
fn every_glyph_shows_as_text_that_reads_back() {
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4] {
        let syntax = game_syntax(game_dir(game));
        let mut values: Vec<u16> = syntax.glyph_names().iter().map(|&(_, value)| value).collect();
        // Glyphs no table names, as the shipped tags hold them.
        values.extend([0xE033, 0xF076, 0x0001]);
        for value in values {
            let glyph = char::from_u32(u32::from(value)).unwrap();
            // Followed by text that could extend a name, and by nothing.
            for after in ["", "_forward", "s", "-up", " and & then \\ \r\n\"x\""] {
                let text = format!("{glyph}{after}");
                let shown = format_shown(&text, &syntax);
                assert_eq!(parse_shown(&shown, &syntax), Ok(text), "{game:?} {shown:?}");
            }
        }
    }
}

#[test]
fn names_that_read_back_as_others_show_their_code_point() {
    // Every glyph shows by its name, Halo 3's stick_move_forward included.
    assert_eq!(format_shown("\u{E45B}", &h3()), "&stick_move_forward");
    assert_eq!(format_shown("\u{E468}", &reach()), "&stick_move_forward");
    // A name followed by text that makes a longer one shows by code point.
    assert_eq!(format_shown("\u{E453}_forward", &h3()), "&U+E453_forward");
    assert_eq!(format_shown("\u{E460}_forward", &reach()), "&U+E460_forward");
    assert_eq!(format_shown("Press \u{E100}", &h3()), "Press &a_button");
}

#[test]
fn strings_files_follow_each_tools_rule() {
    // Halo 3's tool takes the first name: its file writes stick_move_forward
    // by code point, and reads the name as stick_move and `_forward`.
    assert_eq!(strings_file_line("a", "\u{E45B}", &h3()), "a = \"&U+E45B\"");
    assert_eq!(strings_file_line("a", "\u{E453}_forward", &h3()), "a = \"&stick_move_forward\"");
    let read = |line: &str, syntax: &TextSyntax| parse_strings_file(line, syntax).unwrap()[0].1.clone();
    assert_eq!(read("a = \"&stick_move_forward\"", &h3()), "\u{E453}_forward");
    // Reach's takes the longest, as the editor does.
    assert_eq!(strings_file_line("a", "\u{E468}", &reach()), "a = \"&stick_move_forward\"");
    assert_eq!(read("a = \"&stick_move_forward\"", &reach()), "\u{E468}");
    // Each way round, a line reads back as the text it was written from.
    for text in ["\u{E45B}", "\u{E453}_forward", "x \u{E100}"] {
        assert_eq!(read(&strings_file_line("a", text, &h3()), &h3()), text, "{text:?}");
    }
}

#[test]
fn completion_follows_an_ampersand_that_starts_a_glyph() {
    let syntax = h3();
    let at = |shown: &str| completion_at(shown, shown.len(), &syntax);
    assert_eq!(
        at("Press &a_b"),
        Some(glyph(6..10, "a_b"))
    );
    assert_eq!(at("Press &"), Some(glyph(6..7, "")));
    assert_eq!(at("Press &&"), None);
    assert_eq!(at("Press &&a"), None);
    assert_eq!(at("Press &a_button "), None);
    assert_eq!(at(r"\&a"), None);
    // The run after the cursor is replaced too.
    let shown = "Press &a_bXX now";
    assert_eq!(
        completion_at(shown, 9, &syntax),
        Some(glyph(6..12, "a_"))
    );
    assert_eq!(completion_at("&a", 2, &game_syntax(game_dir(GameId::HaloCe))), None);
}

fn glyph(replace: std::ops::Range<usize>, typed: &str) -> Completion {
    Completion { kind: CompletionKind::Glyph, replace, typed: typed.to_owned() }
}

fn keyword(replace: std::ops::Range<usize>, typed: &str) -> Completion {
    Completion { kind: CompletionKind::Keyword, replace, typed: typed.to_owned() }
}

#[test]
fn the_best_match_starts_with_what_was_typed_else_contains_it() {
    let syntax = h3();
    let names = || syntax.glyph_names().iter().map(|(name, _)| name.as_str());
    let at = |typed: &str| best_match(names(), typed).map(|index| syntax.glyph_names()[index].0.as_str());
    assert_eq!(at("a_"), Some("a_button"));
    assert_eq!(at("button_s"), Some("button_switch_grenade"));
    assert_eq!(at("RIFLE"), Some("assault_rifle"));
    assert_eq!(at(""), Some("a_button"));
    assert_eq!(at("nothing_like_it"), None);
}

fn marked(text: &str, game: GameId) -> Vec<(String, MarkupKind, bool)> {
    scan_markup(text, &game_syntax(game_dir(game)).markup().clone())
        .into_iter()
        .map(|span| (text[span.range].to_owned(), span.kind, span.warning))
        .collect()
}

fn mark(text: &str, kind: MarkupKind, warning: bool) -> (String, MarkupKind, bool) {
    (text.to_owned(), kind, warning)
}

#[test]
fn keywords_are_read_whole_and_anything_else_after_a_hash_is_text() {
    let text = "#cause_player killed #effect_player #cause_players #CAUSE_PLAYER # 5";
    assert_eq!(
        marked(text, GameId::Halo3),
        [mark("#cause_player", MarkupKind::Keyword, false), mark("#effect_player", MarkupKind::Keyword, false)]
    );
    // Each game reads its own list.
    assert_eq!(h3().keywords().len(), 17);
    assert_eq!(game_syntax(game_dir(GameId::Halo2)).keywords().len(), 13);
    assert_eq!(game_syntax(game_dir(GameId::Halo3Odst)).keywords().len(), 18);
    assert_eq!(reach().keywords().len(), 19);
    assert_eq!(game_syntax(game_dir(GameId::Halo4)).keywords(), reach().keywords());
    assert!(game_syntax(game_dir(GameId::HaloCe)).keywords().is_empty());
    assert!(marked("#territory_name", GameId::Halo3).is_empty(), "Halo 2's, not Halo 3's");
}

#[test]
fn halo2_reads_a_keyword_by_its_start() {
    assert_eq!(marked("#territory_name", GameId::Halo2), [mark("#territory_name", MarkupKind::Keyword, false)]);
    // `#cause` and a bare `#` both read as the first keyword they start.
    assert_eq!(
        marked("#cause #1 #territory", GameId::Halo2),
        [
            mark("#cause", MarkupKind::Keyword, true),
            mark("#", MarkupKind::Keyword, true),
            mark("#territory", MarkupKind::Keyword, true),
        ]
    );
    let note = scan_markup("#", &game_syntax(game_dir(GameId::Halo2)).markup().clone())[0].note.clone().unwrap();
    assert!(note.contains("#cause_player"), "{note}");
    assert!(marked("#delta_points", GameId::Halo2).is_empty(), "handled nowhere: shown as written");
}

#[test]
fn pipe_escapes_differ_by_game() {
    let text = "a|nb|rc|kFF00FF00d|je||f|xg|kZZ";
    assert_eq!(
        marked(text, GameId::Halo3),
        [
            mark("|n", MarkupKind::Escape, false),
            mark("|r", MarkupKind::Escape, false),
            mark("|kFF00FF00", MarkupKind::Color, false),
            mark("|j", MarkupKind::Escape, false),
            mark("||", MarkupKind::Escape, false),
            mark("|k", MarkupKind::Color, true),
        ]
    );
    assert_eq!(
        marked(text, GameId::Halo2).into_iter().map(|(text, ..)| text).collect::<Vec<_>>(),
        ["|n", "|r", "||"],
        "no color escapes"
    );
    assert_eq!(marked(text, GameId::HaloCe), [mark("|n", MarkupKind::Escape, false)]);
    assert!(marked(text, GameId::CampaignEvolved).is_empty());
    let note = scan_markup("|r", &game_syntax(game_dir(GameId::HaloReach)).markup().clone())[0].note.clone();
    assert_eq!(note.as_deref(), Some("align right"), "|r aligns; it isn't a carriage return");
}

#[test]
fn tags_are_read_as_the_game_reads_them() {
    let text = "<color argb=#FFa1b375>&a_button OK</color> <BR/> <build_number/> <games-found/> <!--x--> <!-- note -->";
    assert_eq!(
        marked(text, GameId::Halo3),
        [
            mark("<color argb=#FFa1b375>", MarkupKind::Tag, false),
            mark("</color>", MarkupKind::Tag, false),
            mark("<BR/>", MarkupKind::Tag, false),
            mark("<build_number/>", MarkupKind::Placeholder, false),
            mark("<!-- note -->", MarkupKind::Comment, false),
        ]
    );
    let halo2 = marked(text, GameId::Halo2);
    // Not empty: an empty list would pass the `all` below with Halo 2's
    // keyword marking gone.
    assert!(!halo2.is_empty(), "Halo 2 marks the # in argb=#FF… as a keyword's start");
    assert!(
        halo2.iter().all(|(_, kind, _)| *kind == MarkupKind::Keyword),
        "Halo 2 has no tags (its # in argb=#FF… reads as a keyword's start)"
    );
    // Screen tags are Halo 3's, and only noted.
    assert_eq!(marked("<lobby-privacy/>", GameId::Halo3), [mark("<lobby-privacy/>", MarkupKind::Placeholder, false)]);
    assert!(marked("<lobby-privacy/>", GameId::HaloReach).is_empty());
    // ODST's screens, from its tag-test build: Firefight's own among them.
    for tag in ["<lobby-privacy/>", "<survival-waves/>", "<metagame-scoring/>", "<loc_time_hm/>"] {
        assert_eq!(marked(tag, GameId::Halo3Odst).len(), 1, "{tag}");
    }
    assert!(marked("<survival-waves/>", GameId::Halo3).is_empty());
    assert!(marked("<loc_time_hm/>", GameId::Halo3).is_empty(), "ODST's date string alone has the time");
    assert_eq!(marked("<uui_month_name/>", GameId::Halo4).len(), 1);
    assert!(marked("<uui_month_name/>", GameId::Halo2Amp).is_empty());
}

#[test]
fn tags_the_game_cant_read_are_warned_about() {
    let warned = |text: &str, game| {
        let spans = scan_markup(text, &game_syntax(game_dir(game)).markup().clone());
        assert_eq!(spans.len(), 1, "{text}");
        spans[0].warning.then(|| spans[0].note.clone().unwrap())
    };
    let literal = warned("<color>", GameId::Halo3).unwrap();
    assert!(literal.contains("as written"), "{literal}");
    let fails = warned("<color>", GameId::HaloReach).unwrap();
    assert!(fails.contains("fails to show the whole string"), "{fails}");
    assert!(warned("<color argb=#a1b375>", GameId::Halo3).unwrap().contains("transparent"));
    assert!(warned("<color argb='#FFa1b375'>", GameId::Halo3).is_some());
    assert_eq!(warned("<color argb=\"0xFFA1B375\">", GameId::Halo3), None);
    assert!(warned("<font face=body_text>", GameId::Halo3).unwrap().contains("quote it"));
    assert_eq!(warned("<font face=\"body_text\">", GameId::Halo3), None);
    assert!(warned("<font face=\"body_text\">", GameId::Halo4).is_some(), "Halo 4's faces differ");
    assert_eq!(warned("<font face=\"arame_thin_14\">", GameId::Halo4), None);
    assert!(warned("<p align=middle>", GameId::Halo3).is_some());
    assert_eq!(warned("<div align=CENTER>", GameId::Halo3), None);
}

#[test]
fn entities_and_bindings() {
    assert_eq!(
        marked("&lt;b&gt; &copy; &#65; &#200; &bogus;", GameId::Halo3),
        [
            mark("&lt;", MarkupKind::Entity, false),
            mark("&gt;", MarkupKind::Entity, false),
            mark("&copy;", MarkupKind::Entity, true),
            mark("&#65;", MarkupKind::Entity, false),
            mark("&#200;", MarkupKind::Entity, true),
        ]
    );
    assert!(marked("&lt;", GameId::Halo2).is_empty());
    let text = "{cui:listing.prop_item_name} {cui:TEMP GAMERTAG} {cui:rank_1.prop_team_index+2}";
    assert_eq!(
        marked(text, GameId::HaloReach),
        [
            mark("{cui:listing.prop_item_name}", MarkupKind::Binding, false),
            mark("{cui:TEMP GAMERTAG}", MarkupKind::Binding, true),
            mark("{cui:rank_1.prop_team_index+2}", MarkupKind::Binding, true),
        ]
    );
    assert_eq!(marked("{cui:rank_1.prop_team_index+2}", GameId::Halo4).len(), 1);
    assert!(!marked("{cui:rank_1.prop_team_index+2}", GameId::Halo4)[0].2, "Halo 4 takes an offset");
    assert!(marked(text, GameId::Halo3).is_empty());
}

#[test]
fn markup_is_placed_on_the_text_as_shown() {
    // A literal `&` is shown `&&`, so `&lt;` is shown `&&lt;`.
    let shown = "Press \\\\|n&&lt; &a_button <br/>";
    let analysis = analyze(shown, &h3());
    let placed: Vec<&str> = analysis.markup.iter().map(|span| &shown[span.range.clone()]).collect();
    assert_eq!(placed, ["|n", "&&lt;", "<br/>"], "\\\\ is a backslash; the | after it starts an escape");
    assert!(!analysis.has_errors());
}

#[test]
fn completion_follows_a_hash_in_a_game_with_keywords() {
    let syntax = h3();
    let at = |shown: &str| completion_at(shown, shown.len(), &syntax);
    assert_eq!(at("Killed by #cause_p"), Some(keyword(10..18, "cause_p")));
    assert_eq!(at("#"), Some(keyword(0..1, "")));
    assert_eq!(at("x #cause_player"), Some(keyword(2..15, "cause_player")));
    assert_eq!(at("# "), None);
    assert_eq!(completion_at("#a", 2, &game_syntax(game_dir(GameId::HaloCe))), None);
}

#[test]
fn completion_follows_a_pipe_or_an_angle_bracket() {
    let syntax = h3();
    let at = |shown: &str| completion_at(shown, shown.len(), &syntax).map(|found| (found.kind, found.typed, found.replace));
    assert_eq!(at("a |"), Some((CompletionKind::Escape, String::new(), 2..3)));
    assert_eq!(at("a |n"), Some((CompletionKind::Escape, "n".to_owned(), 2..4)));
    assert_eq!(at("a ||"), None, "the second | closes the pair");
    assert_eq!(at("a |||"), Some((CompletionKind::Escape, String::new(), 4..5)));
    assert_eq!(at("x <co"), Some((CompletionKind::Tag, "co".to_owned(), 2..5)));
    assert_eq!(at("x </"), Some((CompletionKind::Tag, "/".to_owned(), 2..4)));
    let halo2 = game_syntax(game_dir(GameId::Halo2));
    assert_eq!(completion_at("<", 1, &halo2), None, "Halo 2 reads no tags");
    let ce = game_syntax(game_dir(GameId::HaloCe));
    assert_eq!(completion_at("|", 1, &ce).map(|found| found.kind), Some(CompletionKind::Escape));
}

#[test]
fn each_game_offers_its_own_escapes_and_tags() {
    let count = |game, kind| choices(&game_syntax(game_dir(game)), kind).len();
    assert_eq!(count(GameId::Halo3, CompletionKind::Escape), 8);
    assert_eq!(count(GameId::Halo2, CompletionKind::Escape), 6);
    assert_eq!(count(GameId::HaloCe, CompletionKind::Escape), 1);
    assert_eq!(count(GameId::Halo3, CompletionKind::Tag), 30, "10 formatting, 13 global, 4 saved-file, 3 date");
    assert_eq!(count(GameId::Halo4, CompletionKind::Tag), 32);
    assert_eq!(count(GameId::Halo3Odst, CompletionKind::Tag), 31, "and loc_time_hm");
    assert_eq!(count(GameId::Halo2, CompletionKind::Tag), 0);
    let color = choices(&h3(), CompletionKind::Tag).into_iter().find(|choice| choice.name == "color").unwrap();
    assert_eq!(color.insert, "<color argb=#FFFFFFFF>");
    let glyph = &choices(&h3(), CompletionKind::Glyph)[0];
    assert_eq!((glyph.label.as_str(), glyph.insert.as_str(), glyph.detail.as_str()), ("&a_button", "&a_button", "U+E100"));
}

#[test]
fn strings_file_lines_round_trip() {
    let syntax = h3();
    let text = "Say \"hi\" \u{E100}\r\n& go\\";
    let line = strings_file_line("greeting", text, &syntax);
    assert_eq!(line, r#"greeting = "Say \"hi\" &a_button\r\n&& go\\""#);
    let parsed = parse_strings_file(&format!("\u{feff}[Strings]\n{line}\n\nother = \"x\"\n"), &syntax).unwrap();
    assert_eq!(parsed, vec![("greeting".to_owned(), text.to_owned()), ("other".to_owned(), "x".to_owned())]);
    assert!(parse_strings_file("no equals here", &syntax).is_err());
    assert!(parse_strings_file("id = \"News & Updates\"", &syntax).is_err());
}

#[test]
fn tool_utf8_reads_and_writes_split_surrogates() {
    let mut bytes = Vec::new();
    encode_tool_utf8("a\u{1F600}é", &mut bytes);
    // U+1F600 as two three-byte surrogate sequences, as the tools write it.
    assert_eq!(bytes, [b'a', 0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80, 0xC3, 0xA9]);
    assert_eq!(decode_tool_utf8(&bytes), "a\u{1F600}é");
    assert_eq!(decode_tool_utf8("a\u{1F600}".as_bytes()), "a\u{1F600}");
}

fn entry(id: &str, english: &str) -> StringEntry {
    StringEntry { id: Some(id.to_owned()), texts: vec![Some(english.to_owned())] }
}

#[test]
fn multilingual_edits_rebuild_the_blob_in_the_tools_order() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.storage, Storage::Multilingual);
    assert_eq!(list.languages.len(), 12);
    assert_eq!(list.languages[5].name, "Spanish (Latin America)");
    assert!(list.entries.is_empty());

    apply_string_list_edits(
        &mut tag,
        None,
        &[
            StringListEdit::Insert { at: 0, entries: vec![entry("first", "One"), entry("second", "Two")] },
            StringListEdit::SetText { index: 0, language: 1, text: "一".to_owned() },
            StringListEdit::Insert { at: 1, entries: vec![entry("middle", "Mid")] },
        ],
    )
    .unwrap();
    let list = read_string_list(&tag).unwrap();
    let ids: Vec<_> = list.entries.iter().map(|entry| entry.id.clone().unwrap()).collect();
    assert_eq!(ids, ["first", "middle", "second"]);
    assert_eq!(list.entries[0].texts[1].as_deref(), Some("一"));
    assert_eq!(list.entries[1].texts[1], None);

    let root = tag.root();
    let data = root.field_path(TEXT_DATA).unwrap().as_data().unwrap();
    assert_eq!(data, "One\0一\0Mid\0Two\0".as_bytes());
    let block = root.field_path(REFERENCES_BLOCK).unwrap().as_block().unwrap();
    let offsets = |index: usize| -> Vec<i128> {
        let element = block.element(index).unwrap();
        list.languages.iter().map(|language| element.read_int_any(&language.field).unwrap()).collect()
    };
    assert_eq!(offsets(0)[..3], [0, 4, -1]);
    assert_eq!(offsets(1)[..2], [8, -1]);
    assert_eq!(offsets(2)[0], 12);

    // Emptying a text removes it; removing strings closes the gaps.
    apply_string_list_edits(
        &mut tag,
        None,
        &[
            StringListEdit::SetText { index: 0, language: 1, text: String::new() },
            StringListEdit::Remove { indices: vec![1] },
            StringListEdit::SetId { index: 1, id: "renamed".to_owned() },
        ],
    )
    .unwrap();
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.entries, vec![entry_with_languages("first", "One", 12), entry_with_languages("renamed", "Two", 12)]);
    let data = tag.root().field_path(TEXT_DATA).unwrap().as_data().unwrap().to_vec();
    assert_eq!(data, b"One\0Two\0");
}

/// The HMT and CSV importers refuse a tag holding two rows with one id, so
/// an edit may not make one: renaming onto a taken id, or inserting a row
/// (or two in one insert) carrying it, is refused, case and all.
#[test]
fn an_edit_may_not_give_two_rows_one_string_id() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![entry("a", "A"), entry("b", "B")] }])
        .unwrap();
    let rename = apply_string_list_edits(&mut tag, None, &[StringListEdit::SetId { index: 1, id: "a".to_owned() }]);
    assert!(rename.is_err_and(|error| error.contains("already used")));
    let insert = apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 2, entries: vec![entry("b", "B2")] }]);
    assert!(insert.is_err());
    let twins = [StringListEdit::Insert { at: 0, entries: vec![entry("c", "C"), entry("c", "C2")] }];
    assert!(apply_string_list_edits(&mut tag, None, &twins).is_err());
    // A row keeps its own id, and ids differing only in case are distinct.
    apply_string_list_edits(&mut tag, None, &[StringListEdit::SetId { index: 0, id: "a".to_owned() }]).unwrap();
    apply_string_list_edits(&mut tag, None, &[StringListEdit::SetId { index: 1, id: "A".to_owned() }]).unwrap();
    // Removing a row first frees its id for the insert after it.
    let moved = [
        StringListEdit::Remove { indices: vec![0] },
        StringListEdit::Insert { at: 1, entries: vec![entry("a", "A")] },
    ];
    apply_string_list_edits(&mut tag, None, &moved).unwrap();
}

fn entry_with_languages(id: &str, english: &str, languages: usize) -> StringEntry {
    let mut texts = vec![None; languages];
    texts[0] = Some(english.to_owned());
    StringEntry { id: Some(id.to_owned()), texts }
}

#[test]
fn out_of_range_edits_change_nothing() {
    let mut tag = new_tag("haloreach_mcc", "multilingual_unicode_string_list");
    let entries = ["one", "two"]
        .into_iter()
        .map(|id| StringEntry { id: Some(id.into()), texts: vec![Some(id.into())] })
        .collect();
    apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries }]).unwrap();
    let before = tag.write_to_bytes().unwrap();
    // A good edit ahead of a bad one in the same batch: neither may land.
    let error = apply_string_list_edits(
        &mut tag,
        None,
        &[
            StringListEdit::SetText { index: 0, language: 0, text: "changed".into() },
            StringListEdit::Remove { indices: vec![5] },
        ],
    );
    assert!(error.is_err());
    assert!(tag.write_to_bytes().unwrap() == before, "the batch was partly applied");
}

#[test]
fn new_entries_take_unused_ids() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    let list = read_string_list(&tag).unwrap();
    let first = list.new_entry();
    assert_eq!(first.id.as_deref(), Some("new_string"));
    apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![first] }]).unwrap();
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.new_entry().id.as_deref(), Some("new_string_1"));
}

#[test]
fn every_game_with_the_group_reads_and_writes() {
    for (game, languages) in [
        ("halo2_mcc", 9),
        ("halo3_mcc", 12),
        ("halo3odst_mcc", 12),
        ("haloreach_mcc", 12),
        ("halo4_mcc", 17),
        ("halo2amp_mcc", 17),
        ("haloce_evolved", 12),
    ] {
        let mut tag = new_tag(game, "multilingual_unicode_string_list");
        let list = read_string_list(&tag).unwrap_or_else(|| panic!("{game}"));
        assert_eq!(list.languages.len(), languages, "{game}");
        apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![entry("a", "Text")] }])
            .unwrap_or_else(|error| panic!("{game}: {error}"));
        assert_eq!(read_string_list(&tag).unwrap().entries[0].texts[0].as_deref(), Some("Text"), "{game}");
    }
}

#[test]
fn halo_ce_lists_hold_utf16_text_per_element() {
    let mut tag = new_tag("haloce_mcc", "unicode_string_list");
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.storage, Storage::Classic);
    assert_eq!(list.languages.len(), 1);
    let ce_entry = |text: &str| StringEntry { id: None, texts: vec![Some(text.to_owned())] };
    apply_string_list_edits(
        &mut tag,
        None,
        &[StringListEdit::Insert { at: 0, entries: vec![ce_entry("Slayer"), ce_entry("Line one\r\nLine two")] }],
    )
    .unwrap();
    let root = tag.root();
    let block = root.field_path(REFERENCES_BLOCK).unwrap().as_block().unwrap();
    let bytes = block.element(0).unwrap().field_path(CLASSIC_TEXT).unwrap().as_data().unwrap().to_vec();
    assert_eq!(bytes, b"S\0l\0a\0y\0e\0r\0\0\0");
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.entries[1].texts[0].as_deref(), Some("Line one\r\nLine two"));
    assert!(apply_string_list_edits(&mut tag, None, &[StringListEdit::SetId { index: 0, id: "x".to_owned() }]).is_err());
}

/// Read a kit tag, classic or not.
fn read_kit_tag(path: &Path, game: &str) -> TagFile {
    let bytes = std::fs::read(path).unwrap();
    if ClassicHeader::parse(&bytes).is_some() {
        let group = path.extension().unwrap().to_str().unwrap();
        let layout = TagLayout::from_json(definitions().join(game).join(format!("{group}.json"))).unwrap();
        return read_classic_tag_file(&bytes, layout).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    }
    TagFile::read_from_bytes(&bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn string_lists_under(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            // Our converter's output is not what the tools wrote.
            if !path.file_name().is_some_and(|name| crate::test_kits::is_converted_output(Path::new(name))) {
                string_lists_under(&path, out);
            }
        } else if path
            .extension()
            .is_some_and(|ext| ext == "multilingual_unicode_string_list" || ext == "unicode_string_list")
        {
            out.push(path);
        }
    }
}

/// Every string list in a kit (`var` names its root): written back
/// unchanged, it is byte for byte what the tool wrote, and every text shows as
/// text that reads back.
fn check_kit(var: &str, game: GameId) {
    let Some(kit) = std::env::var_os(var).map(PathBuf::from) else {
        eprintln!("skipped: no {var}");
        return;
    };
    let mut paths = Vec::new();
    string_lists_under(&kit.join("tags"), &mut paths);
    assert!(!paths.is_empty(), "no string lists under {}", kit.display());
    let syntax = game_syntax(game_dir(game));
    let mut damaged = Vec::new();
    for path in &paths {
        let tag = read_kit_tag(path, game.as_str());
        let original = tag.write_to_bytes().unwrap();
        let list = read_string_list(&tag).unwrap();
        if list.damaged_offsets > 0 {
            // Written back with its dangling offsets cleared, so not as it was.
            damaged.push(path.strip_prefix(&kit).unwrap().display().to_string().replace('/', "\\"));
            continue;
        }
        let mut rewritten = read_kit_tag(path, game.as_str());
        write_string_list(&mut rewritten, &list).unwrap();
        rebuild_substitution_pairs(&mut rewritten, &list).unwrap();
        assert!(
            rewritten.write_to_bytes().unwrap() == original,
            "{} changed when written back unchanged",
            path.display()
        );
        for text in list.entries.iter().flat_map(|entry| entry.texts.iter().flatten()) {
            let shown = format_shown(text, &syntax);
            assert_eq!(parse_shown(&shown, &syntax).as_ref(), Ok(text), "{}: {shown:?}", path.display());
        }
    }
    eprintln!("{} string lists checked", paths.len());
    if game == GameId::HaloReach {
        // The pair rebuild is checked only where there are pairs.
        let with_pairs = paths
            .iter()
            .filter(|path| read_string_list(&read_kit_tag(path, game.as_str())).is_some_and(|list| !list.pairs.is_empty()))
            .count();
        eprintln!("{with_pairs} with substitution pairs");
        assert!(with_pairs > 0);
    }
    let expected: &[&str] = match game {
        GameId::Halo2 => &["tags\\scenarios\\descriptions\\anchor_point.multilingual_unicode_string_list"],
        _ => &[],
    };
    assert_eq!(damaged, expected);
}

#[test]
fn halo_ce_kit_string_lists_write_back_unchanged() {
    check_kit("BLAM_TEST_HCEEK", GameId::HaloCe);
}

#[test]
fn halo2_kit_string_lists_write_back_unchanged() {
    check_kit("BLAM_TEST_H2EK", GameId::Halo2);
}

#[test]
fn halo3_kit_string_lists_write_back_unchanged() {
    check_kit("BLAM_TEST_H3EK", GameId::Halo3);
}

#[test]
fn odst_kit_string_lists_write_back_unchanged() {
    check_kit(crate::test_kits::ODST_KIT, GameId::Halo3Odst);
}

#[test]
fn reach_kit_string_lists_write_back_unchanged() {
    check_kit("BLAM_TEST_HREK", GameId::HaloReach);
}

#[test]
fn an_edit_longer_than_the_engine_keeps_is_refused() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![entry("a", "Text")] }]).unwrap();
    let long = "x".repeat(read_string_list(&tag).unwrap().max_text_units() + 1);
    assert!(apply_string_list_edits(&mut tag, None, &[StringListEdit::SetText { index: 0, language: 0, text: long.clone() }]).is_err());
    assert!(apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![entry("b", &long)] }]).is_err());
    assert_eq!(read_string_list(&tag).unwrap().entries.len(), 1);
}

#[test]
fn a_text_holding_a_nul_is_refused_before_the_tag_changes() {
    let mut tag = new_tag("haloce_mcc", "unicode_string_list");
    let before = tag.write_to_bytes().unwrap();
    let mut list = read_string_list(&tag).unwrap();
    let mut entry = list.new_entry();
    entry.texts[0] = Some("a\0b".to_owned());
    list.entries.push(entry);
    assert!(write_string_list(&mut tag, &list).is_err());
    assert_eq!(tag.write_to_bytes().unwrap(), before);
}

#[test]
fn an_entry_with_fewer_texts_than_languages_writes_the_rest_as_none() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![entry("a", "First")] }]).unwrap();
    let mut list = read_string_list(&tag).unwrap();
    list.entries.push(entry("b", "Second"));
    write_string_list(&mut tag, &list).unwrap();
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.entries[1].texts[0].as_deref(), Some("Second"));
    assert!(list.entries[1].texts[1..].iter().all(Option::is_none), "{:?}", list.entries[1].texts);
}

#[test]
fn completion_after_a_multibyte_character_does_not_panic() {
    let syntax = game_syntax("haloce_mcc");
    assert_eq!(completion_at("é", "é".len(), &syntax), None);
    let syntax = h3();
    assert_eq!(completion_at("é", "é".len(), &syntax), None);
    let text = "é&a";
    let completion = completion_at(text, text.len(), &syntax).expect("a glyph is being typed after the é");
    assert_eq!(completion.kind, CompletionKind::Glyph);
    assert_eq!(completion.replace.start, "é".len());
}

#[test]
fn a_negative_offset_other_than_none_counts_as_damaged() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![entry("a", "Text")] }]).unwrap();
    {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(REFERENCES_BLOCK).unwrap();
        let mut block = field.as_block_mut().unwrap();
        let mut element = block.element_mut(0).unwrap();
        element.field_path_mut("japanese offset").unwrap().set(crate::TagFieldData::LongInteger(-5)).unwrap();
    }
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.entries[0].texts[1], None);
    assert_eq!(list.damaged_offsets, 1, "a rewrite will clear it, so it must be reported");
}

#[test]
fn offsets_past_the_text_read_as_no_text_and_write_back_cleared() {
    let mut tag = new_tag("halo3_mcc", "multilingual_unicode_string_list");
    apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 0, entries: vec![entry("a", "Text")] }]).unwrap();
    {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(REFERENCES_BLOCK).unwrap();
        let mut block = field.as_block_mut().unwrap();
        let mut element = block.element_mut(0).unwrap();
        element.field_path_mut("japanese offset").unwrap().set(crate::TagFieldData::LongInteger(500)).unwrap();
    }
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.damaged_offsets, 1);
    assert_eq!(list.entries[0].texts[1], None);
    write_string_list(&mut tag, &list).unwrap();
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.damaged_offsets, 0);
    let root = tag.root();
    let element = root.field_path(REFERENCES_BLOCK).unwrap().as_block().unwrap().element(0).unwrap();
    assert_eq!(element.read_int_any("japanese offset"), Some(-1));
}

#[test]
fn halo_ce_strings_files_refuse_text_they_cannot_read_back() {
    assert!(ce_strings_file(["a", "\r\nb"]).is_err(), "a later string's leading line break would be lost");
    assert!(ce_strings_file(["a ###END-STRING### b"]).is_err(), "the marker would split the string");
    assert!(ce_strings_file(["\r\nfirst", "second"]).is_ok(), "the first string keeps its line break");
}

#[test]
fn halo_ce_strings_files_round_trip() {
    let texts = ["Slayer", "Line one\r\nLine two", " "];
    let file = ce_strings_file(texts).unwrap();
    assert_eq!(file, "Slayer\r\n###END-STRING###\r\nLine one\r\nLine two\r\n###END-STRING###\r\n \r\n###END-STRING###\r\n");
    assert_eq!(parse_ce_strings_file(&format!("\u{feff}{file}")), texts);
    assert_eq!(parse_ce_strings_file("one\n###END-STRING###\n\ntwo"), ["one", "two"]);
}

#[test]
fn bindings_are_found_as_reachs_tool_finds_them() {
    assert_eq!(
        cui_bindings("a {cui:listing.prop_item_name} b {cui:Grade_Info.prop_grade_name}"),
        [("listing".to_owned(), "prop_item_name".to_owned()), ("Grade_Info".to_owned(), "prop_grade_name".to_owned())]
    );
    // The scan stops at the first binding it can't read.
    assert_eq!(cui_bindings("{cui:TEMP GAMERTAG} {cui:a.b}"), []);
    assert_eq!(fold_binding_name("Grade-Info x"), "grade_info_x");
}

#[test]
fn reach_edits_rebuild_the_substitution_pairs() {
    let mut tag = new_tag("haloreach_mcc", "multilingual_unicode_string_list");
    let mut japanese = entry("b", "{cui:Listing.prop_item_count}");
    japanese.texts.resize(12, None);
    japanese.texts[1] = Some("{cui:map_data.prop_item_name}".to_owned());
    let edits = [StringListEdit::Insert {
        at: 0,
        entries: vec![entry("a", "{cui:listing.prop_item_count} of {cui:listing.prop_item_name}"), japanese],
    }];
    apply_string_list_edits(&mut tag, Some(GameId::HaloReach), &edits).unwrap();
    let list = read_string_list(&tag).unwrap();
    let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
    assert_eq!(
        list.pairs,
        [pair("listing", "prop_item_count"), pair("listing", "prop_item_name"), pair("map_data", "prop_item_name")],
        "in string, language and text order, folded, each once"
    );
    assert!(list.has_pair("Listing", "prop_item_count"));
    apply_string_list_edits(&mut tag, Some(GameId::HaloReach), &[StringListEdit::Remove { indices: vec![0] }]).unwrap();
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.pairs, [pair("listing", "prop_item_count"), pair("map_data", "prop_item_name")], "removed with their text");
}

/// A pair's (first, second, associated value), as stored.
fn stored_pairs(tag: &TagFile) -> Vec<(String, String, i32)> {
    let root = tag.root();
    let Some(block) = root.field_path(SUBSTITUTION_PAIRS).and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    block
        .iter()
        .map(|pair| {
            let value = match pair.field_path(ASSOCIATED_VALUE).map(|field| field.value()) {
                Some(Some(crate::TagFieldData::LongInteger(value))) => value,
                _ => 0,
            };
            (
                pair.read_string_id(FIRST_STRING_ID).unwrap_or_default(),
                pair.read_string_id(SECOND_STRING_ID).unwrap_or_default(),
                value,
            )
        })
        .collect()
}

#[test]
fn halo4_bindings_may_carry_an_offset_and_reachs_may_not() {
    let binding = |component: &str, property: &str, offset: i32| CuiBinding {
        component: component.to_owned(),
        property: property.to_owned(),
        offset,
    };
    let text = "{cui:a.b} {cui:profile_reader.prop_player_grade+1} {cui:c.d-12} {cui:e.f+} {cui:g.h}";
    assert_eq!(
        scan_cui_bindings(text, true),
        [
            binding("a", "b", 0),
            binding("profile_reader", "prop_player_grade", 1),
            binding("c", "d", -12),
            binding("e", "f", 0),
            binding("g", "h", 0),
        ]
    );
    // Reach's scanner has no offset token, so its scan stops there.
    assert_eq!(scan_cui_bindings(text, false), [binding("a", "b", 0)]);
    // A binding still has to close right after its offset.
    assert_eq!(scan_cui_bindings("{cui:a.b+1x} {cui:c.d}", true), []);
}

#[test]
fn halo4_edits_rebuild_the_substitution_pairs_with_their_offsets() {
    let mut tag = new_tag("halo4_mcc", "multilingual_unicode_string_list");
    let edits = [StringListEdit::Insert {
        at: 0,
        entries: vec![entry("a", "Rank {cui:Player_Grade_Info.prop_player_spartan_rank+1} of {cui:url_locations.prop_router_url}")],
    }];
    apply_string_list_edits(&mut tag, Some(GameId::Halo4), &edits).unwrap();
    let pair = |a: &str, b: &str, value: i32| (a.to_owned(), b.to_owned(), value);
    assert_eq!(
        stored_pairs(&tag),
        [pair("player_grade_info", "prop_player_spartan_rank", 1), pair("url_locations", "prop_router_url", 0)]
    );
    // Rewriting the text drops the old pair and resets the kept element's value.
    apply_string_list_edits(
        &mut tag,
        Some(GameId::Halo4),
        &[StringListEdit::SetText { index: 0, language: 0, text: "{cui:listing.prop_item_count}".to_owned() }],
    )
    .unwrap();
    assert_eq!(stored_pairs(&tag), [pair("listing", "prop_item_count", 0)]);
}

/// Halo 4's shipped pairs are exactly the bindings of their text, offsets
/// included: rebuilding them changes nothing. Reads the kit's tags folder
/// (or a kit root holding one) from `BLAM_TEST_H4EK`.
#[test]
fn halo4_kit_substitution_pairs_rebuild_unchanged() {
    let Some(kit) = std::env::var_os("BLAM_TEST_H4EK").map(PathBuf::from) else {
        eprintln!("skipped: no BLAM_TEST_H4EK");
        return;
    };
    let tags = if kit.join("tags").is_dir() { kit.join("tags") } else { kit };
    let mut paths = Vec::new();
    string_lists_under(&tags, &mut paths);
    assert!(!paths.is_empty(), "no string lists under {}", tags.display());
    let mut with_values = 0;
    for path in &paths {
        let original = read_kit_tag(path, "halo4_mcc");
        let list = read_string_list(&original).unwrap();
        let mut rebuilt = read_kit_tag(path, "halo4_mcc");
        rebuild_substitution_pairs(&mut rebuilt, &list).unwrap();
        let stored = stored_pairs(&original);
        with_values += stored.iter().filter(|(_, _, value)| *value != 0).count();
        assert_eq!(stored_pairs(&rebuilt), stored, "{}", path.display());
    }
    eprintln!("{} string lists checked, {with_values} pairs with an offset", paths.len());
    assert!(with_values > 0);
}

#[test]
fn loading_reads_string_text_from_meta_and_refuses_bad_code_points() {
    let dir = crate::test_kits::TempDir::new("string_text_load");
    let meta = dir.join("_meta.json");
    // No `_meta.json` reads as a game with no string text, as the other
    // definitions loaders read it.
    let missing = TextSyntax::load(&*dir).unwrap();
    assert!(missing.has_glyphs() && missing.glyph_names().is_empty() && !missing.markup().has_pipes());
    std::fs::write(&meta, r#"{"game": "x"}"#).unwrap();
    let unknown = TextSyntax::load(&*dir).unwrap();
    assert!(unknown.has_glyphs() && unknown.glyph_names().is_empty() && !unknown.markup().has_pipes());
    std::fs::write(
        &meta,
        r#"{"string_text": {"glyphs": true, "glyph_match": "first", "glyph_names": {"b": "E101", "a": "E100"},
            "keywords": ["k"], "keyword_match": "prefix", "escapes": "halo2", "tags": null, "cui": null}}"#,
    )
    .unwrap();
    let loaded = TextSyntax::load(&*dir).unwrap();
    assert_eq!(loaded.glyph_names(), [("b".to_owned(), 0xE101), ("a".to_owned(), 0xE100)], "in file order");
    assert_eq!(parse_shown("&b&a", &loaded), Ok("\u{E101}\u{E100}".to_owned()));
    assert!(loaded.markup().has_pipes() && !loaded.markup().has_tags());
    std::fs::write(
        &meta,
        r#"{"string_text": {"glyphs": true, "glyph_match": "first", "glyph_names": {"a": "E1"},
            "keywords": [], "keyword_match": "exact", "escapes": "none", "tags": null, "cui": null}}"#,
    )
    .unwrap();
    assert!(matches!(TextSyntax::load(&*dir), Err(TextSyntaxError::CodePoint(_, name)) if name == "a"));
}

#[test]
fn colors_carry_their_value_and_where_their_digits_are() {
    let profile = game_syntax("halo3_mcc").markup().clone();
    let text = "W <color argb=#55ffffff>x</color> |kFF00FF00y <color argb=\"0xa1b375\">";
    let colors: Vec<(u32, &str)> = scan_markup(text, &profile)
        .into_iter()
        .filter_map(|span| span.color)
        .map(|color| (color.argb, &text[color.digits]))
        .collect();
    assert_eq!(colors, [(0x55FF_FFFF, "55ffffff"), (0xFF00_FF00, "FF00FF00"), (0x00A1_B375, "a1b375")]);
    let first = scan_markup(text, &profile).into_iter().find_map(|span| span.color).unwrap();
    assert_eq!(first.replaced_in(text, 0x80FF0000), text.replacen("55ffffff", "80FF0000", 1));
    // Placed on the shown text, where a literal & doubles.
    let shown = "&&<color argb=#55ffffff>";
    let analysis = analyze(shown, &game_syntax("halo3_mcc"));
    let color = analysis.markup[0].color.clone().unwrap();
    assert_eq!(&shown[color.digits.clone()], "55ffffff");
    assert_eq!(color.replaced_in(shown, 0x12345678), "&&<color argb=#12345678>");
}

/// Halo CE's syntax with HUD messages on.
fn hud_syntax() -> TextSyntax {
    Storage::HudMessages.text_syntax(game_syntax("haloce_mcc"))
}

/// What the editor stores for `shown` HUD text.
fn hud_text(shown: &str) -> String {
    parse_shown(shown, &hud_syntax()).unwrap_or_else(|errors| panic!("{shown}: {errors:?}"))
}

fn hud_tag(text: &str) -> TagFile {
    let mut tag = TagFile::new_classic(definitions().join("haloce_mcc/hud_message_text.json"), crate::tag_files::tag_files_dx9::ClassicEngine::HaloCe).unwrap();
    let entry = StringEntry { id: Some("message".into()), texts: vec![Some(text.into())] };
    apply_string_list_edits(&mut tag, Some(GameId::HaloCe), &[StringListEdit::Insert { at: 0, entries: vec![entry] }]).unwrap();
    tag
}

fn reopen_hud(tag: &TagFile) -> TagFile {
    let layout = TagLayout::from_json(definitions().join("haloce_mcc/hud_message_text.json")).unwrap();
    read_classic_tag_file(&tag.write_to_bytes().unwrap(), layout).unwrap()
}

/// The first message's text, shown.
fn shown_hud(tag: &TagFile) -> Option<String> {
    let list = read_string_list(&reopen_hud(tag)).unwrap();
    list.entries[0].texts[0].as_deref().map(|text| format_shown(text, &hud_syntax()))
}

#[test]
fn hud_element_names_come_from_the_definitions_in_code_order() {
    let syntax = hud_syntax();
    assert_eq!(syntax.hud_tokens().len(), 40);
    assert_eq!(syntax.hud_tokens()[0], "a-button");
    assert_eq!(syntax.hud_tokens()[18], "action");
    assert_eq!(syntax.hud_tokens()[39], "custom-8");
    assert_eq!(hud_text("%action"), "%{18}");
    assert_eq!(hud_text("%ACTION"), "%{18}", "tool.exe matches names ignoring case");
    assert!(game_syntax("halo3_mcc").hud_tokens().is_empty());
}

#[test]
fn hud_runtime_tokens_and_utf16_chunks_survive_classic_save_and_reopen() {
    let shown = format!("{}😀%action|n{}%% complete %custom-1%custom-8", "日".repeat(253), "a".repeat(600));
    let tag = hud_tag(&hud_text(&shown));
    assert_eq!(shown_hud(&tag).as_deref(), Some(shown.as_str()));
    let elements = tag.root().field_path("message elements").unwrap().as_block().unwrap();
    assert!(elements.iter().any(|element| element.read_int_any("data").unwrap() < 0), "text length is an unsigned byte even above 127");
    for name in hud_syntax().hud_tokens() {
        let shown = format!("%{name}");
        assert_eq!(shown_hud(&hud_tag(&hud_text(&shown))).as_deref(), Some(shown.as_str()));
    }
    assert_eq!(read_string_list(&reopen_hud(&hud_tag(""))).unwrap().entries[0].texts[0], None);
}

#[test]
fn hud_invalid_edits_fail_before_mutating_the_tag() {
    let mut tag = hud_tag(&hud_text("Original %action"));
    let before = tag.write_to_bytes().unwrap();
    for text in ["%action".to_owned(), "50%".to_owned(), "abc\0def".to_owned(), "a".repeat(32768), "%{18}".repeat(256)] {
        assert!(apply_string_list_edits(&mut tag, None, &[StringListEdit::SetText { index: 0, language: 0, text: text.clone() }]).is_err(), "{text}");
        assert_eq!(tag.write_to_bytes().unwrap(), before);
    }
    for name in ["", " leading", "a=b", "名前", "abcdefghijklmnopqrstuvwxyz123456"] {
        assert!(apply_string_list_edits(&mut tag, None, &[StringListEdit::SetId { index: 0, id: name.into() }]).is_err());
        assert_eq!(tag.write_to_bytes().unwrap(), before);
    }
    let entry = read_string_list(&tag).unwrap().entries[0].clone();
    assert!(apply_string_list_edits(&mut tag, None, &[StringListEdit::Insert { at: 1, entries: vec![entry; 1024] }]).is_err());
    assert_eq!(tag.write_to_bytes().unwrap(), before);
}

#[test]
fn hud_bad_offsets_are_not_silently_rewritten() {
    for (field, value) in [("start index into text blob", TagFieldData::ShortInteger(-1)), ("panel count", TagFieldData::CharInteger(127))] {
        let mut tag = hud_tag(&hud_text("Text %action"));
        {
            let mut root = tag.root_mut();
            let mut messages = root.field_path_mut("messages").unwrap();
            let mut block = messages.as_block_mut().unwrap();
            set(&mut block.element_mut(0).unwrap(), field, value).unwrap();
        }
        assert!(read_string_list(&tag).is_none());
        // The damage is reported as such, not as "not a string list".
        let reason = try_read_string_list(&tag).expect_err("a damaged HUD list says why");
        let before = tag.write_to_bytes().unwrap();
        let error = apply_string_list_edits(&mut tag, None, &[StringListEdit::SetText { index: 0, language: 0, text: "Edit".into() }])
            .expect_err("a damaged list is not edited");
        assert_eq!(error, reason);
        assert_eq!(tag.write_to_bytes().unwrap(), before);
    }
}

#[test]
fn hud_elements_without_a_name_keep_their_code() {
    let mut tag = hud_tag(&hud_text("%action"));
    {
        let mut root = tag.root_mut();
        let mut elements = root.field_path_mut("message elements").unwrap();
        let mut block = elements.as_block_mut().unwrap();
        // Element 0 is the empty text run tool writes before the element.
        set(&mut block.element_mut(1).unwrap(), "data", TagFieldData::CharInteger(99)).unwrap();
    }
    let list = read_string_list(&tag).unwrap();
    assert_eq!(list.entries[0].texts[0].as_deref(), Some("%{99}"));
    assert_eq!(format_shown("%{99}", &hud_syntax()), "%{99}");
    assert!(parse_shown("%{99}", &hud_syntax()).is_err(), "the game reads past its custom slots for an unnamed code");
    assert_eq!(hud_text("%{39}"), "%{39}");
    let mut rewritten = reopen_hud(&tag);
    write_string_list(&mut rewritten, &list).unwrap();
    assert_eq!(read_string_list(&reopen_hud(&rewritten)).unwrap(), list);
    assert!(hud_messages_file(&list.entries, &hud_syntax()).is_err(), "native HMT names every element");
}

#[test]
fn hud_native_source_and_editor_syntax_have_distinct_escaping() {
    let syntax = hud_syntax();
    let shown = "Hold %action|n%something";
    assert!(parse_shown(shown, &syntax).is_err());
    assert!(parse_shown(shown, &game_syntax("haloce_mcc")).is_ok(), "ordinary CE strings do not acquire HUD syntax");
    let completion = completion_at("Press %cust", 11, &syntax).unwrap();
    assert_eq!(completion.kind, CompletionKind::Hud);
    assert_eq!(choices(&syntax, completion.kind).len(), 40);
    let native = "pickup= Hold %action to pick up %custom-1\\literal=equals\r\nempty=\r\n";
    let rows = parse_hud_messages_file(native, &syntax).unwrap();
    assert_eq!(rows[0].1, " Hold %{18} to pick up %{32}\\literal=equals");
    let entries: Vec<_> = rows.into_iter().map(|(id, text)| StringEntry { id: Some(id), texts: vec![Some(text)] }).collect();
    assert_eq!(hud_messages_file(&entries, &syntax).unwrap(), native);
    assert_eq!(parse_hud_messages_file("x=%Action", &syntax).unwrap()[0].1, "%{18}");
    assert!(parse_hud_messages_file("same=a\nsame=b", &syntax).is_err());
    assert!(parse_hud_messages_file("a=1\n\nbad", &syntax).unwrap_err().contains("line 3"));
    assert!(parse_hud_messages_file("a=%action", &game_syntax("haloce_mcc")).is_ok());
    assert!(parse_hud_messages_file("a=%action", &TextSyntax::plain()).is_err(), "no names, no native source");
    let tag = hud_tag(&hud_text("100%% complete"));
    assert!(hud_messages_file(&read_string_list(&tag).unwrap().entries, &syntax).is_err(), "native HMT cannot encode a literal percent");
}

/// tool.exe's hud-messages import cuts a name past 31 bytes rather than
/// refusing the file, so the parser does the same; two names that meet once
/// cut are a duplicate.
#[test]
fn a_long_hud_message_name_is_cut_to_31_bytes_as_the_tool_cuts_it() {
    let syntax = hud_syntax();
    let long = "a_message_name_well_past_the_31_byte_field";
    let rows = parse_hud_messages_file(&format!("{long}=text"), &syntax).unwrap();
    assert_eq!(rows[0].0, &long[..MAX_HUD_NAME_LEN]);
    let collide = format!("{long}=one\n{}_other=two", &long[..MAX_HUD_NAME_LEN]);
    assert!(parse_hud_messages_file(&collide, &syntax).unwrap_err().contains("Duplicate"));
}

#[test]
fn hud_hceek_corpus_rebuild_edit_and_source_comparison() {
    let Some(kit) = std::env::var_os("BLAM_TEST_HCEEK").map(PathBuf::from) else {
        eprintln!("skipped: no BLAM_TEST_HCEEK");
        return;
    };
    fn visit(dir: &Path, paths: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, paths)
            } else if path.extension().is_some_and(|ext| ext == "hud_message_text") {
                paths.push(path)
            }
        }
    }
    let mut paths = Vec::new();
    visit(&kit.join("tags"), &mut paths);
    assert!(!paths.is_empty());
    let syntax = hud_syntax();
    let mut count = 0;
    for path in &paths {
        let mut tag = read_kit_tag(path, "haloce_mcc");
        let list = read_string_list(&tag).unwrap();
        count += list.entries.len();
        let original = tag.write_to_bytes().unwrap();
        write_string_list(&mut tag, &list).unwrap();
        assert_eq!(tag.write_to_bytes().unwrap(), original, "unchanged HUD tags preserve bytes");
        // The write above returns early when the list is unchanged, so it
        // never runs the encoder. Encode the same list into a fresh tag and
        // hold it to what tool.exe wrote: the text blob and both blocks,
        // field by field.
        let mut fresh = TagFile::new_classic(definitions().join("haloce_mcc/hud_message_text.json"), crate::tag_files::tag_files_dx9::ClassicEngine::HaloCe).unwrap();
        write_string_list(&mut fresh, &list).unwrap();
        for block in ["text data", "messages", "message elements"] {
            assert_eq!(hud_field_values(&fresh, block), hud_field_values(&tag, block), "{}: {block}", path.display());
        }
        assert_eq!(read_string_list(&reopen_hud(&tag)).unwrap(), list, "{}", path.display());
        for text in list.entries.iter().flat_map(|entry| entry.texts.iter().flatten()) {
            assert_eq!(parse_shown(&format_shown(text, &syntax), &syntax).unwrap(), *text);
        }
        if !list.entries.is_empty() {
            let text = hud_text("Changed %action|n日本語 %custom-2");
            let edits = [StringListEdit::SetText { index: 0, language: 0, text: text.clone() }, StringListEdit::SetId { index: 0, id: "edited_message".into() }];
            apply_string_list_edits(&mut tag, Some(GameId::HaloCe), &edits).unwrap();
            let edited = read_string_list(&reopen_hud(&tag)).unwrap();
            assert_eq!(edited.entries[0].id.as_deref(), Some("edited_message"));
            assert_eq!(edited.entries[0].texts[0].as_deref(), Some(text.as_str()));
            assert_eq!(edited.entries[1..], list.entries[1..]);
        }
    }
    eprintln!("Checked {} HUD tags / {count} messages", paths.len());
    // The shipped HEK has no `data/ui/hud/hud messages.hmt` (nor does its
    // archive); a kit that has one holds the tag to its source.
    let source_path = kit.join("data/ui/hud/hud messages.hmt");
    let Ok(source) = std::fs::read(&source_path) else {
        eprintln!("no {}: the source comparison did not run", source_path.display());
        return;
    };
    let parsed = parse_hud_messages_file(&decode_utf16_text(&source[2..]), &syntax).unwrap();
    let list = read_string_list(&read_kit_tag(&kit.join("tags/ui/hud/hud messages.hud_message_text"), "haloce_mcc")).unwrap();
    let expected: Vec<_> = list.entries.iter().map(|entry| (entry.id.clone().unwrap(), entry.texts[0].clone().unwrap_or_default())).collect();
    assert_eq!(parsed, expected);
    eprintln!("source text matches exactly");
}

/// Every value under `path` in a HUD tag: the data field's bytes, or each
/// block element's field values in order.
fn hud_field_values(tag: &TagFile, path: &str) -> Vec<String> {
    let root = tag.root();
    let field = root.field_path(path).unwrap_or_else(|| panic!("no {path}"));
    if let Some(data) = field.as_data() {
        return vec![format!("{data:?}")];
    }
    let block = field.as_block().unwrap_or_else(|| panic!("{path} is neither data nor a block"));
    block.iter().map(|element| element.fields().map(|f| format!("{}={:?}", f.name(), f.value())).collect::<Vec<_>>().join(", ")).collect()
}

#[test]
fn hud_runtime_boundaries_are_not_reinterpreted_as_different_tokens() {
    let shown = "%{back}-button %back-button";
    let tag = hud_tag(&hud_text(shown));
    let list = read_string_list(&reopen_hud(&tag)).unwrap();
    assert_eq!(list.entries[0].texts[0].as_deref(), Some("%{29}-button %{13}"));
    assert_eq!(shown_hud(&tag).as_deref(), Some(shown));
    let elements = tag.root().field_path("message elements").unwrap().as_block().unwrap();
    // An empty text run, as tool writes before a leading element, then the element.
    assert_eq!(elements.element(0).unwrap().read_int_any("data"), Some(1));
    assert_eq!(elements.element(1).unwrap().read_int_any("data"), Some(29));
    let mut rewritten = reopen_hud(&tag);
    write_string_list(&mut rewritten, &list).unwrap();
    assert_eq!(read_string_list(&reopen_hud(&rewritten)).unwrap(), list);
    assert!(hud_messages_file(&list.entries, &hud_syntax()).is_err());
    assert!(parse_hud_messages_file("name=%%", &hud_syntax()).is_err());
}

#[test]
fn text_built_back_to_front_keeps_its_order_and_heads_only_as_far_as_asked() {
    let mut built = super::syntax::BackToFront::new();
    for piece in ["d", "c", "ab"] {
        built.push_front(piece.to_owned());
    }
    assert_eq!(built.head(1), "ab", "whole pieces, as many as reach the length");
    assert_eq!(built.head(3), "abc");
    assert_eq!(built.head(99), "abcd");
    assert_eq!(built.finish(), "abcd");
}

#[test]
fn a_global_tag_mcc_leaves_empty_says_so_and_a_screen_tag_names_its_screens() {
    let profile = game_syntax("halo3_mcc").markup().clone();
    let note = scan_markup("<build_number/>", &profile)[0].note.clone().unwrap();
    assert_eq!(note, "filled in by the game (empty in MCC)");
    let note = scan_markup("<lobby-privacy/>", &profile)[0].note.clone().unwrap();
    assert!(note.starts_with("filled in only on these screens: "), "{note}");
}
