//! Canonical parsing of Halo tag **field names**.
//!
//! Tag field names embed inline markup that the tools use for presentation and
//! that must be stripped to recover the bare, *addressable* name. This module is
//! the single source of truth for that grammar, ported from Foundation's
//! `Bungie.Tags.TagFieldNameInfo` (HREK `ManagedBlam`), extended with the
//! `[min,max]` range-hint split (which Foundation leaves to native code).
//!
//! ## Markup grammar
//!
//! A raw name is `clean_name` followed, in any order, by marker-introduced
//! sections and trailing flag markers:
//!
//! | marker | meaning |
//! |--------|---------|
//! | `&`    | display-name override (what the grid shows) |
//! | `#`    | description / tooltip |
//! | `:`    | units |
//! | `[…]`  | numeric range hint (e.g. `[0,1]`, `[0,+inf]`) |
//! | `{…}`  | alias annotation: the field's former name (dropped from the clean name, kept as [`FieldNameInfo::alias`]) |
//! | `*`    | read-only (presence-tested, anywhere) |
//! | `!`    | hidden / invisible (presence-tested, anywhere) |
//! | `^`    | trailing-only: this field labels its block's elements |
//!
//! The **clean name** is everything up to the first markup character, with any
//! `{alias}` removed and `/` normalized to `\` (so a clean name can never
//! contain the path separator `/` — matching Foundation, which relies on this
//! instead of per-segment escaping).
//!
//! Literal bracket annotations such as `[Y]`, `[seconds]`, and `[4]` survive
//! in the presentation name. Address cleaning retains its delimiter rules so
//! existing paths stay compatible; display labels need not be valid paths.
//!
//! ## Why this matters
//!
//! Field paths (`crate::field_path`) address fields by their *clean* name. If a
//! raw name like `ambient color:[0,255]` or `max sounds [1,16]` reached the path
//! layer verbatim, its `:`/`[`/`#` would collide with the path grammar's own
//! `type:`, `[index]`, and `#ordinal` tokens. Cleaning both the stored name and
//! the lookup query (see `crate::data::field_name_matches`) makes lookups
//! markup-insensitive regardless of how a given tag happened to store its names.

use std::borrow::Cow;

/// Whether `byte` is a markup character that terminates the clean
/// (addressable) portion of a field name. The first occurrence of any of these
/// ends the clean name.
///
/// `|` is included for the Halo 2 `model_animation_graph` dumper artifact: block
/// names are stored as `animations|ABCDCC`, where the part after `|` is a
/// name-code, not part of the addressable name. Cutting it here makes the clean
/// name (`animations`) consistent across paths, display, and matching — so a
/// path built from the clean name resolves against the stored raw name.
///
/// They are all ASCII, so a byte scan finds the first one at a char boundary —
/// without decoding the name a character at a time, as a `&[char]` pattern
/// does. Name lookups clean a stored name per candidate field, so this is on
/// the hottest path there is.
pub(crate) fn is_name_marker(byte: u8) -> bool {
    matches!(byte, b'&' | b'#' | b':' | b'[' | b'{' | b'*' | b'!' | b'^' | b'|')
}

/// Decomposition of a raw field name into its clean name plus presentation
/// metadata. All borrowed slices point into the input `raw`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FieldNameInfo<'a> {
    /// The bare addressable name: markup-free, `{alias}` dropped, `/`→`\`.
    /// This is what paths and lookups use.
    pub clean_name: Cow<'a, str>,
    /// Presentation name: an `&` override, or the authored label when it
    /// contains literal brackets that cannot be included in a field address.
    /// Otherwise absent, and [`Self::display`] uses `clean_name`.
    pub display_name: Option<&'a str>,
    /// `#`-introduced description / tooltip text.
    pub description: Option<&'a str>,
    /// `:`-introduced units string (e.g. `"dB"`, `"seconds"`).
    pub units: Option<&'a str>,
    /// `[…]` range hint, **with** its brackets (e.g. `"[0,1]"`).
    pub range: Option<&'a str>,
    /// `{…}` alias annotation — the name this field used to carry.
    ///
    /// Dropped from [`Self::clean_name`], because the *current* name is what
    /// addresses the field. Kept here because it is the toolset's own record of
    /// a rename, and the only machine-readable one there is: Campaign Evolved
    /// writes `primary weight source{weight source}`, naming the Halo Reach
    /// field it replaced. Cross-game field matching would otherwise have to
    /// guess at that, or be told by hand.
    pub alias: Option<&'a str>,
    /// `*` present anywhere — the field is read-only.
    pub read_only: bool,
    /// `!` present anywhere — the field is hidden / invisible.
    pub hidden: bool,
    /// Trailing `^` — this field supplies the label for its block's elements.
    pub is_block_label: bool,
}

/// The `&` override if there is one, else the clean name with the `\\` that
/// addressing put in place of `/` turned back.
fn shown_name<'b>(display_name: Option<&'b str>, clean: &'b str) -> Cow<'b, str> {
    match display_name {
        Some(display) => Cow::Borrowed(display),
        None if clean.contains('\\') => Cow::Owned(clean.replace('\\', "/")),
        None => Cow::Borrowed(clean),
    }
}

impl<'a> FieldNameInfo<'a> {
    /// The name to display in a grid/tree: the `&` override if present, else the
    /// clean name as it was written. Foundation turns `/` into `\` only in the
    /// name a field is addressed by, so a path can't split on it, and shows
    /// `left/right bleed`; the definitions have no name with a `\` of its own.
    pub fn display(&self) -> Cow<'_, str> {
        shown_name(self.display_name, &self.clean_name)
    }

    /// [`Self::display`], consuming the info so a borrowed name keeps the
    /// raw name's lifetime.
    pub fn into_display(self) -> Cow<'a, str> {
        match self.clean_name {
            Cow::Borrowed(clean) => shown_name(self.display_name, clean),
            Cow::Owned(clean) => Cow::Owned(shown_name(self.display_name, &clean).into_owned()),
        }
    }

    /// The `[…]` range hint as it is shown: closed, when the name left its `[`
    /// open (Halo 3's and Reach's `left/right bleed:[0 = no bleed, 1 = swap
    /// left/right, 0.5 = mono` does).
    pub fn range_text(&self) -> Option<Cow<'a, str>> {
        let range = self.range?;
        Some(if range.ends_with(']') { Cow::Borrowed(range) } else { Cow::Owned(format!("{range}]")) })
    }
}

/// Parse a raw field name into its [`FieldNameInfo`] components.
///
/// Cheap and allocation-free unless the clean name actually contains a `/`
/// (rare) — then it is normalized to `\` in an owned string.
///
/// Sections are parsed in the canonical order `name [&display] [:units] [#help]`.
/// `#help` is split off first and runs to the end (so it may itself contain any
/// character); `&display` and `:units` are then read out of the head, and a
/// `[range]` hint is excised from the units slot (e.g. `:[0.1-1]seconds` yields
/// units `seconds` + range `[0.1-1]`).
pub fn parse_field_name(raw: &str) -> FieldNameInfo<'_> {
    // Flag markers are presence-tested (mirror Foundation), so their order and
    // position don't matter.
    let read_only = raw.contains('*');
    let hidden = raw.contains('!');

    // `#help` runs to the end; everything before it is the "head".
    let (head, description) = match raw.find('#') {
        Some(hash) => (&raw[..hash], non_empty(raw[hash + 1..].trim())),
        None => (raw, None),
    };

    // The block-element-label marker `^` is trailing on the head (i.e. it comes
    // after the name/units and before any `#help`) — a small improvement over
    // Foundation's raw `EndsWith("^")`, which misses `name^#help`.
    let is_block_label = head.ends_with('^');

    let (label_end, literal_brackets) = presentation_name_end(head);
    let range = range_hint(head, label_end);

    FieldNameInfo {
        clean_name: clean_name_cow(raw),
        // `&display` runs from `&` up to the `:units` marker, an `{alias}`
        // or the end of head, without the presence markers (`*`, `!`, `^`)
        // that may trail it: Halo 5's `optix job size class&Optix Job Size!`
        // shows `Optix Job Size`.
        display_name: between(head, '&', &[':', '{'])
            .and_then(|display| non_empty(display.trim_end_matches(['*', '!', '^']).trim_end()))
            .or_else(|| literal_brackets.then(|| head[..label_end].trim_end())),
        // `:units` runs from `:` to the end of head, with the range excised.
        units: units_slot(head, range),
        range,
        // `{alias}` is delimited on both sides, so it is read from the raw name
        // rather than the head: an alias may sit after a `#help` marker.
        alias: between(raw, '{', &['}']),
        description,
        read_only,
        hidden,
        is_block_label,
    }
}

/// `Some(s)` if `s` is non-empty, else `None`.
fn non_empty(s: &str) -> Option<&str> {
    (!s.is_empty()).then_some(s)
}

/// Text from just after `start` up to the first of `stops` (or the end),
/// trimmed. `None` if `start` is absent or the section is empty.
fn between<'a>(text: &'a str, start: char, stops: &[char]) -> Option<&'a str> {
    let from = text.find(start)? + start.len_utf8();
    let rest = &text[from..];
    let end = rest.find(stops).unwrap_or(rest.len());
    non_empty(rest[..end].trim())
}

/// The `:units` value: everything after the first `:` in `head`, with the
/// `[range]` substring (if it falls inside) removed. `None` if absent/empty.
/// Handles the range sitting before (`:[0.1-1]seconds`), after (`:seconds[..]`),
/// or being the whole slot (`:[0,255]` → no unit).
///
/// A `:` inside an `{alias}` is the alias's own (`skip fraction{playback:skip
/// fraction}`), not the units marker, so aliases are stepped over as
/// `range_hint` does.
fn units_slot<'a>(head: &'a str, range: Option<&str>) -> Option<&'a str> {
    let from = units_colon(head)? + 1;
    let slot = head[from..].trim();
    let unit = match range.and_then(|r| slot.find(r).map(|p| (p, r.len()))) {
        Some((pos, len)) => {
            let after = slot[pos + len..].trim();
            if after.is_empty() { slot[..pos].trim() } else { after }
        }
        None => slot,
    };
    non_empty(unit)
}

/// Where the `:units` marker is in `head`, skipping any `{alias}`.
fn units_colon(head: &str) -> Option<usize> {
    let mut offset = 0;
    while offset < head.len() {
        match head.as_bytes()[offset] {
            b'{' => offset += head[offset..].find('}')? + 1,
            b':' => return Some(offset),
            _ => offset += 1,
        }
    }
    None
}

/// An enum or flags option's name as the editors show it: the same markup
/// as a field's (`#help`, `!`, `*`, `{alias}`, an `&` override) parsed the
/// same way, as Foundation's `TagValueEnumItem` / `TagValueFlagItem` do.
/// Code reading an option by name compares against this, so the option is
/// written as the user sees it.
pub fn option_display_name(raw: &str) -> Cow<'_, str> {
    // `FieldNameInfo::display`, kept borrowing from `raw`.
    parse_field_name(raw).into_display()
}

/// The bare addressable name for `raw` — markup stripped. Borrows when possible.
///
/// This is the hot path used by `crate::data::field_name_matches` and the
/// path layer; keep it allocation-free for the common (no-`/`) case.
pub fn clean_field_name(raw: &str) -> Cow<'_, str> {
    clean_name_cow(raw)
}

fn clean_name_cow(raw: &str) -> Cow<'_, str> {
    // Clean name = up to the first markup marker.
    let end = raw.bytes().position(is_name_marker).unwrap_or(raw.len());
    let base = raw[..end].trim_end();
    // Foundation normalizes `/`→`\` so a name can't split a path.
    if base.contains('/') {
        Cow::Owned(base.replace('/', "\\"))
    } else {
        Cow::Borrowed(base)
    }
}

/// The authored label can contain literal brackets, while address cleaning
/// keeps its existing delimiter rules. This leaves paths and byte-level name
/// matching compatible with tags and clients that already use them.
fn presentation_name_end(raw: &str) -> (usize, bool) {
    let mut offset = 0;
    let mut literal_brackets = false;
    while offset < raw.len() {
        let byte = raw.as_bytes()[offset];
        if byte == b'[' {
            let tail = &raw[offset + 1..];
            let Some(close) = tail.find(']') else { break; };
            let content = &tail[..close];
            if bracket_is_numeric_range(content)
                || content.bytes().any(|byte| is_name_marker(byte) && byte != b'[') {
                break;
            }
            literal_brackets = true;
            offset += close + 2;
        } else if is_name_marker(byte) {
            break;
        } else {
            offset += 1;
        }
    }
    (offset, literal_brackets)
}

fn bracket_is_numeric_range(content: &str) -> bool {
    let starts_bound = |value: &str| {
        let value = value.trim_start().trim_start_matches(['+', '-']);
        value.as_bytes().first().is_some_and(u8::is_ascii_digit)
            || value.strip_prefix('.').is_some_and(|rest|
                rest.as_bytes().first().is_some_and(u8::is_ascii_digit))
            || value.starts_with("inf")
    };
    for (index, _) in content.char_indices().skip(1) {
        if content[..index].trim().parse::<f64>().is_err() { continue; }
        let rest = content[index..].trim_start();
        if rest.starts_with([',', '=']) { return true; }
        if let Some(upper) = rest.strip_prefix("to ").or_else(|| rest.strip_prefix('-')) {
            return starts_bound(upper);
        }
        if let Some(upper) = rest.strip_prefix("..") {
            return starts_bound(upper.trim_start_matches('.')) || upper.starts_with(')');
        }
    }
    false
}

/// Skip literal name annotations and aliases. Numeric ranges in the name,
/// and legacy bracket hints in the units slot, retain their markup behavior.
/// An unclosed hint runs to the end, as it does in the original definitions.
fn range_hint(raw: &str, mut offset: usize) -> Option<&str> {
    let mut in_units = false;
    while offset < raw.len() {
        match raw.as_bytes()[offset] {
            b'{' => { offset += raw[offset..].find('}')? + 1; }
            b':' => { in_units = true; offset += 1; }
            b'[' => {
                let tail = &raw[offset + 1..];
                let Some(close) = tail.find(']') else { return non_empty(raw[offset..].trim_end()); };
                if in_units || bracket_is_numeric_range(&tail[..close]) {
                    return Some(&raw[offset..=offset + close + 1]);
                }
                offset += close + 2;
            }
            _ => offset += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `:` inside an `{alias}` is not the units marker.
    #[test]
    fn a_colon_inside_an_alias_is_not_read_as_units() {
        let info = parse_field_name("skip fraction{playback:skip fraction}#how much to skip");
        assert_eq!(info.units, None);
        assert_eq!(info.alias, Some("playback:skip fraction"));
        let info = parse_field_name("amplitude{old amplitude:Mapping}:seconds");
        assert_eq!(info.units, Some("seconds"));
    }

    /// Presence markers after an `&` override are flags, not part of the label.
    #[test]
    fn markers_trailing_a_display_override_are_not_shown() {
        let info = parse_field_name("optix job size class&Optix Job Size!");
        assert_eq!(info.display_name, Some("Optix Job Size"));
        assert!(info.hidden);
        assert_eq!(parse_field_name("speed&Speed*:wu/s").display_name, Some("Speed"));
    }

    /// The consuming form shows the slash the addressable name replaced,
    /// as the borrowing one does; `TagField::display_name` goes through it.
    #[test]
    fn a_slash_in_a_name_is_shown_as_a_slash_by_both_display_forms() {
        let info = parse_field_name("left/right bleed:[0 = no bleed");
        assert_eq!(info.clean_name, "left\\right bleed");
        assert_eq!(info.display(), "left/right bleed");
        assert_eq!(info.into_display(), "left/right bleed");
    }

    #[test]
    fn literal_brackets_are_display_labels_not_ranges() {
        for raw in ["[Y] unit flags", "[N] unit flags", "[custom] state flags",
            "fade in time [seconds]", "pixel shader code[UNUSED]", "Default Label [4]",
            "texture coordinate u[16-bit]", "normal[11.11.10-bit]", "bumpenv mat[0][1]",
            "日本語 [表示]"] {
            let info = parse_field_name(raw);
            assert_eq!(info.display(), raw);
            assert_eq!(info.range, None, "literal annotation is not a range: {raw}");
            // Presentation must not change existing field path addresses.
            assert_eq!(info.clean_name, raw[..raw.find('[').unwrap()].trim_end());
        }
        let info = parse_field_name("[custom] weight*![0,1]#help");
        assert_eq!(info.display(), "[custom] weight");
        assert_eq!(info.range, Some("[0,1]"));
        assert!(info.read_only && info.hidden);
        assert_eq!(info.description, Some("help"));
        let info = parse_field_name("[custom] weight:[0,1]seconds#help");
        assert_eq!(info.display(), "[custom] weight");
        assert_eq!(info.units, Some("seconds"));
        assert_eq!(info.range, Some("[0,1]"));
        assert_eq!(parse_field_name("[custom] weight&Custom weight").display(), "Custom weight");
    }

    #[test]
    fn numeric_brackets_keep_their_range_semantics() {
        for range in ["[0,1]", "[0-1]", "[0..1]", "[-1...1]", "[0.0 to 1.0]",
            "[0,+inf]", "[0, n]", "[0, ping max view angle]", "[-90,90]"] {
            for prefix in ["weight ", "[custom] weight "] {
                let raw = format!("{prefix}{range}");
                let info = parse_field_name(&raw);
                assert_eq!(info.display(), prefix.trim_end());
                assert_eq!(info.range, Some(range));
            }
        }
        // Preserve the older definitions' units-slot annotations too.
        assert_eq!(parse_field_name("radius:[wu]").range, Some("[wu]"));
        assert_eq!(parse_field_name("weight:[0.1]").range, Some("[0.1]"));
        let info = parse_field_name("bc4 [a.k.a. DXT5A]{old bc4 [old alias]}");
        assert_eq!(info.display(), "bc4 [a.k.a. DXT5A]");
        assert_eq!(info.range, None, "brackets in aliases are not ranges");
    }

    fn clean(raw: &str) -> String {
        clean_field_name(raw).into_owned()
    }

    /// Halo 3's and Reach's `left/right bleed` never closes its range: it is
    /// still the range, not units, and shows closed; its name shows with `/`.
    #[test]
    fn an_unclosed_range_runs_to_the_end_and_shows_closed() {
        let info = parse_field_name("left/right bleed:[0 = no bleed, 1 = swap left/right, 0.5 = mono");
        assert_eq!(info.clean_name, "left\\right bleed");
        assert_eq!(info.display(), "left/right bleed");
        assert_eq!(info.units, None);
        assert_eq!(info.range, Some("[0 = no bleed, 1 = swap left/right, 0.5 = mono"));
        assert_eq!(info.range_text().as_deref(), Some("[0 = no bleed, 1 = swap left/right, 0.5 = mono]"));
        // A closed one is left as it is, and a shipped tag's stripped name
        // displays the same.
        assert_eq!(parse_field_name("ambient color:[0,255]").range_text().as_deref(), Some("[0,255]"));
        assert_eq!(parse_field_name("left\\right bleed").display(), "left/right bleed");
    }

    #[test]
    fn plain_name_is_unchanged() {
        let info = parse_field_name("jump velocity");
        assert_eq!(info.clean_name, "jump velocity");
        assert_eq!(info.display(), "jump velocity");
        assert!(!info.read_only && !info.hidden && !info.is_block_label);
        assert!(info.units.is_none() && info.range.is_none() && info.description.is_none());
    }

    #[test]
    fn units_and_bracket_range_after_colon() {
        // The reported bug's canonical shape.
        let info = parse_field_name("ambient color:[0,255]");
        assert_eq!(info.clean_name, "ambient color");
        assert_eq!(info.range, Some("[0,255]"));
        // units section is "[0,255]" text before the next marker '[' → empty,
        // so units stays None; the range carries it.
        assert!(info.units.is_none());
    }

    #[test]
    fn units_then_range_then_description() {
        let info = parse_field_name("acceleration scale:[0,+inf]#marine 1.0, grunt 1.4");
        assert_eq!(info.clean_name, "acceleration scale");
        assert_eq!(info.range, Some("[0,+inf]"));
        assert_eq!(info.description, Some("marine 1.0, grunt 1.4"));
    }

    #[test]
    fn units_after_an_inline_range() {
        // `:[range]units` — the unit sits after the bracket; capture both.
        let info = parse_field_name("auto-exposure delay:[0.1-1]seconds#how long");
        assert_eq!(info.clean_name, "auto-exposure delay");
        assert_eq!(info.units, Some("seconds"));
        assert_eq!(info.range, Some("[0.1-1]"));
        assert_eq!(info.description, Some("how long"));
    }

    #[test]
    fn help_runs_to_end_including_ampersand() {
        // `#help` is split first and runs to the end, so a `&` inside it is not
        // mistaken for a display-name override.
        let info = parse_field_name("full name^#name of the mode & state");
        assert_eq!(info.clean_name, "full name");
        assert!(info.is_block_label);
        assert_eq!(info.description, Some("name of the mode & state"));
        assert!(info.display_name.is_none());
    }

    #[test]
    fn real_units_string() {
        let info = parse_field_name("air reverb gain{reverb gain}:dB#how much reverb");
        assert_eq!(info.clean_name, "air reverb gain");
        assert_eq!(info.units, Some("dB"));
        assert_eq!(info.description, Some("how much reverb"));
    }

    #[test]
    fn bare_bracket_range_no_colon() {
        // Survives clean_blay compilation with brackets intact → the worst case.
        let info = parse_field_name("max sounds [1,16]");
        assert_eq!(info.clean_name, "max sounds");
        assert_eq!(info.range, Some("[1,16]"));
    }

    #[test]
    fn read_only_and_hidden_flags_are_order_independent() {
        // Foundation semantics: '*' = read-only, '!' = hidden, presence-tested.
        // Baboon's old ends_with+pop dropped '*' when the order was '*!'.
        for name in ["angle*!", "aabb center!*"] {
            let info = parse_field_name(name);
            assert!(info.read_only, "{name}: read_only");
            assert!(info.hidden, "{name}: hidden");
        }
        assert_eq!(clean("angle*!"), "angle");
        assert_eq!(clean("aabb center!*"), "aabb center");
    }

    #[test]
    fn hidden_only() {
        let info = parse_field_name("activity!");
        assert!(info.hidden && !info.read_only);
        assert_eq!(info.clean_name, "activity");
    }

    #[test]
    fn trailing_caret_is_block_label() {
        let info = parse_field_name("activity name^");
        assert!(info.is_block_label);
        assert_eq!(info.clean_name, "activity name");
        // '^' followed by '*' is not trailing → not a block label (Foundation).
        assert!(!parse_field_name("bsp^*").is_block_label);
        assert_eq!(clean("bsp^*"), "bsp");
    }

    #[test]
    fn display_name_override() {
        let info = parse_field_name("bounds 480i&bounds 4x3 (640x480)");
        assert_eq!(info.clean_name, "bounds 480i");
        assert_eq!(info.display_name, Some("bounds 4x3 (640x480)"));
        assert_eq!(info.display(), "bounds 4x3 (640x480)");
    }

    #[test]
    fn alias_is_dropped() {
        assert_eq!(clean("acoustics{background sounds}*"), "acoustics");
        assert_eq!(clean("acoustics palette{background sound palette}"), "acoustics palette");
        // Alias containing a colon — clean name cuts at '{', not the inner ':'.
        assert_eq!(clean("durango compiled shader{..:durango compiled shader}"), "durango compiled shader");
    }

    #[test]
    fn alias_is_captured() {
        let info = parse_field_name("acoustics{background sounds}*");
        assert_eq!(info.clean_name, "acoustics");
        assert_eq!(info.alias, Some("background sounds"));
        assert!(info.read_only);

        // No braces, no alias.
        assert!(parse_field_name("jump velocity").alias.is_none());
        // Empty braces are not an alias.
        assert!(parse_field_name("weird{}").alias.is_none());
    }

    /// The rename these fields exist to record. Campaign Evolved split Halo
    /// Reach's single blend-screen weight source into a primary/secondary pair
    /// and wrote Reach's old names into the aliases, which is the only
    /// machine-readable evidence that the two are the same field.
    #[test]
    fn campaign_evolved_blend_screen_aliases_name_the_reach_fields() {
        let primary = parse_field_name("primary weight source{weight source}");
        assert_eq!(primary.clean_name, "primary weight source");
        assert_eq!(primary.alias, Some("weight source"));

        let function =
            parse_field_name("primary weight source object function{weight source object function}");
        assert_eq!(function.clean_name, "primary weight source object function");
        assert_eq!(function.alias, Some("weight source object function"));

        // The secondary half is genuinely new: no alias, nothing in Reach to
        // map it to, so it stays at its default on the way across.
        assert!(parse_field_name("secondary weight source").alias.is_none());
    }

    /// An alias can sit after a `#help` marker, so it is read from the whole raw
    /// name rather than the pre-`#` head.
    #[test]
    fn alias_after_a_description_is_still_found() {
        let info = parse_field_name("air reverb gain{reverb gain}:dB#how much reverb");
        assert_eq!(info.clean_name, "air reverb gain");
        assert_eq!(info.alias, Some("reverb gain"));
        assert_eq!(info.units, Some("dB"));
    }

    #[test]
    fn jmad_name_code_dumper_suffix_is_cut() {
        // H2 model_animation_graph block names carry a `|<code>` dumper artifact.
        let info = parse_field_name("animations|ABCDCC");
        assert_eq!(info.clean_name, "animations");
        assert_eq!(clean("skeleton nodes|ABCDCC"), "skeleton nodes");
        assert_eq!(clean("modes|AABBCC"), "modes");
    }

    #[test]
    fn forward_slash_becomes_backslash() {
        // A clean name must never contain the path separator.
        assert_eq!(clean("a/b"), "a\\b");
        // Borrow when there's no slash.
        assert!(matches!(clean_field_name("plain name"), Cow::Borrowed(_)));
    }

    #[test]
    fn cleaning_is_idempotent() {
        for raw in [
            "ambient color:[0,255]",
            "max sounds [1,16]",
            "angle*!",
            "activity name^",
            "acoustics{background sounds}*",
        ] {
            let once = clean(raw);
            assert_eq!(clean(&once), once, "idempotent for {raw:?}");
        }
    }
}
