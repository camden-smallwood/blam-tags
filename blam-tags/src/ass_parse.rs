//! Reading `.ass` — the other direction from [`crate::ass`].
//!
//! `ass.rs` reconstructs an ASS scene *from* a `scenario_structure_bsp`.
//! This parses one back, which is what an importer needs and what lets
//! the pair be checked against each other: export a shipped sbsp, parse
//! the result, and the two `AssFile`s must agree. That round trip is a
//! real oracle — the corpus supplies the inputs and the writer supplies
//! the expected answer, so neither side is grading its own work.
//!
//! # The format
//!
//! Four sections, each introduced by a `;###`-style comment the parser
//! ignores along with every other comment and blank line:
//!
//! ```text
//! ;### HEADER ###      version, then four quoted strings
//! ;### MATERIALS ###   count, then shader name + material name + BM strings
//! ;### OBJECTS ###     count, then a class line and a per-class payload
//! ;### INSTANCES ###   count, then a placement per instance
//! ```
//!
//! Versions differ in ways that matter to a reader, and the version
//! line says which: per-vertex colour appears at 6 and above, the
//! `index<TAB>weight` node form at 3 (older splits it over two lines),
//! three-component UVs at 5 (older is two), and the inline triangle at 3
//! (older writes material and three indices on four lines). H3 writes 7
//! and Halo 2 writes 2, and both are read here.
//!
//! # Quoted strings are why this is not `split_whitespace`
//!
//! A material name, an xref path or an instance name can contain spaces,
//! so the tokeniser has to keep a quoted run together. Splitting on
//! whitespace loses the rest of the name and then misreads every field
//! after it as part of the same record — which is silent, because the
//! counts still add up.

use crate::ass::{
    AssFile, AssInstance, AssLight, AssLightKind, AssMaterial, AssObject, AssObjectPayload,
    AssTriangle, AssVertex,
};
use crate::math::{RealPoint3d, RealQuaternion, RealRgbColor, RealVector3d};

/// Why an ASS could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssParseError {
    /// Ran out of tokens where one was required.
    Truncated { what: &'static str },
    /// A token was not the kind of thing expected there.
    Bad { what: &'static str, got: String },
    /// The version line is not one this reader handles.
    Version(u32),
}

impl std::fmt::Display for AssParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated { what } => write!(f, "the file ends where {what} was expected"),
            Self::Bad { what, got } => write!(f, "expected {what}, got {got:?}"),
            Self::Version(v) => write!(f, "ASS version {v} is not supported (2 to 7 are)"),
        }
    }
}

impl std::error::Error for AssParseError {}

type R<T> = Result<T, AssParseError>;

/// One token: either a bare run of non-space characters or the inside of
/// a quoted string.
struct Lexer<'a> {
    toks: Vec<&'a str>,
    at: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        let mut toks = Vec::new();
        for line in src.lines() {
            // A comment runs from a `;` outside quotes to the end of the
            // line, and the section banners are comments too — the counts
            // are what drive the parse, not the banners. A `;` inside a
            // quoted name is part of the name, so comments are found while
            // tokenising rather than cut off first.
            let mut rest = line;
            while !rest.is_empty() {
                let trimmed = rest.trim_start();
                if trimmed.is_empty() || trimmed.starts_with(';') {
                    break;
                }
                if let Some(after) = trimmed.strip_prefix('"') {
                    // Quoted: keep spaces, and tolerate a missing close
                    // quote at end of line rather than swallowing the
                    // rest of the file.
                    //
                    // The closing quote is one followed by whitespace or
                    // the end of the line. A name may contain a quote of
                    // its own — `070_bsp_050` has a material called
                    // `int_catwalk_19'x8'6"_02`, where the inches mark is
                    // part of the name and nothing escapes it — and that
                    // one is followed by a letter. Closing at the first
                    // quote regardless cut the name in half and left
                    // `_02"` as a stray token, which took the level down;
                    // closing at the last would have merged the four
                    // quoted fields of a header line into one.
                    let close = after.char_indices().find(|(i, c)| {
                        *c == '"'
                            && after[i + 1..].chars().next().is_none_or(char::is_whitespace)
                    });
                    match close.map(|(i, _)| i) {
                        Some(end) => {
                            toks.push(&after[..end]);
                            rest = &after[end + 1..];
                        }
                        None => {
                            toks.push(after);
                            break;
                        }
                    }
                } else {
                    let end = trimmed
                        .find(|c: char| c.is_whitespace() || c == ';')
                        .unwrap_or(trimmed.len());
                    toks.push(&trimmed[..end]);
                    rest = &trimmed[end..];
                }
            }
        }
        Self { toks, at: 0 }
    }

    fn next(&mut self, what: &'static str) -> R<&'a str> {
        let t = *self.toks.get(self.at).ok_or(AssParseError::Truncated { what })?;
        self.at += 1;
        Ok(t)
    }

    fn string(&mut self, what: &'static str) -> R<String> {
        Ok(self.next(what)?.to_owned())
    }

    fn i32(&mut self, what: &'static str) -> R<i32> {
        let t = self.next(what)?;
        // Counts and indices are integers. A float written with a zero
        // fraction (`3.0`) is still read, but `3.9`, `nan` or `1e20` is a
        // corrupt count and is reported, not truncated into a different
        // number that desyncs everything after it.
        t.parse::<i32>()
            .ok()
            .or_else(|| {
                t.parse::<f64>()
                    .ok()
                    .filter(|v| v.fract() == 0.0 && *v >= i32::MIN as f64 && *v <= i32::MAX as f64)
                    .map(|v| v as i32)
            })
            .ok_or_else(|| AssParseError::Bad { what, got: t.to_owned() })
    }

    fn usize(&mut self, what: &'static str) -> R<usize> {
        let v = self.i32(what)?;
        usize::try_from(v).map_err(|_| AssParseError::Bad { what, got: v.to_string() })
    }

    /// How much to pre-allocate for `n` elements of at least
    /// `min_tokens_each` tokens: no more than the tokens left can fill, so
    /// a corrupt count cannot become a huge allocation. The read loop then
    /// stops at the first missing token. Mirrors the JMS reader's `hint`.
    fn hint(&self, n: usize, min_tokens_each: usize) -> usize {
        n.min((self.toks.len() - self.at) / min_tokens_each.max(1))
    }

    /// A real as tool reads it. H3 MCC tool.exe's scene reader
    /// (`sub_1400F0050`, "parsing scene") reads each real through
    /// `sub_1400F37F0`, which is the JMS reader's `sub_1400BF6A0`: `atof` of
    /// the token. So MSVC's printed NaN, `-1.#IND000000`, reads as its
    /// numeric prefix, as [`crate::jms::parse::exporter_real`] reads it.
    fn f32(&mut self, what: &'static str) -> R<f32> {
        let t = self.next(what)?;
        crate::jms::parse::exporter_real(t).ok_or_else(|| AssParseError::Bad { what, got: t.to_owned() })
    }

    fn point3(&mut self, what: &'static str) -> R<RealPoint3d> {
        Ok(RealPoint3d { x: self.f32(what)?, y: self.f32(what)?, z: self.f32(what)? })
    }

    fn vector3(&mut self, what: &'static str) -> R<RealVector3d> {
        Ok(RealVector3d { i: self.f32(what)?, j: self.f32(what)?, k: self.f32(what)? })
    }

    fn quat(&mut self, what: &'static str) -> R<RealQuaternion> {
        Ok(RealQuaternion {
            i: self.f32(what)?,
            j: self.f32(what)?,
            k: self.f32(what)?,
            w: self.f32(what)?,
        })
    }

    fn rgb(&mut self, what: &'static str) -> R<RealRgbColor> {
        Ok(RealRgbColor {
            red: self.f32(what)?,
            green: self.f32(what)?,
            blue: self.f32(what)?,
        })
    }
}

/// Parse an ASS scene.
pub fn parse(src: &str) -> R<(AssFile, u32)> {
    let mut lx = Lexer::new(src);

    let version = lx.usize("the version")? as u32;
    if !(2..=7).contains(&version) {
        return Err(AssParseError::Version(version));
    }
    let header_tool = lx.string("the tool name")?;
    let header_tool_version = lx.string("the tool version")?;
    let header_user = lx.string("the user name")?;
    let header_machine = lx.string("the machine name")?;

    // ---- materials --------------------------------------------------
    let count = lx.usize("the material count")?;
    let mut materials = Vec::with_capacity(lx.hint(count, 2));
    for _ in 0..count {
        let name = lx.string("a material name")?;
        let material_name = lx.string("a material name")?;
        let mut bm_strings = Vec::new();
        if version >= 4 {
            let n = lx.usize("a BM string count")?;
            for _ in 0..n {
                bm_strings.push(lx.string("a BM string")?);
            }
        }
        materials.push(AssMaterial { name, material_name, bm_strings });
    }

    // ---- objects ----------------------------------------------------
    let count = lx.usize("the object count")?;
    let mut objects = Vec::with_capacity(lx.hint(count, 3));
    for _ in 0..count {
        let class = lx.string("an object class")?;
        let xref_filepath = lx.string("an xref filepath")?;
        let xref_objectname = lx.string("an xref object name")?;
        let payload = match class.as_str() {
            "MESH" => parse_mesh(&mut lx, version)?,
            "GENERIC_LIGHT" => AssObjectPayload::GenericLight(parse_light(&mut lx)?),
            "SPHERE" => AssObjectPayload::Sphere {
                material: lx.i32("a sphere material")?,
                radius: lx.f32("a sphere radius")?,
            },
            other => {
                return Err(AssParseError::Bad {
                    what: "an object class this reader knows",
                    got: other.to_owned(),
                })
            }
        };
        objects.push(AssObject { xref_filepath, xref_objectname, payload });
    }

    // ---- instances --------------------------------------------------
    let count = lx.usize("the instance count")?;
    let mut instances = Vec::with_capacity(lx.hint(count, 21));
    for _ in 0..count {
        let object_index = lx.i32("an instance object index")?;
        let name = lx.string("an instance name")?;
        let unique_id = lx.i32("a unique id")?;
        let parent_id = lx.i32("a parent id")?;
        let inheritance_flag = lx.i32("an inheritance flag")?;
        let local_rotation = lx.quat("a local rotation")?;
        let local_translation = lx.point3("a local translation")?;
        let local_scale = lx.f32("a local scale")?;
        let pivot_rotation = lx.quat("a pivot rotation")?;
        let pivot_translation = lx.point3("a pivot translation")?;
        let pivot_scale = lx.f32("a pivot scale")?;
        // Bone groups have no count in front: the object's vertices decide
        // it (their highest local node index, plus one), and the object has
        // already been read.
        let group_count = usize::try_from(object_index)
            .ok()
            .and_then(|i| objects.get(i))
            .map_or(0, AssObject::bone_group_count);
        let mut bone_groups = Vec::with_capacity(lx.hint(group_count, 1));
        for _ in 0..group_count {
            bone_groups.push(lx.i32("a bone group node index")?);
        }
        instances.push(AssInstance {
            object_index,
            name,
            unique_id,
            parent_id,
            inheritance_flag,
            local_rotation,
            local_translation,
            local_scale,
            pivot_rotation,
            pivot_translation,
            pivot_scale,
            bone_groups,
        });
    }

    Ok((
        AssFile {
            header_tool,
            header_tool_version,
            header_user,
            header_machine,
            materials,
            objects,
            instances,
        },
        version,
    ))
}

fn parse_mesh(lx: &mut Lexer, version: u32) -> R<AssObjectPayload> {
    let n = lx.usize("a vertex count")?;
    let mut vertices = Vec::with_capacity(lx.hint(n, 8));
    for _ in 0..n {
        let position = lx.point3("a vertex position")?;
        let normal = lx.vector3("a vertex normal")?;
        let color = if version >= 6 {
            lx.rgb("a vertex colour")?
        } else {
            RealRgbColor { red: 0.0, green: 0.0, blue: 0.0 }
        };
        let sets = lx.usize("a node set count")?;
        let mut node_set = Vec::with_capacity(lx.hint(sets, 2));
        for _ in 0..sets {
            // Whether the pair is on one line or two makes no difference
            // once tokenised — the version only changes the whitespace.
            let idx = lx.i32("a node index")?;
            let weight = lx.f32("a node weight")?;
            node_set.push((idx, weight));
        }
        let uv_count = lx.usize("a uv count")?;
        let mut uvs = Vec::with_capacity(lx.hint(uv_count, 2));
        for _ in 0..uv_count {
            let x = lx.f32("a uv u")?;
            let y = lx.f32("a uv v")?;
            let z = if version >= 5 { lx.f32("a uv w")? } else { 0.0 };
            uvs.push(RealPoint3d { x, y, z });
        }
        vertices.push(AssVertex { position, normal, color, node_set, uvs });
    }

    let n = lx.usize("a triangle count")?;
    let mut triangles = Vec::with_capacity(lx.hint(n, 4));
    for _ in 0..n {
        let material = lx.i32("a triangle material")?;
        // Checked here, once, so no builder downstream indexes an object's
        // vertices past their end.
        let mut v = [0u32; 3];
        for slot in &mut v {
            let index = lx.i32("a triangle vertex")?;
            *slot = u32::try_from(index)
                .ok()
                .filter(|&i| (i as usize) < vertices.len())
                .ok_or_else(|| AssParseError::Bad {
                    what: "a triangle vertex inside the object's vertex list",
                    got: index.to_string(),
                })?;
        }
        triangles.push(AssTriangle { material, v });
    }

    Ok(AssObjectPayload::Mesh { vertices, triangles })
}

fn parse_light(lx: &mut Lexer) -> R<AssLight> {
    let kind = match lx.string("a light class")?.as_str() {
        "SPOT_LGT" => AssLightKind::SpotLgt,
        "DIRECT_LGT" => AssLightKind::DirectLgt,
        "OMNI_LGT" => AssLightKind::OmniLgt,
        "AMBIENT_LGT" => AssLightKind::AmbientLgt,
        other => {
            return Err(AssParseError::Bad {
                what: "a light class",
                got: other.to_owned(),
            })
        }
    };
    Ok(AssLight {
        kind,
        color: lx.rgb("a light colour")?,
        intensity: lx.f32("a light intensity")?,
        hotspot_size: lx.f32("a hotspot size")?,
        hotspot_falloff: lx.f32("a hotspot falloff")?,
        use_near_attenuation: lx.i32("a near attenuation flag")? != 0,
        near_atten_min: lx.f32("a near attenuation min")?,
        near_atten_max: lx.f32("a near attenuation max")?,
        use_far_attenuation: lx.i32("a far attenuation flag")? != 0,
        far_atten_min: lx.f32("a far attenuation min")?,
        far_atten_max: lx.f32("a far attenuation max")?,
        shape: lx.i32("a light shape")?,
        aspect: lx.f32("a light aspect")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest complete scene, to pin the section order.
    #[test]
    fn an_empty_scene_round_trips() {
        let src = "\
;### HEADER ###
7
\"tool\"
\"1.0\"
\"user\"
\"machine\"

;### MATERIALS ###
0

;### OBJECTS ###
0

;### INSTANCES ###
0
";
        let (ass, version) = parse(src).expect("parse");
        assert_eq!(version, 7);
        assert_eq!(ass.header_tool, "tool");
        assert_eq!(ass.header_machine, "machine");
        assert!(ass.materials.is_empty() && ass.objects.is_empty());
    }

    /// Names with spaces survive, which whitespace splitting would not
    /// manage — and the failure would be silent, because the counts
    /// still add up.
    #[test]
    fn quoted_names_keep_their_spaces() {
        let src = "\
7
\"a tool\" \"v 1\" \"a user\" \"a machine\"
2
\"shader with spaces\"
\"lightmap one\"
0
\"second\"
\"\"
0
0
0
";
        let (ass, _) = parse(src).expect("parse");
        assert_eq!(ass.materials[0].name, "shader with spaces");
        assert_eq!(ass.materials[0].material_name, "lightmap one");
        assert_eq!(ass.materials[1].name, "second");
        assert_eq!(ass.materials[1].material_name, "");
    }

    /// A name may contain a quote, and the kit's own content does.
    ///
    /// `070_waste`'s `070_bsp_050` has a material called
    /// `%!+int_catwalk_19'x8'6"_02` — feet and inches, unescaped. The
    /// close is the quote followed by whitespace or end of line, so an
    /// inches mark in the middle of a name is just a character, while
    /// the four quoted fields of a header line stay four fields.
    #[test]
    fn a_name_may_contain_a_quote() {
        let src = "7
\"a tool\" \"v 1\" \"a user\" \"a machine\"
1
\"%!+int_catwalk_19'x8'6\"_02\"
\"\"
0
0
0
";
        let (ass, _) = parse(src).expect("parse");
        assert_eq!(ass.materials.len(), 1);
        assert_eq!(ass.materials[0].name, "%!+int_catwalk_19'x8'6\"_02");
    }

    /// A comment is a comment wherever it starts.
    #[test]
    fn comments_and_blank_lines_are_skipped() {
        let src = "\
; leading chatter
7
\"t\" \"v\" \"u\" \"m\"

; how many materials
1
\"mat\"  ; trailing note
\"\"
0

0
0
";
        let (ass, _) = parse(src).expect("parse");
        assert_eq!(ass.materials.len(), 1);
        assert_eq!(ass.materials[0].name, "mat");
    }

    /// A mesh triangle naming a vertex past the object's list is refused at
    /// the parse, so no builder downstream indexes past the end.
    #[test]
    fn a_triangle_past_the_object_vertices_is_refused() {
        let src = "7
\"t\" \"v\" \"u\" \"m\"
0
1
\"MESH\" \"\" \"\"
1
0 0 0  0 0 1  1 1 1
0
0
1
0  0 0 3
0
";
        let err = parse(src).unwrap_err();
        assert!(
            matches!(&err, AssParseError::Bad { got, .. } if got == "3"),
            "expected the bad index, got {err:?}"
        );
        assert!(parse(&src.replace("0  0 0 3", "0  0 0 0")).is_ok());
    }

    /// A truncated file says what it wanted, not just that it failed.
    #[test]
    fn truncation_names_what_was_missing() {
        let err = parse("7\n\"t\" \"v\" \"u\" \"m\"\n2\n\"only\"\n\"\"\n0\n").unwrap_err();
        assert!(
            matches!(err, AssParseError::Truncated { .. }),
            "expected a truncation, got {err:?}"
        );
    }

    #[test]
    fn a_semicolon_inside_a_quoted_name_is_part_of_the_name() {
        let lexer = Lexer::new("\"glass;frosted\" 3 ; trailing comment\n;banner\n7;note\n");
        assert_eq!(lexer.toks, ["glass;frosted", "3", "7"]);
    }

    #[test]
    fn a_count_with_a_fraction_is_refused_rather_than_truncated() {
        for bad in ["3.9", "nan", "1e20"] {
            let mut lexer = Lexer::new(bad);
            assert!(lexer.i32("count").is_err(), "{bad} was accepted");
        }
        let mut lexer = Lexer::new("3.0 -2");
        assert_eq!(lexer.i32("count").unwrap(), 3);
        assert_eq!(lexer.i32("index").unwrap(), -2);
    }

    /// A real reads as tool's `atof` reads it: MSVC's printed NaN
    /// (`-1.#IND000000`, as `ghosttown.ass` carries in a texture
    /// coordinate) is its numeric prefix, and a token that is no number at
    /// all is still refused.
    #[test]
    fn a_real_reads_as_tools_atof_reads_it() {
        let mut lexer = Lexer::new("-1.#IND000000 0.25 1.#QNAN0 bogus");
        assert_eq!(lexer.f32("a uv v").unwrap(), -1.0);
        assert_eq!(lexer.f32("a uv u").unwrap(), 0.25);
        assert_eq!(lexer.f32("a uv u").unwrap(), 1.0);
        assert!(matches!(lexer.f32("a uv u"), Err(AssParseError::Bad { .. })));
    }

    /// Bone groups carry no count, so a reader that skipped them left the
    /// next instance reading the groups as its own fields.
    #[test]
    fn bone_groups_round_trip_and_leave_the_next_instance_intact() {
        let vertex = |node_set: Vec<(i32, f32)>| AssVertex {
            position: RealPoint3d::ZERO,
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            color: RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 },
            node_set,
            uvs: Vec::new(),
        };
        let ass = AssFile {
            objects: vec![AssObject {
                xref_filepath: String::new(),
                xref_objectname: String::new(),
                payload: AssObjectPayload::Mesh {
                    vertices: vec![
                        vertex(vec![(3, 1.0)]),
                        vertex(vec![(5, 0.5), (3, 0.5)]),
                    ],
                    triangles: Vec::new(),
                },
            }],
            instances: vec![
                // Local indices 3 and 5 make the list six long, the unused
                // slots included.
                AssInstance {
                    object_index: 0,
                    name: "skinned".into(),
                    bone_groups: vec![10, 11, 12, 13, 14, 15],
                    ..Default::default()
                },
                AssInstance { object_index: -1, name: "after".into(), unique_id: 9, ..Default::default() },
            ],
            ..Default::default()
        };
        let mut out = Vec::new();
        ass.write(&mut out).unwrap();
        let (back, _) = parse(&String::from_utf8(out).unwrap()).expect("parse");
        assert_eq!(back.instances[0].bone_groups, [10, 11, 12, 13, 14, 15]);
        assert_eq!(back.instances[1].name, "after");
        assert_eq!(back.instances[1].unique_id, 9);

        // A list of the wrong length is refused rather than written for
        // Tool to misread.
        let mut short = ass;
        short.instances[0].bone_groups.truncate(2);
        assert!(matches!(
            short.write(&mut Vec::new()),
            Err(crate::ass::AssError::BoneGroupCount { listed: 2, needed: 6, .. })
        ));
    }
}
