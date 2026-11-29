//! Bungie's own struct declarations, read from decompiled headers: Ares for
//! Halo 3 (`~/Source/MonkeyNuts/Ares/source`) and reach-tool_faux for Reach
//! (`~/Source/reach-tool_faux/source`). Both write each member with its
//! offset (`float ready_time; // 0x14`) and assert each struct's size
//! (`static_assert64(sizeof(_weapon_definition) == 852);`).
//!
//! Only that much C is understood: struct openings, member lines with an
//! offset comment, closing braces and size asserts. Nested structs are read
//! as structs of their own.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// A struct member.
#[derive(Debug, Clone)]
pub struct Member {
    pub offset: u32,
    pub name: String,
    pub c_type: String,
}

impl Member {
    pub fn is_float(&self) -> bool {
        self.c_type.contains("float") || self.c_type.contains("real")
    }
}

/// A declared struct.
#[derive(Debug, Clone)]
pub struct CStruct {
    pub name: String,
    /// The header, relative to the source root (`items/weapon_definitions.h`).
    pub header: PathBuf,
    pub size: Option<u32>,
    /// Members in offset order.
    pub members: Vec<Member>,
}

impl CStruct {
    /// Each member's size: the gap to the next member, or to the end of the
    /// struct when its size is asserted.
    pub fn member_sizes(&self) -> Vec<Option<u32>> {
        (0..self.members.len())
            .map(|i| match self.members.get(i + 1) {
                Some(next) => Some(next.offset - self.members[i].offset),
                None => self.size.map(|s| s.saturating_sub(self.members[i].offset)),
            })
            .collect()
    }
}

/// Every struct declared under one source root, by header.
pub struct HeaderIndex {
    pub root: PathBuf,
    pub by_header: HashMap<PathBuf, Vec<CStruct>>,
}

impl HeaderIndex {
    /// Read every `.h` under `root`. A missing root gives an empty index.
    pub fn load(root: &Path) -> HeaderIndex {
        let mut by_header = HashMap::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "h") {
                    if let Ok(text) = std::fs::read(&path) {
                        let text = String::from_utf8_lossy(&text);
                        let relative = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
                        let structs = parse(&text, &relative);
                        if !structs.is_empty() {
                            by_header.insert(relative, structs);
                        }
                    }
                }
            }
        }
        HeaderIndex { root: root.to_path_buf(), by_header }
    }

    /// The structs of the header matching a definition's `source_file`
    /// (`c:\…\source\omaha\items\weapon_definitions.cpp` →
    /// `items/weapon_definitions.h`).
    pub fn for_source_file(&self, source_file: &str) -> &[CStruct] {
        self.by_header.get(&header_for_source(source_file)).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Every struct, for searches outside the definition's own header.
    pub fn all(&self) -> impl Iterator<Item = &CStruct> {
        self.by_header.values().flatten()
    }
}

/// The header path relative to a source root for a definition's
/// `source_file`: the part after `source\` (and after `omaha\`/`blofeld\`,
/// the Reach and Halo 4 engine roots), with `.cpp` → `.h`.
pub fn header_for_source(source_file: &str) -> PathBuf {
    let s = source_file.replace('\\', "/");
    let after = s.rsplit_once("/source/").map(|(_, a)| a).unwrap_or(&s);
    let after = after
        .strip_prefix("omaha/")
        .or_else(|| after.strip_prefix("blofeld/"))
        .unwrap_or(after);
    PathBuf::from(after.trim_end_matches(".cpp").to_owned() + ".h")
}

fn parse(text: &str, header: &Path) -> Vec<CStruct> {
    let mut done: Vec<CStruct> = Vec::new();
    let mut open: Vec<CStruct> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(name) = struct_opening(t) {
            open.push(CStruct { name, header: header.to_path_buf(), size: None, members: Vec::new() });
            continue;
        }
        if t.starts_with("};") {
            if let Some(s) = open.pop() {
                done.push(s);
            }
            continue;
        }
        if let Some((name, size)) = size_assert(t) {
            if let Some(s) = done.iter_mut().rev().find(|s| s.name == name) {
                s.size = Some(size);
            }
            continue;
        }
        if let (Some(s), Some(member)) = (open.last_mut(), member_line(t)) {
            if s.members.last().is_none_or(|m| m.offset < member.offset) {
                s.members.push(member);
            }
        }
    }
    done
}

fn struct_opening(t: &str) -> Option<String> {
    let rest = t.strip_prefix("struct ")?;
    if rest.contains(';') || rest.contains('(') {
        return None;
    }
    let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    (!name.is_empty()).then_some(name)
}

fn size_assert(t: &str) -> Option<(String, u32)> {
    let rest = t.strip_prefix("static_assert")?;
    let rest = rest.split_once("sizeof(")?.1;
    let (name, rest) = rest.split_once(')')?;
    let value = rest.split_once("==")?.1.trim().trim_end_matches(';').trim_end_matches(')').trim();
    let size = match value.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok()?,
        None => value.parse().ok()?,
    };
    Some((name.trim().to_owned(), size))
}

fn member_line(t: &str) -> Option<Member> {
    let (decl, comment) = t.split_once("//")?;
    let offset = u32::from_str_radix(comment.trim().strip_prefix("0x")?.split_whitespace().next()?, 16).ok()?;
    let decl = decl.trim().strip_suffix(';')?;
    let decl = decl.split('[').next().unwrap_or(decl).trim();
    let (c_type, name) = decl.rsplit_once(|c: char| c.is_whitespace() || c == '*')?;
    let name = name.trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some(Member { offset, name: name.to_owned(), c_type: c_type.trim().to_owned() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_struct_reads_its_members_offsets_and_size() {
        let text = "struct _weapon_definition\n{\n    c_flags<long> flags; // 0x0\n    float ready_time; // 0x4\n    s_tag_reference ready_effect[2]; // 0x8\n};\nstatic_assert64(sizeof(_weapon_definition) == 40);\n";
        let s = parse(text, Path::new("items/weapon_definitions.h"));
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].size, Some(40));
        let names: Vec<_> = s[0].members.iter().map(|m| (m.offset, m.name.as_str())).collect();
        assert_eq!(names, [(0, "flags"), (4, "ready_time"), (8, "ready_effect")]);
        assert_eq!(s[0].member_sizes(), [Some(4), Some(4), Some(32)]);
    }

    #[test]
    fn a_source_file_names_its_header_under_the_engine_root() {
        assert_eq!(
            header_for_source(r"c:\mcc\qfe1\reach\shared\engine\source\omaha\items\weapon_definitions.cpp"),
            PathBuf::from("items/weapon_definitions.h")
        );
        assert_eq!(
            header_for_source(r"c:\mcc\release\h3\source\items\weapon_definitions.cpp"),
            PathBuf::from("items/weapon_definitions.h")
        );
    }
}
