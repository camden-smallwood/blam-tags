//! The headers that no kit ships against the compiled shaders of Reach's kit
//! (`BLAM_TEST_HREK`), which were built with the real ones and carry reflection
//! data.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use super::{CHEAP_PARTICLE_REGISTERS, RAIN_REGISTERS, whole_file};
use crate::dxbc::container::Container;
use crate::dxbc::reflect::{BaseType, BindingKind, Member, Reflection, Variable, parse_rdef};
use crate::dxbc::scan::find_containers;
use crate::shader_library::Gen3Dialect;

/// `D3D_SIT_STRUCTURED` and `D3D_SIT_UAV_RWSTRUCTURED`.
const STRUCTURED: BindingKind = BindingKind::Other(5);
const WRITABLE_STRUCTURED: BindingKind = BindingKind::Other(6);

/// One program of a compiled tag.
struct Compiled {
    /// The tag's file name.
    file: String,
    reflection: Reflection,
    /// Its instructions, each with its opcode's token.
    code: Vec<Vec<u32>>,
}

fn instructions(chunk: &[u8]) -> Vec<Vec<u32>> {
    let words: Vec<u32> = chunk.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let mut out = Vec::new();
    // The version and the length come first.
    let mut at = 2;
    while at < words.len() {
        // Custom data has its length in the next token.
        let length = if words[at] & 0x7FF == 53 { words[at + 1] } else { (words[at] >> 24) & 0x7F } as usize;
        assert!(length > 0 && at + length <= words.len(), "an instruction of {length} tokens at {at}");
        out.push(words[at..at + length].to_vec());
        at += length;
    }
    out
}

/// Every program of the kit's compiled shaders whose file `wanted` takes.
fn compiled(wanted: impl Fn(&str) -> bool) -> Option<Vec<Compiled>> {
    let root = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK")?;
    let folder = root.join("rasterizer/shaders");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&folder).expect("the compiled shaders").flatten().map(|entry| entry.path()).collect();
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let file = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let shader = [".pixel_shader", ".vertex_shader", ".compute_shader"].iter().any(|kind| file.ends_with(kind));
        if !shader || !wanted(&file) {
            continue;
        }
        let bytes = std::fs::read(&path).expect("a compiled shader");
        for (start, length) in find_containers(&bytes).containers {
            let container = Container::parse(&bytes[start..start + length]).unwrap_or_else(|why| panic!("{file}: {why}"));
            let reflection = container.chunk(*b"RDEF").map(parse_rdef).unwrap_or_else(|| panic!("{file}: no reflection data"));
            let code = container.chunk(*b"SHEX").or_else(|| container.chunk(*b"SHDR")).unwrap_or_else(|| panic!("{file}: no code"));
            out.push(Compiled {
                reflection: reflection.unwrap_or_else(|why| panic!("{file}: {why}")),
                code: instructions(code),
                file: file.clone(),
            });
        }
    }
    Some(out)
}

#[derive(Debug, Clone, PartialEq)]
struct Field {
    name: String,
    base: BaseType,
    class: u16,
    rows: u16,
    columns: u16,
    offset: u32,
    /// Not in the reflection of a struct's member.
    size: Option<u32>,
}

impl Field {
    fn of_variable(variable: &Variable) -> Self {
        assert_eq!(variable.elements, 0, "{}: no array is declared", variable.name);
        let Variable { name, base, class, rows, columns, offset, size, .. } = variable.clone();
        Self { name, base, class, rows, columns, offset, size: Some(size) }
    }

    fn of_member(member: &Member) -> Self {
        let Member { name, base, class, rows, columns, offset } = member.clone();
        Self { name, base, class, rows, columns, offset, size: None }
    }
}

/// How the fields of a block lie.
#[derive(Clone, Copy, PartialEq)]
enum Packing {
    /// `cbuffer`: no vector crosses 16 bytes, a matrix starts at them.
    Constants,
    /// An element of a structured buffer: one after the other.
    Tight,
}

/// `fields`, by type and name, where HLSL puts them, and the bytes they take.
fn laid_out(fields: &[(String, String)], packing: Packing) -> (Vec<Field>, u32) {
    let mut end = 0_u32;
    let mut out = Vec::new();
    for (kind, name) in fields {
        let named = |prefix: &str| kind.strip_prefix(prefix);
        let (base, shape) = [("float", BaseType::Float), ("uint", BaseType::UInt), ("bool", BaseType::Bool)]
            .into_iter()
            .find_map(|(prefix, base)| Some((base, named(prefix)?)))
            .unwrap_or_else(|| panic!("{kind} {name}: a type this test does not know"));
        // The class: 0 a scalar, 1 a vector, 3 a matrix by columns.
        let (class, rows, columns) = match shape {
            "" => (0, 1, 1),
            "2" | "3" | "4" => (1, 1, shape.parse::<u16>().expect("a number")),
            "3x3" => (3, 3, 3),
            "4x4" => (3, 4, 4),
            other => panic!("{kind} {name}: the shape {other}"),
        };
        let size = if class == 3 { 16 * (u32::from(columns) - 1) + 4 * u32::from(rows) } else { 4 * u32::from(columns) };
        if packing == Packing::Constants && (class == 3 || end % 16 + size > 16) {
            end = end.next_multiple_of(16);
        }
        out.push(Field { name: name.clone(), base, class, rows, columns, offset: end, size: (packing == Packing::Constants).then_some(size) });
        end += size;
    }
    (out, if packing == Packing::Constants { end.next_multiple_of(16) } else { end })
}

struct Texture {
    /// The start of the target that sees it: `cs`, `vs`, `ps`.
    stage: &'static str,
    name: String,
    /// `D3D_SRV_DIMENSION`.
    dimension: u32,
    slot: u32,
}

struct Buffer {
    name: String,
    kind: BindingKind,
    element: String,
    slot: u32,
}

/// What a header declares.
#[derive(Default)]
struct Header {
    blocks: BTreeMap<String, (Vec<Field>, u32)>,
    structs: BTreeMap<String, (Vec<Field>, u32)>,
    textures: Vec<Texture>,
    buffers: Vec<Buffer>,
}

impl Header {
    /// By the few forms our headers are written in; any other line fails.
    fn read(text: &str) -> Self {
        let mut header = Self::default();
        let mut open = (String::new(), Vec::new());
        for line in text.lines().map(str::trim) {
            if line.is_empty() || line == "{" || line.starts_with("#define ") || line.starts_with("static ") {
                continue;
            }
            if let Some(name) = line.strip_prefix("struct ") {
                open = (name.to_owned(), Vec::new());
                continue;
            }
            if line == "};" {
                let (name, fields) = std::mem::take(&mut open);
                header.structs.insert(name, laid_out(&fields, Packing::Tight));
                continue;
            }
            if line == "CBUFFER_END" {
                let (name, fields) = std::mem::take(&mut open);
                header.blocks.insert(name, laid_out(&fields, Packing::Constants));
                continue;
            }
            let Some((form, rest)) = line.split_once('(') else {
                let (kind, name) = line.strip_suffix(';').and_then(|line| line.split_once(' ')).unwrap_or_else(|| panic!("{line}"));
                open.1.push((kind.to_owned(), name.to_owned()));
                continue;
            };
            let given: Vec<&str> = rest.trim_end_matches(')').split(',').map(str::trim).collect();
            let slot = || given.last().and_then(|slot| slot.parse::<u32>().ok()).unwrap_or_else(|| panic!("{line}: no register"));
            let mut texture = |stage| {
                let dimension = match given[0] {
                    "_2D" => 4,
                    "_2D_ARRAY" => 5,
                    other => panic!("{line}: the dimension {other}"),
                };
                header.textures.push(Texture { stage, name: given[1].to_owned(), dimension, slot: slot() });
            };
            match form {
                "CBUFFER_BEGIN" => open = (given[0].to_owned(), Vec::new()),
                "CBUFFER_CONST" => {
                    assert_eq!(given[0], open.0, "{line}: in another block");
                    open.1.push((given[1].to_owned(), given[2].to_owned()));
                }
                "COMPUTE_TEXTURE_AND_SAMPLER" => texture("cs"),
                "VERTEX_TEXTURE_AND_SAMPLER" => texture("vs"),
                "PIXEL_TEXTURE_AND_SAMPLER" => texture("ps"),
                "STRUCTURED_BUFFER" | "RW_STRUCTURED_BUFFER" => header.buffers.push(Buffer {
                    name: given[0].to_owned(),
                    kind: if form == "STRUCTURED_BUFFER" { STRUCTURED } else { WRITABLE_STRUCTURED },
                    element: given[2].to_owned(),
                    slot: slot(),
                }),
                _ => panic!("{line}: a form this test does not know"),
            }
        }
        header
    }

    /// Everything it declares, by the names that [`Self::compare`] gives.
    fn declared(&self) -> BTreeSet<String> {
        let blocks = self.blocks.iter().flat_map(|(block, (fields, _))| fields.iter().map(move |field| format!("{block}.{}", field.name)));
        let textures = self.textures.iter().flat_map(|texture| ["texture", "sampler"].map(|what| format!("{what} {}", texture.name)));
        let buffers = self.buffers.iter().flat_map(|buffer| {
            let members = self.structs[&buffer.element].0.iter().map(move |field| format!("{}.{}", buffer.name, field.name));
            members.chain([format!("buffer {}", buffer.name)])
        });
        blocks.chain(textures).chain(buffers).collect()
    }

    /// That whatever `shader` has of it is as declared here; what it has goes
    /// into `shown`.
    fn compare(&self, shader: &Compiled, shown: &mut BTreeSet<String>) {
        let Compiled { file, reflection, .. } = shader;
        let block_of = |name: &str| reflection.constant_buffers.iter().find(|block| block.name == name);
        for (name, (fields, size)) in &self.blocks {
            let Some(found) = block_of(name) else { continue };
            assert_eq!(found.variables.iter().map(Field::of_variable).collect::<Vec<_>>(), *fields, "{file}: {name}");
            assert_eq!(found.size, *size, "{file}: {name}'s size");
            shown.extend(fields.iter().map(|field| format!("{name}.{}", field.name)));
        }
        for buffer in &self.buffers {
            let name = &buffer.name;
            let Some(binding) = reflection.bindings.iter().find(|binding| binding.name == *name) else { continue };
            assert_eq!((binding.kind, binding.slot), (buffer.kind, buffer.slot), "{file}: {name}");
            let (fields, size) = &self.structs[&buffer.element];
            let element = block_of(name).and_then(|block| block.variable("$Element")).unwrap_or_else(|| panic!("{file}: {name} has no element"));
            assert_eq!(element.members.iter().map(Field::of_member).collect::<Vec<_>>(), *fields, "{file}: {name}");
            assert_eq!(element.size, *size, "{file}: {name}'s element");
            shown.insert(format!("buffer {name}"));
            shown.extend(fields.iter().map(|field| format!("{name}.{}", field.name)));
        }
        for texture in self.textures.iter().filter(|texture| reflection.target.starts_with(texture.stage)) {
            let name = &texture.name;
            for binding in &reflection.bindings {
                if binding.name == format!("GlobalTexture_{name}") {
                    let found = (binding.kind, binding.dimension, binding.slot);
                    assert_eq!(found, (BindingKind::Texture, texture.dimension, texture.slot), "{file}: {name}");
                    shown.insert(format!("texture {name}"));
                } else if binding.name == format!("GlobalSampler_{name}") {
                    assert_eq!((binding.kind, binding.slot), (BindingKind::Sampler, texture.slot), "{file}: {name}'s sampler");
                    shown.insert(format!("sampler {name}"));
                }
            }
        }
    }

    /// What it declares and none of `shaders` shows.
    fn not_shown<'a>(&self, shaders: impl Iterator<Item = &'a Compiled>) -> Vec<String> {
        let mut shown = BTreeSet::new();
        for shader in shaders {
            self.compare(shader, &mut shown);
        }
        self.declared().difference(&shown).cloned().collect()
    }
}

/// The offsets that this test gives the fields, on a block whose rules matter:
/// a scalar fills the row of a `float3`, a vector that does not fit starts a new
/// row, and a `float3x3` ends 4 bytes before one.
#[test]
fn a_header_is_laid_out_as_hlsl_does() {
    let text = "CBUFFER_BEGIN(A)\nCBUFFER_CONST(A, float3, a, k)\nCBUFFER_CONST(A, float, b, k)\nCBUFFER_CONST(A, float, c, k)\n\
                CBUFFER_CONST(A, float4, d, k)\nCBUFFER_CONST(A, float3x3, e, k)\nCBUFFER_CONST(A, bool, f, k)\nCBUFFER_END\n\
                struct S\n{\nuint a;\nfloat4 b;\n};";
    let header = Header::read(text);
    let offsets = |fields: &[Field]| fields.iter().map(|field| field.offset).collect::<Vec<_>>();
    let (fields, size) = &header.blocks["A"];
    assert_eq!((offsets(fields), *size), (vec![0, 12, 16, 32, 48, 92], 96));
    let (fields, size) = &header.structs["S"];
    assert_eq!((offsets(fields), *size), (vec![0, 4], 20));
}

/// Every member of `RainPS` and `RainVS`: name, type, order, offset and size.
#[test]
fn kit_the_rain_header_is_that_of_the_compiled_shaders() {
    let Some(shaders) = compiled(|_| true) else { return };
    assert_eq!(Header::read(RAIN_REGISTERS).not_shown(shaders.iter()), Vec::<String>::new(), "declared, and in no compiled shader");
}

/// Every constant, buffer, member of a buffer and texture of the cheap
/// particles, with the registers. The two samplers are the only things that no
/// compiled shader shows: the type textures are loaded from, not sampled.
#[test]
fn kit_the_cheap_particle_header_is_that_of_the_compiled_shaders() {
    let Some(shaders) = compiled(|file| file.starts_with("cheap_particles_")) else { return };
    let header = Header::read(CHEAP_PARTICLE_REGISTERS);
    assert_eq!(header.not_shown(shaders.iter()), ["sampler cs_type_texture", "sampler vs_type_texture"], "declared, and in no compiled shader");

    // `dcl_thread_group`, which the three thread macros stand for.
    let groups: Vec<&[u32]> = shaders.iter().flat_map(|shader| &shader.code).filter(|code| code[0] & 0x7FF == 155).map(|code| &code[1..]).collect();
    assert!(!groups.is_empty());
    for stage in ["INIT", "SPAWN", "UPDATE"] {
        assert!(CHEAP_PARTICLE_REGISTERS.contains(&format!("#define CS_CHEAP_PARTICLE_{stage}_THREADS 64\n")));
    }
    assert!(groups.iter().all(|group| **group == [64, 1, 1]), "{groups:?}");
}

/// `clip(alpha - k_decorator_alpha_test_threshold)` of the compiled decorators:
/// a `mad` with the threshold negated, `lt` 0, `discard`.
#[test]
fn kit_the_decorators_clip_at_the_threshold_of_our_header() {
    const MAD: u32 = 50;
    const LT: u32 = 49;
    const DISCARD: u32 = 13;
    /// An operand that is one number in the code.
    const NUMBER: u32 = 0x4001;
    let Some(shaders) = compiled(|file| file.starts_with("decorator_") && file.ends_with(".pixel_shader")) else { return };
    assert!(!shaders.is_empty());
    let header = whole_file(Gen3Dialect::Reach, "decorators\\decorators.h", "").expect("the header");
    let value = header.trim().strip_prefix("#define k_decorator_alpha_test_threshold ").and_then(|value| value.strip_suffix('f'));
    let ours: f32 = value.and_then(|value| value.parse().ok()).expect("a number");
    for Compiled { file, code, .. } in &shaders {
        let place = |wanted: u32| code.iter().position(|code| code[0] & 0x7FF == wanted);
        let discard = place(DISCARD).unwrap_or_else(|| panic!("{file}: nothing is clipped"));
        // The register and the lane that an operand of one lane writes or reads.
        let written = |operand: &[u32]| (operand[1], ((operand[0] >> 4) & 0xF).trailing_zeros());
        let read = |operand: &[u32]| (operand[1], (operand[0] >> 4) & 3);
        let before = |opcode: u32, end: usize, result: (u32, u32)| {
            let found = code[..end].iter().rposition(|code| code[0] & 0x7FF == opcode && written(&code[1..3]) == result);
            found.unwrap_or_else(|| panic!("{file}: no opcode {opcode} writes what is tested"))
        };
        let test = before(LT, discard, read(&code[discard][1..3]));
        assert_eq!(code[test][5..], [NUMBER, 0], "{file}: less than 0");
        let less = before(MAD, test, read(&code[test][3..5]));
        let [.., NUMBER, threshold] = code[less][..] else { panic!("{file}: the threshold is not a number in the code") };
        assert_eq!(-f32::from_bits(threshold), ours, "{file}");
    }
}
