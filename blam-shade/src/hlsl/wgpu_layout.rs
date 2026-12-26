//! What the emitters share: the std140 layout of a pass's uniform blocks, the
//! declarations of a stage's bindings, and the semantic → location tables both
//! stages read. The binding convention itself is [`crate::interface`].
//!
//! A stage has one block a [`BlockLifetime`] it reads from. `View` and
//! `Object` are kept rows of one layout for all shaders of a family
//! ([`ConstantTable`](crate::engine_constants::ConstantTable)): a stage
//! declares the members it reads, each at the table's offset, with
//! `baboon_gap_N` members in between. `Material` and `Draw` are laid out for
//! each pass, the vertex stage's members first.
//!
//! naga 30's Metal writer lays a std140 array of scalars or 2-vectors out at
//! the element's own size (std140's stride is 16) and every member after it
//! at the wrong offset, silently. So no such array reaches a uniform block:
//! [`Layout::Widened`] puts each element in a 16-byte slot of a 4-vector
//! array, which every writer agrees on.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::ops::Range;

use crate::interface::{
    self as shader_interface, BlockLifetime, SamplerBinding, StorageBinding, TextureBinding, TextureKind, UniformBlock, UniformMember, ValueType,
    WgpuInterface,
};

/// A uniform's shape in its block, after the emitter's rewrites: no `bool` (a
/// `uint` stands for it) and no array of scalars or 2-vectors.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Layout {
    Value(ValueType),
    /// An array of scalars or 2-vectors, each element in the first
    /// components of a 4-vector: declared as a `vec4` / `ivec4` / `uvec4`
    /// array and read through `.x` or `.xy`. Its members report the element
    /// type with a 16-byte stride.
    Widened(ValueType, u32),
    /// An array of anything else: 3- or 4-vectors, matrices, structs, arrays.
    Array(Box<Layout>, u32),
    /// Named fields, in order.
    Struct(Vec<(String, Layout)>),
}

fn round_up(value: u32, to: u32) -> u32 {
    value.div_ceil(to) * to
}

/// std140's base alignment and size of a value.
fn value_shape(ty: ValueType) -> (u32, u32) {
    match ty {
        ValueType::Float | ValueType::Int | ValueType::UInt => (4, 4),
        ValueType::Vec2 | ValueType::IVec2 | ValueType::UVec2 => (8, 8),
        ValueType::Vec3 | ValueType::IVec3 | ValueType::UVec3 => (16, 12),
        ValueType::Vec4 | ValueType::IVec4 | ValueType::UVec4 => (16, 16),
        // Columns of 3-vectors, each padded to 16 bytes: GLSL `mat3`.
        ValueType::Mat3 => (16, 48),
        ValueType::Mat4 => (16, 64),
        // GLSL `mat4x3`: four columns of 3-vectors.
        ValueType::Mat4x3 => (16, 64),
    }
}

impl Layout {
    /// std140's base alignment and size.
    pub fn shape(&self) -> (u32, u32) {
        match self {
            Self::Value(ty) => value_shape(*ty),
            Self::Widened(_, count) => (16, 16 * count),
            Self::Array(element, count) => {
                let (align, size) = element.shape();
                let align = round_up(align, 16);
                (align, round_up(size, align) * count)
            }
            Self::Struct(fields) => {
                let mut end = 0;
                let mut align = 16;
                for (_, field) in fields {
                    let (field_align, size) = field.shape();
                    end = round_up(end, field_align) + size;
                    align = align.max(field_align);
                }
                (align, round_up(end, align))
            }
        }
    }

    /// The members this one is, flattened from `offset`: a struct's fields
    /// as `name.field`, an array of structs or arrays element by element as
    /// `name[i]`.
    fn flatten(&self, name: &str, offset: u32, members: &mut Vec<UniformMember>) {
        match self {
            Self::Value(ty) => members.push(UniformMember { name: name.to_owned(), ty: *ty, offset, stride: 0, count: 1 }),
            Self::Widened(ty, count) => {
                members.push(UniformMember { name: name.to_owned(), ty: *ty, offset, stride: 16, count: *count });
            }
            Self::Array(element, count) => {
                let (align, size) = element.shape();
                let stride = round_up(size, round_up(align, 16));
                match **element {
                    Self::Value(ty) => {
                        members.push(UniformMember { name: name.to_owned(), ty, offset, stride, count: *count });
                    }
                    _ => {
                        for at in 0..*count {
                            element.flatten(&format!("{name}[{at}]"), offset + at * stride, members);
                        }
                    }
                }
            }
            Self::Struct(fields) => {
                let mut end = 0;
                for (field_name, field) in fields {
                    let (align, size) = field.shape();
                    let at = round_up(end, align);
                    field.flatten(&format!("{name}.{field_name}"), offset + at, members);
                    end = at + size;
                }
            }
        }
    }
}

/// The std140 block holding `members` in order: each one's offset, and the
/// block's size rounded to 16 bytes.
pub fn uniform_block(members: &[(String, Layout)]) -> UniformBlock {
    let mut flat = Vec::new();
    let mut end = 0;
    for (name, layout) in members {
        let (align, size) = layout.shape();
        let at = round_up(end, align);
        layout.flatten(name, at, &mut flat);
        end = at + size;
    }
    UniformBlock { size: round_up(end, 16), members: flat }
}

/// The line that opens a stage's bindings in its source, and the one that
/// closes them: what [`link`](super::emit::link) writes again for a pair.
pub const BINDINGS_BEGIN: &str = "// wgpu bindings\n";
pub const BINDINGS_END: &str = "// end of wgpu bindings\n";

/// What a filler member of a kept row is named, with a number after it. No
/// shader reads one, and no interface lists it.
pub(super) const GAP: &str = "baboon_gap_";

/// One member of a stage's uniform block, enough to declare it again in
/// the other stage of a pass.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BlockMember {
    /// The uniform's name, as the interface reports it.
    pub name: String,
    /// Its declaration inside the block (`    vec4 hlsl_u_x[5];\n`).
    pub line: String,
    pub layout: Layout,
    /// Its place in a kept row, a multiple of 16; `None` in a block that is
    /// laid out for the pass.
    pub offset: Option<u32>,
}

impl BlockMember {
    /// `members` as they stand in their block: a kept row's at their own
    /// places, the others packed in the order they come. Each with where it
    /// starts and where it ends.
    fn placed(members: &[Self]) -> Result<Vec<(&Self, u32, u32)>, String> {
        let mut order: Vec<&Self> = members.iter().collect();
        order.sort_by_key(|member| member.offset);
        let mut end = 0;
        let mut placed: Vec<(&Self, u32, u32)> = Vec::with_capacity(order.len());
        for member in order {
            let (align, size) = member.layout.shape();
            let at = member.offset.unwrap_or_else(|| round_up(end, align));
            if member.offset.is_some() && at < end {
                return Err(format!("the uniform {} lies on another one", member.name));
            }
            end = at + size;
            placed.push((member, at, end));
        }
        Ok(placed)
    }
}

/// A block's GLSL name.
fn block_name(lifetime: BlockLifetime) -> &'static str {
    match lifetime {
        BlockLifetime::View => "hlsl_View",
        BlockLifetime::Material => "hlsl_Material",
        BlockLifetime::Object => "hlsl_Object",
        BlockLifetime::Draw => "hlsl_Draw",
    }
}

/// What a stage binds, as declarations. The linker uses the union as the full
/// pass layout; the vertex stage's own declarations are its prefix.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WgpuBindings {
    /// The struct definitions the blocks' members need (`T_` and `U_`), by
    /// name, dependencies first.
    pub structs: Vec<(String, String)>,
    /// By [`BlockLifetime`].
    pub blocks: [Vec<BlockMember>; 4],
    /// Textures in binding order: name, kind, the GLSL texture type.
    #[serde(with = "crate::hlsl::serde_binding_textures")]
    pub textures: Vec<(String, TextureKind, &'static str)>,
    /// Those of `textures` the stage samples. One it only loads has no sampler
    /// (Halo 3's `albedo_texture`, Reach's per-vertex wetness).
    pub sampled: BTreeSet<String>,
    /// Storage buffers in binding order.
    pub buffers: Vec<String>,
    /// Those of `buffers` the stage writes.
    pub written: BTreeSet<String>,
}

impl WgpuBindings {
    /// Both stages' bindings, `self`'s first: a member, texture or buffer
    /// both declare must be declared alike.
    pub fn union(&self, other: &Self) -> Result<Self, String> {
        let mut union = self.clone();
        for (name, text) in &other.structs {
            match union.structs.iter().find(|(known, _)| known == name) {
                Some((_, known)) if known != text => return Err(format!("the struct {name} differs between the stages")),
                Some(_) => {}
                None => union.structs.push((name.clone(), text.clone())),
            }
        }
        for (block, members) in union.blocks.iter_mut().zip(&other.blocks) {
            for member in members {
                match block.iter().find(|known| known.name == member.name) {
                    Some(known) if known != member => {
                        return Err(format!("the uniform {} differs between the stages", member.name));
                    }
                    Some(_) => {}
                    None => block.push(member.clone()),
                }
            }
        }
        for texture in &other.textures {
            match union.textures.iter().find(|known| known.0 == texture.0) {
                Some(known) if known != texture => return Err(format!("the texture {} differs between the stages", texture.0)),
                Some(_) => {}
                None => union.textures.push(texture.clone()),
            }
        }
        union.sampled.extend(other.sampled.iter().cloned());
        for buffer in &other.buffers {
            if !union.buffers.contains(buffer) {
                union.buffers.push(buffer.clone());
            }
        }
        union.written.extend(other.written.iter().cloned());
        Ok(union)
    }

    /// What the pixel stage of a pass declares, of the pass's bindings
    /// (`self`) and its own: in a block laid out for the pass everything that
    /// comes before its own members, of a kept row its own members alone.
    pub fn for_pixel(&self, own: &Self) -> Self {
        let mut bindings = self.clone();
        for lifetime in [BlockLifetime::View, BlockLifetime::Object] {
            bindings.blocks[lifetime as usize].clone_from(&own.blocks[lifetime as usize]);
        }
        bindings
    }

    /// The interface these bindings make (without attributes and varyings).
    /// `shared_samplers` is a sampler slot by texture; without it texture `i`
    /// has slot `i`, and a texture that is only loaded has no sampler at its
    /// slot. More slots than a stage may bind
    /// ([`MAX_SAMPLERS`](crate::interface::MAX_SAMPLERS)) are told as they
    /// are: whoever asked knows the sampler states and shares slots.
    pub fn interface(&self, shared_samplers: Option<&[u8]>) -> Result<WgpuInterface, String> {
        let mut interface = WgpuInterface::default();
        for (block, members) in interface.blocks.iter_mut().zip(&self.blocks) {
            if members.is_empty() {
                continue;
            }
            // Two names of one row (`g_exposure` in the pixel stage,
            // `v_exposure` in the vertex stage) may stand at one place here,
            // so each member of a kept row is placed on its own.
            let mut flat = Vec::new();
            let mut end = 0;
            let mut order: Vec<&BlockMember> = members.iter().collect();
            order.sort_by_key(|member| member.offset);
            for member in order {
                let (align, size) = member.layout.shape();
                let at = member.offset.unwrap_or_else(|| round_up(end, align));
                member.layout.flatten(&member.name, at, &mut flat);
                end = end.max(at + size);
            }
            *block = Some(UniformBlock { size: round_up(end, 16), members: flat });
        }
        let mut slots = BTreeSet::new();
        for (index, (name, kind, _)) in self.textures.iter().enumerate() {
            let slot = sampler_slot(index, name, shared_samplers)?;
            if self.sampled.contains(name) {
                slots.insert(slot);
            }
            interface.textures.push(TextureBinding {
                name: name.clone(),
                kind: *kind,
                binding: shader_interface::texture_binding(index as u32),
                sampler_slot: slot,
            });
        }
        interface.samplers = slots.into_iter().map(|slot| SamplerBinding { slot, binding: shader_interface::sampler_binding(slot) }).collect();
        interface.buffers =
            self.buffers.iter().enumerate().map(|(binding, name)| StorageBinding { name: name.clone(), binding: binding as u32 }).collect();
        interface.written = interface.buffers.iter().filter(|buffer| self.written.contains(&buffer.name)).map(|buffer| buffer.binding).collect();
        Ok(interface)
    }

    /// The declarations, between [`BINDINGS_BEGIN`] and [`BINDINGS_END`], by
    /// the binding convention. `shared_samplers` as for [`Self::interface`];
    /// each sampled texture's sampler is the macro `hlsl_s_<texture>`, which the
    /// stage's sampling calls name. Structs `source` already defines are not
    /// written again.
    pub fn declare(&self, shared_samplers: Option<&[u8]>, source: &str) -> Result<String, String> {
        self.declare_structs(shared_samplers, |declaration| source.contains(declaration))
    }

    /// Redeclare without making a temporary copy of the stage with its old
    /// bindings removed. If the declarations did not change, borrow its text.
    pub(super) fn redeclare<'a>(&self, shared_samplers: Option<&[u8]>, source: &'a str) -> Result<Cow<'a, str>, String> {
        let range = binding_range(source)?;
        let before = &source[..range.start];
        let after = &source[range.end..];
        let bindings = self.declare_structs(shared_samplers, |declaration| {
            before.contains(declaration) || after.contains(declaration) || {
                // The old lookup searched the two sections concatenated.
                let bytes = declaration.as_bytes();
                (1..bytes.len()).any(|split| before.as_bytes().ends_with(&bytes[..split]) && after.as_bytes().starts_with(&bytes[split..]))
            }
        })?;
        if &source[range] == bindings.as_str() {
            return Ok(Cow::Borrowed(source));
        }
        let mut linked = String::with_capacity(before.len() + bindings.len() + after.len());
        linked.push_str(before);
        linked.push_str(&bindings);
        linked.push_str(after);
        Ok(Cow::Owned(linked))
    }

    fn declare_structs(&self, shared_samplers: Option<&[u8]>, has_definition: impl Fn(&str) -> bool) -> Result<String, String> {
        let mut text = String::from(BINDINGS_BEGIN);
        for (name, definition) in &self.structs {
            if !has_definition(&format!("struct {name} {{")) {
                text.push_str(definition);
            }
        }
        // The blocks have no instance names, so every member is a name of the
        // whole stage: the gaps are counted through all blocks.
        let mut gaps = 0;
        for (lifetime, members) in BlockLifetime::ALL.into_iter().zip(&self.blocks) {
            if members.is_empty() {
                continue;
            }
            let _ = writeln!(
                text,
                "layout(std140, set = {}, binding = {}) uniform {} {{",
                shader_interface::UNIFORM_GROUP,
                lifetime.binding(),
                block_name(lifetime)
            );
            let mut end = 0;
            for (member, at, after) in BlockMember::placed(members)? {
                if member.offset.is_some() {
                    declare_gap(end, at, &mut gaps, &mut text);
                }
                text.push_str(&member.line);
                end = after;
            }
            text.push_str("};\n");
        }
        let group = shader_interface::TEXTURE_GROUP;
        let mut slots = BTreeSet::new();
        for (index, (name, _, glsl)) in self.textures.iter().enumerate() {
            let binding = shader_interface::texture_binding(index as u32);
            let slot = sampler_slot(index, name, shared_samplers)?;
            let _ = writeln!(text, "layout(set = {group}, binding = {binding}) uniform {glsl} {name};");
            if self.sampled.contains(name) {
                slots.insert(slot);
                let _ = writeln!(text, "#define hlsl_s_{name} hlsl_sampler{slot}");
            }
        }
        for slot in slots {
            let binding = shader_interface::sampler_binding(slot);
            let _ = writeln!(text, "layout(set = {group}, binding = {binding}) uniform sampler hlsl_sampler{slot};");
        }
        for (binding, name) in self.buffers.iter().enumerate() {
            let access = if self.written.contains(name) { "" } else { "readonly " };
            let _ = writeln!(
                text,
                "layout(std430, set = {}, binding = {binding}) {access}buffer hlsl_buffer_{name} {{ uint {name}[]; }};",
                shader_interface::STORAGE_GROUP
            );
        }
        text.push_str(BINDINGS_END);
        Ok(text)
    }
}

/// Members that fill a kept row from `end` to `at`: single floats up to a
/// multiple of 16, then whole rows. With them std140 alone gives every member
/// its place, whoever reads the text.
fn declare_gap(mut end: u32, at: u32, gaps: &mut u32, text: &mut String) {
    while end < at && !end.is_multiple_of(16) {
        let _ = writeln!(text, "    float {GAP}{gaps};");
        *gaps += 1;
        end += 4;
    }
    if end < at {
        let _ = writeln!(text, "    vec4 {GAP}{gaps}[{}];", (at - end) / 16);
        *gaps += 1;
    }
}

/// Texture `index`'s sampler slot.
fn sampler_slot(index: usize, name: &str, shared_samplers: Option<&[u8]>) -> Result<u32, String> {
    match shared_samplers {
        None => Ok(index as u32),
        Some(slots) => slots.get(index).map(|slot| u32::from(*slot)).ok_or_else(|| format!("no sampler slot for the texture {name}")),
    }
}

/// `source` with its bindings (between [`BINDINGS_BEGIN`] and
/// [`BINDINGS_END`]) replaced by `bindings`.
pub fn replace_bindings(source: &str, bindings: &str) -> Result<String, String> {
    let range = binding_range(source)?;
    Ok(format!("{}{bindings}{}", &source[..range.start], &source[range.end..]))
}

fn binding_range(source: &str) -> Result<Range<usize>, String> {
    let begin = source.find(BINDINGS_BEGIN).ok_or("a stage without its bindings")?;
    let end = source[begin..].find(BINDINGS_END).ok_or("a stage whose bindings do not close")? + begin + BINDINGS_END.len();
    Ok(begin..end)
}

/// Vertex attributes by semantic (canonical, upper case: `TEXCOORD0`): one
/// fixed location each, so a vertex type's buffer layout serves every stage
/// that reads it. The commonest come first. 30 locations: DX12's
/// `max_vertex_attributes` (Metal gives 31); a stage reading one past 15
/// needs the device's limit raised above WebGPU's default 16. Every entry is
/// a vertex input some translated stage declares (Halo 3, ODST and Reach kit
/// sources: the water shading vertex's `POSITION1`–`7` and `NORMAL1`–`4`,
/// `static_prt_quadratic_vs`'s `BLENDWEIGHT1`–`3`), so none can go; the
/// others share a slot instead ([`SHARED_ATTRIBUTES`]).
/// `BLENDINDICES1`, which once held a slot, no Halo 3, ODST or Reach kit
/// source reads.
const ATTRIBUTES: [&str; 30] = [
    "POSITION0", "NORMAL0", "TEXCOORD0", "TANGENT0", "BINORMAL0", "BLENDINDICES0", "BLENDWEIGHT0", "COLOR0",
    "TEXCOORD1", "TEXCOORD2", "TEXCOORD3", "TEXCOORD4", "TEXCOORD5", "TEXCOORD6", "TEXCOORD7", "BLENDWEIGHT1",
    "POSITION1", "POSITION2", "POSITION3", "POSITION4", "POSITION5", "POSITION6", "POSITION7", "NORMAL1",
    "NORMAL2", "NORMAL3", "NORMAL4", "BLENDWEIGHT2", "BLENDWEIGHT3", "COLOR1",
];

/// Semantics placed at another's location: (semantic, the one whose slot it
/// takes). A pair may share only while no stage declares both and no layout
/// feeds both. `COLOR2` is the Reach and Halo 4 decorators' instance
/// `auxilary_info` (Reach `decorators.hlsl`'s `s_decorator_instance_input`,
/// the one kit vertex input with that semantic; the decorator layout feeds
/// it); `BLENDWEIGHT3` is read only by the PRT quadratic entries
/// (`static_prt_quadratic_vs`: Halo 3 and ODST `entry_points.fx`,
/// `terrain_new.fx`, Reach `foliage.hlsl`), which declare no `COLOR2`, and
/// no layout feeds it (PRT streams are not uploaded: a PRT instance draws
/// `static_sh`). Halo 3's other `COLOR2` input (the contrail's
/// `next_col_sample`) sits in the `pc` DX9 branch beside a `COLOR3` that
/// has no location either. `BINORMAL1` is the second frame of Halo 2's sprites
/// and beams, read only by its `particle` vertex shader; `BLENDWEIGHT2` is
/// another of the PRT quadratic inputs, which Halo 2 does not have.
const SHARED_ATTRIBUTES: [(&str, &str); 2] = [("COLOR2", "BLENDWEIGHT3"), ("BINORMAL1", "BLENDWEIGHT2")];

/// Varyings by semantic: the vertex stage's output and the pixel stage's
/// input meet at one location though each is translated alone. The first 16
/// (what the translated Halo 3, ODST, Reach and Halo 4 stages and the Halo CE
/// and Halo 2 pixel stages use) fit WebGPU's default
/// `max_inter_stage_shader_variables`; the rest need it raised (Metal on
/// Apple GPUs gives 31).
const VARYINGS: [&str; 24] = [
    "TEXCOORD0", "TEXCOORD1", "TEXCOORD2", "TEXCOORD3", "TEXCOORD4", "TEXCOORD5", "TEXCOORD6", "TEXCOORD7",
    "TEXCOORD8", "TEXCOORD9", "TEXCOORD10", "TEXCOORD11", "COLOR0", "COLOR1", "NORMAL0", "FOG0",
    "TEXCOORD12", "TEXCOORD13", "TEXCOORD14", "TEXCOORD15", "TANGENT0", "BINORMAL0", "COLOR2", "COLOR3",
];

/// The fixed location of a vertex input, by canonical semantic.
/// A semantic of `SHARED_ATTRIBUTES` has its partner's location.
pub fn attribute_location(semantic: &str) -> Option<u32> {
    let semantic = SHARED_ATTRIBUTES.iter().find(|(shared, _)| *shared == semantic).map_or(semantic, |(_, partner)| *partner);
    ATTRIBUTES.iter().position(|known| *known == semantic).map(|at| at as u32)
}

/// The fixed location of a varying, by canonical semantic.
pub fn varying_location(semantic: &str) -> Option<u32> {
    VARYINGS.iter().position(|known| *known == semantic).map(|at| at as u32)
}

/// The separate GLSL texture type of a stencil, a [`TextureKind::D2`] of whole
/// numbers.
pub const STENCIL_TEXTURE: &str = "utexture2D";

/// The separate GLSL texture type a stage declares for a binding of
/// `kind`: the emitter's `texture_type` for the source kind each binding
/// kind comes from (a 1D texture and a buffer have no binding kind).
pub fn glsl_texture_type(kind: TextureKind) -> &'static str {
    match kind {
        TextureKind::D2 => "texture2D",
        TextureKind::D2Array => "texture2DArray",
        TextureKind::D3 => "texture3D",
        TextureKind::Cube => "textureCube",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// std140 by hand: a float after a vec3 packs into its last four bytes;
    /// an array of floats takes 16 bytes an element; a struct rounds to 16;
    /// a mat4x3 is four padded columns.
    #[test]
    fn a_wgpu_uniform_block_follows_std140() {
        let members = vec![
            ("a".to_owned(), Layout::Value(ValueType::Vec3)),
            ("b".to_owned(), Layout::Value(ValueType::Float)),
            ("c".to_owned(), Layout::Widened(ValueType::Float, 5)),
            ("d".to_owned(), Layout::Value(ValueType::Vec2)),
            (
                "s".to_owned(),
                Layout::Array(
                    Box::new(Layout::Struct(vec![
                        ("x".to_owned(), Layout::Value(ValueType::Float)),
                        ("y".to_owned(), Layout::Widened(ValueType::Vec2, 2)),
                    ])),
                    2,
                ),
            ),
            ("m".to_owned(), Layout::Value(ValueType::Mat4x3)),
            ("v".to_owned(), Layout::Array(Box::new(Layout::Value(ValueType::Vec4)), 3)),
        ];
        let block = uniform_block(&members);
        let at = |name: &str| block.members.iter().find(|member| member.name == name).unwrap().clone();
        assert_eq!(at("a").offset, 0);
        assert_eq!(at("b").offset, 12);
        assert_eq!((at("c").offset, at("c").stride, at("c").count, at("c").ty), (16, 16, 5, ValueType::Float));
        assert_eq!(at("d").offset, 96);
        // The struct aligns to 16: x at 112, y at 128 (two 16-byte slots), 48 bytes an element.
        assert_eq!(at("s[0].x").offset, 112);
        assert_eq!((at("s[0].y").offset, at("s[0].y").stride), (128, 16));
        assert_eq!(at("s[1].x").offset, 160);
        assert_eq!(at("m").offset, 208);
        assert_eq!((at("v").offset, at("v").stride, at("v").count), (272, 16, 3));
        assert_eq!(block.size, 320);
    }

    fn member(name: &str, glsl: &str, layout: Layout, offset: Option<u32>) -> BlockMember {
        BlockMember { name: name.to_owned(), line: format!("    {glsl};\n"), layout, offset }
    }

    fn textures(count: usize) -> WgpuBindings {
        let textures: Vec<_> = (0..count).map(|at| (format!("t{at}"), TextureKind::D2, glsl_texture_type(TextureKind::D2))).collect();
        let sampled = textures.iter().map(|(name, ..)| name.clone()).collect();
        WgpuBindings { textures, sampled, ..WgpuBindings::default() }
    }

    /// Up to 16 textures and beyond, a texture has the slot of its number; a
    /// list of slots is taken as it is, and one too short is refused.
    #[test]
    fn a_texture_has_its_own_sampler_unless_told_otherwise() {
        let slots = |interface: &WgpuInterface| interface.textures.iter().map(|texture| texture.sampler_slot).collect::<Vec<_>>();
        let own = textures(18).interface(None).unwrap();
        assert_eq!(slots(&own), (0..18).collect::<Vec<u32>>());
        assert_eq!(own.samplers.len(), 18, "too many to bind, and told so");
        assert_eq!((own.textures[3].binding, own.samplers[3].binding), (6, 7));
        let shared = textures(4).interface(Some(&[0, 1, 2, 1])).unwrap();
        assert_eq!(slots(&shared), [0, 1, 2, 1]);
        assert_eq!(shared.samplers.iter().map(|sampler| sampler.slot).collect::<Vec<_>>(), [0, 1, 2]);
        let text = textures(4).declare(Some(&[0, 1, 2, 1]), "").unwrap();
        assert!(text.contains("#define hlsl_s_t3 hlsl_sampler1\n"), "{text}");
        assert_eq!(text.matches("uniform sampler hlsl_sampler").count(), 3, "{text}");
        assert!(textures(4).declare(Some(&[0, 1]), "").is_err());
    }

    /// A texture that is only loaded keeps its place and has no sampler; one
    /// the other stage samples has one.
    #[test]
    fn a_loaded_texture_has_no_sampler() {
        let mut bindings = textures(3);
        bindings.sampled.remove("t1");
        let interface = bindings.interface(None).unwrap();
        assert_eq!(interface.textures.iter().map(|texture| texture.binding).collect::<Vec<_>>(), [0, 2, 4]);
        assert_eq!(interface.samplers.iter().map(|sampler| sampler.slot).collect::<Vec<_>>(), [0, 2]);
        let text = bindings.declare(None, "").unwrap();
        assert!(text.contains(" t1;\n") && !text.contains("hlsl_s_t1") && !text.contains("hlsl_sampler1"), "{text}");
        assert_eq!(bindings.union(&textures(3)).unwrap().interface(None).unwrap().samplers.len(), 3);
    }

    #[test]
    fn redeclaration_borrows_unchanged_text_and_preserves_the_binding_rewrite() {
        let mut bindings = textures(2);
        bindings.structs.push(("T_existing".into(), "struct T_existing { float x; };\n".into()));
        bindings.structs.push(("T_needed".into(), "struct T_needed { float y; };\n".into()));
        let before = "#version 450 core\n";
        let after = "struct T_existing { float x; };\nvoid main() {}\n";
        let bare = format!("{before}{after}");
        let standalone = bindings.declare(None, &bare).unwrap();
        let source = format!("{before}{standalone}{after}");
        assert!(matches!(bindings.redeclare(None, &source).unwrap(), Cow::Borrowed(_)));

        let slots = Some([0, 0].as_slice());
        let declaration = bindings.declare(slots, &bare).unwrap();
        let expected = replace_bindings(&source, &declaration).unwrap();
        assert_eq!(bindings.redeclare(slots, &source).unwrap().as_ref(), expected);
        assert_eq!(expected.matches("struct T_existing").count(), 1);
        assert_eq!(expected.matches("struct T_needed").count(), 1);
    }

    /// A kept row's members stand at the table's places whatever else the
    /// stage reads, with fillers in between; a pass's own block is packed.
    #[test]
    fn a_kept_row_is_declared_with_gaps() {
        let mut bindings = WgpuBindings::default();
        bindings.blocks[BlockLifetime::View as usize] = vec![
            member("far", "vec4 far", Layout::Value(ValueType::Vec4), Some(128)),
            member("eye", "vec3 eye", Layout::Value(ValueType::Vec3), Some(16)),
            member("near", "float near", Layout::Value(ValueType::Float), Some(32)),
        ];
        bindings.blocks[BlockLifetime::Draw as usize] = vec![
            member("a", "vec4 a", Layout::Value(ValueType::Vec4), None),
            member("b", "float b", Layout::Value(ValueType::Float), None),
        ];
        let text = bindings.declare(None, "").unwrap();
        assert!(
            text.contains(
                "layout(std140, set = 3, binding = 0) uniform hlsl_View {\n    vec4 baboon_gap_0[1];\n    vec3 eye;\n    float baboon_gap_1;\n    \
                 float near;\n    float baboon_gap_2;\n    float baboon_gap_3;\n    float baboon_gap_4;\n    vec4 baboon_gap_5[5];\n    vec4 far;\n};\n"
            ),
            "{text}"
        );
        assert!(text.contains("layout(std140, set = 3, binding = 3) uniform hlsl_Draw {\n    vec4 a;\n    float b;\n};\n"), "{text}");
        let interface = bindings.interface(None).unwrap();
        let view = interface.block(BlockLifetime::View).unwrap();
        assert_eq!(view.size, 144);
        assert_eq!(view.members.iter().map(|member| (member.name.as_str(), member.offset)).collect::<Vec<_>>(), [("eye", 16), ("near", 32), ("far", 128)]);
        assert!(interface.block(BlockLifetime::Material).is_none() && interface.block(BlockLifetime::Object).is_none());
        assert_eq!(interface.block(BlockLifetime::Draw).unwrap().size, 32);
    }

    /// Two stages' names for one row of a kept block stand at one place in the
    /// pass; in one stage they would lie on each other.
    #[test]
    fn two_names_of_one_row_meet_in_the_pass_alone() {
        let named = |name: &str| {
            let mut bindings = WgpuBindings::default();
            bindings.blocks[BlockLifetime::View as usize] = vec![member(name, &format!("vec4 {name}"), Layout::Value(ValueType::Vec4), Some(96))];
            bindings
        };
        let (vertex, pixel) = (named("v_exposure"), named("g_exposure"));
        let pass = vertex.union(&pixel).unwrap();
        let interface = pass.interface(None).unwrap();
        let view = interface.block(BlockLifetime::View).unwrap();
        assert_eq!((view.size, view.members.len(), view.members[0].offset, view.members[1].offset), (112, 2, 96, 96));
        assert!(pass.declare(None, "").is_err());
        let declared = pass.for_pixel(&pixel).declare(None, "").unwrap();
        assert!(declared.contains("g_exposure") && !declared.contains("v_exposure"), "{declared}");
    }

    #[test]
    fn wgpu_locations_are_fixed_by_semantic() {
        assert_eq!(attribute_location("POSITION0"), Some(0));
        assert_eq!(attribute_location("COLOR1"), Some(29));
        // COLOR2 shares BLENDWEIGHT3's slot; every location fits DX12's 30.
        assert_eq!(attribute_location("BLENDWEIGHT3"), Some(28));
        assert_eq!(attribute_location("COLOR2"), Some(28));
        // So do Halo 2's BINORMAL1 and BLENDWEIGHT2.
        assert_eq!(attribute_location("BLENDWEIGHT2"), Some(27));
        assert_eq!(attribute_location("BINORMAL1"), Some(27));
        assert_eq!(attribute_location("COLOR3"), None);
        let every: Vec<u32> = ATTRIBUTES.iter().chain(SHARED_ATTRIBUTES.iter().map(|(shared, _)| shared)).filter_map(|semantic| attribute_location(semantic)).collect();
        assert_eq!(every.len(), 32, "every semantic has a location");
        assert!(every.iter().all(|&location| location < 30), "{every:?}");
        // Distinct but for the shared pairs, whose partners are in the table.
        let mut distinct = every;
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), ATTRIBUTES.len());
        for (shared, partner) in SHARED_ATTRIBUTES {
            assert!(!ATTRIBUTES.contains(&shared) && ATTRIBUTES.contains(&partner), "{shared} {partner}");
        }
        assert_eq!(attribute_location("BLENDINDICES1"), None);
        assert_eq!(attribute_location("PSIZE0"), None);
        assert_eq!(varying_location("TEXCOORD0"), Some(0));
        assert_eq!(varying_location("FOG0"), Some(15));
        assert_eq!(varying_location("SV_POSITION"), None);
    }

    /// A binding kept by kind is declared again with the type the emitter wrote
    /// for it (`emit.rs` `texture_type`).
    #[test]
    fn binding_texture_types_rebuild_as_the_emitter_wrote_them() {
        for (kind, written) in [(TextureKind::D2, "texture2D"), (TextureKind::D2Array, "texture2DArray"), (TextureKind::D3, "texture3D"), (TextureKind::Cube, "textureCube")] {
            assert_eq!(glsl_texture_type(kind), written, "{kind:?}");
        }
    }
}
