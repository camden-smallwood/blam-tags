//! What a mesh draw binds, by group, and the layouts of it: instance rows
//! (group 0), textures and samplers (1), storage (2), and the uniform blocks
//! (3), one binding for each [`BlockLifetime`] with a dynamic offset. What
//! changes most often comes last.
//!
//! A binding stands in a layout only if a stage reads it, and only for the
//! stages that do: Metal sets a resource once for each stage it is visible to.
//! Which stage reads what is not in the pass's interface, so it is read off the
//! stage's text, once for each text.
//!
//! Equal layouts are one: a pass, a group and a pipeline are filed under a
//! number worked out from the layout alone, the same in every run.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::{
    BlockLifetime, INSTANCE_GROUP, STORAGE_GROUP, TEXTURE_GROUP, TextureKind, UNIFORM_GROUP, WgpuInterface, sampler_binding,
    texture_binding,
};
use blam_shade::stage::{ShaderStage, StageSource};

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_states::StandardLayoutId;

/// What a shader takes out of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Sampled {
    Float,
    Depth,
    Uint,
    Sint,
}

/// What a text declares at a binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Declared {
    Uniform,
    Storage,
    Texture(TextureKind, Sampled),
    Sampler,
}

/// The bindings one stage reads, by group and binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageReads(Vec<(u32, u32, Declared)>);

impl StageReads {
    pub fn of(stage: &ShaderStage) -> Self {
        let mut reads = match stage.source() {
            StageSource::Wgsl(text) => wgsl_reads(&words(text), stage.entry()),
            StageSource::Glsl { source, .. } | StageSource::Compute(source) => glsl_reads(&words(source)),
        };
        reads.sort_by_key(|(group, binding, _)| (*group, *binding));
        reads.dedup_by_key(|(group, binding, _)| (*group, *binding));
        Self(reads)
    }
}

/// Words and single signs of a shader's text, comments left out.
fn words(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let of_a_word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let find = |from: usize, end: &str| text[from..].find(end).map_or(bytes.len(), |at| from + at + end.len());
    let mut words = Vec::with_capacity(bytes.len() / 4);
    let mut at = 0;
    while at < bytes.len() {
        let start = at;
        match bytes[at] {
            b'/' if bytes.get(at + 1) == Some(&b'/') => at = find(at, "\n"),
            b'/' if bytes.get(at + 1) == Some(&b'*') => at = find(at + 2, "*/"),
            byte if of_a_word(byte) => {
                while at < bytes.len() && of_a_word(bytes[at]) {
                    at += 1;
                }
                words.push(&text[start..at]);
            }
            byte if byte.is_ascii_graphic() => {
                at += 1;
                words.push(&text[start..at]);
            }
            _ => at += 1,
        }
    }
    words
}

fn is_name(word: &str) -> bool {
    word.starts_with(|first: char| first.is_ascii_alphabetic() || first == '_')
}

fn number(word: Option<&&str>) -> Option<u32> {
    word?.trim_end_matches(['u', 'i']).parse().ok()
}

/// The word that closes what the word at `open` opens; the end if none does.
fn closing(words: &[&str], open: usize) -> usize {
    let mut depth = 0usize;
    for (at, word) in words.iter().enumerate().skip(open) {
        match *word {
            "(" | "{" | "[" => depth += 1,
            ")" | "}" | "]" => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return at;
                }
            }
            _ => {}
        }
    }
    words.len()
}

/// `layout(set = G, binding = B) uniform ... ;` and the names it brings: the
/// texture's or sampler's own, a block's members and, if it has one, the block's
/// instance name.
fn glsl_reads(words: &[&str]) -> Vec<(u32, u32, Declared)> {
    let mut declared = Vec::new();
    let mut names: HashMap<&str, usize> = HashMap::new();
    let mut samplers = HashMap::new();
    let mut used = Vec::new();
    let mut at = 0;
    while at < words.len() {
        // The HLSL emitter writes each texture's alias before declaring
        // the shared sampler slots. Only a use of the alias reads its slot.
        if let ["#", "define", alias, slot, ..] = &words[at..]
            && alias.starts_with("hlsl_s_")
            && slot.starts_with("hlsl_sampler")
        {
            samplers.insert(*alias, *slot);
            at += 4;
            continue;
        }
        if words[at] != "layout" || words.get(at + 1) != Some(&"(") {
            let word = samplers.get(words[at]).copied().unwrap_or(words[at]);
            if let Some(&which) = names.get(word) {
                used[which] = true;
            }
            at += 1;
            continue;
        }
        let close = closing(words, at + 1);
        let qualifiers = words.get(at + 2..close).unwrap_or_default();
        let value = |name: &str| qualifiers.windows(3).find(|three| three[0] == name && three[1] == "=").and_then(|three| number(three.get(2)));
        at = close + 1;
        let (Some(group), Some(binding)) = (value("set"), value("binding")) else { continue };
        let mut end = at;
        while end < words.len() && words[end] != ";" {
            end = if words[end] == "{" { closing(words, end) + 1 } else { end + 1 };
        }
        let text = words.get(at..(end + 1).min(words.len())).unwrap_or_default();
        at = end + 1;
        if let Some(what) = glsl_type(text) {
            for two in text.windows(2) {
                if is_name(two[0]) && matches!(two[1], ";" | "[" | ",") {
                    names.insert(two[0], declared.len());
                }
            }
            declared.push((group, binding, what));
            used.push(false);
        }
    }
    declared.into_iter().zip(used).filter_map(|(what, used)| used.then_some(what)).collect()
}

fn glsl_type(declaration: &[&str]) -> Option<Declared> {
    for word in declaration {
        let (sampled, bare) = match *word {
            "buffer" => return Some(Declared::Storage),
            "{" => return Some(Declared::Uniform),
            "sampler" => return Some(Declared::Sampler),
            word => match (word.strip_prefix("utexture"), word.strip_prefix("itexture"), word.strip_prefix("texture")) {
                (Some(shape), ..) => (Sampled::Uint, shape),
                (_, Some(shape), _) => (Sampled::Sint, shape),
                (.., Some(shape)) => (Sampled::Float, shape),
                _ => continue,
            },
        };
        let kind = match bare {
            "2D" => TextureKind::D2,
            "2DArray" => TextureKind::D2Array,
            "Cube" => TextureKind::Cube,
            "3D" => TextureKind::D3,
            _ => continue,
        };
        return Some(Declared::Texture(kind, sampled));
    }
    None
}

/// The names of a full-screen GLSL program's input textures, by binding.
/// Full-screen programs do not carry a material interface.
#[cfg(debug_assertions)]
pub(crate) fn screen_texture_names(stage: &ShaderStage) -> Vec<(u32, Box<str>)> {
    let StageSource::Glsl { source, fragment: true } = stage.source() else { return Vec::new() };
    let words = words(source);
    words.iter().enumerate().filter_map(|(at, word)| {
        if *word != "layout" || words.get(at + 1) != Some(&"(") {
            return None;
        }
        let close = closing(&words, at + 1);
        let qualifiers = words.get(at + 2..close)?;
        let value = |name| qualifiers.windows(3).find(|three| three[0] == name && three[1] == "=").and_then(|three| number(three.get(2)));
        if value("set")? != 0 {
            return None;
        }
        let declaration = words.get(close + 1..)?;
        let end = declaration.iter().position(|word| *word == ";")?;
        let declaration = &declaration[..end];
        let Declared::Texture(TextureKind::D2, _) = glsl_type(declaration)? else { return None };
        Some((value("binding")?, (*declaration.last()?).into()))
    }).collect()
}

/// `@group(G) @binding(B) var<...> name: type;`, read by what `entry` calls.
/// Without such an entry point everything declared counts as read.
fn wgsl_reads(words: &[&str], entry: &str) -> Vec<(u32, u32, Declared)> {
    let mut declared: Vec<((u32, u32, Declared), bool)> = Vec::new();
    let mut names: HashMap<&str, usize> = HashMap::new();
    let mut functions: HashMap<&str, Range<usize>> = HashMap::new();
    let (mut group, mut binding) = (None, None);
    let mut at = 0;
    while at < words.len() {
        match words[at] {
            "@" => {
                let value = if words.get(at + 2) == Some(&"(") { number(words.get(at + 3)) } else { None };
                match words.get(at + 1) {
                    Some(&"group") => group = value,
                    Some(&"binding") => binding = value,
                    _ => {}
                }
                at = if words.get(at + 2) == Some(&"(") { closing(words, at + 2) + 1 } else { at + 2 };
            }
            "var" => {
                let end = words[at..].iter().position(|word| *word == ";").map_or(words.len(), |end| at + end);
                let text = &words[at..end];
                // The name is the word before the first colon: `<storage, read>`
                // has none.
                if let (Some(group), Some(binding), Some(colon)) = (group.take(), binding.take(), text.iter().position(|word| *word == ":"))
                    && let Some(what) = wgsl_type(&text[..colon], &text[colon + 1..])
                {
                    names.insert(text[colon - 1], declared.len());
                    declared.push(((group, binding, what), false));
                }
                at = end + 1;
            }
            "fn" => {
                let mut open = at;
                while open < words.len() && words[open] != "{" {
                    open += 1;
                }
                let end = closing(words, open);
                if let Some(name) = words.get(at + 1) {
                    functions.insert(*name, at + 2..end);
                }
                at = end + 1;
            }
            // A struct's members have attributes of their own.
            "{" => at = closing(words, at) + 1,
            _ => at += 1,
        }
    }
    let Some(body) = functions.remove(entry) else {
        return declared.into_iter().map(|(what, _)| what).collect();
    };
    let mut open = vec![body];
    while let Some(body) = open.pop() {
        for word in &words[body] {
            if let Some(&which) = names.get(word) {
                declared[which].1 = true;
            }
            open.extend(functions.remove(word));
        }
    }
    declared.into_iter().filter_map(|(what, used)| used.then_some(what)).collect()
}

fn wgsl_type(variable: &[&str], ty: &[&str]) -> Option<Declared> {
    if variable.contains(&"uniform") {
        return Some(Declared::Uniform);
    }
    if variable.contains(&"storage") {
        return Some(Declared::Storage);
    }
    let texel = match ty.get(2) {
        Some(&"u32") => Sampled::Uint,
        Some(&"i32") => Sampled::Sint,
        _ => Sampled::Float,
    };
    Some(match *ty.first()? {
        "sampler" => Declared::Sampler,
        "texture_2d" => Declared::Texture(TextureKind::D2, texel),
        "texture_2d_array" => Declared::Texture(TextureKind::D2Array, texel),
        "texture_cube" => Declared::Texture(TextureKind::Cube, texel),
        "texture_3d" => Declared::Texture(TextureKind::D3, texel),
        "texture_depth_2d" => Declared::Texture(TextureKind::D2, Sampled::Depth),
        _ => return None,
    })
}

/// A texture a pass reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureUse {
    /// In binding order: `BindingWriter::texture`'s number.
    pub index: u32,
    pub kind: TextureKind,
    pub sampled: Sampled,
    /// The sampler slot it is sampled through.
    pub slot: u32,
    pub stages: wgpu::ShaderStages,
}

/// What a pass reads, of both its stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PassBindings {
    /// The stages that read the instance rows.
    pub rows: wgpu::ShaderStages,
    pub textures: Vec<TextureUse>,
    /// Sampler slots with the stages that read them.
    pub samplers: Vec<(u32, wgpu::ShaderStages)>,
    /// Storage buffers by `BindingWriter::storage`'s number.
    pub storage: Vec<(u32, wgpu::ShaderStages)>,
    /// By [`BlockLifetime`].
    pub blocks: [wgpu::ShaderStages; 4],
}

impl PassBindings {
    /// `interface` says which textures share a sampler; without one texture `i`
    /// has slot `i`.
    pub fn new(vertex: &StageReads, fragment: Option<&StageReads>, interface: Option<&WgpuInterface>) -> Self {
        let none = wgpu::ShaderStages::NONE;
        let mut pass = Self { rows: none, textures: Vec::new(), samplers: Vec::new(), storage: Vec::new(), blocks: [none; 4] };
        let of_fragment = fragment.into_iter().flat_map(|reads| reads.0.iter().map(|read| (wgpu::ShaderStages::FRAGMENT, *read)));
        let mut reads: Vec<_> = vertex.0.iter().map(|read| (wgpu::ShaderStages::VERTEX, *read)).chain(of_fragment).collect();
        reads.sort_by_key(|(_, (group, binding, _))| (*group, *binding));
        for (stages, (group, binding, what)) in reads {
            match (group, what) {
                (INSTANCE_GROUP, Declared::Storage) if binding == 0 => pass.rows |= stages,
                (TEXTURE_GROUP, Declared::Texture(kind, sampled)) if binding % 2 == 0 => {
                    let index = binding / 2;
                    match pass.textures.last_mut() {
                        Some(last) if last.index == index => last.stages |= stages,
                        _ => {
                            let slot = interface.and_then(|all| all.textures.get(index as usize)).map_or(index, |texture| texture.sampler_slot);
                            pass.textures.push(TextureUse { index, kind, sampled, slot, stages });
                        }
                    }
                }
                (TEXTURE_GROUP, Declared::Sampler) if binding % 2 == 1 => join(&mut pass.samplers, binding / 2, stages),
                (STORAGE_GROUP, Declared::Storage) => join(&mut pass.storage, binding, stages),
                (UNIFORM_GROUP, Declared::Uniform) => {
                    if let Some(block) = pass.blocks.get_mut(binding as usize) {
                        *block |= stages;
                    }
                }
                // Anything else has no place in a mesh draw. wgpu refuses the
                // pipeline and names the binding.
                _ => {}
            }
        }
        pass
    }

    pub fn reads(&self, lifetime: BlockLifetime) -> bool {
        !self.blocks[lifetime as usize].is_empty()
    }

    /// Whether sampler `slot` filters: not if a texture read through it cannot be
    /// filtered.
    pub fn filters(&self, slot: u32, unfilterable: impl Fn(u32) -> bool) -> bool {
        !self.textures.iter().any(|texture| texture.slot == slot && unfilterable(texture.index))
    }

    /// The texture whose sampler state `slot` takes: the first that is read
    /// through it, for a slot that does not filter the first that cannot be
    /// filtered.
    pub fn sampler_source(&self, slot: u32, unfilterable: impl Fn(u32) -> bool) -> Option<u32> {
        let filters = self.filters(slot, &unfilterable);
        self.textures.iter().find(|texture| texture.slot == slot && (filters || unfilterable(texture.index))).map(|texture| texture.index)
    }

    /// The entries of the four groups, where `unfilterable` says which of the
    /// textures bound now cannot be filtered.
    fn entries(&self, unfilterable: impl Fn(u32) -> bool) -> [Vec<Entry>; 4] {
        let entry = |binding, stages, ty| Entry { binding, stages, ty };
        let rows = (!self.rows.is_empty()).then(|| entry(0, self.rows, EntryType::Storage));
        let textures = self.textures.iter().map(|texture| {
            let sample = match texture.sampled {
                Sampled::Float => wgpu::TextureSampleType::Float { filterable: !unfilterable(texture.index) },
                Sampled::Depth => wgpu::TextureSampleType::Depth,
                Sampled::Uint => wgpu::TextureSampleType::Uint,
                Sampled::Sint => wgpu::TextureSampleType::Sint,
            };
            entry(texture_binding(texture.index), texture.stages, EntryType::Texture(sample, view_dimension(texture.kind)))
        });
        let samplers = self.samplers.iter().map(|(slot, stages)| {
            let ty = if self.filters(*slot, &unfilterable) { wgpu::SamplerBindingType::Filtering } else { wgpu::SamplerBindingType::NonFiltering };
            entry(sampler_binding(*slot), *stages, EntryType::Sampler(ty))
        });
        let storage = self.storage.iter().map(|(binding, stages)| entry(*binding, *stages, EntryType::Storage));
        let blocks = BlockLifetime::ALL.into_iter().filter(|lifetime| self.reads(*lifetime));
        let blocks = blocks.map(|lifetime| entry(lifetime.binding(), self.blocks[lifetime as usize], EntryType::Block));
        [rows.into_iter().collect(), textures.chain(samplers).collect(), storage.collect(), blocks.collect()]
    }
}

fn join(list: &mut Vec<(u32, wgpu::ShaderStages)>, number: u32, stages: wgpu::ShaderStages) {
    match list.last_mut() {
        Some((last, seen)) if *last == number => *seen |= stages,
        _ => list.push((number, stages)),
    }
}

fn view_dimension(kind: TextureKind) -> wgpu::TextureViewDimension {
    match kind {
        TextureKind::D2 => wgpu::TextureViewDimension::D2,
        TextureKind::D2Array => wgpu::TextureViewDimension::D2Array,
        TextureKind::Cube => wgpu::TextureViewDimension::Cube,
        TextureKind::D3 => wgpu::TextureViewDimension::D3,
    }
}

/// One entry of a group's layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Entry {
    binding: u32,
    stages: wgpu::ShaderStages,
    ty: EntryType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum EntryType {
    /// A uniform block with a dynamic offset.
    Block,
    Storage,
    Texture(wgpu::TextureSampleType, wgpu::TextureViewDimension),
    Sampler(wgpu::SamplerBindingType),
}

impl Entry {
    fn wgpu(self) -> wgpu::BindGroupLayoutEntry {
        let ty = match self.ty {
            EntryType::Block => {
                wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None }
            }
            EntryType::Storage => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            EntryType::Texture(sample_type, view_dimension) => wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false },
            EntryType::Sampler(ty) => wgpu::BindingType::Sampler(ty),
        };
        wgpu::BindGroupLayoutEntry { binding: self.binding, visibility: self.stages, ty, count: None }
    }
}

/// The layout of one group. Passes whose groups are laid out alike share it,
/// and with it the bind groups made for it.
#[derive(Debug)]
pub(crate) struct GroupLayout {
    /// Worked out from the entries, the same in every run.
    pub id: u64,
    pub layout: Arc<wgpu::BindGroupLayout>,
}

/// The layouts of a pass's four groups; `None` for one it does not use.
#[derive(Debug)]
pub(crate) struct PassLayout {
    pub id: StandardLayoutId,
    pub groups: [Option<Arc<GroupLayout>>; 4],
}

impl PassLayout {
    /// For a pipeline: up to the last group that is used.
    pub fn bind_group_layouts(&self) -> Vec<Option<Arc<wgpu::BindGroupLayout>>> {
        let used = self.groups.iter().rposition(Option::is_some).map_or(0, |last| last + 1);
        self.groups[..used].iter().map(|group| group.as_ref().map(|group| Arc::clone(&group.layout))).collect()
    }
}

fn group_id(group: usize, entries: &[Entry]) -> u64 {
    // `DefaultHasher::new` has fixed keys, so the id holds for every run.
    let mut hasher = DefaultHasher::new();
    (group, entries).hash(&mut hasher);
    hasher.finish()
}

/// Every layout made so far.
#[derive(Default)]
pub(crate) struct PassLayouts {
    groups: HashMap<u64, Arc<GroupLayout>>,
    passes: HashMap<[u64; 4], Arc<PassLayout>>,
}

impl PassLayouts {
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn count(&self) -> usize {
        self.passes.len()
    }

    const LABELS: [&'static str; 4] = ["instance rows", "pass textures", "pass storage", "pass blocks"];

    pub fn get(&mut self, gpu: &Gpu, bindings: &PassBindings, unfilterable: impl Fn(u32) -> bool) -> Result<Arc<PassLayout>, CreateError> {
        let entries = bindings.entries(unfilterable);
        let ids: [u64; 4] = std::array::from_fn(|group| if entries[group].is_empty() { 0 } else { group_id(group, &entries[group]) });
        if let Some(pass) = self.passes.get(&ids) {
            return Ok(Arc::clone(pass));
        }
        let mut groups = [const { None }; 4];
        for (group, entries) in entries.iter().enumerate().filter(|(_, entries)| !entries.is_empty()) {
            groups[group] = Some(self.group(gpu, ids[group], Self::LABELS[group], entries)?);
        }
        let mut hasher = DefaultHasher::new();
        ids.hash(&mut hasher);
        let pass = Arc::new(PassLayout { id: StandardLayoutId(hasher.finish()), groups });
        self.passes.insert(ids, Arc::clone(&pass));
        Ok(pass)
    }

    fn group(&mut self, gpu: &Gpu, id: u64, label: &str, entries: &[Entry]) -> Result<Arc<GroupLayout>, CreateError> {
        if let Some(group) = self.groups.get(&id) {
            return Ok(Arc::clone(group));
        }
        let entries: Vec<_> = entries.iter().map(|entry| entry.wgpu()).collect();
        let layout = create(gpu, || {
            gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
        })?;
        let group = Arc::new(GroupLayout { id, layout: Arc::new(layout) });
        self.groups.insert(id, Arc::clone(&group));
        Ok(group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::engine_constants::DRAW_WGSL;
    use blam_shade::interface::TextureBinding;

    const VERTEX: wgpu::ShaderStages = wgpu::ShaderStages::VERTEX;
    const FRAGMENT: wgpu::ShaderStages = wgpu::ShaderStages::FRAGMENT;

    fn glsl(source: &str) -> StageReads {
        StageReads::of(&ShaderStage::new("test", StageSource::Glsl { source: source.into(), fragment: true }, "main"))
    }

    /// Members, arrays and buffers count by their names; what stands only in its
    /// own declaration or in a comment is not read.
    #[test]
    fn a_translated_stage_reads_what_its_code_names() {
        let reads = glsl(
            "#version 450\n\
             layout(std140, set = 3, binding = 0) uniform hlsl_View { mat4 view_projection; vec4 baboon_gap_0[2]; };\n\
             layout(std140, set = 3, binding = 1) uniform hlsl_Material { vec4 tint; float unused; };\n\
             layout(std140, set = 3, binding = 2) uniform hlsl_Object { vec4 nodes[COUNT]; };\n\
             layout(set = 1, binding = 0) uniform texture2D base_map;\n\
             layout(set = 1, binding = 1) uniform sampler hlsl_sampler0;\n\
             layout(set = 1, binding = 2) uniform textureCube environment; // environment\n\
             layout(set = 1, binding = 4) uniform texture2DArray lightmap;\n\
             layout(std430, set = 2, binding = 0) readonly buffer hlsl_buffer_profiles { uint profiles[]; };\n\
             layout(location = 0) in vec2 uv;\n\
             layout(location = 0) out vec4 color;\n\
             /* tint */ void main() {\n\
                 color = texture(sampler2D(base_map, hlsl_sampler0), uv) * nodes[1] * float(profiles[0]);\n\
                 color += texture(sampler2DArray(lightmap, hlsl_sampler0), vec3(uv, 0.0));\n\
             }\n",
        );
        assert_eq!(
            reads.0,
            [
                (1, 0, Declared::Texture(TextureKind::D2, Sampled::Float)),
                (1, 1, Declared::Sampler),
                (1, 4, Declared::Texture(TextureKind::D2Array, Sampled::Float)),
                (2, 0, Declared::Storage),
                (3, 2, Declared::Uniform),
            ]
        );
    }

    #[test]
    fn translated_glsl_reads_only_the_sampler_slots_used_by_alias() {
        let text = "
            layout(set = 1, binding = 0) uniform texture2D a;
            #define hlsl_s_a hlsl_sampler0
            layout(set = 1, binding = 2) uniform texture2D b;
            #define hlsl_s_b hlsl_sampler0
            layout(set = 1, binding = 4) uniform texture2D c;
            #define hlsl_s_c hlsl_sampler1
            layout(set = 1, binding = 1) uniform sampler hlsl_sampler0;
            layout(set = 1, binding = 3) uniform sampler hlsl_sampler1;
            void main() { vec4 sample_b = texture(sampler2D(b, hlsl_s_b), vec2(0.0)); }";
        assert_eq!(glsl_reads(&words(text)), [
            (1, 2, Declared::Texture(TextureKind::D2, Sampled::Float)),
            (1, 1, Declared::Sampler),
        ]);
    }

    /// Two entry points in one text read their own bindings, through what they
    /// call.
    #[test]
    fn an_entry_point_reads_what_it_calls() {
        let text = format!(
            "{DRAW_WGSL}\
             struct Material {{ tint: vec4<f32>, }};\n\
             @group(3) @binding(1) var<uniform> material: Material;\n\
             @group(1) @binding(0) var picture: texture_2d<f32>;\n\
             @binding(1) @group(1) var picture_sampler: sampler;\n\
             @group(1) @binding(2) var depth: texture_depth_2d;\n\
             @group(1) @binding(4) var ids: texture_2d<u32>;\n\
             struct Out {{ @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32>, }};\n\
             fn read(uv: vec2<f32>) -> vec4<f32> {{ return textureSample(picture, picture_sampler, uv); }}\n\
             fn nobody() -> f32 {{ return textureLoad(depth, vec2<i32>(0), 0); }}\n\
             @vertex fn vs(@location(0) p: vec3<f32>, @builtin(instance_index) i: u32) -> Out {{\n\
                 var out: Out; out.position = view.view_projection * vec4<f32>(world_position(instances[i], p), 1.0); return out;\n\
             }}\n\
             @fragment fn fs(in: Out) -> @location(0) vec4<f32> {{ if (in.uv.x > 0.5) {{ return material.tint; }} return read(in.uv); }}\n"
        );
        let stage = |entry| StageReads::of(&ShaderStage::wgsl("test", text.as_str(), entry));
        let (vertex, fragment) = (stage("vs"), stage("fs"));
        assert_eq!(vertex.0, [(0, 0, Declared::Storage), (3, 0, Declared::Uniform)]);
        let picture = (1, 0, Declared::Texture(TextureKind::D2, Sampled::Float));
        assert_eq!(fragment.0, [picture, (1, 1, Declared::Sampler), (3, 1, Declared::Uniform)]);
        let everything = stage("not there");
        assert!(everything.0.contains(&(1, 2, Declared::Texture(TextureKind::D2, Sampled::Depth))));
        assert!(everything.0.contains(&(1, 4, Declared::Texture(TextureKind::D2, Sampled::Uint))));

        let pass = PassBindings::new(&vertex, Some(&fragment), None);
        assert_eq!((pass.rows, pass.blocks), (VERTEX, [VERTEX, FRAGMENT, wgpu::ShaderStages::NONE, wgpu::ShaderStages::NONE]));
        assert_eq!((pass.textures.len(), pass.samplers.as_slice()), (1, &[(0, FRAGMENT)][..]));
    }

    fn textures(count: u32) -> StageReads {
        let texture = |index| (TEXTURE_GROUP, texture_binding(index), Declared::Texture(TextureKind::D2, Sampled::Float));
        let sampler = |slot| (TEXTURE_GROUP, sampler_binding(slot), Declared::Sampler);
        StageReads((0..count).map(texture).chain((0..2).map(sampler)).collect())
    }

    /// Three textures over two samplers: one that cannot be filtered turns its
    /// sampler into a point sampler and gives it its own state; the other keeps
    /// the state of its first texture.
    #[test]
    fn a_sampler_takes_the_state_of_the_texture_that_needs_it() {
        let slots = [0, 1, 0];
        let binding = |index: usize| TextureBinding {
            name: String::new(),
            kind: TextureKind::D2,
            binding: texture_binding(index as u32),
            sampler_slot: slots[index],
        };
        let interface = WgpuInterface { textures: (0..3).map(binding).collect(), ..WgpuInterface::default() };
        let nothing = StageReads(Vec::new());
        let pass = PassBindings::new(&nothing, Some(&textures(3)), Some(&interface));
        assert_eq!((pass.sampler_source(0, |_| false), pass.sampler_source(1, |_| false)), (Some(0), Some(1)));
        let third = |index| index == 2;
        assert_eq!((pass.filters(0, third), pass.filters(1, third)), (false, true));
        assert_eq!((pass.sampler_source(0, third), pass.sampler_source(1, third)), (Some(2), Some(1)));
        assert_eq!(pass.sampler_source(5, third), None);
    }

    /// A layout's number is made of what it binds: the stages and whether a
    /// texture filters are part of it, the pass it was made for is not.
    #[test]
    fn equal_groups_have_one_number() {
        let nothing = StageReads(Vec::new());
        let ids = |pass: &PassBindings, unfilterable: fn(u32) -> bool| {
            let entries = pass.entries(unfilterable);
            std::array::from_fn::<_, 4, _>(|group| group_id(group, &entries[group]))
        };
        let of_fragment = PassBindings::new(&nothing, Some(&textures(2)), None);
        let of_both = PassBindings::new(&textures(2), Some(&textures(2)), None);
        assert_eq!(ids(&of_fragment, |_| false), ids(&of_fragment.clone(), |_| false));
        assert_ne!(ids(&of_fragment, |_| false)[1], ids(&of_both, |_| false)[1]);
        assert_ne!(ids(&of_fragment, |_| false)[1], ids(&of_fragment, |index| index == 0)[1]);
        assert_eq!(ids(&of_fragment, |_| false)[3], ids(&of_both, |_| false)[3]);
    }
}
