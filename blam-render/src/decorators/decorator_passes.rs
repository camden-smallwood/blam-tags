//! Translate the kit's own decorator passes and bind the constants of a set.

use std::sync::Arc;

use blam_shade::interface::{Attribute, BlockLifetime, TextureBinding, TextureKind, ValueType, WgpuInterface};
use blam_shade::shader_library::engine_shaders::EngineShaderId;
use blam_shade::shader_library::{PassRequest, ShaderFaultKind, TranslatedPass};
use blam_shade::stage::{ShaderStage, StageSource};
use blam_shade::uniform_writer::{UniformValue, UniformWriter};
use blam_sim::decorators::decorator_rules::InstanceEncoding;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use blam_sim::render_methods::render_method_forms::DefaultImage;

use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_vertex_definitions::StreamStep;
use crate::render::render_mesh::{StreamDesc, layout_id_with};
use crate::render_methods::material_build::{MaterialBuild, fault_text, request_ahead, shared_samplers};
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, ObjectRows, PassRef, Sharing, VertexKind, ViewVariant, next_revision};
use crate::render_methods::shader_pass::texture_index;

use super::decorator_instances::{STRIP_PLACE, instance_layout, mesh_layout};

pub(super) struct SetPass {
    pub entry: EntryName,
    pub source: PassRequest,
    pub encoding: InstanceEncoding,
    pub state: PassState,
}

pub(super) fn engine_pass(shader: EngineShaderId) -> PassRequest {
    PassRequest::Engine { shader, case: 0 }
}

pub(super) fn material(cx: &MaterialBuild<'_>, set: &DecoratorSetDefinition, pass: SetPass) -> Option<MaterialEntry> {
    match build(cx, set, pass) {
        Ok(passes) => Some(MaterialEntry { passes: Arc::new(passes), origin: None, wants_scope_camera: false }),
        Err(why) => {
            cx.tags.note(format!("decorator {}: {why}", set.shader.name()));
            None
        }
    }
}

fn build(cx: &MaterialBuild<'_>, set: &DecoratorSetDefinition, pass: SetPass) -> Result<SetMaterial, String> {
    let filter = match pass.encoding {
        InstanceEncoding::Halo3 | InstanceEncoding::Odst => Filter::Bilinear,
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => Filter::Trilinear,
    };
    let sampler = SamplerState { filter, ..SamplerState::wrap() };
    let diffuse = cx.textures.bitmap(cx.tags, set.texture.as_ref(), DefaultImage::White, TextureKind::D2, sampler);
    let sampler_for = |binding: &TextureBinding| {
        if binding.name.contains("diffuse_texture") {
            sampler
        } else if binding.name.contains("wind") || binding.name.contains("cloud") || binding.name.contains("gel") {
            SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() }
        } else {
            SamplerState::point_clamp()
        }
    };
    let mut request = pass.source;
    let translated = match cx.shaders.pass(&request) {
        Ok(translated) => translated,
        Err(fault) => {
            let (PassRequest::Technique { shared_samplers: slots, .. }, ShaderFaultKind::TooManySamplers { interface }) = (&mut request, &fault.why) else {
                return Err(fault_text(&fault));
            };
            let states: Vec<_> = interface.textures.iter().map(sampler_for).collect();
            *slots = shared_samplers(interface, &states);
            cx.shaders.pass(&request).map_err(|fault| fault_text(&fault))?
        }
    };
    let mut interface = (*translated.interface).clone();
    let vertex = packed_vertex(&translated.vertex, pass.encoding, &mut interface)?;
    let translated = TranslatedPass {
        vertex,
        fragment: translated.fragment.clone(),
        interface: Arc::new(interface),
        family: translated.family,
        scope: translated.scope,
        unknown: translated.unknown.clone(),
        registers: translated.registers.clone(),
        samplers: translated.samplers.clone(),
    };
    let textures = translated.interface.textures.iter().map(|binding| {
        let sampler = translated.interface.textures.iter().find(|other| other.sampler_slot == binding.sampler_slot).map_or(sampler, sampler_for);
        let picture = if binding.name.contains("diffuse_texture") {
            MaterialTexture { sampler, ..diffuse.clone() }
        } else {
            let color = if binding.name.contains("wind") { [0, 0, 0, 255] } else { [255; 4] };
            TextureTable::constant(binding.kind, color, sampler)
        };
        (texture_index(binding), binding.kind, picture)
    }).collect();
    let authored = [
        ("translucency", set.translucency),
        ("wave_flow", set.wave),
        ("contrast", [set.shaded[0], set.shaded[1], 0.0, 0.0]),
    ];
    let block = |lifetime| {
        let Some(block) = translated.interface.block(lifetime) else { return Box::default() };
        let mut bytes = vec![0; block.size as usize];
        let mut writer = UniformWriter::new(block, &mut bytes);
        for (name, row) in authored {
            writer.write_named(name, UniformValue::Vec4(row));
        }
        bytes.into_boxed_slice()
    };
    let stream = StreamDesc::own(instance_layout(pass.encoding), None, StreamStep::Instance);
    let layout = layout_id_with(&mesh_layout(pass.encoding), [&stream]);
    let material = SetMaterial {
        entry: pass.entry,
        revision: next_revision(),
        pass: cx.passes.pass(&translated, layout, pass.state, ObjectRows::Rigid),
        textures,
        material: block(BlockLifetime::Material),
        draw: block(BlockLifetime::Draw),
    };
    request_ahead(cx.sink, &material);
    Ok(material)
}

/// These variables are emitted by `emit::translate`, not names from a kit.
/// Alter the vertex input declaration only: integer HLSL semantics that were
/// exported as float inputs keep the exact same values after a GLSL cast.
fn packed_vertex(stage: &Arc<ShaderStage>, encoding: InstanceEncoding, interface: &mut WgpuInterface) -> Result<Arc<ShaderStage>, String> {
    let StageSource::Glsl { source, fragment: false } = stage.source() else { return Err("expected a translated decorator vertex stage".to_owned()) };
    let mut text = source.to_string();
    let (location, semantic) = match encoding {
        InstanceEncoding::Halo3 | InstanceEncoding::Odst => (8, "TEXCOORD1"),
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => (28, "COLOR2"),
    };
    let declaration = format!("layout(location = {location}) in vec4 a_{semantic};");
    text = text.replace(&declaration, &format!("layout(location = {location}) in uvec4 packed_{semantic};\n#define a_{semantic} vec4(packed_{semantic})"));
    if let Some(attribute) = interface.attributes.iter_mut().find(|attribute| attribute.location == location) {
        attribute.ty = ValueType::UVec4;
    }
    let modern = matches!(encoding, InstanceEncoding::Reach | InstanceEncoding::Halo4);
    if modern {
        text = text.replace("layout(location = 16) in float a_POSITION1;", "layout(location = 16) in uint packed_POSITION1;\n#define a_POSITION1 packed_POSITION1");
        if let Some(attribute) = interface.attributes.iter_mut().find(|attribute| attribute.location == 16) {
            attribute.ty = ValueType::UInt;
        }
        if text.contains("int(gl_VertexIndex)") {
            let start = text.find('\n').ok_or("invalid GLSL header")? + 1;
            text = text.replace("int(gl_VertexIndex)", "int(decorator_strip_place)");
            text.insert_str(start, &format!("layout(location = {STRIP_PLACE}) in uint decorator_strip_place;\n"));
            interface.attributes.push(Attribute { semantic: "TEXCOORD7".to_owned(), location: STRIP_PLACE, ty: ValueType::UInt });
        }
    }
    Ok(ShaderStage::new(stage.label(), StageSource::Glsl { source: text.into(), fragment: false }, stage.entry()))
}

struct SetMaterial {
    entry: EntryName,
    revision: u64,
    pass: PassRef,
    textures: Vec<(u32, TextureKind, MaterialTexture)>,
    material: Box<[u8]>,
    draw: Box<[u8]>,
}

impl MaterialPasses for SetMaterial {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
        (entry == self.entry).then(|| self.pass.clone())
    }

    fn facts(&self, _: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Stage, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false }
    }

    fn bind(&self, _: EntryName, _: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        for (index, kind, picture) in &self.textures {
            out.texture(*index, picture, *kind);
        }
        write_block(out, BlockLifetime::Material, &self.material);
    }

    fn bind_draw(&self, _: EntryName, _: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        write_block(out, BlockLifetime::Draw, &self.draw);
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for &(_, kind, ref texture) in &self.textures {
            visit(texture, kind);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(self.entry, VertexKind::World, &self.pass);
    }
}

fn write_block(out: &mut BindingWriter<'_>, lifetime: BlockLifetime, data: &[u8]) {
    if !data.is_empty() {
        out.block(lifetime, data.len() as u32, &mut |bytes: &mut [u8]| bytes.copy_from_slice(data));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_draw_reads_strip_place_and_compact_attributes() {
        let source = "#version 450 core\nlayout(location = 16) in float a_POSITION1;\nlayout(location = 28) in vec4 a_COLOR2;\nint n = int(gl_VertexIndex);\n";
        let original = ShaderStage::new("test", StageSource::Glsl { source: source.into(), fragment: false }, "main");
        let mut interface = WgpuInterface::default();
        let stage = packed_vertex(&original, InstanceEncoding::Halo4, &mut interface).expect("translated vertex");
        let StageSource::Glsl { source, .. } = stage.source() else { panic!("GLSL vertex") };
        assert!(!source.contains("gl_VertexIndex"));
        assert!(source.contains("int(decorator_strip_place)"));
        assert!(source.contains("in uvec4 packed_COLOR2;"));
        assert!(source.contains("in uint packed_POSITION1;"));
        assert_eq!(interface.attributes.last().map(|attribute| attribute.location), Some(STRIP_PLACE));
    }

    /// Halo 3 and ODST: the placement's four position words reach the PC
    /// shader's `instance_position_int` as whole numbers, neither normalized
    /// nor signed. The stream feeds them as `Uint16x4` at the location the
    /// rewrite declares unsigned, and the rewrite turns them into floats
    /// unchanged; the stream is the game's 16 bytes.
    #[test]
    fn the_layout_reads_the_instance_as_the_pc_shader_does() {
        use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;

        let source = "#version 450 core\nlayout(location = 8) in vec4 a_TEXCOORD1;\nvec4 p = a_TEXCOORD1;\n";
        let original = ShaderStage::new("test", StageSource::Glsl { source: source.into(), fragment: false }, "main");
        for encoding in [InstanceEncoding::Halo3, InstanceEncoding::Odst] {
            let layout = instance_layout(encoding);
            assert_eq!(layout.attributes.iter().map(|attribute| attribute.offset + attribute.format.size()).max(), Some(16), "{encoding:?}");
            let words = layout.attributes.iter().find(|attribute| attribute.offset == 0).expect("the position words");
            assert_eq!(words.format, VertexFormat::Uint16x4, "{encoding:?}");
            let stage = packed_vertex(&original, encoding, &mut WgpuInterface::default()).expect("translated vertex");
            let StageSource::Glsl { source, .. } = stage.source() else { panic!("GLSL vertex") };
            assert!(source.contains(&format!("layout(location = {}) in uvec4 packed_TEXCOORD1;", words.location)), "{encoding:?}: {source}");
            assert!(source.contains("#define a_TEXCOORD1 vec4(packed_TEXCOORD1)"), "{encoding:?}: {source}");
        }
    }

    /// ODST's vertex shader turns a plant by `instance_quaternion` as it comes
    /// (`decorators.hlsl_include`: `quaternion_transform_point`, with no `* 2 -
    /// 1` before it), and its instance element is signed (0x14196B4E0), so the
    /// rewrite leaves the rotation alone. Squeezed into 0 to 1, litter that
    /// lies on the ground stood on its edges.
    #[test]
    fn the_rotation_reaches_the_shader_as_it_is_packed() {
        use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;

        let rotation = "layout(location = 9) in vec4 a_TEXCOORD2;\nvec4 q = a_TEXCOORD2;\n";
        let source = format!("#version 450 core\nlayout(location = 8) in vec4 a_TEXCOORD1;\n{rotation}");
        let original = ShaderStage::new("test", StageSource::Glsl { source: source.into(), fragment: false }, "main");
        for (encoding, format) in [(InstanceEncoding::Halo3, VertexFormat::Unorm8x4), (InstanceEncoding::Odst, VertexFormat::Snorm8x4)] {
            let layout = instance_layout(encoding);
            let element = layout.attributes.iter().find(|attribute| attribute.location == 9).expect("the rotation");
            assert_eq!((element.offset, element.format), (8, format), "{encoding:?}");
            let stage = packed_vertex(&original, encoding, &mut WgpuInterface::default()).expect("translated vertex");
            let StageSource::Glsl { source, .. } = stage.source() else { panic!("GLSL vertex") };
            assert!(source.ends_with(rotation), "{encoding:?}: {source}");
        }
    }
}
