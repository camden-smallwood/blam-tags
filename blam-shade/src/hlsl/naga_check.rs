//! A translated stage in naga 30, as wgpu 30 reads GLSL: the front end, the
//! validator, and the Metal, SPIR-V and HLSL writers, without a GPU. Tests of
//! this crate and of the ones that build passes from its translations use it;
//! the sweeps over whole kits stand beside the passes they reach.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::emit::Stage;
use super::wgpu_layout::GAP;
use crate::interface::{BlockLifetime, UNIFORM_GROUP, WgpuInterface};
use crate::stage::StageSource;

fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
        .unwrap_or_else(|| "a panic".to_owned())
}

/// `source` through naga as wgpu would take it, and every writer a wgpu
/// back end uses: the module, or the first step that refused it (a panic
/// counts as a refusal).
pub fn naga_check(source: &str, stage: Stage) -> Result<naga::Module, String> {
    let shader_stage = match stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Pixel => naga::ShaderStage::Fragment,
        Stage::Compute => naga::ShaderStage::Compute,
    };
    in_every_back_end(source, || {
        naga::front::glsl::Frontend::default()
            .parse(&naga::front::glsl::Options::from(shader_stage), source)
            .map_err(|errors| errors.emit_to_string(source))
    })
}

/// [`naga_check`] of a stage in the language it has.
pub fn naga_check_stage(source: &StageSource) -> Result<naga::Module, String> {
    match source {
        StageSource::Wgsl(text) => in_every_back_end(text, || naga::front::wgsl::parse_str(text).map_err(|error| error.emit_to_string(text))),
        StageSource::Glsl { source, fragment } => naga_check(source, if *fragment { Stage::Pixel } else { Stage::Vertex }),
        StageSource::Compute(source) => naga_check(source, Stage::Compute),
    }
}

/// The module that `parse` makes of `source`, if it is valid and every writer
/// takes it.
fn in_every_back_end(source: &str, parse: impl FnOnce() -> Result<naga::Module, String>) -> Result<naga::Module, String> {
    let caught = catch_unwind(AssertUnwindSafe(|| -> Result<naga::Module, String> {
        let module = parse().map_err(|why| format!("parse: {why}"))?;
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map_err(|error| format!("validate: {}", error.emit_to_string(source)))?;
        let options = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
        naga::back::msl::write_string(&module, &info, &options, &naga::back::msl::PipelineOptions::default())
            .map_err(|error| format!("msl: {error}"))?;
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .map_err(|error| format!("spv: {error}"))?;
        let mut text = String::new();
        naga::back::hlsl::Writer::new(&mut text, &Default::default(), &Default::default())
            .write(&module, &info, None)
            .map_err(|error| format!("hlsl: {error}"))?;
        Ok(module)
    }));
    caught.unwrap_or_else(|panic| Err(format!("panic: {}", panic_text(&*panic))))
}

/// Why a pixel stage's inputs are not what its vertex stage writes, by the
/// two interfaces: each input needs an output at its location, of its type.
pub fn interface_mismatch(vertex: &WgpuInterface, pixel: &WgpuInterface) -> Option<String> {
    for input in &pixel.varyings {
        match vertex.varyings.iter().find(|output| output.location == input.location) {
            Some(output) if output.ty == input.ty && output.semantic == input.semantic => {}
            Some(output) => return Some(format!("{} reads {:?}, the vertex stage writes {output:?}", input.semantic, input.ty)),
            None => return Some(format!("{} is read and never written", input.semantic)),
        }
    }
    None
}

/// The uniform blocks a stage declares: where each is bound, its members as
/// naga laid them out, and its size.
fn uniform_blocks(module: &naga::Module) -> impl Iterator<Item = (Option<(u32, u32)>, &[naga::StructMember], u32)> {
    module.global_variables.iter().filter(|(_, global)| global.space == naga::AddressSpace::Uniform).filter_map(move |(_, global)| {
        let naga::TypeInner::Struct { members, span } = &module.types[global.ty].inner else { return None };
        Some((global.binding.as_ref().map(|at| (at.group, at.binding)), members.as_slice(), *span))
    })
}

/// A block's members by name and byte offset, without the fillers of a kept
/// row.
fn named_members(members: &[naga::StructMember]) -> impl Iterator<Item = (&str, u32)> {
    members.iter().map(|member| (member.name.as_deref().unwrap_or_default(), member.offset)).filter(|(name, _)| !name.starts_with(GAP))
}

/// Every uniform member of a stage as naga laid it out: name and byte offset
/// in its block, block after block.
pub fn naga_block_offsets(module: &naga::Module) -> Vec<(String, u32)> {
    uniform_blocks(module).flat_map(|(_, members, _)| named_members(members)).map(|(name, offset)| (name.to_owned(), offset)).collect()
}

/// What is not where the interface says it is: each uniform block a stage
/// declares has to be bound as that of its lifetime and be no longer than the
/// pass's, and each of its members to stand at the offset naga gives it. The
/// interface reports a converted member by its uniform's name, which the block
/// declares as `hlsl_u_<name>`. naga's WGSL sets a `_` after a name that ends in
/// a digit.
pub fn block_disagreement(module: &naga::Module, interface: &WgpuInterface) -> Option<String> {
    for (place, members, span) in uniform_blocks(module) {
        let Some(lifetime) = BlockLifetime::ALL.into_iter().find(|lifetime| place == Some((UNIFORM_GROUP, lifetime.binding()))) else {
            return Some(format!("a uniform block is bound at {place:?}, which is no lifetime's place"));
        };
        let Some(block) = interface.block(lifetime) else {
            return Some(format!("the stage has a {lifetime:?} block, the interface has none"));
        };
        if span > block.size {
            return Some(format!("the {lifetime:?} block is {span} bytes, in the interface {}", block.size));
        }
        for (name, offset) in named_members(members) {
            let uniform = name.strip_prefix("hlsl_u_").unwrap_or(name);
            // A struct or an array of structs reports its first leaf.
            let first = |uniform: &str| block.members.iter().find(|member| {
                member.name == uniform
                    || member.name.strip_prefix(uniform).is_some_and(|rest| rest.starts_with('.') || rest.starts_with('['))
            });
            // Halo CE's and Halo 2's passes name a register by its block too.
            let registered = ["material_", "draw_"].into_iter().find_map(|block| uniform.strip_prefix(block));
            match first(uniform).or_else(|| first(registered?)).or_else(|| first(uniform.strip_suffix('_')?)) {
                Some(member) if member.offset == offset => {}
                Some(member) => return Some(format!("{name}: naga puts it at {offset}, the interface at {}", member.offset)),
                None => return Some(format!("{name} is not in the interface's {lifetime:?} block")),
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
use std::fmt::Write as _;

use super::*;
use crate::engine_constants::{ConstantFamily, ConstantTable};
use crate::hlsl::emit::{ScreenCoordinates, TranslateOptions, Translated, link, translate};
use crate::hlsl::parse::parse;
use crate::hlsl::pre::Preprocessor;
use crate::interface::{Interpolation, MAX_SAMPLERS, STORAGE_GROUP, TEXTURE_GROUP, UniformMember, ValueType};

fn translated(source: &str, entry: &str, stage: Stage, options: &TranslateOptions<'_>) -> Result<Translated, String> {
    let mut include = |_: &str, _: &str| None;
    let tokens = Preprocessor::new(&[], &mut include).run(source)?;
    translate(&parse(&tokens)?, entry, stage, options)
}

fn plain(source: &str, entry: &str, stage: Stage) -> Translated {
    translated(source, entry, stage, &TranslateOptions::default()).unwrap()
}

/// `text` through naga, its blocks where `interface` has them.
fn validated(text: &str, stage: Stage, interface: &WgpuInterface) -> naga::Module {
    let module = naga_check(text, stage).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert_eq!(block_disagreement(&module, interface), None, "{text}");
    module
}

/// `source` translated and validated.
fn checked(source: &str, entry: &str, stage: Stage) -> Translated {
    let done = plain(source, entry, stage);
    validated(&done.source, stage, &done.interface);
    done
}

/// The uniform `name` of a stage whose names no family's table knows.
fn uniform(interface: &WgpuInterface, name: &str) -> UniformMember {
    let block = interface.block(BlockLifetime::Draw).unwrap();
    block.members.iter().find(|member| member.name == name).cloned().unwrap_or_else(|| panic!("{name}: {:?}", block.members))
}

/// A row's place is the table's, whatever a stage reads beside it: declared one
/// after another, and with gaps where rows are left out.
#[test]
fn kept_rows_stand_where_naga_puts_them() {
    for family in [ConstantFamily::Plain, ConstantFamily::Halo3, ConstantFamily::Reach, ConstantFamily::Halo4, ConstantFamily::Dx9] {
        let table = ConstantTable::of(family);
        for step in 1..4 {
            let kept = |lifetime| matches!(lifetime, BlockLifetime::View | BlockLifetime::Object);
            let rows: Vec<_> = table.rows.iter().filter(|row| kept(row.lifetime)).step_by(step).collect();
            let (mut declarations, mut reads) = (String::new(), String::new());
            for row in &rows {
                let (ty, lane) = match row.ty {
                    ValueType::Float => ("float", ""),
                    ValueType::Vec2 => ("float2", ".x"),
                    ValueType::Vec3 => ("float3", ".x"),
                    ValueType::Vec4 => ("float4", ".x"),
                    ValueType::Int => ("int", ""),
                    ValueType::IVec2 => ("int2", ".x"),
                    ValueType::IVec3 => ("int3", ".x"),
                    ValueType::IVec4 => ("int4", ".x"),
                    ValueType::UInt => ("uint", ""),
                    ValueType::UVec2 => ("uint2", ".x"),
                    ValueType::UVec3 => ("uint3", ".x"),
                    ValueType::UVec4 => ("uint4", ".x"),
                    ValueType::Mat3 => ("float3x3", "[0].x"),
                    ValueType::Mat4 => ("float4x4", "[0].x"),
                    ValueType::Mat4x3 => ("float4x3", "[0].x"),
                };
                let (length, first) = if row.count > 1 { (format!("[{}]", row.count), "[0]") } else { (String::new(), "") };
                writeln!(declarations, "{ty} {}{length};", row.names[0]).unwrap();
                writeln!(reads, "total += {}{first}{lane};", row.names[0]).unwrap();
            }
            let source = format!("{declarations}float4 main_vs(float4 p : POSITION) : SV_Position {{ float total = 0;\n{reads}return p * total; }}\n");
            let done = translated(&source, "main_vs", Stage::Vertex, &TranslateOptions { constants: family, ..TranslateOptions::default() }).unwrap();
            validated(&done.source, Stage::Vertex, &done.interface);
            let found: Vec<_> = done.interface.members().map(|(lifetime, member)| (lifetime, member.name.as_str(), member.offset)).collect();
            let mut wanted: Vec<_> = rows.iter().map(|row| (row.lifetime, row.names[0], row.offset)).collect();
            wanted.sort_unstable_by_key(|(lifetime, _, offset)| (*lifetime, *offset));
            assert_eq!(found, wanted, "{family:?}");
            if step == 1 {
                assert_eq!(done.interface.block(BlockLifetime::View).unwrap().size, table.view_size, "{family:?}");
            }
        }
    }
}

/// The check can disagree: an offset, a length, a place and a missing block or
/// member are each found.
#[test]
fn a_misplaced_uniform_is_found() {
    let source = "float4 before; float4 tint; float4 main_ps() : SV_Target { return before + tint; }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    let module = naga_check(&done.source, Stage::Pixel).unwrap();
    let draw = BlockLifetime::Draw as usize;
    let disagrees = |change: &dyn Fn(&mut WgpuInterface)| {
        let mut interface = done.interface.clone();
        change(&mut interface);
        block_disagreement(&module, &interface).unwrap()
    };
    assert!(disagrees(&|interface| interface.blocks[draw].as_mut().unwrap().members[1].offset = 32).contains("tint: naga puts it at 16"));
    assert!(disagrees(&|interface| interface.blocks[draw].as_mut().unwrap().size = 16).contains("32 bytes"));
    assert!(disagrees(&|interface| interface.blocks[draw].as_mut().unwrap().members.truncate(1)).contains("tint is not in"));
    assert!(disagrees(&|interface| interface.blocks[draw] = None).contains("has none"));
    let moved = done.source.replace("set = 3, binding = 3", "set = 0, binding = 3");
    assert_ne!(moved, done.source);
    let module = naga_check(&moved, Stage::Pixel).unwrap();
    assert!(block_disagreement(&module, &done.interface).unwrap().contains("no lifetime's place"));
}

/// What a stage is told about its target and its depth views is still a text
/// naga takes.
#[test]
fn stages_that_know_their_target_validate() {
    let vertex = "float4x4 View_Projection; void main_vs(float3 p : POSITION, out float4 o : SV_Position, out float2 t : TEXCOORD0) { o = mul(float4(p, 1), View_Projection); t = p.xy; }\n";
    let pixel = "Texture2D color; Texture2D depth; Texture2D plane; SamplerState s;\n\
        float4 main_ps(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n\
            return color.Load(int3(p.xy * 2, 0), int2(1, 0)) + depth.Gather(s, uv) + plane.Sample(s, uv) + ddy(uv).xyxy + atan2(uv.x, uv.y);\n\
        }\n";
    for screen in [
        ScreenCoordinates::Native,
        ScreenCoordinates::SourceRows,
        ScreenCoordinates::FlippedHalfResolution { source: "color", depth: "depth" },
        ScreenCoordinates::FlippedAtan2Y,
    ] {
        let options = TranslateOptions { constants: ConstantFamily::Halo3, screen, turned_dfdy: true, loaded: &["plane"], ..TranslateOptions::default() };
        let vertex = translated(vertex, "main_vs", Stage::Vertex, &options).unwrap();
        let pixel = translated(pixel, "main_ps", Stage::Pixel, &options).unwrap();
        let linked = link(&vertex, Some(&pixel), None).unwrap();
        validated(&linked.vertex, Stage::Vertex, &linked.interface);
        validated(&linked.pixel.unwrap(), Stage::Pixel, &linked.interface);
    }
}

/// ODST's VISR: the stencil as numbers, and a bitmap laid over the screen.
#[test]
fn a_stencil_and_a_bitmap_over_the_screen_validate() {
    let vertex = "void main_vs(float3 p : POSITION, out float4 o : SV_Position, out float2 t : TEXCOORD0) { o = float4(p, 1); t = p.xy; }\n";
    let pixel = "texture2D<uint2> stencil : register(t1); Texture2D image; SamplerState s;\n\
        float4 main_ps(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n\
            float2 size; stencil.GetDimensions(size.x, size.y);\n\
            uint raw = stencil.Load(int3(uv * size, 0)).g;\n\
            return image.Sample(s, uv) * (raw / 255.0f);\n\
        }\n";
    let options = TranslateOptions { constants: ConstantFamily::Halo3, screen: ScreenCoordinates::FlippedImage { image: "image" }, ..TranslateOptions::default() };
    let vertex = translated(vertex, "main_vs", Stage::Vertex, &options).unwrap();
    let pixel = translated(pixel, "main_ps", Stage::Pixel, &options).unwrap();
    let linked = link(&vertex, Some(&pixel), None).unwrap();
    validated(&linked.pixel.unwrap(), Stage::Pixel, &linked.interface);
}

#[test]
fn unreferenced_helper_families_are_left_out() {
    let source = "
        float4 unused(uint4 bits) { return f16tof32(bits); }
        float4 hlsl_fmod(float4 x) { return x; }
        float4 main_ps(float4 x : TEXCOORD0) : SV_Target { return hlsl_fmod(x); }
    ";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(done.source.contains("f1_hlsl_fmod(l_x)"), "{}", done.source);
    assert!(!done.source.contains("float hlsl_fmod("), "{}", done.source);
    for call in ["hlsl_f16tof32(", "hlsl_layer(", "hlsl_clip("] {
        assert!(!done.source.contains(call), "{}", done.source);
    }
}

#[test]
fn helpers_are_kept_for_global_initializers_and_vector_overloads() {
    let source = "
        float amount;
        static float remainder = amount % 2.0;
        float4 main_ps(float4 x : TEXCOORD0) : SV_Target {
            clip(x);
            return f16tof32(uint4(x)) + remainder;
        }
    ";
    let done = checked(source, "main_ps", Stage::Pixel);
    for reference in [
        "g_remainder = hlsl_fmod(",
        "float hlsl_f16tof32(uint h)",
        "vec2 hlsl_f16tof32(uvec2 h)",
        "vec4 hlsl_f16tof32(uvec4 h)",
        "hlsl_clip(l_x);",
    ] {
        assert!(done.source.contains(reference), "{}", done.source);
    }
    assert!(!done.source.contains("hlsl_layer("), "{}", done.source);
}

/// A loop test that converts to `bool` (an integer counter) still reaches
/// naga: the test is parenthesized, so its opening type is not read as a
/// declaration. The control: the unparenthesized header naga refuses.
#[test]
fn a_loop_test_that_opens_with_a_type_validates() {
    let source = "int count;\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { float4 r = 0; int n = count; for (; n; --n) { r += uv.xyxy; } return r; }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(done.source.contains("for (; (bool("), "{}", done.source);
    let bare = done.source.replacen("for (; (bool(l_n));", "for (; bool(l_n);", 1);
    assert_ne!(bare, done.source, "control: the header names l_n");
    assert!(naga_check(&bare, Stage::Pixel).is_err(), "control: naga refuses the bare test");
}

/// A pixel stage reading `float4 COLOR1` behind a vertex stage writing
/// `float3 COLOR1` (ODST's `cortana_fx` `static_sh`) takes the three and reads
/// its `w` as 0. The control: the stages' own interfaces disagree.
#[test]
fn a_wider_read_takes_what_is_written() {
    let vs = "void main_vs(float4 p : POSITION, out float4 o : SV_Position, out float3 c : COLOR1) { o = p; c = p.xyz; }\n";
    let ps = "float4 main_ps(float4 c : COLOR1) : SV_Target { return float4(c.xyz, 1); }\n";
    let (vertex, pixel) = (plain(vs, "main_vs", Stage::Vertex), plain(ps, "main_ps", Stage::Pixel));
    assert!(interface_mismatch(&vertex.interface, &pixel.interface).is_some(), "control: the stages disagree as translated");
    let linked = link(&vertex, Some(&pixel), None).unwrap();
    let text = linked.pixel.unwrap();
    assert!(text.contains("in vec3 hlsl_v_COLOR1;") && linked.vertex.contains("out vec3 v_COLOR1;"), "{text}\n{}", linked.vertex);
    validated(&linked.vertex, Stage::Vertex, &linked.interface);
    validated(&text, Stage::Pixel, &linked.interface);
    assert_eq!(interface_mismatch(&vertex.interface, &linked.interface), None);
}

/// A pixel stage reading `COLOR0` behind a vertex stage that never writes
/// it (Reach MCC's `custom` `single_pass_per_pixel` pairing) links with the
/// input a zero-valued global, its varying left out of the pass's
/// interface, and both stages validate. The control: the stages' own
/// interfaces disagree, and an input the vertex stage writes stays an input.
#[test]
fn an_unwritten_input_reads_zero() {
    let vs = "void main_vs(float4 p : POSITION, out float4 o : SV_Position, out float2 t : TEXCOORD0) { o = p; t = p.xy; }\n";
    let ps = "float4 main_ps(float2 t : TEXCOORD0, float4 c : COLOR0) : SV_Target { return float4(t, 0, 1) + c; }\n";
    let (vertex, pixel) = (plain(vs, "main_vs", Stage::Vertex), plain(ps, "main_ps", Stage::Pixel));
    assert_eq!(interface_mismatch(&vertex.interface, &pixel.interface).as_deref(), Some("COLOR0 is read and never written"), "control");
    let linked = link(&vertex, Some(&pixel), None).unwrap();
    let text = linked.pixel.unwrap();
    assert!(text.contains("vec4 v_COLOR0 = vec4(0);"), "{text}");
    assert!(text.contains(" in vec2 v_TEXCOORD0;"), "control: the written input stays: {text}");
    assert_eq!(linked.interface.varyings.iter().map(|v| v.semantic.as_str()).collect::<Vec<_>>(), ["TEXCOORD0"]);
    validated(&text, Stage::Pixel, &linked.interface);
    assert_eq!(interface_mismatch(&vertex.interface, &linked.interface), None);
}

/// Scalar, 2-vector and `bool` arrays, `bool`s and a struct holding a float
/// array go into the block widened, at the offsets std140 and naga agree on,
/// and read back as their own types.
#[test]
fn uniforms_are_std140_with_no_narrow_arrays() {
    let source = "struct strip { float row[8]; float4 color; };\n\
        float filmic[5]; float4 after; bool enabled; bool2 pair; int pattern[4]; float2 offsets[3]; strip s;\n\
        float4x3 m; float3x4 n; float3 v; float w;\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {\n\
            float4 r = after * filmic[2] + s.color * s.row[uv.x > 0.5 ? 1 : 3];\n\
            if (enabled && pair.y) { r.x += pattern[1] + offsets[2].y; }\n\
            return r + float4(mul(float4(uv, 0, 1), m), 1) + mul(n, float4(v, w)).xyzz;\n\
        }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    let text = &done.source;
    assert!(text.contains("vec4 hlsl_u_filmic[5];"), "{text}");
    assert!(text.contains("uint hlsl_u_enabled;"), "{text}");
    assert!(text.contains("struct U_strip {\n    vec4 row[8];"), "{text}");
    let member = |name: &str| uniform(&done.interface, name);
    assert_eq!((member("filmic").ty, member("filmic").stride, member("filmic").count), (ValueType::Float, 16, 5));
    assert_eq!(member("after").offset, 80);
    assert_eq!(member("s.color").offset - member("s.row").offset, 128);
    assert_eq!(member("n").count, 3, "a 3x4 matrix is its three rows");
}

/// A texture stands beside its sampler and travels with it into a function; a
/// 2D array's layer rounds.
#[test]
fn textures_and_samplers_are_bound_apart() {
    let source = "Texture2D a; Texture2D b; Texture2DArray c; TextureCube d; SamplerState s;\n\
        float4 look(Texture2D t, float2 uv) { return t.Sample(s, uv); }\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {\n\
            float2 size; a.GetDimensions(size.x, size.y);\n\
            return look(a, uv) + look(b, uv / size) + c.Sample(s, float3(uv, 2.7)) + d.Sample(s, uv.xyx) + a.Load(int3(0, 0, 0));\n\
        }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(done.source.contains("in texture2D l_t, in sampler l_t_s"), "{}", done.source);
    assert!(done.source.contains("hlsl_layer(vec3("), "{}", done.source);
    let textures: Vec<_> = done.interface.textures.iter().map(|texture| (texture.binding, texture.sampler_slot)).collect();
    assert_eq!(textures, [(0, 0), (2, 1), (4, 2), (6, 3)]);
    assert_eq!(done.interface.samplers.iter().map(|sampler| sampler.binding).collect::<Vec<_>>(), [1, 3, 5, 7]);
    assert_eq!(done.interface.varyings[0].location, 0);
}

/// Only what is sampled counts toward the samplers: Halo 3's `static_per_pixel`
/// loads its albedo and its normal, and the shipped shader binds no sampler for
/// them (`_7_2_0_2_1_2_0_3_1_0`: 16 textures, 14 samplers).
#[test]
fn a_texture_that_is_only_loaded_binds_no_sampler() {
    let vertex_source = "Texture2D<float4> wetness; float4 main_vs(float4 p : POSITION, out float2 uv : TEXCOORD0) : SV_Position { uv = p.xy + wetness.Load(int3(0, 0, 0)).xy; return p; }\n";
    let vertex = plain(vertex_source, "main_vs", Stage::Vertex);
    let source = "Texture2D albedo; Texture2D base; SamplerState s;\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return albedo.Load(int3(0, 0, 0)) + base.Sample(s, uv); }\n";
    let pass = link(&vertex, Some(&plain(source, "main_ps", Stage::Pixel)), None).unwrap();
    assert_eq!(pass.interface.textures.len(), 3);
    let base = pass.interface.textures.iter().find(|texture| texture.name == "base").unwrap();
    assert_eq!(pass.interface.samplers.iter().map(|sampler| sampler.slot).collect::<Vec<_>>(), [base.sampler_slot]);
    validated(&pass.vertex, Stage::Vertex, &pass.interface);
    validated(&pass.pixel.unwrap(), Stage::Pixel, &pass.interface);
}

/// A pass of more textures than a stage may bind samplers says so in its
/// interface, and fits once its textures share them.
#[test]
fn more_than_sixteen_textures_share_their_samplers() {
    let vertex = plain("float4 main_vs(float4 p : POSITION, out float2 uv : TEXCOORD0) : SV_Position { uv = p.xy; return p; }\n", "main_vs", Stage::Vertex);
    let many: String = (0..17).map(|at| format!("Texture2D t{at}; ")).collect();
    let reads: Vec<String> = (0..17).map(|at| format!("t{at}.Sample(s, uv)")).collect();
    let source = format!("{many}SamplerState s;\nfloat4 main_ps(float2 uv : TEXCOORD0) : SV_Target {{ return {}; }}\n", reads.join(" + "));
    let pixel = plain(&source, "main_ps", Stage::Pixel);
    let apart = link(&vertex, Some(&pixel), None).unwrap();
    assert!(apart.interface.samplers.len() > MAX_SAMPLERS as usize);
    let slots: Vec<u8> = (0..17).map(|at| at % 3).collect();
    let shared = link(&vertex, Some(&pixel), Some(&slots)).unwrap();
    assert_eq!(shared.interface.samplers.len(), 3);
    assert_eq!(shared.interface.textures[16].sampler_slot, 1);
    validated(&shared.pixel.unwrap(), Stage::Pixel, &shared.interface);
}

/// `StructuredBuffer` and `ByteAddressBuffer` are read-only storage
/// buffers; a vertex stage gets `invariant gl_Position`, its attributes and
/// varyings fixed locations, `gl_VertexIndex`; a `_centroid` semantic meets
/// its plain-named output.
#[test]
fn vertex_stages_bind_buffers_and_fixed_locations() {
    let source = "struct profile { float3 offset; uint flags; };\n\
        StructuredBuffer<profile> profiles; ByteAddressBuffer words; float4x4 view;\n\
        struct v2p { float4 p : SV_Position; float4 t : TEXCOORD4_centroid; float4 c : COLOR0; };\n\
        v2p main_vs(float3 p : POSITION, float2 uv : TEXCOORD0, uint id : SV_VertexID) {\n\
            v2p o; profile x = profiles[id];\n\
            o.p = mul(float4(p + x.offset, 1), view); o.t = float4(uv, asfloat(words.Load(id * 4)), x.flags); o.c = 1;\n\
            return o;\n\
        }\n\
        float4 main_ps(v2p i) : SV_Target { return i.t * i.c; }\n";
    let vertex = checked(source, "main_vs", Stage::Vertex);
    let text = &vertex.source;
    assert!(text.starts_with("#version 450 core\ninvariant gl_Position;\n"), "{text}");
    assert!(text.contains("readonly buffer hlsl_buffer_profiles { uint profiles[]; };"), "{text}");
    assert!(text.contains("int(gl_VertexIndex)"), "{text}");
    let pixel = checked(source, "main_ps", Stage::Pixel);
    let (vertex, pixel) = (vertex.interface, pixel.interface);
    assert_eq!(vertex.buffers.len(), 2);
    assert_eq!(vertex.attributes.iter().map(|attribute| attribute.location).collect::<Vec<_>>(), [0, 2]);
    assert_eq!(interface_mismatch(&vertex, &pixel), None);
    let centroid = pixel.varyings.iter().find(|varying| varying.semantic == "TEXCOORD4").unwrap();
    assert_eq!((centroid.location, centroid.interpolation), (4, Interpolation::Centroid));
}

/// Compute and pixel stages store to a structured buffer by words: a whole
/// element, a field, some components. What only reads it keeps it read only.
#[test]
fn a_compute_and_a_pixel_stage_store_to_a_buffer() {
    let source = "#define THREADS 64\n\
        struct drop { float3 place; uint seed; float2 age; };\n\
        RWStructuredBuffer<drop> drops : register(u1); RWStructuredBuffer<float4> hits : register(u2); float delta;\n\
        [numthreads(THREADS, 1, 1)] void main_cs(in uint index : SV_DispatchThreadID) {\n\
            drop d = drops[index]; d.age.x += delta; drops[index] = d;\n\
            drops[index].seed = index; drops[index].age.y *= 2; hits[index] = float4(d.place, hits[index].w);\n\
        }\n\
        float4 main_ps(float4 at : SV_Position) : SV_Target { hits[at.x * 2] = at; return at; }\n\
        float4 main_vs(uint id : SV_VertexID) : SV_Position { return hits[id]; }\n";
    let compute = checked(source, "main_cs", Stage::Compute);
    let text = &compute.source;
    assert!(text.contains("layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;"), "{text}");
    assert!(text.contains("binding = 0) buffer hlsl_buffer_drops { uint drops[]; };"), "{text}");
    assert!(text.contains("void hlsl_store_T_drop_drops_0_1_2_3_4_5(int i, T_drop v) {\n    int w = i * 6;\n"), "{text}");
    assert!(text.contains("void hlsl_store_uint_drops_3(int i, uint v) {\n    int w = i * 6;\n    drops[w + 3] = v;\n}"), "{text}");
    assert!(text.contains("drops[w + 5] = floatBitsToUint(v);"), "{text}");
    assert_eq!(compute.interface.written, [0, 1]);

    let pixel = checked(source, "main_ps", Stage::Pixel);
    assert_eq!(pixel.interface.written, [0]);
    let vertex = checked(source, "main_vs", Stage::Vertex);
    assert!(vertex.source.contains("readonly buffer hlsl_buffer_hits"), "{}", vertex.source);
    assert!(vertex.interface.written.is_empty());
}

/// The kits pack their particles' velocities as halves.
#[test]
fn a_compute_stage_packs_halves() {
    let source = "RWStructuredBuffer<uint2> packed : register(u0); float4 v;\n\
        uint pack(in float2 v) { return f32tof16(v.x) | (f32tof16(v.y) << 16); }\n\
        [numthreads(8, 1, 1)] void main_cs(uint i : SV_DispatchThreadID) { packed[i] = uint2(pack(v.xy), pack(v.zw)); }\n";
    let compute = checked(source, "main_cs", Stage::Compute);
    assert!(compute.source.contains("uint hlsl_f32tof16(float v)"), "{}", compute.source);
}

/// Halo 4's light volumes and tracers hold what they evaluate in arrays named
/// by a `typedef`, in a constant buffer and as what a function returns.
#[test]
fn a_named_array_is_a_uniform_and_a_result() {
    let source = "struct property { float4 innards; };\n\
        typedef property properties[3];\n\
        typedef float4 colors[2];\n\
        typedef float evaluated[3];\n\
        cbuffer c { properties given; colors tints; };\n\
        evaluated evaluate(float scale) {\n\
            float values[3] = { 0, 0, 0, };\n\
            for (int i = 0; i < 3; ++i) { property p = given[i]; values[i] = p.innards.x * scale; }\n\
            return values;\n\
        }\n\
        evaluated early(float scale) { if (scale > 0) { return evaluate(scale); } }\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {\n\
            float values[3] = evaluate(uv.x); evaluated others = early(uv.y);\n\
            return tints[1] * values[2] + others[0];\n\
        }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(done.source.contains("float[3] f0_evaluate(in float l_scale) {"), "{}", done.source);
    assert!(done.source.contains("float l_values[3] = f0_evaluate("), "{}", done.source);
}

/// HLSL's loop counter belongs to the block around the loop: Halo 4's
/// `forge_block_compress` counts with it again. The last loop to declare the
/// name has it.
#[test]
fn a_loop_counter_outlives_its_loop() {
    let main = |body: &str| {
        let source = format!("float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {{ float s = 0; {body} return s; }}\n");
        checked(&source, "main_ps", Stage::Pixel).source
    };
    let again = main("for (int i = 0; i < 4; ++i) { s += uv.x; } for (i = 0; i < 3; i++) { s += uv.y * i; }");
    assert_eq!(again.matches("int l_i = 0;").count(), 1, "{again}");
    assert!(again.contains("float l_s = 0.0;\nint l_i = 0;\n"), "beside the loop, not in it: {again}");
    let last = main("for (int i = 0; i < 4; ++i) { s += i; } s += i; for (int i = 0; i < 9; ++i) { s += i; } s *= i;");
    assert!(last.contains("(l_s + float(l_i))") && last.contains("(l_s * float(hlsl_t"), "{last}");
    let own = main("for (int i = 0; i < 4; ++i) { s += i; } for (int i = 0; i < 3; ++i) { s += i; } { int i = 2; s += i; }");
    assert_eq!(own.matches("{\nint l_i = 0;").count(), 2, "a loop keeps a counter nobody uses after it: {own}");
}

/// Halo 4's `cui_directional_blur`.
#[test]
fn a_constant_of_the_function_is_a_length() {
    let source = "static const int count = 7;\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {\n\
            const static int count = 3; const int twice = count * 2;\n\
            const float weights[count] = { 0.25, 0.5, 0.25 }; float sums[twice]; float s = 0;\n\
            for (int i = 0; i < count; i++) { sums[i] = weights[i] * uv.x; s += sums[i]; }\n\
            return s;\n\
        }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(done.source.contains("float l_weights[3] = float[3]("), "{}", done.source);
    assert!(done.source.contains("float l_sums[6];"), "{}", done.source);
}

/// Halo 4's `restore_color_depth`.
#[test]
fn an_array_of_targets_is_one_output_each() {
    let source = "struct targets { float4 color[2] : SV_Target0; };\n\
        targets main_ps(float4 uv : TEXCOORD0) { targets o; o.color[0] = uv; o.color[1] = uv.wzyx; return o; }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    for target in 0..2 {
        assert!(done.source.contains(&format!("layout(location = {target}) out vec4 o_target{target};")), "{}", done.source);
        assert!(done.source.contains(&format!("o_target{target} = hlsl_result.color[{target}];")), "{}", done.source);
    }
}

/// Halo 4's `forge_block_compress` returns the words of its blocks.
#[test]
fn a_target_of_whole_numbers_keeps_their_bits() {
    let source = "uint4 main_ps(float2 uv : TEXCOORD0) : SV_Target { uint2 half_block = asuint(uv); return uint4(half_block, 0, 1); }\n\
        int2 two_ps(float2 uv : TEXCOORD0) : SV_Target1 { return int2(uv); }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(done.source.contains("layout(location = 0) out uvec4 o_target0;"), "{}", done.source);
    assert!(done.source.contains("    o_target0 = hlsl_result;"), "{}", done.source);
    let done = checked(source, "two_ps", Stage::Pixel);
    assert!(done.source.contains("layout(location = 1) out ivec4 o_target1;"), "{}", done.source);
    assert!(done.source.contains("    o_target1 = ivec4(hlsl_result, 0, 0);"), "{}", done.source);
}

/// Reach's particles: an element holds arrays and matrices, and a part of it is
/// read by itself. The places are those the kit's compiled `particle_update`
/// lists: no padding, a matrix column after column.
#[test]
fn a_part_of_a_large_element_is_read_by_itself() {
    let source = "struct inner { float4 a; float4 b; }; struct one { float value; };\n\
        struct item { float4 range; inner values; }; struct all_state { one inputs[3]; };\n\
        struct system { bool tiled; float4x3 world; all_state state; item items[5]; float4 colors[2]; };\n\
        StructuredBuffer<system> systems : register(t5); RWStructuredBuffer<float4> result : register(u0);\n\
        static uint current; typedef void out_t; typedef float list_t[2];\n\
        list_t both(int n) { float list[2] = { 0, 0, }; for (int i = 0; i < 2; ++i) { list[i] = systems[current].colors[i].y * n; } return list; }\n\
        out_t run(uint n) {\n\
            out_t unused; item it = systems[current].items[n + 1]; float list[2] = both(n);\n\
            float3 moved = mul(float4(it.values.b.xyz, 1), systems[current].world);\n\
            if (systems[current].tiled) { moved.x *= systems[current].state.inputs[n].value; }\n\
            result[n] = float4(moved, list[1] + systems[current].colors[n].w);\n\
        }\n\
        [numthreads(64, 1, 1)] void main_cs(uint n : SV_DispatchThreadID) { current = n >> 4; run(n); }\n";
    let done = checked(source, "main_cs", Stage::Compute);
    let text = &done.source;
    // 1 + 12 + 3 + 5 * 12 + 2 * 4 words.
    assert!(text.contains("hlsl_load_at_T_item_systems((int(g_current)) * 84 + ("), "{text}");
    assert!(text.contains(") * 12 + 16)"), "{text}");
    assert!(text.contains("hlsl_load_at_bool_systems((int(g_current)) * 84 + 0)"), "{text}");
    assert!(text.contains("hlsl_load_at_mat4x3_systems((int(g_current)) * 84 + 1)"), "{text}");
    assert!(text.contains("    r[1] = uintBitsToFloat(uvec3(systems[w + 1], systems[w + 5], systems[w + 9]));"), "{text}");
    assert!(text.contains(") * 1 + 13)") && text.contains(") * 4 + 76)"), "{text}");
    assert!(text.contains("    r.values.b = uintBitsToFloat(uvec4(systems[w + 8], systems[w + 9], systems[w + 10], systems[w + 11]));"), "{text}");
    assert!(!text.contains("hlsl_load_T_system_systems"), "no whole element: {text}");
}

/// Halo 4's `blendshape_generate`: what it reads of its output buffer it
/// writes back.
#[test]
fn a_byte_address_buffer_is_written_by_words() {
    let source = "float4 scale[4]; uint most;\n\
        RWByteAddressBuffer result : register(u0); ByteAddressBuffer given : register(t16);\n\
        [numthreads(64, 1, 1)] void main_cs(in uint index : SV_DispatchThreadID) {\n\
            if (index < most) {\n\
                uint offset = index * 16; float4 sum = asfloat(result.Load4(offset));\n\
                for (float i = 0; i < scale[0].x && i < 16; ++i) { sum += asfloat(given.Load4(offset)) * scale[i / 4][i % 4]; }\n\
                result.Store4(offset, uint4(asuint(sum.xy), asuint(sum.zw))); result.Store(0, index);\n\
            }\n\
        }\n";
    let done = checked(source, "main_cs", Stage::Compute);
    assert!(done.source.contains("readonly buffer hlsl_buffer_given") && !done.source.contains("readonly buffer hlsl_buffer_result"), "{}", done.source);
    assert!(done.source.contains("void hlsl_store_bytes_uvec4_result(int at, uvec4 v) {\n    int w = at / 4;\n    result[w + 0] = v[0];"), "{}", done.source);
    assert!(done.source.contains("hlsl_store_bytes_uint_result(0, "), "{}", done.source);
    assert_eq!(done.interface.written.len(), 1, "{:?}", done.interface.buffers);
}

/// Reach's `chud_cortana_composite` shares a structure of Direct3D 9's
/// semantics between its stages: `POSITION` is no varying.
#[test]
fn a_pixel_stage_takes_the_clip_position_by_its_old_name() {
    let source = "struct corner { float4 at : POSITION; float2 uv : TEXCOORD0; };\n\
        corner main_vs(float3 p : POSITION) { corner o; o.at = float4(p, 1); o.uv = p.xy; return o; }\n\
        float4 main_ps(corner i) : COLOR { return float4(i.uv, i.at.xy); }\n";
    let (vertex, pixel) = (checked(source, "main_vs", Stage::Vertex), checked(source, "main_ps", Stage::Pixel));
    assert_eq!(interface_mismatch(&vertex.interface, &pixel.interface), None);
    assert_eq!(pixel.interface.varyings.len(), 1, "{:?}", pixel.interface.varyings);
}

/// A function that can fall off its end returns zero; an `out` argument
/// that is not a plain variable goes through one; an entry input nothing
/// assigns starts at zero.
#[test]
fn naga_gets_a_return_on_every_path_and_plain_out_arguments() {
    let source = "struct pair { float4 a; float4 b; };\n\
        float4 pick(float x, float4 a, float4 b) { if (x > 0) { return a; } if (x < 0) { return b; } }\n\
        void fill(out float4 v, inout float w) { v = 1; w += 1; }\n\
        float4 main_ps(float2 uv : TEXCOORD0, pair unused) : SV_Target {\n\
            pair p; float4 m[2]; fill(p.a, m[1].y); fill(m[0], p.b.x);\n\
            return pick(uv.x, p.a, m[0]) + unused.a;\n\
        }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(done.source.contains("return vec4(0);"), "{}", done.source);
    assert!(done.source.contains("T_pair hlsl_p1 = T_pair(vec4(0), vec4(0));"), "{}", done.source);
}

/// A pass's stages read different uniforms, textures and buffers; linked, what
/// both read has one place, and what only the pixel stage reads comes after it.
/// The vertex stage declares none of that, so its text is one for all pixel
/// stages it is linked to. A uniform the two stages type differently cannot
/// link.
#[test]
fn a_linked_pass_agrees_on_every_binding() {
    let source = "
        float4x4 view; float fade[3]; float4 tint_b;
        struct pixel_params { float4 tint; }; pixel_params params_a;
        Texture2D vertex_map; Texture2D shared_map; Texture2D map_a; Texture2D map_b;
        SamplerState s;
        ByteAddressBuffer shared_words; ByteAddressBuffer pixel_words;

        void main_vs(float3 p : POSITION, float2 uv : TEXCOORD0, out float4 o : SV_Position, out float2 t : TEXCOORD0) {
            o = mul(float4(p, 1), view) * fade[1];
            t = uv + vertex_map.SampleLevel(s, uv, 0).xy + shared_map.SampleLevel(s, uv, 0).xy
                + asfloat(shared_words.Load(0));
        }
        float4 pixel_a(float3 t : TEXCOORD0, float4 missing : COLOR0) : SV_Target {
            return (map_a.Sample(s, t.xy) + shared_map.Sample(s, t.xy)) * params_a.tint * fade[2]
                + missing + asfloat(shared_words.Load(0)) + asfloat(pixel_words.Load(0));
        }
        float4 pixel_b(float3 t : TEXCOORD0, float4 missing : COLOR0) : SV_Target {
            return (map_b.Sample(s, t.xy) + shared_map.Sample(s, t.xy)) * tint_b * fade[2]
                + missing + asfloat(shared_words.Load(0));
        }
    ";
    let vertex = checked(source, "main_vs", Stage::Vertex);
    let (pixel_a, pixel_b) = (checked(source, "pixel_a", Stage::Pixel), checked(source, "pixel_b", Stage::Pixel));
    assert_ne!(uniform(&vertex.interface, "fade").offset, uniform(&pixel_a.interface, "fade").offset, "control: each stage alone lays out only its own");
    // The vertex stage's two textures first, then the pixel stage's own.
    let pass_a = link(&vertex, Some(&pixel_a), Some(&[0, 0, 1])).unwrap();
    let pass_b = link(&vertex, Some(&pixel_b), Some(&[0, 0, 0])).unwrap();
    assert_eq!(pass_a.vertex, pass_b.vertex);
    for (pass, only) in [(&pass_a, "params_a.tint"), (&pass_b, "tint_b")] {
        validated(&pass.vertex, Stage::Vertex, &pass.interface);
        validated(pass.pixel.as_ref().unwrap(), Stage::Pixel, &pass.interface);
        let places: Vec<_> = pass.interface.members().map(|(lifetime, member)| (lifetime, member.name.as_str(), member.offset)).collect();
        assert_eq!(places, [(BlockLifetime::Draw, "view", 0), (BlockLifetime::Draw, "fade", 64), (BlockLifetime::Draw, only, 112)]);
    }

    let text = &pass_a.vertex;
    assert!(text.starts_with("#version 450 core\ninvariant gl_Position;\n"));
    for pixel_only in ["map_a", "map_b", "params_a", "pixel_params", "tint_b", "pixel_words", "hlsl_sampler1"] {
        assert!(!text.contains(pixel_only), "{pixel_only} leaked into the vertex source");
    }
    let interface = &pass_a.interface;
    let names: Vec<&str> = interface.textures.iter().map(|texture| texture.name.as_str()).collect();
    assert_eq!(names, ["vertex_map", "shared_map", "map_a"]);
    assert_eq!((interface.samplers.len(), pass_b.interface.samplers.len()), (2, 1));
    assert_eq!((interface.buffers.len(), pass_b.interface.buffers.len()), (2, 1));
    assert_eq!((interface.attributes.len(), interface.varyings.len()), (2, 1));

    let module = naga_check(text, Stage::Vertex).unwrap();
    let has_binding = |group, binding| {
        module.global_variables.iter().any(|(_, global)| {
            global.binding.as_ref().is_some_and(|slot| slot.group == group && slot.binding == binding)
        })
    };
    assert!(has_binding(UNIFORM_GROUP, BlockLifetime::Draw.binding()));
    for texture in &interface.textures[..2] {
        assert!(has_binding(TEXTURE_GROUP, texture.binding));
        assert_eq!(texture.sampler_slot, 0);
        assert!(text.contains(&format!("#define hlsl_s_{} hlsl_sampler0\n", texture.name)));
    }
    assert!(has_binding(TEXTURE_GROUP, interface.samplers[0].binding));
    assert!(!has_binding(TEXTURE_GROUP, interface.textures[2].binding));
    assert!(has_binding(STORAGE_GROUP, interface.buffers[0].binding) && !has_binding(STORAGE_GROUP, interface.buffers[1].binding));

    let clash = plain("float4 tint; float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return tint; }\n", "main_ps", Stage::Pixel);
    let other = plain("float tint; float4 main_vs(float3 p : POSITION) : SV_Position { return float4(p, tint); }\n", "main_vs", Stage::Vertex);
    let error = link(&other, Some(&clash), None).unwrap_err();
    assert!(error.contains("tint"), "{error}");
}

/// A vertex stage that reads no uniform declares no block, whatever its pixel
/// stage reads; the pass has the block all the same.
#[test]
fn a_vertex_stage_without_uniforms_declares_none() {
    let vertex = checked("float4 main_vs(float4 p : POSITION) : SV_Position { return p; }", "main_vs", Stage::Vertex);
    let pixel = checked("float4 tint; float4 main_ps() : SV_Target { return tint; }", "main_ps", Stage::Pixel);
    let linked = link(&vertex, Some(&pixel), None).unwrap();
    assert!(naga_block_offsets(&validated(&linked.vertex, Stage::Vertex, &linked.interface)).is_empty());
    assert_eq!(naga_block_offsets(&validated(&linked.pixel.unwrap(), Stage::Pixel, &linked.interface)), [("tint".to_owned(), 0)]);
}

/// A texture passed to a function that never reads it (terrain's
/// `detail_bump` with four materials active) is neither bound nor passed, as
/// fxc strips it; one the callee reads still is.
#[test]
fn a_texture_nothing_samples_is_not_bound() {
    let source = "Texture2D used; Texture2D unused; SamplerState s;\n\
        float4 look(Texture2D a, Texture2D b, float2 uv) { return a.Sample(s, uv); }\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return look(used, unused, uv); }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    let names: Vec<&str> = done.interface.textures.iter().map(|texture| texture.name.as_str()).collect();
    assert_eq!(names, ["used"]);
    assert!(!done.source.contains("unused"), "{}", done.source);
    assert!(done.source.contains("in texture2D l_a, in sampler l_a_s, in vec2 l_uv)"), "{}", done.source);
}

/// Code after a `return` is not written: naga's front end culls it
/// but keeps the expressions it built for it, and its validator refuses a
/// call's result no statement visits ("Expression not visited by the
/// appropriate statement"). Halo 4's `srf_ward` defines
/// `DISABLE_SHARPEN_FALLOFF`, so `sh.fxh`'s `LinearSHClampedCosineConvolution`
/// returns before an `if` whose branch calls `sample2D`; this is its shape.
/// The control: naga refuses the text with a dead call put back.
#[test]
fn code_after_a_return_is_not_written() {
    let source = "float4 tint; Texture2D t; SamplerState s;\n\
        float half_of(float x) { return x * 0.5; }\n\
        float conv(float4 sh, float3 n, bool notProbe) {\n\
            const float c0 = 0.28;\n\
            float f = half_of(dot(sh, float4(n, c0)));\n\
            return saturate(f);\n\
            if (!notProbe) { float g = dot(sh, float4(n * 2, c0)); return saturate(g); }\n\
            else { float g = dot(sh, float4(n, 1)); { float h = g * 2; return half_of(t.Sample(s, float2(g, h)).x); } }\n\
        }\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return conv(tint, float3(uv, 1), uv.x > 0.5); }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    assert!(!done.source.contains("!l_notProbe"), "{}", done.source);
    assert!(done.interface.textures.is_empty(), "the dead branch's texture is not bound: {}", done.source);
    // The helper as the translation names it, and a dead call to it.
    let call = done.source.find("half_of(").unwrap_or_else(|| panic!("no helper: {}", done.source));
    let start = done.source[..call].rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).map_or(0, |i| i + 1);
    let helper = done.source[start..call + "half_of".len()].to_owned();
    let at = done.source.find("return clamp(l_f").unwrap_or_else(|| panic!("no saturate return: {}", done.source));
    let end = at + done.source[at..].find('\n').unwrap() + 1;
    let mut dead = done.source;
    dead.insert_str(end, &format!("if (!l_notProbe) {{ return {helper}(l_f); }}\n"));
    let error = naga_check(&dead, Stage::Pixel).expect_err("naga refuses a call after a return");
    assert!(error.contains("not visited"), "{error}\n{dead}");
}

/// fxc leaves out a local nothing reads, and with it a texture sampled only
/// into it (blend.fx's `opacity_texture` in a halogram, whose definition has
/// no `alpha_blend_source`: no branch reads the sample, and the game's
/// templates bind no such texture). Chains go too (`b` reads only `a`, and
/// nothing reads `b`). The controls: the same sample read keeps its
/// texture; a local passed to an `out` parameter is kept.
#[test]
fn a_texture_only_a_dead_local_samples_is_no_binding() {
    let dead = "Texture2D o; Texture2D a; SamplerState s;\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { float4 opacity = o.Sample(s, uv); float4 x = a.Sample(s, uv); float4 y = x * 2; return 1; }\n";
    let done = checked(dead, "main_ps", Stage::Pixel);
    assert!(done.interface.textures.is_empty(), "{:?}\n{}", done.interface.textures, done.source);
    assert!(!done.source.contains("l_opacity"), "{}", done.source);

    let read = "Texture2D o; SamplerState s;\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { float4 opacity = o.Sample(s, uv); return opacity; }\n";
    assert_eq!(checked(read, "main_ps", Stage::Pixel).interface.textures.len(), 1);

    let out = "void set(out float v) { v = 2; }\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { float v; set(v); float w = v; return 1; }\n";
    let kept = checked(out, "main_ps", Stage::Pixel).source;
    assert!(kept.contains("l_v"), "{kept}");
}

/// A struct value with a semantic of its own and none on its members
/// (Halo 4's `out s_vmf_sample_data vmf_sample_vertex : TEXCOORD6`, `float4
/// coefficients[4]`, read by `static_per_vertex_default_ps`) numbers them
/// from it as HLSL does: `TEXCOORD6`..`TEXCOORD9` on both stages, each
/// element wired: per-vertex lit surfaces are black without it. An array with a
/// semantic numbers its elements alike. The control: a member with its own
/// semantic keeps it.
#[test]
fn a_struct_semantic_numbers_its_members() {
    let source = "struct vmf { float4 coefficients[4]; };\n\
        struct ao { float4 c; };\n\
        struct v2p { float4 t : TEXCOORD0; };\n\
        float4x4 view;\n\
        void main_vs(float3 p : POSITION, out float4 position : SV_Position, out v2p o, out vmf v : TEXCOORD6, out float2 pair[2] : TEXCOORD2) {\n\
            position = mul(float4(p, 1), view); o.t = 1;\n\
            v.coefficients[0] = 1; v.coefficients[1] = 2; v.coefficients[2] = 3; v.coefficients[3] = 4; pair[0] = 5; pair[1] = 6;\n\
        }\n\
        float4 main_ps(v2p i, in vmf v : TEXCOORD6, in float2 pair[2] : TEXCOORD2) : SV_Target { return i.t * v.coefficients[3] + v.coefficients[0] + pair[1].x; }\n";
    let vertex = checked(source, "main_vs", Stage::Vertex);
    let pixel = checked(source, "main_ps", Stage::Pixel);
    for k in 6..10 {
        assert!(vertex.source.contains(&format!("v_TEXCOORD{k} = hlsl_p3.coefficients[{}];", k - 6)), "{}", vertex.source);
        assert!(pixel.source.contains(&format!("hlsl_p1.coefficients[{}] = v_TEXCOORD{k};", k - 6)), "{}", pixel.source);
    }
    assert!(vertex.source.contains("v_TEXCOORD3 = hlsl_p4[1];"), "{}", vertex.source);
    assert!(pixel.source.contains("hlsl_p2[0] = v_TEXCOORD2;"), "{}", pixel.source);
    let (vertex, pixel) = (vertex.interface, pixel.interface);
    let semantics: Vec<&str> = pixel.varyings.iter().map(|varying| varying.semantic.as_str()).collect();
    assert_eq!(semantics, ["TEXCOORD0", "TEXCOORD6", "TEXCOORD7", "TEXCOORD8", "TEXCOORD9", "TEXCOORD2", "TEXCOORD3"]);
    assert_eq!(interface_mismatch(&vertex, &pixel), None);
    // Control: `v2p`'s member keeps its own TEXCOORD0 (and is not renumbered).
    assert_eq!(pixel.varyings.iter().find(|varying| varying.semantic == "TEXCOORD0").map(|varying| varying.location), Some(0));
}

/// An array of a matrix std140 cannot hold as is (`float3x2`, Halo 4's
/// `player_emblem_registers.fxh` `foreground_xform[2]`) is stored as every
/// element's rows in turn, one `vec4` array, and rebuilt when the globals
/// start: naga takes it and the block agrees. Control: an array of a matrix
/// the block holds as is (`float4x4`) keeps its own layout.
#[test]
fn an_array_of_three_by_two_matrices_is_stored_row_by_row() {
    let source = "float3x2 xf[2]; float4x4 whole[2];\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {\n\
            return float4(mul(float3(uv, 1.0f), xf[1]), 0, 1) + mul(float4(uv, 0, 1), whole[1]);\n\
        }\n";
    let done = checked(source, "main_ps", Stage::Pixel);
    let text = &done.source;
    assert!(text.contains("vec4 hlsl_u_xf[6];"), "{text}");
    assert!(text.contains("xf[1][2] = hlsl_u_xf[5].xy;"), "{text}");
    assert!(text.contains("xf[0][0] = hlsl_u_xf[0].xy;"), "{text}");
    let xf = uniform(&done.interface, "xf");
    assert_eq!((xf.ty, xf.stride, xf.count), (ValueType::Vec4, 16, 6));
    assert!(!text.contains("hlsl_u_whole"), "control: a float4x4 array is declared as is\n{text}");
}

/// `TranslateOptions::lod_bias` in a pixel stage. Each texture gets a
/// `<name>_lod_bias` in the `Material` block; a texture passed to a function
/// carries its bias in; `Sample` and `tex2D` sample with it, `SampleBias`
/// adds it to its own, `SampleGrad` scales its gradients by `exp2`, and
/// `SampleLevel` takes none. naga
/// accepts the stage. The controls: with the option off, and in a vertex stage
/// with it on, there is no member and no bias.
#[test]
fn lod_bias_travels_with_each_texture_into_its_samples() {
    let source = "Texture2D a; Texture2D b; TextureCube cube; SamplerState s; sampler2D legacy;\n\
        float4 look(Texture2D t, float2 uv) { return t.Sample(s, uv); }\n\
        float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {\n\
            return look(a, uv) + b.SampleBias(s, uv, 0.5) + b.SampleGrad(s, uv, ddx(uv), ddy(uv)) + b.SampleLevel(s, uv, 2)\n\
                 + cube.Sample(s, uv.xyx) + tex2D(legacy, uv);\n\
        }\n";
    let on = TranslateOptions { lod_bias: true, ..TranslateOptions::default() };
    let done = translated(source, "main_ps", Stage::Pixel, &on).unwrap();
    let text = &done.source;
    validated(text, Stage::Pixel, &done.interface);
    let members: Vec<&str> = done.interface.block(BlockLifetime::Material).unwrap().members.iter().map(|member| member.name.as_str()).collect();
    for texture in ["a", "b", "cube", "legacy"] {
        assert!(members.contains(&format!("{texture}_lod_bias").as_str()), "{texture}'s bias member: {members:?}");
    }
    assert!(text.contains("in texture2D l_t, in sampler l_t_s, in float l_t_lb"), "{text}");
    assert!(text.contains("texture(sampler2D(l_t, l_t_s), l_uv, l_t_lb)"), "the parameter's bias: {text}");
    assert!(text.contains("a, hlsl_s_a, a_lod_bias"), "the call passes a's bias: {text}");
    assert!(text.contains("(0.5 + b_lod_bias)"), "SampleBias adds: {text}");
    assert!(text.contains("* exp2(b_lod_bias))"), "SampleGrad scales: {text}");
    assert!(text.contains(", cube_lod_bias)"), "{text}");
    assert!(text.contains("legacy_lod_bias)"), "tex2D: {text}");
    let call = "textureLod(sampler2D(b, hlsl_s_b), ";
    let at = text.find(call).expect("the SampleLevel call") + call.len();
    let level = &text[at..at + text[at..].find(')').unwrap_or(0)];
    assert!(!level.contains("lod_bias"), "SampleLevel takes none: {level}");
    let off = plain(source, "main_ps", Stage::Pixel);
    assert!(!off.source.contains("lod_bias") && !off.source.contains("_lb"), "control: the option off: {}", off.source);
    let vertex_source = "Texture2D a; SamplerState s;\nfloat4 main_vs(float2 uv : TEXCOORD0) : SV_Position { return a.SampleLevel(s, uv, 0); }\n";
    let vertex = translated(vertex_source, "main_vs", Stage::Vertex, &on).unwrap();
    assert!(!vertex.source.contains("lod_bias"), "control: a vertex stage takes none: {}", vertex.source);
}
}
