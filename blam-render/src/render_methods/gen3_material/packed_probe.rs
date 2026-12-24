//! The H4 family reads its five per-vertex light layers with integer Load.
//! Keep the little-endian words in RG8 and expand at that read only. The
//! ordinary texture and shader remain available for overrides and other uses.
use super::{Builder, ExternTexture, GameId, MaterialTexture, PassRef, SamplerState, TextureKind, TextureSlotPlan};
use blam_shade::stage::{ShaderStage, StageSource};
use std::sync::Arc;

#[cfg(test)]
mod gpu_tests;

pub(super) struct Probe {
    pub texture: MaterialTexture,
    pub vertex: Arc<ShaderStage>,
}

pub(super) fn prepare(builder: &Builder<'_>, pass: &PassRef, slots: &[TextureSlotPlan]) -> Option<Box<Probe>> {
    if !matches!(builder.cx.game, GameId::Halo4 | GameId::Halo2Amp) {
        return None;
    }
    #[cfg(feature = "test-support")]
    if std::env::var_os("BLAM_EXPANDED_PROBES").is_some() {
        return None;
    }
    let mut probes = pass.interface.as_ref()?.textures.iter().zip(slots).filter_map(|(binding, slot)| {
        let TextureSlotPlan::Extern(ExternTexture::VertexLight, state) = slot else { return None };
        Some((binding, state))
    });
    let (binding, state) = probes.next()?;
    if probes.next().is_some() || binding.kind != TextureKind::D2Array || *state != SamplerState::point_clamp() {
        return None;
    }
    let [page] = builder.inputs.lightmap.as_ref()?.pages.as_slice() else { return None };
    let mut maps = page.iter().filter(|(role, _)| *role == ExternTexture::VertexLight);
    let (_, original) = maps.next()?;
    if maps.next().is_some() {
        return None;
    }
    let texture = builder.cx.textures.packed_vertex_light(original)?;
    let name = &binding.name;
    if pass.fragment.as_ref().is_some_and(|stage| !declarations_only(stage.source().text(), name)) {
        return None;
    }
    let vertex = builder.cx.passes.probe_stage(pass.vertex.id(), || {
        let StageSource::Glsl { source, fragment: false } = pass.vertex.source() else { return None };
        let text = specialize(source, name);
        #[cfg(feature = "test-support")]
        if std::env::var_os("BLAM_TRACE_WAITING_IMAGES").is_some() {
            println!("probe_shader binding={name} specialized={} fetches={}", text.is_some(), source.matches(&format!("texelFetch({name},")).count());
        }
        let text = text?;
        Some(ShaderStage::new(pass.vertex.label(), StageSource::Glsl { source: text.into(), fragment: false }, pass.vertex.entry()))
    })?;
    builder.cx.sink.stage(&vertex);
    Some(Box::new(Probe { texture, vertex }))
}

// Match the declarations emitted by hlsl::wgpu_layout. Reject indirect
// reads, filtering, or a changed emitter rather than packing an unknown use.
fn declaration(line: &str, name: &str) -> bool {
    (line.starts_with("layout(") && line.contains(" uniform texture2DArray ") && line.strip_suffix(';').is_some_and(|s| s.ends_with(name)))
        || line.strip_prefix("#define hlsl_s_").is_some_and(|s| s.split_whitespace().next() == Some(name))
}

fn declarations_only(source: &str, name: &str) -> bool {
    source.lines().all(|line| !line.contains(name) || declaration(line, name))
}

// The game's device reads the stored words as B5G6R5_UNORM (format 85), each
// channel divided by its own largest value: 31, 63 and 31. Halo 2 Anniversary
// Sapien asks the device which formats it supports (0x140BD31B0) and widens
// 565 words to bytes only without that one (0x140C99476); Halo 4 Sapien has
// the same pair (0x140BD3CE0, 0x140C965B6). Direct3D requires the format of
// every feature level 11 device, which these vs_5_0 shaders need.
const EXPAND: &str = r"
vec4 baboon_probe565(in texture2DArray tex, ivec3 pos, int lod) {
    vec4 raw = texelFetch(tex, pos, lod);
    uvec2 bytes = uvec2(round(raw.rg * 255.0));
    uint word = bytes.x | (bytes.y << 8u);
    return vec4(float(word >> 11u) / 31.0, float((word >> 5u) & 63u) / 63.0, float(word & 31u) / 31.0, raw.a);
}
";

fn specialize(source: &str, name: &str) -> Option<String> {
    if name.is_empty() || source.contains("baboon_probe565") {
        return None;
    }
    let fetch = format!("texelFetch({name},");
    let mut reads = 0;
    let mut insert = None;
    let mut offset = 0;
    for line in source.split_inclusive('\n') {
        offset += line.len();
        let line = line.trim_end();
        if !line.contains(name) {
            continue;
        }
        if declaration(line, name) {
            if line.starts_with("layout(") {
                insert = Some(offset);
            }
            continue;
        }
        let count = line.matches(&fetch).count();
        if insert.is_none() || count != line.matches(name).count() {
            return None;
        }
        reads += count;
    }
    if reads == 0 {
        return None;
    }
    let mut packed = source.replace(&fetch, &format!("baboon_probe565({name},"));
    packed.insert_str(insert?, EXPAND);
    Some(packed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_direct_probe_loads_are_specialized() {
        let source = "#version 450 core\nlayout(set = 1, binding = 0) uniform texture2DArray probe_map;\n#define hlsl_s_probe_map hlsl_sampler0\nvoid main() { gl_Position = texelFetch(probe_map, ivec3(0), 0); }\n";
        let text = specialize(source, "probe_map").unwrap();
        assert!(text.contains("baboon_probe565(probe_map, ivec3(0), 0)"));
        assert!(specialize(&source.replace("texelFetch(", "texture("), "probe_map").is_none());
        assert!(specialize(&format!("{source}void f() {{ other(probe_map); }}"), "probe_map").is_none());
        let mut parser = naga::front::glsl::Frontend::default();
        let module = parser.parse(&naga::front::glsl::Options::from(naga::ShaderStage::Vertex), &text).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
}
