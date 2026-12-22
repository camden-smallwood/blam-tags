//! An object's cheap particles on the GPU (Ares `effects/cheap_particle_emitters`, Reach): the corner records, their texture
//! and pass, drawn in the object view's sprite set (`gpu_particle::light_volume_gpu_reach::ReachObjectSprites`).
//! Reach + Halo 4 share the cheap particles: this is `_reach` (the earlier game).

use crate::rasterizer::rasterizer_textures::StoredBlocksTexture as _;
use std::sync::{Arc, Mutex, PoisonError};
use blam_tags::bitmap::SubresourceOrder;
use blam_tags::render_method::AlphaBlendMode;
use blam_sim::effects::cheap_particles_reach::CheapRenderTexture;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render_methods::render_method_submit::pass_state;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_textures::TextureKind;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::interface::{SamplerBinding, StorageBinding, TextureBinding, TextureKind as InterfaceTextureKind, WgpuInterface, sampler_binding, texture_binding};
use crate::gpu_particle::light_volume_gpu_reach::{CHEAP, empty_storage};

// ------------------------------------------------------------------ cheap

/// `cheap.vert` / `cheap.frag` in WGSL (module doc).
pub const CHEAP_WGSL: &str = r#"
struct Draw {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    params: vec4<f32>,
    // x: the exposure, y: the self-illumination exposure.
    exposure: vec4<f32>,
};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var render: texture_2d_array<f32>;
@group(1) @binding(1) var render_sampler: sampler;

struct Corner {
    place: vec4<f32>,
    // u, v and the layer.
    texcoord: vec4<f32>,
    color: vec4<f32>,
};
@group(2) @binding(0) var<storage, read> corners: array<Corner>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) texcoord: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_cheap(@location(0) unused: f32, @builtin(vertex_index) index: u32) -> VsOut {
    var out: VsOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0) + vec4<f32>(unused * 0.0);
    out.texcoord = vec3<f32>(0.0);
    out.color = vec4<f32>(0.0);
    if (index >= arrayLength(&corners)) {
        return out;
    }
    let c = corners[index];
    var clip = draw.view_proj * vec4<f32>(c.place.xyz, 1.0);
    if (draw.params.x > 0.5) {
        clip.z = (clip.z + clip.w) * 0.5;
    }
    clip.y = -clip.y;
    out.clip = clip;
    out.texcoord = c.texcoord.xyz;
    out.color = c.color;
    return out;
}

@fragment
fn fs_cheap(i: VsOut) -> @location(0) vec4<f32> {
    // GL's layer: floor(z + 0.5), held to the array.
    let layers = i32(textureNumLayers(render));
    let layer = clamp(i32(floor(i.texcoord.z + 0.5)), 0, layers - 1);
    let texel = textureSampleBias(render, render_sampler, i.texcoord.xy, layer, -0.5) * i.color;
    return vec4<f32>(texel.rgb * mix(draw.exposure.x, draw.exposure.y, texel.a), texel.a);
}
"#;

fn cheap_stage(entry: &str) -> ShaderStage {
    ShaderStage { label: "reach object cheap particles", source: StageSource::Wgsl(Arc::from(CHEAP_WGSL)), entry: entry.to_owned() }
}

/// The render texture array as `upload_cheap_render_texture` uploads it:
/// every level's layers together, RGBA8; none where a level is short.
pub fn cheap_texture_bytes(render: &CheapRenderTexture) -> Result<OwnedTexture, String> {
    // The array as stored, where the GPU takes it (H4-WARTHOG).
    if let Some(blocks) = &render.blocks {
        return blocks.load();
    }
    let mut bytes = Vec::new();
    for (level, rgba) in render.levels.iter().enumerate() {
        let (width, height) = ((render.width >> level).max(1), (render.height >> level).max(1));
        if rgba.len() != width * height * render.layers * 4 {
            return Err(format!("the cheap particle render texture's level {level} holds {} bytes, not {}", rgba.len(), width * height * render.layers * 4));
        }
        bytes.extend_from_slice(rgba);
    }
    Ok(OwnedTexture::Raw {
        format: wgpu::TextureFormat::Rgba8Unorm,
        kind: TextureKind::D2Array(render.layers as u32),
        width: render.width as u32,
        height: render.height as u32,
        mips: render.levels.len().max(1) as u32,
        order: SubresourceOrder::LevelMajor,
        bytes,
    })
}

struct CheapSource {
    render: CheapRenderTexture,
}

impl TextureSource for CheapSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        cheap_texture_bytes(&self.render)
    }
}

/// The cheap particles' one batch.
pub struct CheapPart {
    pub(crate) texture: MaterialTexture,
    pub(crate) interface: Arc<WgpuInterface>,
    pub(crate) state: PassState,
    pub(crate) records: Mutex<(StorageData, [f32; 2])>,
    pub(crate) vertex: ShaderStage,
    pub(crate) fragment: ShaderStage,
}

/// `CheapGl::draw`'s state: premultiplied, tested at or nearer and not
/// written, both faces, every channel written.
pub fn cheap_state() -> PassState {
    let base = pass_state(CHEAP, AlphaBlendMode::PreMultipliedAlpha, true);
    PassState { depth_write: false, depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual), cull: CullKey::NONE, write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4], ..base }
}

impl CheapPart {
    pub(crate) fn new(render: &CheapRenderTexture, library: usize) -> Self {
        let interface = WgpuInterface {
            textures: vec![TextureBinding { name: "render".to_owned(), kind: InterfaceTextureKind::D2Array, binding: texture_binding(0), sampler_slot: 0 }],
            samplers: vec![SamplerBinding { slot: 0, binding: sampler_binding(0) }],
            buffers: vec![StorageBinding { name: "corners".to_owned(), binding: 0 }],
            ..WgpuInterface::default()
        };
        // `upload_cheap_render_texture`: clamped, trilinear.
        let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
        let texture = MaterialTexture { key: TextureKey::new(&format!("<reach cheap render {library:x}>"), 0), sampler, source: Arc::new(CheapSource { render: render.clone() }) };
        Self {
            texture,
            interface: Arc::new(interface),
            state: cheap_state(),
            records: Mutex::new((empty_storage(), [1.0; 2])),
            vertex: cheap_stage("vs_cheap"),
            fragment: cheap_stage("fs_cheap"),
        }
    }
}

impl MaterialPasses for CheapPart {
    fn corner_stride(&self, _: EntryName) -> Option<usize> {
        Some(super::CHEAP_RECORD_BYTES)
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == CHEAP).then(|| PassRef {
            vertex: self.vertex.id(),
            fragment: Some(self.fragment.id()),
            layout: placeholder_layout().id(),
            interface: Some(Arc::clone(&self.interface)),
            state: self.state.clone(),
        })
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == CHEAP { vec![self.texture.clone()] } else { Vec::new() }
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = draw;
        if entry != CHEAP {
            return Vec::new();
        }
        let [exposure, self_illum] = self.records.lock().unwrap_or_else(PoisonError::into_inner).1;
        [exposure, self_illum, 0.0, 0.0].iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        let _ = draw;
        if entry != CHEAP {
            return Vec::new();
        }
        vec![self.records.lock().unwrap_or_else(PoisonError::into_inner).0.clone()]
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }
}
