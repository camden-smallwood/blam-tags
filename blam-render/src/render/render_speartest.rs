//! The materials of the 1999 Halo CE ("Speartest") models as `blambeta.exe`
//! draws them. It has no shaders: each map is a pass of the card's fixed
//! functions, and the light is one color for each vertex. The hand-written
//! program here is those functions, read from its Direct3D renderer.
//!
//! The passes draw stored values into the 8-bit picture, as the game does, so
//! that its blends give its colors and stop at white.

use std::sync::Arc;

use blam_shade::engine_constants::ConstantFamily;
use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::stage::ShaderStage;
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::render_methods::material_speartest::{
    SpeartestBlend, SpeartestBlendFactor, SpeartestMap, SpeartestMapType, SpeartestMaterial, SpeartestTexelLight,
};

use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::VertexLayoutId;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState};
use crate::render::render_plain::{PLAIN_WGSL, PlainMaterial, WHITE, bones, draw_block, object_layout, wire_state};
use crate::render::render_quad_batches::QuadLook;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialTexture, ObjectRows, Pass, PassRef, PassRows, Sharing, VertexKind, ViewVariant,
    next_revision,
};

/// The passes of an opaque material, in order: a material has at most eight
/// maps. One that blends has a material for each pass, all of them
/// [`MAPS`]`[0]`.
pub(crate) const MAPS: [EntryName; 8] = [
    EntryName("speartest_map_0"), EntryName("speartest_map_1"), EntryName("speartest_map_2"), EntryName("speartest_map_3"),
    EntryName("speartest_map_4"), EntryName("speartest_map_5"), EntryName("speartest_map_6"), EntryName("speartest_map_7"),
];
/// The wireframe over the 8-bit picture, for a dark and a light backdrop.
pub(crate) const STORED_WIRE: EntryName = EntryName("speartest_wire");
pub(crate) const STORED_DARK_WIRE: EntryName = EntryName("speartest_dark_wire");

/// Group 0: instance records; group 1: the map and the one that goes into it;
/// group 2: the pose; group 3: view, map and draw blocks.
pub(crate) const SPEARTEST_WGSL: &str = r#"
struct View {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    params: vec4<f32>,
};
struct Map {
    // Scale in xy, offset in zw: of the map, and of the one in it.
    first: vec4<f32>,
    second: vec4<f32>,
    // w: 1 for a surface with no other light.
    self_illumination: vec4<f32>,
    // x: the texture alone, times the light, plus the light. y, z: the second
    // map multiplies the color, the alpha.
    texel: vec4<f32>,
    // x, y: the map, the second one, is a reflection.
    reflection: vec4<f32>,
};
struct Draw {
    light: vec4<f32>,
    parameters: vec4<f32>,
    // w: the color of the light.
    rotation0: vec4<f32>,
    rotation1: vec4<f32>,
    rotation2: vec4<f32>,
};
struct Record {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    fade: vec4<f32>,
    ids: vec4<u32>,
};
@group(0) @binding(0) var<storage, read> records: array<Record>;
@group(1) @binding(0) var t0: texture_2d<f32>;
@group(1) @binding(1) var s0: sampler;
@group(1) @binding(2) var t1: texture_2d<f32>;
@group(1) @binding(3) var s1: sampler;
@group(2) @binding(0) var<storage, read> bones: array<vec4<f32>>;
@group(3) @binding(0) var<uniform> view: View;
@group(3) @binding(1) var<uniform> map: Map;
@group(3) @binding(3) var<uniform> draw: Draw;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(5) nodes: vec4<f32>,
    @location(6) weights: vec4<f32>,
};
struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) first: vec2<f32>,
    @location(1) second: vec2<f32>,
    @location(2) light: vec3<f32>,
};

// blambeta.exe 0x46ED30: self-illumination, ambient light and a cosine for each
// light, up to white. The game takes its lights from the level; these are the
// page's.
fn vertex_light(normal: vec3<f32>) -> vec3<f32> {
    if (map.self_illumination.w > 0.5) {
        return map.self_illumination.rgb;
    }
    var light = 1.0;
    if (draw.parameters.y > 0.5) {
        let n = mat3x3<f32>(draw.rotation0.xyz, draw.rotation1.xyz, draw.rotation2.xyz) * normal;
        let key = max(dot(n, normalize(vec3<f32>(-0.35, -0.55, 0.76))), 0.0);
        let fill = max(dot(n, normalize(vec3<f32>(0.72, 0.22, 0.36))), 0.0);
        light = 0.45 + key * 0.65 + fill * 0.2;
    } else if (draw.light.w != 0.0) {
        light = 0.45 + max(dot(normal, draw.light.xyz), 0.0) * 0.65;
    }
    let color = vec3<f32>(draw.rotation0.w, draw.rotation1.w, draw.rotation2.w);
    return min((map.self_illumination.rgb + light) * color, vec3<f32>(1.0));
}

// 0x46EC50: sphere mapping about the world's up. The line from the eye keeps
// its length, as in the game.
fn reflection(world: vec3<f32>, normal: vec3<f32>) -> vec2<f32> {
    let r = reflect(world - view.eye.xyz, normal);
    return r.xy * (0.5 / max(length(r + vec3<f32>(0.0, 0.0, 1.0)), 0.000001)) + 0.5;
}

@vertex
fn vs_map(v: VsIn, @builtin(instance_index) instance: u32) -> VsOut {
    // 0x46E220: the position follows both nodes, the normal the heavier one.
    var position = vec3<f32>(0.0);
    var normal = v.normal;
    var total = 0.0;
    var heaviest = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let at = 3u * u32(v.nodes[i]);
        let weight = v.weights[i];
        if (weight > 0.0 && at + 2u < arrayLength(&bones)) {
            let x = bones[at];
            let y = bones[at + 1u];
            let z = bones[at + 2u];
            let p = vec4<f32>(v.position, 1.0);
            position += vec3<f32>(dot(x, p), dot(y, p), dot(z, p)) * weight;
            if (weight > heaviest) {
                heaviest = weight;
                normal = v.normal * mat3x3<f32>(x.xyz, y.xyz, z.xyz);
            }
            total += weight;
        }
    }
    let p = vec4<f32>(select(v.position, position, total > 0.0001), 1.0);
    let r = records[instance];
    let world = vec3<f32>(dot(r.row0, p), dot(r.row1, p), dot(r.row2, p));
    normal = normal * mat3x3<f32>(r.row0.xyz, r.row1.xyz, r.row2.xyz);
    normal = normal / max(length(normal), 0.000001);
    var out: VsOut;
    out.clip = view.view_proj * vec4<f32>(world, 1.0);
    out.clip.y = -out.clip.y;
    let around = reflection(world, normal);
    out.first = select(v.uv * map.first.xy + map.first.zw, around, map.reflection.x > 0.5);
    out.second = select(v.uv * map.second.xy + map.second.zw, around, map.reflection.y > 0.5);
    out.light = vertex_light(normal);
    return out;
}

// 0x459B50, and 0x45B6E0 for two maps in one pass.
@fragment
fn fs_map(i: VsOut) -> @location(0) vec4<f32> {
    var texel = textureSample(t0, s0, i.first);
    let second = textureSample(t1, s1, i.second);
    if (map.texel.x == 1.0) {
        texel = vec4<f32>(texel.rgb * i.light, texel.a);
    } else if (map.texel.x == 2.0) {
        texel = vec4<f32>(min(texel.rgb + i.light, vec3<f32>(1.0)), texel.a);
    }
    if (map.texel.y > 0.5) {
        texel = vec4<f32>(texel.rgb * second.rgb, texel.a);
    }
    if (map.texel.z > 0.5) {
        texel.a *= second.a;
    }
    // w: an opaque pass has no use for the alpha and covers the backdrop.
    return vec4<f32>(texel.rgb, select(texel.a, 1.0, map.texel.w > 0.5));
}

@fragment
fn fs_wire() -> @location(0) vec4<f32> {
    return vec4<f32>(vec3<f32>(190.0, 205.0, 215.0) / 255.0, 1.0);
}

@fragment
fn fs_dark_wire() -> @location(0) vec4<f32> {
    return vec4<f32>(vec3<f32>(37.0, 55.0, 65.0) / 255.0, 1.0);
}
"#;

/// The corners of a flare, eight rows a quad
/// ([`QuadRecord`](crate::render::render_quad_batches::QuadRecord)): four of a
/// corner's way from the middle on screen and its map coordinates, the middle,
/// the color, two that this game has no use for.
const SPRITE_WGSL: &str = r#"
struct View {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    params: vec4<f32>,
};
@group(1) @binding(0) var map: texture_2d<f32>;
@group(1) @binding(1) var map_sampler: sampler;
@group(2) @binding(0) var<storage, read> quads: array<vec4<f32>>;
@group(3) @binding(0) var<uniform> view: View;

struct Corner {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_sprite(@builtin(vertex_index) index: u32) -> Corner {
    let quad = index / 4u * 8u;
    let corner = quads[quad + index % 4u];
    let middle = quads[quad + 4u];
    return Corner(vec4<f32>(middle.x + corner.x, -(middle.y + corner.y), middle.z, 1.0), corner.zw, quads[quad + 5u]);
}

// Four `CornerRecord`s a sprite, three rows each: place, map coordinates, color
// and three more, of which the second is the share that shows.
@vertex
fn vs_placed(@builtin(vertex_index) index: u32) -> Corner {
    let first = quads[index * 3u];
    let second = quads[index * 3u + 1u];
    let third = quads[index * 3u + 2u];
    let color = vec4<f32>(second.yzw, third.x * third.z);
    var clip = view.view_proj * vec4<f32>(first.xyz, 1.0);
    clip.y = -clip.y;
    return Corner(clip, vec2<f32>(first.w, second.x), color);
}

// What is added fades to black: its alpha, which the blend has no use for, is
// the share that is left.
@fragment
fn fs_added(i: Corner) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(map, map_sampler, i.uv).rgb * i.color.rgb * i.color.a, 0.0);
}

@fragment
fn fs_sprite(i: Corner) -> @location(0) vec4<f32> {
    return textureSample(map, map_sampler, i.uv) * i.color;
}
"#;

/// What draws the sprites of one bitmap: flares, glows, particles. Whoever asks
/// for it binds the corners.
#[derive(Debug)]
pub(crate) struct SpeartestSprite {
    revision: u64,
    pass: PassRef,
    image: MaterialTexture,
}

impl SpeartestSprite {
    pub(crate) fn new(look: QuadLook, layout: VertexLayoutId, state: PassState, image: MaterialTexture) -> Self {
        let (vertex, fragment) = match look {
            QuadLook::Flare { .. } => ("vs_sprite", "fs_sprite"),
            QuadLook::Halo1 { blend: FramebufferBlend::Add, .. } => ("vs_placed", "fs_added"),
            QuadLook::Halo1 { .. } | QuadLook::Halo1Plain { .. } | QuadLook::Widget(_) | QuadLook::Antenna => ("vs_placed", "fs_sprite"),
        };
        let pass = Arc::new(Pass {
            vertex: ShaderStage::wgsl("speartest sprite", SPRITE_WGSL, vertex),
            fragment: Some(ShaderStage::wgsl("speartest sprite", SPRITE_WGSL, fragment)),
            layout,
            interface: None,
            state,
            rows: PassRows { family: ConstantFamily::Plain, object: ObjectRows::None },
        });
        Self { revision: next_revision(), pass, image }
    }
}

impl MaterialPasses for SpeartestSprite {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, _: EntryName, _: VertexKind) -> Option<PassRef> {
        Some(Arc::clone(&self.pass))
    }

    fn facts(&self, _: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Stage, animates: true, variant: ViewVariant::default(), copies_frame: None, instanced: false }
    }

    fn bind(&self, _: EntryName, _: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        out.texture(0, &self.image, TextureKind::D2);
    }

    fn bind_draw(&self, _: EntryName, _: &DrawContext<'_>, _: &mut BindingWriter<'_>) {}

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        visit(&self.image, TextureKind::D2);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(EntryName("quads"), VertexKind::World, &self.pass);
    }
}

fn factor(factor: SpeartestBlendFactor, other: [wgpu::BlendFactor; 2]) -> wgpu::BlendFactor {
    match factor {
        SpeartestBlendFactor::Zero => wgpu::BlendFactor::Zero,
        SpeartestBlendFactor::One => wgpu::BlendFactor::One,
        SpeartestBlendFactor::Color => other[0],
        SpeartestBlendFactor::InverseColor => other[1],
        SpeartestBlendFactor::Alpha => wgpu::BlendFactor::SrcAlpha,
        SpeartestBlendFactor::InverseAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
    }
}

fn blend(of: SpeartestBlend) -> BlendKey {
    use wgpu::BlendFactor as F;
    if of == SpeartestBlend::OPAQUE {
        return BlendKey::NONE;
    }
    let color = wgpu::BlendComponent {
        src_factor: factor(of.source, [F::Dst, F::OneMinusDst]),
        dst_factor: factor(of.destination, [F::Src, F::OneMinusSrc]),
        operation: wgpu::BlendOperation::Add,
    };
    BlendKey::new(Some(wgpu::BlendState { color, alpha: color }))
}

/// One map, with what goes into it.
#[derive(Debug)]
struct MapPass {
    pass: PassRef,
    textures: [Option<MaterialTexture>; 2],
    /// The WGSL's `Map`.
    block: [[f32; 4]; 5],
}

/// A model's material: the entries without game shaders, and the passes.
#[derive(Debug)]
pub(crate) struct SpeartestPasses {
    revision: u64,
    /// `None` for the later passes of a material that blends: its first has the
    /// surface's other looks.
    plain: Option<PlainMaterial>,
    maps: Vec<MapPass>,
    /// Which change color of its object the light is of.
    change_color: Option<u8>,
    wires: [(EntryName, PassRef); 2],
}

fn pass(fragment: &str, state: PassState) -> PassRef {
    let vertex = if fragment == "fs_map" {
        ShaderStage::wgsl("speartest", SPEARTEST_WGSL, "vs_map")
    } else {
        ShaderStage::wgsl("plain object", PLAIN_WGSL, "vs_object")
    };
    Arc::new(Pass {
        vertex,
        fragment: Some(ShaderStage::wgsl("speartest", SPEARTEST_WGSL, fragment)),
        layout: object_layout().id(),
        interface: None,
        state,
        rows: PassRows { family: ConstantFamily::Plain, object: ObjectRows::None },
    })
}

impl SpeartestPasses {
    /// The materials that draw `material`: one with every pass, or one for each
    /// pass where it blends, for the parts to be sorted with what is around
    /// them. `texture` finds a map's texture.
    pub(crate) fn of(
        material: &SpeartestMaterial,
        plain: PlainMaterial,
        texture: impl Fn(&SpeartestMap) -> Option<MaterialTexture>,
    ) -> Vec<Self> {
        let flag = |on: bool| f32::from(u8::from(on));
        let transparent = material.transparent();
        let maps: Vec<_> = material.passes().into_iter().take(MAPS.len()).map(|(map, second)| {
            let cull = if material.double_sided { CullKey::NONE } else { CullKey::BACK };
            let state = PassState { blend: [blend(map.blend); 4], cull, depth_write: !transparent, ..PassState::opaque() };
            let light = match map.light {
                SpeartestTexelLight::Alone => 0.0,
                SpeartestTexelLight::Multiplied => 1.0,
                SpeartestTexelLight::Added => 2.0,
            };
            let [color, alpha] = map.multiplied.map(|on| flag(on && second.is_some()));
            let place = |map: &SpeartestMap| [map.scale[0], map.scale[1], map.offset[0], map.offset[1]];
            let reflects = |map: &SpeartestMap| flag(map.kind == SpeartestMapType::Reflection);
            let [red, green, blue] = material.self_illumination;
            let rows = [
                place(map),
                second.map_or([1.0, 1.0, 0.0, 0.0], place),
                [red, green, blue, flag(material.unlit)],
                [light, color, alpha, flag(map.blend == SpeartestBlend::OPAQUE)],
                [reflects(map), second.map_or(0.0, reflects), 0.0, 0.0],
            ];
            MapPass { pass: pass("fs_map", state.counting_coverage(false)), textures: [texture(map), second.and_then(&texture)], block: rows }
        }).collect();
        let wires = [(STORED_WIRE, pass("fs_wire", wire_state())), (STORED_DARK_WIRE, pass("fs_dark_wire", wire_state()))];
        let new = |plain, maps| Self { revision: next_revision(), plain, maps, change_color: material.change_color, wires: wires.clone() };
        if !transparent || maps.is_empty() {
            return vec![new(Some(plain), maps)];
        }
        let mut plain = Some(plain);
        maps.into_iter().map(|map| new(plain.take(), vec![map])).collect()
    }

    fn map(&self, entry: EntryName) -> Option<&MapPass> {
        self.maps.get(MAPS.iter().position(|map| *map == entry)?)
    }

    fn wire(&self, entry: EntryName) -> Option<&PassRef> {
        self.plain.as_ref()?;
        self.wires.iter().find(|(name, _)| *name == entry).map(|(_, pass)| pass)
    }
}

impl MaterialPasses for SpeartestPasses {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let own = self.map(entry).map(|map| &map.pass).or_else(|| self.wire(entry));
        own.cloned().or_else(|| self.plain.as_ref()?.pass(entry, vertex))
    }

    fn facts(&self, _: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Object, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false }
    }

    fn culls_by_frame(&self, entry: EntryName) -> bool {
        self.map(entry).is_some_and(|map| map.pass.state.cull != CullKey::NONE)
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(map) = self.map(entry) else {
            if self.wire(entry).is_some() {
                out.storage(0, &bones(draw.world.object_of(draw.instance).and_then(|object| object.pose.as_ref())));
            } else if let Some(plain) = &self.plain {
                plain.bind(entry, draw, out);
            }
            return;
        };
        out.storage(0, &bones(draw.world.object_of(draw.instance).and_then(|object| object.pose.as_ref())));
        for (slot, texture) in (0..).zip(&map.textures) {
            out.texture(slot, texture.as_ref().unwrap_or(&WHITE), TextureKind::D2);
        }
        out.block(BlockLifetime::Material, 80, &mut |bytes| {
            for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(map.block.as_flattened()) {
                *slot = value.to_le_bytes();
            }
        });
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if self.map(entry).is_some() {
            draw_block(draw, -1.0, self.change_color, out);
        } else if self.wire(entry).is_none()
            && let Some(plain) = &self.plain
        {
            plain.bind_draw(entry, draw, out);
        }
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for texture in self.maps.iter().flat_map(|map| &map.textures).flatten() {
            visit(texture, TextureKind::D2);
        }
        if let Some(plain) = &self.plain {
            plain.images(visit);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for (entry, map) in MAPS.iter().zip(&self.maps) {
            visit(*entry, VertexKind::World, &map.pass);
        }
        if let Some(plain) = &self.plain {
            for (entry, pass) in &self.wires {
                visit(*entry, VertexKind::World, pass);
            }
            plain.passes(visit);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::game::game_rules::GameRules;
    use blam_sim::objects::object_placement::ObjectIndex;
    use blam_sim::objects::widgets_halo1::WidgetDefinition;
    use blam_sim::render::render_blend_halo1::FramebufferBlend;
    use blam_sim::tag_files::test_kits::{kit, kit_root};
    use blam_tags::game::GameId;

    use super::*;
    use crate::harness::world_shot::WorldShot;
    use crate::main::load_pool::{Cancel, LoadPool};
    use crate::main::preview_load::{LoadError, LoadOptions, LoadServices, ObjectRequest, PreviewLoad};
    use crate::render::render_layer_filter::Layer;

    #[test]
    fn the_fixed_functions_validate() {
        for text in [SPEARTEST_WGSL, SPRITE_WGSL] {
            let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|error| panic!("{}", error.emit_to_string(text)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .expect("valid WGSL");
        }
    }

    #[test]
    fn the_color_of_a_factor_is_the_other_sides() {
        use wgpu::BlendFactor as F;
        let double_multiply = SpeartestBlend { source: SpeartestBlendFactor::Color, destination: SpeartestBlendFactor::Color };
        let color = blend(double_multiply).state().expect("it blends").color;
        assert_eq!((color.src_factor, color.dst_factor), (F::Dst, F::Src));
        assert_eq!(blend(SpeartestBlend::OPAQUE), BlendKey::NONE);
    }

    /// Every model of the kit that has something to draw does so in both looks,
    /// without an error, and the game's look asks for no shader of a kit.
    #[test]
    fn every_kit_model_draws_in_both_looks() {
        every_tag_draws("models", *b"mode");
    }

    /// So does every object, in the pose it stands in.
    #[test]
    fn every_kit_object_draws_in_both_looks() {
        every_tag_draws("objects", *b"obje");
    }

    fn every_tag_draws(folder: &str, group: [u8; 4]) {
        let Some((root, kit)) = kit_root(GameId::HaloCeSpeartest).zip(kit(GameId::HaloCeSpeartest)) else { return };
        if crate::harness::device::gpu_for("every_tag_draws").is_none() {
            return;
        }
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let (mut drawn, mut empty) = (0, 0);
        for file in std::fs::read_dir(root.join(folder)).expect("the kit's folder") {
            let name = file.expect("a file").file_name().into_string().expect("a name");
            let tag = kit.tags().key((&group, name.as_str())).expect("a key");
            let pictures = [false, true].map(|game_shaders| {
                let services = LoadServices {
                    kit: kit.clone(), shaders: shaders.clone(), sink: None, cancel: Cancel::default(), progress: Arc::default(),
                    pool: LoadPool::single(),
                };
                let options = LoadOptions { game_shaders, ..LoadOptions::default() };
                let request = ObjectRequest { tag: tag.clone(), settings: Default::default(), decorators: Default::default(), options, foreign: None };
                let loaded: Result<_, LoadError> = PreviewLoad::new(services).object(request);
                let loaded = loaded.ok()?;
                let mut shot = WorldShot::of(loaded.world);
                let view = shot.opening_camera().view(GameRules::of(Some(GameId::HaloCeSpeartest)).camera, [160, 120]);
                let input = shot.input(view);
                let picture = shot.draw(&input);
                assert!(picture.stats.errors.is_empty(), "{name}: {:?}", picture.stats.errors);
                Some(picture.ldr)
            });
            match pictures {
                [None, None] => empty += 1,
                [Some(plain), Some(game)] => {
                    // An object without a model draws nothing.
                    if plain.chunks(4).all(|texel| texel == &plain[..4]) {
                        empty += 1;
                        continue;
                    }
                    assert!(plain != game, "{name} looks the same in both");
                    if let Some(folder) = std::env::var_os("SPEARTEST_SHOTS") {
                        let folder = std::path::Path::new(&folder).join(u32::from_be_bytes(group).to_string());
                        std::fs::create_dir_all(&folder).expect("the pictures' folder");
                        std::fs::write(folder.join(format!("{name}.rgba")), [plain, game].concat()).expect("the picture");
                    }
                    drawn += 1;
                }
                _ => panic!("{name} opens in one look only"),
            }
        }
        eprintln!("{drawn} of {folder} drawn, {empty} with nothing to draw");
        assert!(drawn > 0);
        assert_eq!(shaders.stats().asked, 0);
    }

    /// What the pictures of the other test can miss: antennas, which fade out
    /// within five units, and drips, which come and go.
    #[test]
    fn antennas_and_drips_show() {
        let Some(root) = kit_root(GameId::HaloCeSpeartest) else { return };
        if crate::harness::device::gpu_for("antennas_and_drips_show").is_none() {
            return;
        }
        let mut missing = Vec::new();
        // The antennas stand at the edge of what the opening camera shows.
        for (name, nearer) in [("c mechanic", 0.0), ("h warthog pickup", -0.5), ("h tank scorpion", -0.5), ("h tank stealth", -0.5)] {
            // A folder can hold a part of the tags.
            let widget = if name == "c mechanic" { "effects/slime drip" } else { "widgets.antennas" };
            if !root.join("objects").join(name).exists() || !root.join(widget).exists() {
                continue;
            }
            let mut shot = WorldShot::object(GameId::HaloCeSpeartest, (b"obje", name)).expect("the kit's object");
            shot.advance_to(0.4);
            let bounds = shot.preview.world.assets.bounds;
            let mut camera = shot.opening_camera();
            let middle = |min: f32, max: f32| (min + max) * 0.5;
            let moved = |eye: f32, min: f32, max: f32| eye + (middle(min, max) - eye) * nearer;
            let ([x0, y0, z0], [x1, y1, z1]) = (bounds.min, bounds.max);
            camera.position.x = moved(camera.position.x, x0, x1);
            camera.position.y = moved(camera.position.y, y0, y1);
            camera.position.z = moved(camera.position.z, z0, z1);
            let view = camera.view(GameRules::of(Some(GameId::HaloCeSpeartest)).camera, [320, 240]);
            let mut input = shot.input(view);
            let [without, with] = [false, true].map(|shown| {
                input.layers.set(Layer::Particles, shown);
                let picture = shot.draw(&input);
                assert!(picture.stats.errors.is_empty(), "{name}: {:?}", picture.stats.errors);
                picture.ldr
            });
            if let Some(folder) = std::env::var_os("SPEARTEST_SHOTS") {
                std::fs::write(std::path::Path::new(&folder).join(format!("near {name}.rgba")), [without.clone(), with.clone()].concat()).expect("the picture");
            }
            let changed = with.as_chunks::<4>().0.iter().zip(without.as_chunks::<4>().0).filter(|(with, without)| with != without).count();
            eprintln!("{name}: {changed} pixels");
            missing.extend((changed == 0).then_some(name));
        }
        assert!(missing.is_empty(), "nothing shows: {missing:?}");
    }

    /// What the kit's objects carry adds to their pictures and takes nothing
    /// from them. One that the game leaves off adds nothing.
    #[test]
    fn what_objects_carry_adds_to_their_pictures() {
        let Some(root) = kit_root(GameId::HaloCeSpeartest) else { return };
        if crate::harness::device::gpu_for("what_objects_carry_adds_to_their_pictures").is_none() {
            return;
        }
        let layers = [Layer::Flares, Layer::Particles];
        let (mut lit, mut dimmed, mut flags) = ([Vec::new(), Vec::new()], Vec::new(), Vec::new());
        for file in std::fs::read_dir(root.join("objects")).expect("the kit's folder") {
            let name = file.expect("a file").file_name().into_string().expect("a name");
            let Some(mut shot) = WorldShot::object(GameId::HaloCeSpeartest, (b"obje", &name)) else { continue };
            shot.advance_to(1.5);
            // An antenna covers what is behind it, and so does the smoke of a
            // contrail.
            let carried = shot.preview.world.sim.effects.carried();
            let covers = !carried.antennas.is_empty()
                || carried.widgets.iter().any(|widget| {
                    matches!(&*widget.definition, WidgetDefinition::Contrail(contrail) if contrail.look.blend == FramebufferBlend::AlphaBlend)
                });
            // A flag is part of every picture.
            let flag = shot.preview.world.sim.effects.carried().cloths.len();
            let view = shot.opening_camera().view(GameRules::of(Some(GameId::HaloCeSpeartest)).camera, [320, 240]);
            let mut input = shot.input(view);
            let mut picture = |shown: [bool; 2]| {
                for (layer, shown) in layers.into_iter().zip(shown) {
                    input.layers.set(layer, shown);
                }
                let picture = shot.draw(&input);
                assert!(picture.stats.errors.is_empty(), "{name}: {:?}", picture.stats.errors);
                picture.ldr
            };
            let without = picture([false; 2]);
            let mut changed = false;
            for (at, shown) in [[true, false], [false, true]].into_iter().enumerate() {
                let with = picture(shown);
                if with == without {
                    continue;
                }
                changed = true;
                // By more than what rounds.
                let darker = with.iter().zip(&without).position(|(with, without)| with.saturating_add(1) < *without);
                dimmed.extend(darker.filter(|_| !covers).map(|at| format!("{name}: byte {at} went from {} to {}", without[at], with[at])));
                lit[at].push(name.clone());
            }
            flags.extend((flag > 0).then(|| name.clone()));
            if (changed || flag > 0) && let Some(folder) = std::env::var_os("SPEARTEST_SHOTS") {
                let with = picture([true; 2]);
                std::fs::write(std::path::Path::new(&folder).join(format!("{name}.rgba")), [without, with].concat()).expect("the picture");
            }
        }
        eprintln!("with a flag: {flags:?}");
        // A folder can hold a part of the tags.
        let holds = |folder: &str| root.join(folder).exists();
        assert_eq!(flags.is_empty(), !holds("widgets.flags"));
        assert!(dimmed.is_empty(), "light was taken away: {dimmed:#?}");
        for (list, (what, from)) in lit.iter_mut().zip([("flares", "objects.lights"), ("glows and particles", "widgets.glow")]) {
            list.sort();
            eprintln!("{} objects with {what}: {list:?}", list.len());
            assert!(!list.is_empty() || !holds(from), "no {what}");
        }
    }

    /// Draws `shot`, with `around` units on all sides of it, without and with
    /// what objects let go of: how many pixels that changes.
    fn let_go(shot: &mut WorldShot, around: f32, name: &str) -> usize {
        let mut bounds = shot.preview.world.assets.bounds;
        bounds.min = bounds.min.map(|at| at - around);
        bounds.max = bounds.max.map(|at| at + around);
        let rules = GameRules::of(Some(GameId::HaloCeSpeartest)).camera;
        let view = FlyingCamera::framing(&bounds, rules).view(rules, [320, 240]);
        let mut input = shot.input(view);
        let [without, with] = [false, true].map(|shown| {
            input.layers.set(Layer::Particles, shown);
            let picture = shot.draw(&input);
            assert!(picture.stats.errors.is_empty(), "{name}: {:?}", picture.stats.errors);
            picture.ldr
        });
        if let Some(folder) = std::env::var_os("SPEARTEST_SHOTS") {
            std::fs::write(std::path::Path::new(&folder).join(format!("{name}.rgba")), [without.clone(), with.clone()].concat()).expect("the picture");
        }
        let changed = with.as_chunks::<4>().0.iter().zip(without.as_chunks::<4>().0).filter(|(with, without)| with != without).count();
        eprintln!("{name}: {changed} pixels");
        changed
    }

    /// A projectile that flies leaves its ribbon behind, with a bitmap or
    /// without; one that stands leaves none to speak of.
    #[test]
    fn what_flies_leaves_a_contrail() {
        let Some(root) = kit_root(GameId::HaloCeSpeartest) else { return };
        if crate::harness::device::gpu_for("what_flies_leaves_a_contrail").is_none() {
            return;
        }
        for (name, contrail) in [
            ("tank shell", "tank shell contrail"), ("rifle grenade", "grenade contrail"), ("rifle tracer", "rifle tracer contrail"),
            ("fuel rod rocket", "fuel rod rocket contrail"),
        ] {
            // A folder can hold a part of the tags.
            if !root.join("objects").join(name).exists() || !root.join("contrails").join(contrail).exists() {
                continue;
            }
            let [stands, flies] = [0.0, 1.0].map(|speed| {
                let mut shot = WorldShot::object(GameId::HaloCeSpeartest, (b"obje", name)).expect("the kit's object");
                let start = shot.preview.world.objects.row(ObjectIndex(0)).transform;
                // Two units in two thirds of a second, to end where it was
                // opened.
                for step in 0..=40u8 {
                    let mut moved = start;
                    moved[10] -= speed * 2.0 * (1.0 - f32::from(step) / 40.0);
                    Arc::make_mut(&mut shot.preview.world.objects).set_transform(ObjectIndex(0), moved);
                    shot.advance_to(f64::from(step + 1) / 60.0);
                }
                let_go(&mut shot, 1.0, &format!("{name} {speed}"))
            });
            assert!(flies > stands + 50, "{name}: {flies} pixels in flight, {stands} at rest");
        }
    }

    /// The defoliant projector sprays while somebody fires it, which is when
    /// its attachments' magnitude is 1, and nobody does in a preview.
    #[test]
    fn the_defoliant_projector_sprays_when_fired() {
        let Some(root) = kit_root(GameId::HaloCeSpeartest) else { return };
        let there = |path: &str| root.join(path).exists();
        if !there("objects/h defoliant projector") || !there("particle systems/defoliant") || crate::harness::device::gpu_for("the_defoliant_projector_sprays_when_fired").is_none() {
            return;
        }
        let gun = (b"obje", "h defoliant projector");
        let fired = |tags: &blam_sim::tag_files::Tags| {
            let mut object = blam_tags::TagFile::clone(&tags.raw(gun).expect("the object"));
            for at in 0..object.root().field_path("attachments").and_then(|field| field.as_block().map(|block| block.len())).expect("its attachments") {
                let mut root = object.root_mut();
                let mut constant = root.field_path_mut(&format!("attachments[{at}]/constant")).expect("a constant");
                constant.set(blam_tags::TagFieldData::Real(1.0)).expect("a number");
            }
            vec![(tags.key(gun).expect("a key"), object)]
        };
        let [idle, firing] = [WorldShot::object(GameId::HaloCeSpeartest, gun), WorldShot::object_edited(GameId::HaloCeSpeartest, gun, fired)].map(|shot| {
            let mut shot = shot.expect("the kit's object");
            shot.advance_to(3.0);
            shot
        });
        assert_eq!(let_go(&mut { idle }, 5.0, "defoliant idle"), 0);
        // The gun stands on end in its model, so that it sprays up.
        assert!(let_go(&mut { firing }, 5.0, "defoliant firing") > 300);
    }
}
