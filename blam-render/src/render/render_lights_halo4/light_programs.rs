//! The pixel shaders of Halo 4's and Halo 2 Anniversary's screen lights and the
//! material that draws with one of them.
//!
//! There are two shaders, `gobo_specular` (explicit 187) for artistic lights
//! and `pointphysicallycorrect` (204) for physically correct ones. Both have
//! sixteen techniques, `MAKE_SS_LIGHT_TECHNIQUE`: 1 with a gobo, 2 with a
//! shadow, 4 a spot, 8 with a highlight (`0x140C5F260`). Whether a light is a
//! spot goes by its type (`0x140C5EDF0`), not by its cone; a point light takes
//! neither gobo nor shadow (`0x140C5F02D`).

use std::sync::Arc;

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::{BlockLifetime, TextureKind, UniformMember, ValueType};
use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO4_SCREEN_LIGHT, HALO4_SCREEN_LIGHT_PHYSICAL};
use blam_shade::stage::ShaderStage;
use blam_sim::objects::object_lights_halo4::{H4LitLight, SMALLEST};

use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_lights_screen::screen_light_state;
use crate::render::render_stages::TargetRef;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialTexture, Pass, PassRef, Sharing, VertexKind, next_revision,
};
use crate::render_methods::shader_pass::ShaderPass;

/// `RenderSSLightInternal`'s fourteen rows
/// ([`H4LitLight::constants`](blam_sim::objects::object_lights_halo4::H4LitLight::constants)).
pub(super) const LIGHT_ROWS: &str = "ps_screen_space_light_constants";
/// The picture a spot throws.
pub(super) const GOBO: &str = "gobo_samplerTexture";
const DEPTH: &str = "depth_samplerTexture";
const ALBEDO: &str = "albedo_samplerTexture";
const NORMAL: &str = "normal_samplerTexture";
pub(super) const SHADOW_MAP: &str = "ps_shadow_depth_map_texture";
pub(super) const SHADOW_TAPS: &str = "ps_midgraph_poisson_shadow_taps";
pub(super) const SHADOW_INFO: &str = "ps_midgraph_poisson_shadow_info";
pub(super) const TRANSFORM: &str = "lamp_volume_transform";

const WITH_GOBO: u8 = 1;
const WITH_SHADOW: u8 = 2;
const SPOT: u8 = 4;
const WITH_HIGHLIGHT: u8 = 8;

/// Which of the 32 shaders a light is drawn with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LightProgram {
    /// Explicit 204 in place of 187.
    physical: bool,
    technique: u8,
}

impl LightProgram {
    /// A non-specular point light emitted by an effect.
    pub(super) const POINT: Self = Self { physical: false, technique: 0 };

    const ENTRIES: [[EntryName; 16]; 2] = [
        [
            EntryName("lamp_artistic_0"), EntryName("lamp_artistic_1"), EntryName("lamp_artistic_2"), EntryName("lamp_artistic_3"),
            EntryName("lamp_artistic_4"), EntryName("lamp_artistic_5"), EntryName("lamp_artistic_6"), EntryName("lamp_artistic_7"),
            EntryName("lamp_artistic_8"), EntryName("lamp_artistic_9"), EntryName("lamp_artistic_10"), EntryName("lamp_artistic_11"),
            EntryName("lamp_artistic_12"), EntryName("lamp_artistic_13"), EntryName("lamp_artistic_14"), EntryName("lamp_artistic_15"),
        ],
        [
            EntryName("lamp_physical_0"), EntryName("lamp_physical_1"), EntryName("lamp_physical_2"), EntryName("lamp_physical_3"),
            EntryName("lamp_physical_4"), EntryName("lamp_physical_5"), EntryName("lamp_physical_6"), EntryName("lamp_physical_7"),
            EntryName("lamp_physical_8"), EntryName("lamp_physical_9"), EntryName("lamp_physical_10"), EntryName("lamp_physical_11"),
            EntryName("lamp_physical_12"), EntryName("lamp_physical_13"), EntryName("lamp_physical_14"), EntryName("lamp_physical_15"),
        ],
    ];

    pub(super) fn entry(self) -> EntryName {
        Self::ENTRIES[usize::from(self.physical)][usize::from(self.technique)]
    }

    /// `gobo`: its picture was found; `shadow`: it has a map. The physically
    /// correct shader reads no map in any technique, so it never has one.
    pub fn of(lit: &H4LitLight, gobo: bool, shadow: bool) -> Self {
        let bit = |bit: u8, on: bool| if on { bit } else { 0 };
        let technique = bit(WITH_GOBO, lit.spot && gobo)
            | bit(WITH_SHADOW, lit.spot && shadow && !lit.physical)
            | bit(SPOT, lit.spot)
            | bit(WITH_HIGHLIGHT, lit.specular > SMALLEST);
        Self { physical: lit.physical, technique }
    }

    pub fn has_shadow(self) -> bool {
        self.technique & WITH_SHADOW != 0
    }

    /// This program with its map, or without.
    pub fn shadowed(self, shadow: bool) -> Self {
        let bare = self.technique & !WITH_SHADOW;
        let shadow = shadow && self.technique & SPOT != 0 && !self.physical;
        Self { technique: if shadow { bare | WITH_SHADOW } else { bare }, ..self }
    }

    /// The shader and its case.
    pub fn shader(self) -> (EngineShaderId, u16) {
        (if self.physical { HALO4_SCREEN_LIGHT_PHYSICAL } else { HALO4_SCREEN_LIGHT }, u16::from(self.technique))
    }
}

/// All the techniques the game can draw, with a volume vertex stage in place
/// of the triangle provided by the engine shader recipe.
pub(super) fn light_material(cx: &MaterialBuild<'_>, shadows: bool) -> Result<Arc<dyn MaterialPasses>, String> {
    let mut passes = Vec::new();
    for physical in [false, true] {
        for technique in 0..16u8 {
            let program = LightProgram { physical, technique };
            if technique & SPOT == 0 && technique & (WITH_GOBO | WITH_SHADOW) != 0
                || program.has_shadow() && (physical || !shadows)
            {
                continue;
            }
            let point = SamplerState::point_clamp();
            let (shader, case) = program.shader();
            let mut base = ShaderPass::engine(cx, shader, case)?
                .entry(program.entry())
                .layout(position_layout().id())
                .state(screen_light_state(false))
                .texture(DEPTH, MaterialTexture::frame(TargetRef::Depth, point))
                .texture(ALBEDO, MaterialTexture::frame(TargetRef::Frame(TargetId::Albedo), point))
                .texture(NORMAL, MaterialTexture::frame(TargetRef::Frame(TargetId::Normal), point));
            if program.has_shadow() {
                base = base.texture(SHADOW_MAP, MaterialTexture::frame(TargetRef::Frame(TargetId::LightShadowMap), point));
            }
            let base = base.build()?;
            let original = base.pass(program.entry(), VertexKind::World).ok_or("no screen-light pass")?;
            let mut interface = (**base.interface().ok_or("no screen-light interface")?).clone();
            let draw = interface.blocks[BlockLifetime::Draw as usize].get_or_insert_with(Default::default);
            let offset = draw.size.div_ceil(16) * 16;
            draw.members.push(UniformMember {
                name: TRANSFORM.to_owned(),
                ty: ValueType::Vec4,
                offset,
                stride: 16,
                count: 3,
            });
            draw.size = offset + 48;
            let vertex = volume_vertex(offset);
            let pass = Arc::new(Pass {
                vertex,
                fragment: original.fragment.clone(),
                layout: original.layout,
                interface: Some(Arc::new(interface)),
                state: original.state.clone(),
                rows: original.rows,
            });
            passes.push((program.entry(), base, pass, offset + 48));
        }
    }
    let material = Arc::new(LightPass { revision: next_revision(), passes });
    crate::render_methods::material_build::request_ahead(cx.sink, material.as_ref());
    Ok(material)
}

fn volume_vertex(offset: u32) -> Arc<ShaderStage> {
    let padding = if offset == 0 {
        String::new()
    } else {
        format!("prefix: array<vec4<f32>, {}>,", offset / 16)
    };
    ShaderStage::wgsl("halo4 light volume", format!("{DRAW_WGSL}
struct LampVolume {{ {padding} world: array<vec4<f32>, 3>, }}
@group(3) @binding(3) var<uniform> lamp: LampVolume;
@vertex fn vs_lamp(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {{
    let q = vec4<f32>(p, 1.0);
    let world = vec3<f32>(dot(lamp.world[0], q), dot(lamp.world[1], q), dot(lamp.world[2], q));
    let clip = view.view_projection * vec4<f32>(world, 1.0);
    return vec4<f32>(clip.x, -clip.y, max(clip.z, 0.0), clip.w);
}}
"), "vs_lamp")
}

/// A light's pass, held to the pixels the light can reach: another rectangle
/// for every draw.
struct LightPass {
    revision: u64,
    passes: Vec<(EntryName, Arc<ShaderPass>, PassRef, u32)>,
}

impl MaterialPasses for LightPass {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        (vertex == VertexKind::World).then(|| self.passes.iter().find(|p| p.0 == entry).map(|p| p.2.clone())).flatten()
    }

    /// The stage lays other rows and another gobo over every light.
    fn facts(&self, entry: EntryName) -> EntryFacts {
        let _ = entry;
        EntryFacts { sharing: Sharing::Draw, animates: false, variant: Default::default(), copies_frame: None, instanced: false }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if let Some((_, base, _, _)) = self.passes.iter().find(|p| p.0 == entry) {
            base.bind(entry, draw, out);
        }
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if let Some(light) = draw.frame.game.halo4().and_then(|view| view.lights.screen.iter().find(|light| light.instance == draw.instance)) {
            out.scissor(light.bounds.scissor);
        }
        if let Some((_, _, _, size)) = self.passes.iter().find(|p| p.0 == entry) {
            // The stage supplies both the vertex transform and the fragment's
            // per-lamp rows through its overrides.
            out.block(BlockLifetime::Draw, *size, &mut |_| {});
        }
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for (_, base, _, _) in &self.passes {
            base.images(visit);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for (entry, _, pass, _) in &self.passes {
            visit(*entry, VertexKind::World, pass);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(spot: bool, physical: bool, specular: f32) -> H4LitLight {
        H4LitLight {
            physical,
            spot,
            specular,
            diffuse: 1.0,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            start: 0.0,
            end: 5.0,
            outer: 1.0,
            inner: 0.5,
            gobo: None,
        }
    }

    #[test]
    fn the_case_is_the_place_of_the_technique() {
        assert_eq!(LightProgram::of(&lit(true, false, 1.0), true, true).shader(), (HALO4_SCREEN_LIGHT, 15));
        assert_eq!(LightProgram::of(&lit(true, false, 0.0), false, true).shader(), (HALO4_SCREEN_LIGHT, 6));
        assert_eq!(LightProgram::of(&lit(false, false, 1.0), true, true).shader(), (HALO4_SCREEN_LIGHT, 8), "a point has neither gobo nor shadow");
        assert_eq!(LightProgram::of(&lit(true, true, 0.0), true, true).shader(), (HALO4_SCREEN_LIGHT_PHYSICAL, 5), "no technique of 204 reads a map");
    }
}
