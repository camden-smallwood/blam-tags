//! Halo CE's dynamic lights' specular pass on structure (pass 12), after
//! the diffuse-texture pass (10) and the decal layers primary and secondary
//! (11), before the reflections (13). Package G-CE.
//!
//! The game (MCC `haloce_mcc_tag_test.exe`, `rasterizer_dx9_environment_specular_light.c`):
//!
//! - **Which lights** (`lights_render_specular` `0x7FC880`): every dynamic
//!   light the scene kept (not black, a radius above 0) whose tag is not
//!   `no specular`, gathering the structure surfaces in its sphere
//!   ([`halo1_light_bounding_sphere`](blam_sim::objects::object_attachments_halo1::halo1_light_bounding_sphere))
//!   at its radius times the [runtime scale](blam_sim::objects::object_attachments_halo1::HALO1_SPECULAR_RADIUS_SCALE)
//!   of 2 (light +36), redrawn through
//!   `sub_894470` (`render_structure_specular_lights`).
//! - **Per light** (`0x84D320`): its form. With no cone (`cos falloff` −1)
//!   or no cube map, the point form: vertex stage
//!   `environment_specular_light.vsh`, c13 = (position, 0.5/(2r)), c14–c17
//!   = (0, 0, 0, 1) ([`halo1_specular_light_constants`]); texture 1 the
//!   `rasterizer data` `distance attenuation` volume, border-addressed
//!   (black border); pixel entry `main_T0_P1`. Otherwise the spot form
//!   (`0x84DB20`): `environment_specular_spot_light.vsh`, c13–c17 the gel
//!   frame and the distance row ([`halo1_specular_spot_light_constants`]);
//!   texture 1 the `primary cube map` (else the secondary), clamped; entry
//!   `main_T0_P0`. The light's brightness is `real_rgb_color_brightness` of
//!   its colour.
//! - **Per surface** (`0x84D510`): skipped unless the environment's specular
//!   `brightness` (+656) and the light's brightness are above 0; effect 41
//!   `env_spec_light_bumped.psh`, or 40 `env_spec_light_flat.psh` under `bump
//!   map is specular mask` (+40 bit 1); texture 0 the `bump map` (+308, wrap),
//!   2 and 3 the `vector normalization` cube; c10 = (bump scale, bump scale,
//!   1, 1), c11 = (1, 0, 0, u), c12 = (0, 1, 0, v) (the base map's animated
//!   offsets); pixel c0 = brightness × specular brightness on every
//!   component, c1 = (`perpendicular color`, 1), c2 = (`parallel color`, 1),
//!   c3 = 4 under specular `overbright` (+636 bit 0), else 2.
//! - **State** (`0x84D940`): blend DESTALPHA, ONE on RGB only (the
//!   diffuse-texture pass left the base map's alpha in the target), alpha
//!   test above 0 (in the shader: `AlphaTest_Greater00`), depth EQUAL and not
//!   written, culled CCW.
//!
//! As in the diffuse pass, each rendered view gathers the receivers using
//! the current sphere and the light's partition (`sub_7F9760`).

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::objects::object_attachments_halo1::{
    halo1_specular_is_point, halo1_specular_light_constants, halo1_specular_spot_light_constants,
};
use blam_tags::math::color_math::rgb_brightness_halo1;

use crate::render::render_lights_halo1::LIGHT_PICK_KIND;
use crate::render::render_lights_halo1::LIGHT_RECEIVER;
use crate::render::render_lights_halo1::rasterizer_data_map;
use super::light_is_active;
use blam_sim::objects::lights_halo1::dynamic_light::CeDynamicLight;
use crate::render_methods::render_method_submit_halo1::materials::clamp_bilinear;
use crate::render_methods::render_method_submit_halo1::materials::image_texture;
use crate::render_methods::render_method_submit_halo1::materials::put;
use crate::render_methods::render_method_submit_halo1::materials::put_register;
use crate::render_methods::render_method_submit_halo1::materials::solid;
use crate::render::render_structure_halo1::receivers::{ReceiverMesh, place};
use crate::render::render_structure_halo1::surfaces::SurfaceGeometry;
use crate::render::render_structure_halo1::CeEnvironmentLook;
use crate::render::render_structure_halo1::CeLinkedPass;
use crate::render::render_structure_halo1::CeStructureBuilder;
use crate::render::render_structure_halo1::CeStructureMaterial;
use crate::render::render_structure_halo1::STRUCTURE_CULL;
use crate::render::render_structure_halo1::TEXSCALE;
use crate::render::render_structure_halo1::UvAnimation;
use crate::render::render_structure_halo1::by_slot;
use crate::render::render_structure_halo1::normalization;
use crate::render::render_structure_halo1::put_component;
use crate::render::render_structure_halo1::put_view;
use crate::render::render_structure_halo1::structure_layout;
use crate::render::render_structure_halo1::texture_or;
use crate::render::render_structure_halo1::wrap;
use blam_sim::bitmaps::bitmap_images::Image;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::Filter;
use crate::rasterizer::PassState;
use crate::rasterizer::SamplerState;
use crate::rasterizer::ShaderId;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::interface::TextureKind as InterfaceTextureKind;
use blam_tags::bitmap::SamplerKind;

/// The dynamic lights' specular pass on structure (pass 12).
pub const LIGHT_SPECULAR: EntryName = EntryName("ce dynamic light specular");

pub const POINT_VERTEX: &str = "environment_specular_light.vsh";
pub const SPOT_VERTEX: &str = "environment_specular_spot_light.vsh";
/// Effect 41 and, under `bump map is specular mask`, 40.
pub const BUMPED_PIXEL: &str = "env_spec_light_bumped.psh";
pub const FLAT_PIXEL: &str = "env_spec_light_flat.psh";
/// The technique-0 passes `rasterizer_dx11_effect_beginpass` takes: 0 for a
/// spot light, 1 for a point light.
pub const SPOT_ENTRY: &str = "main_T0_P0";
pub const POINT_ENTRY: &str = "main_T0_P1";
/// `FAKELIGHT_OFFSET`: c13–c17.
const LIGHT_REGISTERS: u32 = 13;

/// The pass's two stages for a light form and an environment.
pub fn specular_files(spot: bool, mask: bool) -> (&'static str, &'static str, &'static str) {
    let pixel = if mask { FLAT_PIXEL } else { BUMPED_PIXEL };
    if spot { (SPOT_VERTEX, pixel, SPOT_ENTRY) } else { (POINT_VERTEX, pixel, POINT_ENTRY) }
}

/// `c_multiplier` (pixel c3): 4 under the specular `overbright` flag, else 2.
pub fn specular_multiplier(overbright: bool) -> f32 {
    if overbright { 4.0 } else { 2.0 }
}

/// `c_specular_brightness` (pixel c0) for a light of `color` and `radius`
/// this frame on an environment of specular `surface` brightness: 0 for a
/// light the scene drops (black, or no radius), which the pass's alpha test
/// then drops pixel by pixel.
pub fn specular_brightness(color: [f32; 3], radius: f32, surface: f32) -> f32 {
    if light_is_active(color, radius) { rgb_brightness_halo1(color) * surface } else { 0.0 }
}

/// The pass's state (`0x84D940`): DESTALPHA, ONE on RGB, depth EQUAL and not
/// written, culled CCW (D3D's winding under the y turn).
pub fn specular_light_state() -> PassState {
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::DstAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Equal),
        write_mask: [rgb; 4],
        cull: STRUCTURE_CULL,
        ..PassState::opaque()
    }
}

/// One light's specular pass over one environment's triangles.
pub struct CeSpecularReceiverMaterial {
    linked: Arc<CeLinkedPass>,
    pass: PassRef,
    textures: Vec<MaterialTexture>,
    block: Vec<u8>,
    animation: [UvAnimation; 2],
    /// The environment's specular `brightness`.
    surface: f32,
    spot: bool,
    pub light: Arc<CeDynamicLight>,
}

impl CeSpecularReceiverMaterial {
    fn new(linked: Arc<CeLinkedPass>, look: &CeEnvironmentLook, light: Arc<CeDynamicLight>, spot: bool, light_map: Option<&Arc<Image>>) -> Self {
        let specular = &look.specular;
        let light_unit = match (spot, light_map) {
            (true, Some(gel)) => MaterialTexture { sampler: clamp_bilinear(), ..image_texture(gel) },
            (true, None) => solid(InterfaceTextureKind::Cube, Some([255; 4])),
            (false, Some(attenuation)) => {
                let border = SamplerState { address: [wgpu::AddressMode::ClampToBorder; 3], filter: Filter::Bilinear, anisotropy: 1, border: Some([0.0; 4]), lod: [None; 2] };
                MaterialTexture { sampler: border, ..image_texture(attenuation) }
            }
            (false, None) => solid(InterfaceTextureKind::D3, Some([0, 0, 0, 255])),
        };
        let units = vec![
            // A missing bump map reads the default vector map: a flat normal.
            texture_or(specular.map.as_ref(), wrap(Filter::Trilinear, 1), [128, 128, 255, 255]),
            light_unit,
            normalization(),
            normalization(),
        ];
        let textures = by_slot(&linked.interface, &units);
        let mut block = vec![0u8; linked.block.size as usize];
        put(&mut block, &linked.block, "c", TEXSCALE, &[look.bump_scale, look.bump_scale, 1.0, 1.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 1, &[1.0, 0.0, 0.0, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 2, &[0.0, 1.0, 0.0, 0.0]);
        let [pr, pg, pb] = specular.perpendicular;
        let [lr, lg, lb] = specular.parallel;
        let multiplier = specular_multiplier(specular.overbright);
        for (name, value) in [
            ("c_view_perpendicular_color", [pr, pg, pb, 1.0]),
            ("c_view_parallel_color", [lr, lg, lb, 1.0]),
            ("c_multiplier", [multiplier; 4]),
        ] {
            if let Some(register) = linked.pixel_shader.register(name) {
                put_register(&mut block, &linked.block, register, value);
            }
        }
        let pass = PassRef {
            vertex: linked.vertex.id(),
            fragment: Some(linked.pixel.id()),
            layout: structure_layout().id(),
            interface: Some(linked.interface.clone()),
            state: specular_light_state(),
        };
        Self { linked, pass, textures, block, animation: look.animation, surface: specular.brightness, spot, light }
    }

    /// The block one draw writes at scene time `time` for `view`.
    fn block_at(&self, view: &blam_sim::render::render_view::View, time: f32) -> Vec<u8> {
        let mut bytes = self.block.clone();
        let block = &self.linked.block;
        put_view(&mut bytes, block, view);
        let [u, v] = self.animation.map(|a| a.offset(time));
        put_component(&mut bytes, block, TEXSCALE + 1, 3, u);
        put_component(&mut bytes, block, TEXSCALE + 2, 3, v);
        let light = &self.light;
        let radius = light.radius(time);
        let level = specular_brightness(light.color(time), radius, self.surface);
        let radius = radius.max(1e-4);
        let place = light.place();
        let constants = if self.spot {
            halo1_specular_spot_light_constants(place.position, place.forward, place.up, radius)
        } else {
            halo1_specular_light_constants(place.position, radius)
        };
        for (k, row) in constants.iter().enumerate() {
            put(&mut bytes, block, "c", LIGHT_REGISTERS + k as u32, row);
        }
        if let Some(register) = self.linked.pixel_shader.register("c_specular_brightness") {
            put_register(&mut bytes, block, register, [level; 4]);
        }
        bytes
    }
}

impl MaterialPasses for CeSpecularReceiverMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == LIGHT_SPECULAR).then(|| self.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == LIGHT_SPECULAR { self.textures.clone() } else { Vec::new() }
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        (entry == LIGHT_SPECULAR).then(|| self.block_at(draw.view, draw.scene.constants.view.time))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.linked.vertex, &self.linked.pixel].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// The lights' specular receivers, placed.
#[derive(Clone, Default)]
pub struct CeSpecularReceivers {
    /// The receiver instances, drawn by the specular stage.
    pub instances: Vec<u32>,
    /// Per light: its receiver instances.
    pub per_light: Vec<Vec<u32>>,
    /// Per light: the slots to fill with surfaces gathered for the view.
    pub(crate) receiver_meshes: Vec<Option<ReceiverMesh>>,
    /// Lights in the spot form.
    pub spots: usize,
    pub notes: Vec<String>,
}

impl CeSpecularReceivers {
    /// Add the receivers of the lights past the first `lights`, placed by
    /// themselves.
    pub(crate) fn append(&mut self, lights: usize, added: Self) {
        self.instances.extend(added.instances);
        self.per_light.resize_with(lights, Vec::new);
        self.per_light.extend(added.per_light);
        self.receiver_meshes.resize_with(lights, || None);
        self.receiver_meshes.extend(added.receiver_meshes);
        self.spots += added.spots;
        self.notes.extend(added.notes);
    }
}

/// Register receiver materials for specular lights and environments.
pub(crate) fn ce_place_specular_receivers(
    builder: &mut CeStructureBuilder,
    part_scene: &mut Scene,
    structure_ids: &HashMap<u32, usize>,
    structure: &[Arc<CeStructureMaterial>],
    geometry: Option<&SurfaceGeometry>,
    lights: &[Arc<CeDynamicLight>],
) -> CeSpecularReceivers {
    let mut out = CeSpecularReceivers::default();
    let Some(geometry) = geometry else { return out };
    if lights.is_empty() {
        return out;
    }
    let mut attenuation: Option<Option<Arc<Image>>> = None;
    for light in lights {
        if !light.definition.dynamic || light.definition.no_specular {
            out.per_light.push(Vec::new());
            out.receiver_meshes.push(None);
            continue;
        }
        let spot = !halo1_specular_is_point(&light.definition);
        let light_map = if spot {
            let secondary = light.definition.secondary_cube_map.as_ref().filter(|r| !r.path.is_empty()).map(|r| r.path.clone());
            light.look.gel.clone().or_else(|| secondary.and_then(|path| builder.image(&path, SamplerKind::Cube, 0)))
        } else {
            attenuation
                .get_or_insert_with(|| match rasterizer_data_map(&builder.reader, "distance attenuation", SamplerKind::Volume) {
                    Ok(image) => Some(image),
                    Err(why) => {
                        out.notes.push(format!("specular lights: {why}"));
                        None
                    }
                })
                .clone()
        };
        out.spots += usize::from(spot);
        let materials: Vec<_> = geometry.opaque_materials().filter_map(|source| {
            let look = &structure.get(*structure_ids.get(&source.0)?)?.look;
            // `0x84D510`: an environment with no specular brightness draws nothing.
            if look.specular.brightness <= 0.0 {
                return None;
            }
            let (vertex, pixel, entry) = specular_files(spot, look.specular.mask);
            let linked = match builder.shaders.pass_entry(vertex, pixel, entry) {
                Ok(linked) => linked,
                Err(why) => {
                    let note = format!("specular lights: {why}");
                    if !out.notes.contains(&note) {
                        out.notes.push(note);
                    }
                    return None;
                }
            };
            let material = Arc::new(CeSpecularReceiverMaterial::new(linked, look, Arc::clone(light), spot, light_map.as_ref()));
            let id = MaterialId(part_scene.materials.len() as u32);
            part_scene.materials.push(MaterialEntry { passes: material });
            Some((source, id))
        }).collect();
        let receiver = place(part_scene, geometry, materials, LIGHT_RECEIVER, LIGHT_PICK_KIND);
        if let Some(mesh) = &receiver {
            out.instances.push(mesh.instance);
        }
        out.per_light.push(receiver.iter().map(|mesh| mesh.instance).collect());
        out.receiver_meshes.push(receiver);
    }
    out
}

