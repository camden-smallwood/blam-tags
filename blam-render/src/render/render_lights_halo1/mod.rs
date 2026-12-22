//! Halo CE's dynamic lights in a level: the `light` attachments of placed
//! objects whose tag is `dynamic`, as point lights on objects and as the
//! structure's diffuse light pass (pass 8). Package W10b.
//!
//! The game (MCC `haloce_mcc_tag_test.exe`):
//!
//! - **Where a light is** (`light_new` / `light_reconnect_to_map`, 2-ce §6.3):
//!   at the first slot of its attachment's marker on the object
//!   (`object_get_marker_by_name`, the origin when the name finds none),
//!   pointing along the marker's forward with its up.
//! - **Its value**: the object's output its attachment's `primary scale`
//!   names (1 with none); colour `rgb_colors_interpolate_and_scale` of the
//!   tag's bounds by the attachment's change colour; radius `radius ×
//!   lerp(radius modifier)` (`lights_preprocess_scene` MCC `0x7FB590`).
//! - **Objects** (`find_point_lights_for_object_in_cluster` MCC `0x7F94E0`,
//!   2-ce §2.7): two lights reaching the object's sphere (`d < radius +
//!   object radius`) scored `brightness(colour) × (1 − d²/r²)`, kept in two
//!   slots in the order found (a later light replacing the lowest-scored
//!   slot when it scores higher; no sort), skipping its own under `don't
//!   light own object`; c15–c20 of the model
//!   stages ([`ce_object_point_lights`](blam_sim::objects::lights_halo1::dynamic_light::ce_object_point_lights)).
//! - **Structure** (`lights_render_diffuse` MCC `0x7FC690`): per light the
//!   surfaces in its [sphere](blam_sim::objects::object_attachments_halo1::halo1_light_bounding_sphere) redrawn by
//!   `environment_diffuse_light.vsh` + `fx/env_diffuse_lights.psh`
//!   (`_rasterizer_environment_diffuse_lights_begin` `0x8484C0`, per light
//!   `0x847FA0`, per surface `0x8486F0`): texture 0 the bump map (none
//!   under `bump map is specular mask`), 1 the light's `primary cube map`
//!   (the gel), 2 `rasterizer data.distance attenuation` (border 0), 3
//!   `vector normalization`; c10–c12 the bump scale and the base map's
//!   animation, c13–c17 the light ([`halo1_diffuse_light_constants`], the gel
//!   turned by its yaw, pitch and roll functions); pixel c0 the light's
//!   colour, c1 the shader's `material color`. Blend ONE, ONE on RGB, alpha
//!   test above 0 (in the shader), depth EQUAL, not written, culled CCW.
//!
//! The specular pass (12) uses the same per-window admission. Each pass
//! gathers receivers from the current sphere and the view's surface bits.

pub(crate) mod admission;
pub(crate) use admission::{CeLightAdmission, CeLightSelection, flare_only_radii};
pub mod specular;
pub use specular::*;
pub mod object;

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::objects::lights_halo1::dynamic_light::CeDynamicLight;
use blam_sim::objects::object_attachments_halo1::halo1_diffuse_light_constants;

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
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_sim::bitmaps::bitmap_images::decode_game_image;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::Filter;
use crate::rasterizer::PassState;
use crate::rasterizer::SamplerState;
use crate::rasterizer::ShaderId;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::interface::TextureKind as InterfaceTextureKind;
use blam_tags::bitmap::SamplerKind;

/// The dynamic lights' diffuse pass on structure (pass 8).
pub const LIGHT_DIFFUSE: EntryName = EntryName("ce dynamic light diffuse");
/// The structure triangles a light redraws: drawn only by the light stage.
pub const LIGHT_RECEIVER: DrawableTags = DrawableTags::LIGHT_VOLUME;
/// Their pick kind (as Halo 3's light volumes).
pub const LIGHT_PICK_KIND: u8 = 12;

pub const DIFFUSE_LIGHT_VERTEX: &str = "environment_diffuse_light.vsh";
pub const DIFFUSE_LIGHT_PIXEL: &str = "env_diffuse_lights.psh";
/// `FAKELIGHT_OFFSET`: c13–c17.
const LIGHT_REGISTERS: u32 = 13;

/// `lights_preprocess_scene` (MCC 0x7FB590) does not submit black lights
/// or dynamic lights with no radius.
fn light_is_active(color: [f32; 3], radius: f32) -> bool {
    radius.is_finite() && radius > 0.0 && color != [0.0; 3]
}

/// The diffuse pass's state (`0x8484C0`): ONE, ONE on RGB, depth EQUAL and
/// not written, culled CCW (D3D's winding under the y turn).
pub fn diffuse_light_state() -> PassState {
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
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

/// One light's diffuse pass over one environment's triangles.
pub struct CeLightReceiverMaterial {
    linked: Arc<CeLinkedPass>,
    pass: PassRef,
    textures: Vec<MaterialTexture>,
    block: Vec<u8>,
    animation: [UvAnimation; 2],
    material_color: [f32; 3],
    pub light: Arc<CeDynamicLight>,
}

impl CeLightReceiverMaterial {
    fn new(linked: Arc<CeLinkedPass>, look: &CeEnvironmentLook, light: Arc<CeDynamicLight>, attenuation: Option<&Arc<Image>>) -> Self {
        let border = SamplerState { address: [wgpu::AddressMode::ClampToBorder; 3], filter: Filter::Bilinear, anisotropy: 1, border: Some([0.0; 4]), lod: [None; 2] };
        let units = vec![
            texture_or(look.bump.as_ref(), wrap(Filter::Trilinear, 1), [128, 128, 255, 255]),
            match &light.look.gel {
                Some(gel) => MaterialTexture { sampler: clamp_bilinear(), ..image_texture(gel) },
                None => solid(InterfaceTextureKind::Cube, Some([255; 4])),
            },
            match attenuation {
                Some(image) => MaterialTexture { sampler: border, ..image_texture(image) },
                None => solid(InterfaceTextureKind::D3, Some([0, 0, 0, 255])),
            },
            normalization(),
        ];
        let textures = by_slot(&linked.interface, &units);
        let mut block = vec![0u8; linked.block.size as usize];
        // c10 (`0x8486F0`): the bump scale, then the base rows (offsets per draw).
        put(&mut block, &linked.block, "c", TEXSCALE, &[look.bump_scale, look.bump_scale, 1.0, 1.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 1, &[1.0, 0.0, 0.0, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 2, &[0.0, 1.0, 0.0, 0.0]);
        let pass = PassRef {
            vertex: linked.vertex.id(),
            fragment: Some(linked.pixel.id()),
            layout: structure_layout().id(),
            interface: Some(linked.interface.clone()),
            state: diffuse_light_state(),
        };
        Self { linked, pass, textures, block, animation: look.animation, material_color: look.material_color, light }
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
        // A light with no radius this frame lights nothing: black, which the
        // pass's alpha test drops.
        let color = light.color(time);
        let color = if light_is_active(color, radius) { color } else { [0.0; 3] };
        let constants = halo1_diffuse_light_constants(light.place().position, radius.max(1e-4), &light.gel_basis(time));
        for (k, row) in constants.iter().enumerate() {
            put(&mut bytes, block, "c", LIGHT_REGISTERS + k as u32, row);
        }
        let shader = &self.linked.pixel_shader;
        let [r, g, b] = color;
        let [mr, mg, mb] = self.material_color;
        for (name, value) in [("c0", [r, g, b, 1.0]), ("c1", [mr, mg, mb, 1.0])] {
            if let Some(register) = shader.register(name) {
                put_register(&mut bytes, block, register, value);
            }
        }
        bytes
    }
}

impl MaterialPasses for CeLightReceiverMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == LIGHT_DIFFUSE).then(|| self.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == LIGHT_DIFFUSE { self.textures.clone() } else { Vec::new() }
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        (entry == LIGHT_DIFFUSE).then(|| self.block_at(draw.view, draw.scene.constants.view.time))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.linked.vertex, &self.linked.pixel].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// `globals\globals`' `rasterizer data` texture `name`, decoded as `kind`.
pub fn rasterizer_data_map(reader: &TagLoader, name: &str, kind: SamplerKind) -> Result<Arc<Image>, String> {
    let globals = reader.load("globals\\globals", "globals", *b"matg").map_err(|error| error.to_string())?;
    let data = blam_sim::tag_files::tag_fields::elements(globals.root(), "rasterizer data");
    let first = data.first().ok_or("globals has no rasterizer data")?;
    let path = first.read_tag_ref_path(name).filter(|path| !path.is_empty()).ok_or_else(|| format!("rasterizer data has no {name}"))?;
    decode_game_image(reader, &path, kind, 0).ok_or_else(|| format!("{path} did not decode"))
}

/// The lights' structure receivers, placed.
#[derive(Clone, Default)]
pub struct CeLightReceivers {
    /// The receiver instances, drawn by the light stage.
    pub instances: Vec<u32>,
    /// Per light: its receiver instances.
    pub per_light: Vec<Vec<u32>>,
    /// Per light: the slots to fill with surfaces gathered for the view.
    pub(crate) receiver_meshes: Vec<Option<ReceiverMesh>>,
    pub notes: Vec<String>,
}

impl CeLightReceivers {
    /// Add the receivers of the lights past the first `lights`, placed by
    /// themselves.
    pub(crate) fn append(&mut self, lights: usize, added: Self) {
        self.instances.extend(added.instances);
        self.per_light.resize_with(lights, Vec::new);
        self.per_light.extend(added.per_light);
        self.receiver_meshes.resize_with(lights, || None);
        self.receiver_meshes.extend(added.receiver_meshes);
        self.notes.extend(added.notes);
    }
}

/// Register one receiver material per (light, environment).
pub(crate) fn ce_place_light_receivers(
    builder: &mut CeStructureBuilder,
    part_scene: &mut Scene,
    structure_ids: &HashMap<u32, usize>,
    structure: &[Arc<CeStructureMaterial>],
    geometry: Option<&SurfaceGeometry>,
    lights: &[Arc<CeDynamicLight>],
) -> CeLightReceivers {
    let mut out = CeLightReceivers::default();
    let Some(geometry) = geometry else { return out };
    if !lights.iter().any(|light| light.definition.dynamic) {
        return out;
    }
    let linked = match builder.shaders.pass(DIFFUSE_LIGHT_VERTEX, DIFFUSE_LIGHT_PIXEL) {
        Ok(linked) => linked,
        Err(why) => {
            out.notes.push(format!("dynamic lights: {why}"));
            return out;
        }
    };
    let attenuation = match rasterizer_data_map(&builder.reader, "distance attenuation", SamplerKind::Volume) {
        Ok(image) => Some(image),
        Err(why) => {
            out.notes.push(format!("dynamic lights: {why}"));
            None
        }
    };
    for light in lights {
        if !light.definition.dynamic {
            out.per_light.push(Vec::new());
            out.receiver_meshes.push(None);
            continue;
        }
        let materials: Vec<_> = geometry.opaque_materials().filter_map(|source| {
            let look = &structure.get(*structure_ids.get(&source.0)?)?.look;
            let material = Arc::new(CeLightReceiverMaterial::new(Arc::clone(&linked), look, Arc::clone(light), attenuation.as_ref()));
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

