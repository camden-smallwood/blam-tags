//! Halo 4's light shadow maps on the wgpu renderer: a shadowed Dynamic
//! `stli` spot drawn by the screen-space pass (stage 13) renders its casters'
//! depth into a map just before it, and its pixel stage (explicit 187 or
//! 204 with the technique's shadow bit, 2) darkens what the map hides (G-H4f).
//!
//! # Which lights (`MidnightLightParfait::RenderSpotlight` M `0x1408DEFC0`)
//!
//! A spot shadows when its datum's +92 is set and its location byte (+20,
//! the light's cluster) is not `0xFF`. `MidnightLightFromDefinition` (M
//! `0x1408DD5A0`) sets +92 from the definition's `Shadows` and the tweak
//! `DebugDynamicLightShadowsEnabled` (M `0x1424A1EF8`, 1); a Point light's
//! `Shadows` is cleared at postprocess (H4-A). Stli lights are taken to sit in
//! a cluster `[inferred: +20 comes from the light object, +80]`. The kit's 50
//! shadowed Dynamic stli lights (every `levels/**` lighting info outside
//! `cinematics`) are all screen-space spots (`Cone` shape, near, far and bias
//! 0; 9 with a gobo); no forward spot and no directional light shadows, so
//! only the screen-space branch is built here ([`H4LightShadow::of`]).
//!
//! # The shadow camera (`sub_1408E0490` M, called by `RenderSpotlight`)
//!
//! From the light's forward `F` and up `U` (`sub_1408DBB80` turned by the two
//! angles `RenderIndex` passes as 0): the view's axes are `X = F × U`,
//! `Y = X × F`, `Z = −F` (normalized; the `shadowProjection->view_to_world`
//! asserts), its origin the light. The projection (row vectors, D3D) is
//! `m00 = k·cot`, `m11 = k·cot / a`, `m20 = 1/res + m00·x'`, `m21 = m11·y' −
//! 1/res`, `m22 = −f/(f − n)`, `m23 = −1`, `m32 = −n·f/(f − n)`, where
//! `cot = 1/tan(outer / 2)` (the render geometry's +12, the datum's +108),
//! `k = √2` for a `Cone Projection Shape` other than `Cone` (datum +84), `a` the
//! geometry's +108 (`sub_140E5D580`: 1, × the gobo image's height / width when
//! the light has a gobo), `x', y'` the geometry's direction in view space
//! (`−x/z`, `−y/z`: 0 for a spot, whose direction is its forward), `f` the
//! light's reach (the geometry's +124: the attenuation end, or for a
//! physically correct light `√(max c / π)`), `n = f / 100` for a shadowed
//! light, then the definition's shadow near / far where they are not 0. The
//! resolution is `get_resoultion_from_quality(2 + (datum +100 > 0))`: datum
//! +100 is the definition's `Dynamic Shadow Quality` in a cinematic only, so
//! [`SHADOW_RESOLUTION`] (512, surface 4 `shadow_1`).
//!
//! # The map (`RenderShadow` M `0x1408DED10` → `RenderLightShadow` M `0x1408DE4E0`)
//!
//! Depth cleared to 1, no colour, z mode 4 (less-equal); objects (pass 4,
//! cull 2, the depth bias `DynamicLightShadowBias` (M `0x1424A2884`, 1e-4)
//! plus the definition's `Shadow Bias Offset`, slope `0x1424A2888` 1.414)
//! unless the definition says `Ignore Dynamic Objects` (`CollectShadowOccluders`
//! M `0x1408DBD80`: flag 8), then the visible structure (`sub_14088D940(4)`:
//! cull off). The prebuilt light-instance mesh (datum +128: `Lbsp` `Dynamic
//! Light Shadow Geometry`) is empty in every kit `Lbsp` (2-h4 §8.3), so that
//! branch is not built. Here the casters are depth-only mirrors of the
//! scene's opaque structure, instance and object parts whose sphere meets the
//! light's frustum `[deviation, named: the light's own visibility collection
//! (c_visibility_collection::compute from its cluster) is the frustum here;
//! alpha-tested casters shadow whole; every caster takes the objects' bias
//! and draws both faces]`. The constant bias is a D3D9-style depth offset,
//! added to the clip z as `b·w` in the generate view ([`H4ShadowFrame::generate_view`]).
//!
//! # The lookup (`RenderSSLightInternal` M `0x1408DE5C0`, `gobo_specular.fx`)
//!
//! `ps_screen_space_light_constants[10..13]` = `(½(F − cot·U), 0)`,
//! `(½(F − cot·L), 0)`, `(F, 0)` with `L = U × F` and the datum's unturned
//! up and plain `cot` (no `k`, no `a`: [`lookup_rows`]); `[13].xy` = the
//! projection's `(m22, m32)`. The pixel stage takes `r = rows · (light →
//! pixel)`, reads the map at `(r.y, r.x) / r.z`, depth `−m22 + m32 / r.z`,
//! through `midgraph_poisson_shadow_8tap`: eight taps, turned per pixel, each
//! `step(depth, map)`. The taps (`sub_14090BE60` M, mode 1: `Src_0` M
//! `0x141B88FE0` and seven more) scaled by `DynamicLightShadowFilterSize`
//! (M `0x1424A1EFC`, 1.5) / the resolution, stored `(s·x, s·y, s·x, −s·y)`
//! ([`poisson_constants`]). Where `k` or `a` is not 1 the map and the lookup
//! disagree in the game too: kept.
//!
//! The map reads the game's depth (0 near, 1 far) in its own target, so its
//! generate pass compares less-equal, unlike the frame's reversed depth.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use blam_sim::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4LightType, draws_forward};
use blam_sim::render::render_lights_halo4::{H4ShadowFrame, lookup_rows};

use crate::render::render_lights_halo4::screen::H4ScreenLight;

use crate::render::render_lights_halo4::screen::LIGHT;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::{DepthConvention, Mat4};
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::render::screen_postprocess_halo2::screen_quad;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_sim::math::bounds::BoundingSphere;
use blam_sim::math::bounds::Plane;
use blam_sim::math::bounds::SphereTest;
use blam_sim::math::bounds::sphere_test;
use crate::render::render_visibility::instance_sphere;
use crate::render::render_mesh::VertexFormat;
use crate::render::render_mesh::VertexLayout;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use blam_sim::math::real_math::cross;
use blam_sim::math::real_math::dot;

/// `get_resoultion_from_quality(2)` (M `0x140EB3390`): every non-cinematic
/// light map.
pub const SHADOW_RESOLUTION: u32 = 512;
/// The map's format.
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// `DynamicLightShadowBias` (M `0x1424A2884`).
pub const SHADOW_BIAS: f32 = 1e-4;
/// The slope bias `RenderShadow` passes beside it (M `0x1424A2888`).
pub const SHADOW_SLOPE_BIAS: f32 = 1.414;
/// `DynamicLightShadowFilterSize` (M `0x1424A1EFC`).
pub const SHADOW_FILTER_SIZE: f32 = 1.5;
/// The eight taps of `sub_14090BE60`'s mode 1 (`Src_0` M `0x141B88FE0`, then
/// `0x141B88F70`, `…FC0`, `…EA0`, `…FF0`, `…F30`, `…EC0`, `…EE0`).
pub const POISSON_TAPS: [[f32; 2]; 8] = [
    [0.108_055_6, -0.712_468_5],
    [-0.438_191_4, -0.127_536_4],
    [0.745_647, -0.540_629],
    [0.204_579, 0.098_870_38],
    [-0.649_062_2, -0.716_312_5],
    [0.108_727_8, 0.795_983],
    [0.876_915_4, 0.297_595_4],
    [-0.788_037, 0.452_374_5],
];
/// `MAX_TAPS` of `shadow_apply_poisson_registers.fxh`.
pub const MAX_TAPS: usize = 12;

/// The mirrors' own bit (the generate stage selects it), with a rig bit so
/// the frame's culling and picking skip them.
pub const LIGHT_SHADOW_SELECT: DrawableTags = DrawableTags::H4_LIGHT_SHADOW_MIRROR;
pub const LIGHT_SHADOW_TAGS: DrawableTags = LIGHT_SHADOW_SELECT.union(DrawableTags::SHADOW_CASTER);
/// The generate pass's entry.
pub const LIGHT_SHADOW_GENERATE: EntryName = EntryName("halo4_light_shadow_generate");
/// What the mirrors copy: the scene's structure, instances and objects.
const CASTS: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT);







/// `ps_midgraph_poisson_shadow_info` and `…_taps` (`sub_14090BE60` M,
/// mode 1): the scale `filter / resolution`, the taps `(s·x, s·y, s·x,
/// −s·y)`, padded to [`MAX_TAPS`]. Info lanes 1–3 are a runtime value, 3.0
/// and a count the 8-tap function does not read: 0, 3, 0.
pub fn poisson_constants(resolution: u32) -> ([f32; 4], Vec<[f32; 4]>) {
    let s = SHADOW_FILTER_SIZE / resolution.max(1) as f32;
    let mut taps: Vec<[f32; 4]> = POISSON_TAPS.iter().map(|[x, y]| [s * x, s * y, s * x, -s * y]).collect();
    taps.resize(MAX_TAPS, [0.0; 4]);
    ([s, 0.0, 3.0, 0.0], taps)
}


/// A screen-space spot's shadow: what its pixel stage reads.
#[derive(Debug, Clone)]
pub struct H4LightShadow {
    pub frame: H4ShadowFrame,
    /// `[10..13]`.
    pub rows: [[f32; 4]; 3],
    /// `[13].xy`.
    pub projection: [f32; 2],
    pub info: [f32; 4],
    pub taps: Vec<[f32; 4]>,
    /// The definition's `Shadow Bias Offset` and `Ignore Dynamic Objects`.
    pub bias: f32,
    pub ignore_objects: bool,
    /// The frame target the map is in (set by [`h4_light_shadows_layer`]).
    pub base: Arc<AtomicU32>,
}

impl H4LightShadow {
    /// The shadow of `light` when it is a shadowed spot the screen-space
    /// pass draws (module doc); else `None`.
    pub fn of(light: &Halo4DynamicLight, gobo_aspect: f32) -> Option<Self> {
        let screen = light.screen_space || !draws_forward(light);
        if light.light_type != Halo4LightType::Spot || !light.definition.shadows || !screen {
            return None;
        }
        let frame = H4ShadowFrame::of(light, gobo_aspect, SHADOW_RESOLUTION)?;
        let (info, taps) = poisson_constants(SHADOW_RESOLUTION);
        Some(Self {
            frame,
            rows: lookup_rows(light),
            projection: frame.light_projection(),
            info,
            taps,
            bias: light.definition.shadow_bias,
            ignore_objects: light.definition.ignore_dynamic_objects,
            base: Arc::new(AtomicU32::new(0)),
        })
    }

    /// The map's frame target.
    pub fn target(&self) -> TargetRef {
        TargetRef::Frame(self.base.load(Ordering::Relaxed))
    }
}

/// The executor's per-draw header and the instance records.
const HEADER_WGSL: &str = "    view_proj: mat4x4<f32>,\n    eye: vec4<f32>,\n    params: vec4<f32>,\n";
const RECORDS_WGSL: &str = r"
struct Record {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    fade: vec4<f32>,
    ids: vec4<u32>,
};
@group(3) @binding(0) var<storage, read> records: array<Record>;

fn place(r: Record, p: vec3<f32>) -> vec3<f32> {
    let q = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(r.row0, q), dot(r.row1, q), dot(r.row2, q));
}
";

/// The depth-only caster stage for a float position at location 0: the
/// game's projection as it is (D3D's clip space is wgpu's: no `y` turn, no
/// depth fix-up).
pub fn generate_source(position: VertexFormat) -> Option<String> {
    let ty = match position {
        VertexFormat::Float32x3 => "vec3<f32>",
        VertexFormat::Float32x4 => "vec4<f32>",
        _ => return None,
    };
    Some(format!(
        "struct Draw {{\n{HEADER_WGSL}}};\n@group(0) @binding(0) var<uniform> draw: Draw;\n{RECORDS_WGSL}\n\
@vertex\nfn vs_light_shadow(@location(0) position: {ty}, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
    return draw.view_proj * vec4<f32>(place(records[i], position.xyz), 1.0);\n}}\n"
    ))
}

/// Depth written and tested less-equal (the game's z mode 4 on a map cleared
/// to 1), both faces, the slope bias; no colour.
pub fn generate_state() -> PassState {
    PassState {
        depth_write: true,
        depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual),
        cull: CullKey::NONE,
        bias: DepthBiasKey::new(0, SHADOW_SLOPE_BIAS),
        ..PassState::default()
    }
}

/// The depth-only material of one vertex layout.
pub struct H4LightShadowGenerate {
    layout: VertexLayoutId,
    vertex: ShaderStage,
}

impl H4LightShadowGenerate {
    /// `None` when the layout's location 0 is no float position.
    pub fn new(layout: &VertexLayout) -> Option<Self> {
        let position = layout.attributes.iter().find(|a| a.location == 0)?;
        let source = generate_source(position.format)?;
        let vertex = ShaderStage { label: "halo4 light shadow generate", source: StageSource::Wgsl(Arc::from(source)), entry: "vs_light_shadow".to_owned() };
        Some(Self { layout: layout.id(), vertex })
    }
}

impl MaterialPasses for H4LightShadowGenerate {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == LIGHT_SHADOW_GENERATE).then(|| PassRef { vertex: self.vertex.id(), fragment: None, layout: self.layout, interface: None, state: generate_state() })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        (id == self.vertex.id()).then(|| self.vertex.clone())
    }
}

/// One shadowed light as the layer keeps it.
#[derive(Debug, Clone)]
pub struct H4ShadowedLight {
    /// Its own screen quad (scene index).
    pub quad: u32,
    /// The generate view (bias in).
    pub view: View,
    /// Its reach from the light, for the camera's test.
    pub sphere: BoundingSphere,
    /// The mirrors it draws (scene indices).
    pub mirrors: Vec<u32>,
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    pub position: [f32; 3],
    #[allow(dead_code)]
    pub forward: [f32; 3],
}

/// The level's shadowed screen-space spots.
#[derive(Debug, Default)]
pub struct H4LightShadows {
    pub lights: Vec<H4ShadowedLight>,
    /// The map's frame target (shared by every light's shadow).
    base: Arc<AtomicU32>,
    /// On by default; off, each generate stage draws no caster (the map stays
    /// cleared to 1, so every pixel is lit): the gates' "without" picture.
    pub casters_shown: Arc<AtomicBool>,
    /// Off by default; on, every shadowed light rebuilds its pixels' world
    /// points from unturned rows (`super::lights`' module doc, H4-LSHAPE):
    /// the valhalla gate's control.
    pub unturned: Arc<AtomicBool>,
}

impl H4LightShadows {
    /// The one map, every light's in turn (`RenderShadow` renders each just
    /// before its light into the same surface).
    pub fn targets() -> Vec<TargetDesc> {
        vec![TargetDesc { name: "halo4 light shadow", format: SHADOW_FORMAT, size: Some([SHADOW_RESOLUTION; 2]) }]
    }

    /// Where [`Self::targets`] start in the frame's.
    pub fn set_base(&self, base: u32) {
        self.base.store(base, Ordering::Relaxed);
    }

    /// The lights `view` sees (their reach meets its frustum), in order.
    pub fn visible(&self, view: &View) -> Vec<&H4ShadowedLight> {
        let frustum = view.frustum();
        self.lights.iter().filter(|l| sphere_test(&frustum, &l.sphere) != SphereTest::Outside).collect()
    }

    /// `view`'s stages: per light its map, then the light reading it.
    pub fn stages(&self, view: &View) -> Vec<StageDesc> {
        let target = TargetRef::Frame(self.base.load(Ordering::Relaxed));
        let shown = self.casters_shown.load(Ordering::Relaxed);
        let mut out = Vec::new();
        for light in self.visible(view) {
            let mirrors = if shown { light.mirrors.iter().map(|&i| (i, 1.0)).collect() } else { Vec::new() };
            out.push(StageDesc {
                name: "halo4 light shadow generate",
                kind: StageKind::Draw,
                targets: TargetSet { color: Vec::new(), depth: Some(target), inputs: Vec::new() },
                clear: Some(ClearValues { color: None, depth: Some(1.0), stencil: None }),
                select: Select { tags: LIGHT_SHADOW_SELECT, pass: PassFilter::Opaque },
                entry: LIGHT_SHADOW_GENERATE,
                order: DrawOrder::StateSorted,
                view: Some(Arc::new(StageView { view: light.view, visible: Some(VisibleSet { instances: mirrors, objects: Vec::new() }), viewport: Some([0, 0, SHADOW_RESOLUTION, SHADOW_RESOLUTION]) })),
                ..StageDesc::default()
            });
            out.push(StageDesc {
                name: "halo4 shadowed light",
                kind: StageKind::Draw,
                targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
                select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
                entry: LIGHT,
                view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: vec![(light.quad, 1.0)], objects: Vec::new() }), viewport: None })),
                ..StageDesc::default()
            });
        }
        out
    }
}

/// Counts of what the layer built.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H4LightShadowsBuilt {
    pub lights: usize,
    pub mirrors: usize,
    /// Casting instances whose layout has no float position.
    pub unmirrored: usize,
    /// Mirrors per light, summed.
    pub drawn: usize,
}

/// Each light of `lights` (each with a shadow) on its own screen quad, and
/// depth mirrors of every opaque structure, instance and object part some
/// light's frustum meets, appended to `scene` (the caller names them).
pub fn h4_light_shadows_layer(scene: &mut Scene, lights: Vec<H4ScreenLight>) -> (H4LightShadows, H4LightShadowsBuilt) {
    let mut built = H4LightShadowsBuilt::default();
    let base = Arc::new(AtomicU32::new(0));
    let mut kept: Vec<(H4LightShadow, H4ScreenLight)> = Vec::new();
    for mut light in lights {
        let Some(shadow) = light.shadow_mut() else { continue };
        shadow.base = base.clone();
        let shadow = shadow.clone();
        kept.push((shadow, light));
    }
    let frusta: Vec<Vec<Plane>> = kept.iter().map(|(shadow, _)| shadow.frame.frustum()).collect();
    // Mirrors of every caster some light reaches: one depth material per
    // layout, one mirror mesh per caster mesh.
    let mut layout_materials: std::collections::HashMap<VertexLayoutId, Option<MaterialId>> = std::collections::HashMap::new();
    let mut mirror_meshes: std::collections::HashMap<u32, MeshId> = std::collections::HashMap::new();
    let mut mirrors: Vec<(u32, BoundingSphere, bool)> = Vec::new();
    let originals = scene.instances.len() as u32;
    for index in 0..originals {
        let instance = &scene.instances[index as usize];
        if !instance.tags.intersects(CASTS) || instance.tags.intersects(DrawableTags::RIG.union(DrawableTags::SKY)) {
            continue;
        }
        let Some(sphere) = instance_sphere(scene, index) else { continue };
        if !frusta.iter().any(|planes| sphere_test(planes, &sphere) != SphereTest::Outside) {
            continue;
        }
        let object = instance.tags.intersects(DrawableTags::OBJECT);
        let original = instance.clone();
        let Some(mesh) = scene.meshes.get(original.mesh.0 as usize) else { continue };
        if !mesh.desc.parts.iter().any(|p| p.kind == PartKind::Opaque) {
            continue;
        }
        let layout = mesh.desc.layout.clone();
        let material = *layout_materials.entry(layout.id()).or_insert_with(|| {
            H4LightShadowGenerate::new(&layout).map(|m| {
                scene.materials.push(MaterialEntry { passes: Arc::new(m) });
                MaterialId(scene.materials.len() as u32 - 1)
            })
        });
        let Some(material) = material else {
            built.unmirrored += 1;
            continue;
        };
        let mirror_mesh = *mirror_meshes.entry(original.mesh.0).or_insert_with(|| {
            let desc = &scene.meshes[original.mesh.0 as usize].desc;
            let copy = MeshDesc {
                layout: desc.layout.clone(),
                vertices: desc.vertices.clone(),
                indices: desc.indices.clone(),
                parts: desc.parts.iter().filter(|p| p.kind == PartKind::Opaque).map(|p| MeshPart { material, sort: None, ..p.clone() }).collect(),
                streams: Vec::new(),
                bounds: desc.bounds,
            };
            scene.meshes.push(MeshEntry { desc: copy });
            MeshId(scene.meshes.len() as u32 - 1)
        });
        mirrors.push((scene.instances.len() as u32, sphere, object));
        scene.instances.push(Instance {
            mesh: mirror_mesh,
            transform: original.transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: original.cluster,
            tags: LIGHT_SHADOW_TAGS,
            pick: original.pick,
        });
    }
    built.mirrors = mirrors.len();
    let mut out = H4LightShadows { lights: Vec::new(), base, casters_shown: Arc::new(AtomicBool::new(true)), unturned: Arc::default() };
    for ((shadow, light), planes) in kept.into_iter().zip(&frusta) {
        let drawn: Vec<u32> = mirrors.iter().filter(|(_, sphere, object)| !(*object && shadow.ignore_objects) && sphere_test(planes, sphere) != SphereTest::Outside).map(|(i, _, _)| *i).collect();
        built.drawn += drawn.len();
        let (position, forward) = (light.light.position, light.light.forward);
        let light = light.with_unturned_switch(out.unturned.clone());
        scene.materials.push(MaterialEntry { passes: Arc::new(light) });
        let material = MaterialId(scene.materials.len() as u32 - 1);
        scene.meshes.push(MeshEntry { desc: screen_quad(&[material]) });
        let quad = scene.instances.len() as u32;
        scene.instances.push(screen_instance(MeshId(scene.meshes.len() as u32 - 1)));
        out.lights.push(H4ShadowedLight {
            quad,
            view: shadow.frame.generate_view(SHADOW_BIAS + shadow.bias),
            sphere: BoundingSphere { center: shadow.frame.eye, radius: shadow.frame.far },
            mirrors: drawn,
            position,
            forward,
        });
    }
    built.lights = out.lights.len();
    (out, built)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::structures::structure_lighting_info_halo4::Halo4LightDefinition;

    fn spot(shadows: bool) -> Halo4DynamicLight {
        Halo4DynamicLight {
            bsp: 0,
            instance: 0,
            position: [10.0, 0.0, 5.0],
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            light_type: Halo4LightType::Spot,
            definition: Halo4LightDefinition { artistic: true, attenuation_start: 1.0, attenuation_end: 20.0, outer_cone: 70.0, inner_cone: 40.0, shadows, screenspace: true, ..Default::default() },
            colour: [1.0, 1.0, 1.0],
            screen_space: true,
        }
    }



    /// Only a shadowed spot the screen-space pass draws has a shadow: not
    /// the unshadowed one (the control), a point, or a forward spot.
    #[test]
    fn only_shadowed_screen_space_spots_shadow() {
        assert!(H4LightShadow::of(&spot(true), 1.0).is_some());
        assert!(H4LightShadow::of(&spot(false), 1.0).is_none());
        let mut point = spot(true);
        point.light_type = Halo4LightType::Point;
        assert!(H4LightShadow::of(&point, 1.0).is_none());
        let mut forward = spot(true);
        (forward.screen_space, forward.definition.screenspace) = (false, false);
        assert!(draws_forward(&forward));
        assert!(H4LightShadow::of(&forward, 1.0).is_none());
        // The technique takes the shadow bit only with its map.
        use blam_sim::objects::object_lights_halo4::shadowed_technique;
        assert_eq!(shadowed_technique(&spot(true), false, true), 2 | 4);
        assert_eq!(shadowed_technique(&spot(true), false, false), 4);
        assert_eq!(shadowed_technique(&spot(false), false, true), 4, "an unshadowed definition has no bit to keep");
    }

    /// The taps: scaled by 1.5 / 512 and laid out so the shader's dots turn
    /// them by the per-pixel angle (`x' = c·x − s·y`, `y' = s·x + c·y`).
    #[test]
    fn poisson_taps_turn_as_the_shader_reads_them() {
        let (info, taps) = poisson_constants(512);
        assert_eq!(taps.len(), MAX_TAPS);
        assert!((info[0] - 1.5 / 512.0).abs() < 1e-9);
        let (c, s) = (0.6f32, 0.8f32);
        for (tap, [x, y]) in taps.iter().zip(POISSON_TAPS) {
            let turned = [c * tap[0] + s * tap[3], s * tap[0] + c * tap[1]];
            let scale = info[0];
            assert!((turned[0] - scale * (c * x - s * y)).abs() < 1e-7 && (turned[1] - scale * (s * x + c * y)).abs() < 1e-7);
        }
        assert!(taps[8..].iter().all(|t| *t == [0.0; 4]));
    }


    /// The layer mirrors a caster in a light's cone and not one above it
    /// (the control), skips objects for a light that ignores them, and puts
    /// each light on its own quad after its map, in the map's target.
    #[test]
    fn the_layer_mirrors_what_the_lights_reach() {
        use crate::render::render_instance::PickId;
        use blam_sim::math::bounds::Aabb;
        use crate::render::render_mesh::VertexAttribute;
        let layout = VertexLayout { stride: 16, attributes: vec![VertexAttribute { location: 0, format: VertexFormat::Float32x4, offset: 0 }] };
        let mut scene = Scene::default();
        let part = MeshPart { index_start: 0, index_count: 3, material: MaterialId(0), kind: PartKind::Opaque, sort: None };
        scene.meshes.push(MeshEntry {
            desc: MeshDesc { layout, vertices: Arc::from(vec![0u8; 48]), indices: Arc::from(vec![0u32, 1, 2]), parts: vec![part], streams: Vec::new(), bounds: Aabb { min: [-0.5; 3], max: [0.5; 3] } },
        });
        let at = |x: f32, y: f32, z: f32| [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, y, z];
        for (transform, tags) in [(at(10.0, 0.0, 0.0), DrawableTags::STRUCTURE), (at(10.0, 0.0, 9.0), DrawableTags::STRUCTURE), (at(10.5, 0.0, 1.0), DrawableTags::OBJECT)] {
            scene.instances.push(Instance { mesh: MeshId(0), transform, lighting: InstanceLighting::None, cubemap: None, fade: FadeRange::default(), cluster: None, tags, pick: PickId::NONE });
        }
        let light = spot(true);
        let mut ignoring = light.clone();
        ignoring.definition.ignore_dynamic_objects = true;
        let screen = |light: &Halo4DynamicLight| H4ScreenLight::for_tests(blam_sim::objects::object_lights_halo4::dynamic_lit_light(light).unwrap()).with_shadow(H4LightShadow::of(light, 1.0));
        let (made, built) = h4_light_shadows_layer(&mut scene, vec![screen(&light), screen(&ignoring)]);
        assert_eq!((built.lights, built.mirrors), (2, 2), "{built:?}");
        assert_eq!(made.lights[0].mirrors.len(), 2, "below the light: the floor and the object");
        assert_eq!(made.lights[1].mirrors.len(), 1, "ignore dynamic objects drops the object");
        assert!(made.lights.iter().all(|l| scene.instances[l.quad as usize].tags.intersects(DrawableTags::SCREEN)));
        made.set_base(7);
        let stages = made.stages(&made.lights[0].view);
        assert_eq!(stages.len(), 4, "both lights seen from the first's own camera");
        for pair in stages.chunks(2) {
            assert_eq!((pair[0].name, pair[1].name), ("halo4 light shadow generate", "halo4 shadowed light"));
            assert_eq!(pair[0].targets.depth, Some(TargetRef::Frame(7)));
        }
        made.casters_shown.store(false, Ordering::Relaxed);
        let bare = made.stages(&made.lights[0].view);
        assert!(bare[0].view.as_ref().and_then(|v| v.visible.as_ref()).is_some_and(|v| v.instances.is_empty()), "casters off: the map stays clear");
    }
}
