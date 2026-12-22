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

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use blam_sim::objects::object_edits::ObjectEdits;
use blam_sim::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4LightType, draws_forward};
use blam_sim::render::render_lights_halo4::{H4ShadowFrame, lookup_rows};

use crate::render::render_lights_halo4::H4LightListing;
use crate::render::render_lights_halo4::screen::H4ScreenLight;
use crate::render::render::frame_caches_off;

use crate::render::render_lights_halo4::screen::LIGHT;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::View;
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::render::screen_postprocess_halo2::screen_quad;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::Plane;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use crate::render::render_picking::Picked;
use crate::render::render_visibility::instance_sphere;
use crate::render::render_visibility_publish::ObjectStandIns;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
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
use crate::render::render_lightmap_shadows_halo4::part_casts;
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
    cached_pass: Option<PassRef>,
}

impl H4LightShadowGenerate {
    /// `None` when the layout's location 0 is no float position.
    pub fn new(layout: &VertexLayout) -> Option<Self> {
        let position = layout.attributes.iter().find(|a| a.location == 0)?;
        let source = generate_source(position.format)?;
        let vertex = ShaderStage { label: "halo4 light shadow generate", source: StageSource::Wgsl(Arc::from(source)), entry: "vs_light_shadow".to_owned() };
        let mut generate = Self { layout: layout.id(), vertex, cached_pass: None };
        if !frame_caches_off("campaign_h4_lights") {
            generate.cached_pass = Some(generate.make_pass());
        }
        Some(generate)
    }

    fn cached_pass(&self) -> Option<&PassRef> {
        self.cached_pass.as_ref().filter(|_| !frame_caches_off("campaign_h4_lights"))
    }

    fn make_pass(&self) -> PassRef {
        PassRef {
            vertex: self.vertex.id(),
            fragment: None,
            layout: self.layout,
            interface: None,
            state: generate_state(),
        }
    }
}

impl MaterialPasses for H4LightShadowGenerate {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == LIGHT_SHADOW_GENERATE).then(|| self.cached_pass().cloned().unwrap_or_else(|| self.make_pass()))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        let vertex = self.cached_pass().map_or_else(|| self.vertex.id(), |pass| pass.vertex);
        (id == vertex).then(|| self.vertex.clone())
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
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// What reaches into its map, and whether objects stay out of it.
    frustum: Vec<Plane>,
    ignore_objects: bool,
    /// Its place in the clusters' lists ([`H4ScreenLight::listing`]).
    listing: H4LightListing,
}

/// The level's shadowed screen-space spots.
#[derive(Debug, Clone, Default)]
pub struct H4LightShadows {
    pub lights: Vec<H4ShadowedLight>,
    /// Each light's view and mirror list as built by the layer.
    generate_views: Vec<Arc<StageView>>,
    /// Each object's mirror by that object: a hidden one leaves every map.
    pub stand_ins: ObjectStandIns,
    /// The map's frame target (shared by every light's shadow).
    base: Arc<AtomicU32>,
    /// On by default; off, each generate stage draws no caster (the map stays
    /// cleared to 1, so every pixel is lit): the gates' "without" picture.
    pub casters_shown: Arc<AtomicBool>,
    /// Off by default; on, every shadowed light rebuilds its pixels' world
    /// points from unturned rows (`super::lights`' module doc, H4-LSHAPE):
    /// the valhalla gate's control.
    pub unturned: Arc<AtomicBool>,
    /// The mirrors' meshes, for an edit to add to.
    meshes: MirrorMeshes,
}

impl H4LightShadows {
    /// These shadows after an edit of the level's objects, already in
    /// `scene`: an edited object is in the maps of the lights that reach it
    /// now. The lights are the level's own and stay.
    pub fn edited(&self, scene: &mut Scene, edits: &ObjectEdits) -> Self {
        let mut out = self.clone();
        for light in &mut out.lights {
            self.stand_ins.drop_edited(edits, &mut light.mirrors);
        }
        for index in 0..scene.instances.len() as u32 {
            let instance = &scene.instances[index as usize];
            if !instance.tags.intersects(CASTS) || instance.tags.intersects(DrawableTags::RIG.union(DrawableTags::SKY)) {
                continue;
            }
            if !matches!(instance.pick.decode(), Picked::Object(object) if edits.of(Some(object)).is_some()) {
                continue;
            }
            let original = instance.clone();
            let Some(sphere) = instance_sphere(scene, index) else { continue };
            let reached = |light: &H4ShadowedLight| !light.ignore_objects && sphere_test(&light.frustum, &sphere) != SphereTest::Outside;
            if !out.lights.iter().any(reached) || !casting_mesh(scene, original.mesh) {
                continue;
            }
            let Some(mesh) = out.meshes.mirror(scene, original.mesh) else { continue };
            let mirror = scene.instances.len() as u32;
            for light in out.lights.iter_mut().filter(|light| reached(light)) {
                light.mirrors.push(mirror);
            }
            out.stand_ins.stand_in(mirror, original.pick);
            scene.instances.push(mirror_instance(&original, mesh));
        }
        if !out.generate_views.is_empty() {
            out.generate_views = out.lights.iter().map(H4ShadowedLight::every_mirror).collect();
        }
        out
    }

    /// The one map, every light's in turn (`RenderShadow` renders each just
    /// before its light into the same surface).
    pub fn targets() -> Vec<TargetDesc> {
        vec![TargetDesc { name: "halo4 light shadow", format: SHADOW_FORMAT, size: Some([SHADOW_RESOLUTION; 2]) }]
    }

    /// Where [`Self::targets`] start in the frame's.
    pub fn set_base(&self, base: u32) {
        self.base.store(base, Ordering::Relaxed);
    }

    /// The lights `view` sees (`H4ShadowedLight::seen`), in order.
    pub fn visible(&self, view: &View) -> Vec<&H4ShadowedLight> {
        let frustum = view.frustum();
        self.lights.iter().filter(|light| light.seen(&frustum)).collect()
    }

    /// `view`'s stages: per light its map, then the light reading it.
    pub fn stages(&self, view: &View) -> Vec<StageDesc> {
        let target = TargetRef::Frame(self.base.load(Ordering::Relaxed));
        let shown = self.casters_shown.load(Ordering::Relaxed);
        // The prepared lists hold every mirror.
        let cached = !frame_caches_off("campaign_h4_lights") && !self.stand_ins.hides_any();
        let frustum = view.frustum();
        let mut out = Vec::new();
        for (index, light) in self.lights.iter().enumerate() {
            if !light.seen(&frustum) {
                continue;
            }
            let prepared = if cached && shown {
                self.generate_views.get(index).filter(|prepared| {
                    // `lights` is also used by diagnostics and can be edited.
                    // Reuse only when the original list and camera still match.
                    super::same_view(&prepared.view, &light.view)
                        && prepared.visible.as_ref().is_some_and(|v| v.instances.iter().map(|&(i, _)| i).eq(light.mirrors.iter().copied()))
                }).cloned()
            } else {
                None
            };
            let mirrors = || if shown { self.stand_ins.shown(&light.mirrors) } else { Vec::new() };
            out.push(generate_stage(target, prepared.unwrap_or_else(|| light.generate_stage_view(mirrors()))));
            out.push(shadowed_light_stage(*view, vec![(light.quad, 1.0)]));
        }
        out
    }

    /// Preload the light-specific materials and caster layouts without the
    /// main camera's frustum test. All lights share the same depth target
    /// and caster pipeline states, so visit each caster mirror once.
    pub(crate) fn preload_stages(&self, view: &View) -> Vec<StageDesc> {
        if self.lights.is_empty() {
            return Vec::new();
        }
        let mut seen = std::collections::HashSet::new();
        let mirrors = self.lights.iter().flat_map(|light| &light.mirrors)
            .filter(|&&id| seen.insert(id)).map(|&id| (id, 1.0)).collect();
        let target = TargetRef::Frame(self.base.load(Ordering::Relaxed));
        let casters = Arc::new(StageView {
            view: *view,
            visible: Some(VisibleSet { instances: mirrors, objects: Vec::new() }),
            viewport: Some([0, 0, SHADOW_RESOLUTION, SHADOW_RESOLUTION]),
        });
        let quads = self.lights.iter().map(|light| (light.quad, 1.0)).collect();
        vec![generate_stage(target, casters), shadowed_light_stage(*view, quads)]
    }
}

fn generate_stage(target: TargetRef, view: Arc<StageView>) -> StageDesc {
    StageDesc {
        name: "halo4 light shadow generate",
        kind: StageKind::Draw,
        targets: TargetSet { color: Vec::new(), depth: Some(target), inputs: Vec::new() },
        clear: Some(ClearValues { color: None, depth: Some(1.0), stencil: None }),
        select: Select { tags: LIGHT_SHADOW_SELECT, pass: PassFilter::Opaque },
        entry: LIGHT_SHADOW_GENERATE,
        order: DrawOrder::StateSorted,
        view: Some(view),
        ..StageDesc::default()
    }
}

fn shadowed_light_stage(view: View, instances: Vec<(u32, f32)>) -> StageDesc {
    StageDesc {
        name: "halo4 shadowed light",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
        select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
        entry: LIGHT,
        view: Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances, objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

impl H4ShadowedLight {
    /// Whether the view of `frustum` draws it: its reach meets the frustum,
    /// and the view collects it.
    fn seen(&self, frustum: &[Plane]) -> bool {
        sphere_test(frustum, &self.sphere) != SphereTest::Outside && self.listing.draws()
    }

    /// Its map drawn from every mirror of its list.
    fn every_mirror(&self) -> Arc<StageView> {
        self.generate_stage_view(self.mirrors.iter().map(|&mirror| (mirror, 1.0)).collect())
    }

    /// Its map drawn from `instances` of its mirrors.
    fn generate_stage_view(&self, instances: Vec<(u32, f32)>) -> Arc<StageView> {
        Arc::new(StageView {
            view: self.view,
            visible: Some(VisibleSet { instances, objects: Vec::new() }),
            viewport: Some([0, 0, SHADOW_RESOLUTION, SHADOW_RESOLUTION]),
        })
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

/// The mirrors' meshes: one depth material per vertex layout, one mesh per
/// caster mesh.
#[derive(Debug, Clone, Default)]
struct MirrorMeshes {
    /// `None` for a layout with no float position.
    by_layout: HashMap<VertexLayoutId, Option<MaterialId>>,
    by_mesh: HashMap<MeshId, MeshId>,
}

impl MirrorMeshes {
    /// `mesh`'s casting parts on the depth material, added to `scene` the
    /// first time; `None` where its layout has no float position.
    fn mirror(&mut self, scene: &mut Scene, mesh: MeshId) -> Option<MeshId> {
        if let Some(&mirror) = self.by_mesh.get(&mesh) {
            return Some(mirror);
        }
        let desc = &scene.meshes.get(mesh.0 as usize)?.desc;
        let material = (*self.by_layout.entry(desc.layout.id()).or_insert_with(|| {
            H4LightShadowGenerate::new(&desc.layout).map(|m| {
                scene.materials.push(MaterialEntry { passes: Arc::new(m) });
                MaterialId(scene.materials.len() as u32 - 1)
            })
        }))?;
        let copy = MeshDesc {
            layout: desc.layout.clone(),
            vertices: desc.vertices.clone(),
            indices: desc.indices.clone(),
            parts: desc.parts.iter().filter(|p| part_casts(&scene.materials, p)).map(|p| MeshPart { material, sort: None, ..p.clone() }).collect(),
            streams: Vec::new(),
            bounds: desc.bounds,
        };
        scene.meshes.push(MeshEntry { desc: copy });
        let mirror = MeshId(scene.meshes.len() as u32 - 1);
        self.by_mesh.insert(mesh, mirror);
        Some(mirror)
    }
}

/// Whether any part of `mesh` casts.
fn casting_mesh(scene: &Scene, mesh: MeshId) -> bool {
    scene.meshes.get(mesh.0 as usize).is_some_and(|mesh| mesh.desc.parts.iter().any(|p| part_casts(&scene.materials, p)))
}

/// `original`'s mirror, drawing `mesh`.
fn mirror_instance(original: &Instance, mesh: MeshId) -> Instance {
    Instance {
        mesh,
        transform: original.transform,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: original.cluster,
        tags: LIGHT_SHADOW_TAGS,
        pick: original.pick,
    }
}

/// Each light of `lights` (each with a shadow) on its own screen quad, and
/// depth mirrors of every opaque structure, instance and object part some
/// light's frustum meets, appended to `scene` (the caller names them).
pub fn h4_light_shadows_layer(scene: &mut Scene, lights: Vec<H4ScreenLight>) -> (H4LightShadows, H4LightShadowsBuilt) {
    let mut built = H4LightShadowsBuilt::default();
    let cached = !frame_caches_off("campaign_h4_lights");
    let base = Arc::new(AtomicU32::new(0));
    let mut kept = Vec::new();
    for mut light in lights {
        let Some(shadow) = light.shadow_mut() else { continue };
        shadow.base = base.clone();
        kept.push((shadow.frame, shadow.bias, shadow.ignore_objects, light));
    }
    let frusta: Vec<Vec<Plane>> = kept.iter().map(|(frame, _, _, _)| frame.frustum()).collect();
    let mut per_light = vec![Vec::new(); if cached { kept.len() } else { 0 }];
    // Mirrors of every caster some light reaches: one depth material per
    // layout, one mirror mesh per caster mesh.
    let mut meshes = MirrorMeshes::default();
    let mut mirrors: Vec<(u32, BoundingSphere, bool)> = Vec::new();
    let mut stand_ins = ObjectStandIns::default();
    let originals = if cached && kept.is_empty() { 0 } else { scene.instances.len() as u32 };
    for index in 0..originals {
        let instance = &scene.instances[index as usize];
        if !instance.tags.intersects(CASTS) || instance.tags.intersects(DrawableTags::RIG.union(DrawableTags::SKY)) {
            continue;
        }
        let Some(sphere) = instance_sphere(scene, index) else { continue };
        let Some(first) = frusta.iter().position(|planes| sphere_test(planes, &sphere) != SphereTest::Outside) else { continue };
        let object = instance.tags.intersects(DrawableTags::OBJECT);
        let original = instance.clone();
        if !casting_mesh(scene, original.mesh) {
            continue;
        }
        let Some(mirror_mesh) = meshes.mirror(scene, original.mesh) else {
            built.unmirrored += 1;
            continue;
        };
        let mirror = scene.instances.len() as u32;
        if cached {
            // Earlier frusta already rejected the sphere. The first hit
            // admits the mirror even if that light ignores dynamic objects.
            for (index, ((drawn, planes), (_, _, ignore_objects, _))) in per_light.iter_mut().zip(&frusta).zip(&kept).enumerate().skip(first) {
                if !(object && *ignore_objects) && (index == first || sphere_test(planes, &sphere) != SphereTest::Outside) {
                    drawn.push(mirror);
                }
            }
        } else {
            mirrors.push((mirror, sphere, object));
        }
        built.mirrors += 1;
        stand_ins.stand_in(mirror, original.pick);
        scene.instances.push(mirror_instance(&original, mirror_mesh));
    }
    let mut out = H4LightShadows { lights: Vec::new(), generate_views: Vec::new(), stand_ins, base, casters_shown: Arc::new(AtomicBool::new(true)), unturned: Arc::default(), meshes };
    for (index, (frame, bias, ignore_objects, light)) in kept.into_iter().enumerate() {
        let drawn = if cached {
            std::mem::take(&mut per_light[index])
        } else {
            mirrors.iter().filter(|(_, sphere, object)| !(*object && ignore_objects) && sphere_test(&frusta[index], sphere) != SphereTest::Outside).map(|(i, _, _)| *i).collect()
        };
        built.drawn += drawn.len();
        let (position, forward, listing) = (light.light.position, light.light.forward, light.listing().clone());
        let light = light.with_unturned_switch(out.unturned.clone());
        scene.materials.push(MaterialEntry { passes: Arc::new(light) });
        let material = MaterialId(scene.materials.len() as u32 - 1);
        scene.meshes.push(MeshEntry { desc: screen_quad(&[material]) });
        let quad = scene.instances.len() as u32;
        scene.instances.push(screen_instance(MeshId(scene.meshes.len() as u32 - 1)));
        let shadowed = H4ShadowedLight {
            quad,
            view: frame.generate_view(SHADOW_BIAS + bias),
            sphere: BoundingSphere { center: frame.eye, radius: frame.far },
            mirrors: drawn,
            position,
            forward,
            frustum: frusta[index].clone(),
            ignore_objects,
            listing,
        };
        if cached {
            out.generate_views.push(shadowed.every_mirror());
        }
        out.lights.push(shadowed);
    }
    built.lights = out.lights.len();
    (out, built)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::render_instance::PickId;
    use crate::render::render_visibility_publish::HidingProbe;
    use blam_sim::structures::structure_lighting_info_halo4::Halo4LightDefinition;
    use blam_sim::visibility::hidden_objects::HiddenObjects;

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


    fn at(x: f32, y: f32, z: f32) -> [f32; 12] {
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, y, z]
    }

    /// A unit mesh standing at each place.
    fn scene_of(instances: &[([f32; 12], DrawableTags, PickId)]) -> Scene {
        use crate::render::render_mesh::PartKind;
        use blam_tags::math::real_math::Aabb;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
        let layout = VertexLayout { stride: 16, attributes: vec![VertexAttribute { location: 0, format: VertexFormat::Float32x4, offset: 0 }] };
        let mut scene = Scene::default();
        let part = MeshPart { index_start: 0, index_count: 3, material: MaterialId(0), kind: PartKind::Opaque, sort: None };
        scene.meshes.push(MeshEntry {
            desc: MeshDesc { layout, vertices: Arc::from(vec![0u8; 48]), indices: Arc::from(vec![0u32, 1, 2]), parts: vec![part], streams: Vec::new(), bounds: Aabb { min: [-0.5; 3], max: [0.5; 3] } },
        });
        for &(transform, tags, pick) in instances {
            scene.instances.push(Instance { mesh: MeshId(0), transform, lighting: InstanceLighting::None, cubemap: None, fade: FadeRange::default(), cluster: None, tags, pick });
        }
        scene
    }

    fn screen(light: &Halo4DynamicLight) -> H4ScreenLight {
        H4ScreenLight::for_tests(blam_sim::objects::object_lights_halo4::dynamic_lit_light(light).unwrap()).with_shadow(H4LightShadow::of(light, 1.0))
    }

    /// Objects 0 and 1 below one shadowed spot: its map's casters.
    pub(crate) fn hiding_probe(hidden: &HiddenObjects) -> HidingProbe {
        let mut scene = scene_of(&[0, 1].map(|object| (at(10.0 + object as f32, 0.0, 1.0), DrawableTags::OBJECT, PickId::object(object))));
        let (mut made, _) = h4_light_shadows_layer(&mut scene, vec![screen(&spot(true))]);
        made.stand_ins.follow(hidden);
        HidingProbe::new("shadow maps of lights", move |_| {
            let stages = made.stages(&made.lights[0].view);
            let map = stages[0].view.as_ref().and_then(|view| view.visible.as_ref()).expect("the light's map");
            map.instances.iter().filter_map(|&(mirror, _)| match scene.instances[mirror as usize].pick.decode() {
                Picked::Object(object) => Some(object),
                _ => None,
            }).collect()
        })
    }

    /// Of two spots in the view, one the walk does not collect draws neither
    /// its map nor itself. Control: both do with every cluster shown.
    #[test]
    fn a_spot_the_view_does_not_collect_draws_no_map() {
        let mut scene = scene_of(&[(at(10.0, 0.0, 0.0), DrawableTags::STRUCTURE, PickId::NONE)]);
        let lists = crate::render::render_lights_halo4::lists_for_tests(2);
        let lights = [0, 1].map(|index| screen(&spot(true)).listed(None, H4LightListing::new(&lists, index)));
        let (made, _) = h4_light_shadows_layer(&mut scene, lights.into());
        let view = made.lights[0].view;
        let quads = || made.visible(&view).iter().map(|light| light.quad).collect::<Vec<_>>();
        assert_eq!((quads().len(), made.stages(&view).len()), (2, 4));
        lists.collect(Some(&[(0, 1)]), &|_, _| true);
        assert_eq!((quads(), made.stages(&view).len()), (vec![made.lights[1].quad], 2));
        lists.collect(None, &|_, _| true);
        assert_eq!(made.stages(&view).len(), 4, "every cluster shown");
    }

    /// The layer mirrors a caster in a light's cone and not one above it
    /// (the control), skips objects for a light that ignores them, and puts
    /// each light on its own quad after its map, in the map's target.
    #[test]
    fn the_layer_mirrors_what_the_lights_reach() {
        let mut scene = scene_of(&[
            (at(10.0, 0.0, 0.0), DrawableTags::STRUCTURE, PickId::NONE),
            (at(10.0, 0.0, 9.0), DrawableTags::STRUCTURE, PickId::NONE),
            (at(10.5, 0.0, 1.0), DrawableTags::OBJECT, PickId::object(4)),
        ]);
        let light = spot(true);
        let mut ignoring = light.clone();
        ignoring.definition.ignore_dynamic_objects = true;
        let (mut made, built) = h4_light_shadows_layer(&mut scene, vec![screen(&light), screen(&ignoring)]);
        let hidden = HiddenObjects::default();
        made.stand_ins.follow(&hidden);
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
        let drawn = |stage: &StageDesc| stage.view.as_ref().and_then(|v| v.visible.as_ref()).map_or(0, |v| v.instances.len());
        assert_eq!(drawn(&stages[0]), 2);
        hidden.set(std::collections::HashSet::from([4]));
        let without = made.stages(&made.lights[0].view);
        assert_eq!((drawn(&without[0]), drawn(&without[2])), (1, 1), "the hidden object leaves the map, the floor stays");
        hidden.set(std::collections::HashSet::new());
        made.casters_shown.store(false, Ordering::Relaxed);
        let bare = made.stages(&made.lights[0].view);
        assert!(bare[0].view.as_ref().and_then(|v| v.visible.as_ref()).is_some_and(|v| v.instances.is_empty()), "casters off: the map stays clear");
        let preload = made.preload_stages(&View::default());
        assert_eq!(preload[0].targets.depth, Some(TargetRef::Frame(7)));
        let instances = |stage: &StageDesc| stage.view.as_ref().unwrap().visible.as_ref().unwrap()
            .instances.iter().map(|&(id, _)| id).collect::<Vec<_>>();
        assert_eq!(instances(&preload[0]), made.lights[0].mirrors, "shared mirrors are requested once");
        assert_eq!(instances(&preload[1]), vec![made.lights[0].quad, made.lights[1].quad]);
        assert!(!made.casters_shown.load(Ordering::Relaxed), "the private plan leaves the live toggle alone");

        // An edit moves the object out of the lights' reach, the next brings
        // it back, a third takes it away; the floor stays in the map.
        use crate::render::render::scene_at;
        use blam_sim::objects::object_edits::{ObjectEdit, ObjectMove};
        let edits = |edit| {
            let mut edits = ObjectEdits::default();
            edits.insert(4, edit);
            edits
        };
        let mut away = scene_at(&scene, 0.0);
        away.instances[2].transform = at(100.0, 0.0, 1.0);
        let left = made.edited(&mut away, &edits(ObjectEdit::Moved(ObjectMove(at(89.5, 0.0, 0.0)))));
        assert_eq!(left.lights[0].mirrors, made.lights[0].mirrors[..1].to_vec(), "out of reach");
        let mut back = scene_at(&away, 0.0);
        back.instances[2].transform = at(9.5, 0.0, 1.0);
        let returned = left.edited(&mut back, &edits(ObjectEdit::Moved(ObjectMove(at(-90.5, 0.0, 0.0)))));
        assert_eq!((returned.lights[0].mirrors.len(), returned.lights[1].mirrors.len()), (2, 1), "back in the light that takes objects");
        let mirror = &back.instances[returned.lights[0].mirrors[1] as usize];
        assert_eq!((mirror.transform, mirror.pick), (at(9.5, 0.0, 1.0), PickId::object(4)));
        back.instances[2].tags = DrawableTags(0);
        assert_eq!(returned.edited(&mut back, &edits(ObjectEdit::Gone)).lights[0].mirrors.len(), 1, "gone");
        assert_eq!(made.lights[0].mirrors.len(), 2, "the loaded lists stay");
    }
}
