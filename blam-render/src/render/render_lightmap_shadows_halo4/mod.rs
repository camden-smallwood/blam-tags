//! Halo 4's object (lightmap) shadows into the screen shadow mask (stage 9,
//! [`crate::render::views::render_player_view_halo4::H4Slot::ShadowMask`], after the mask's clear to
//! (0, 1, 1, 1)), on the wgpu renderer (W1c).
//!
//! # Who casts (`c_lightmap_shadows_view::render_third_person_shadows` X `0x83A98D18`)
//!
//! Every visible root object hierarchy whose shadow alpha (the visibility's
//! byte) is above 0 and whose definition's shadow type
//! (`RenderObjectGetShadowTypeFromObjectDefinition` X `0x83ABF928`) has a
//! lightmap shadow ([`halo4_shadow_type`](blam_sim::render::render_objects_static_lighting_halo4::halo4_shadow_type), the GL preview's `shadow_type`): by
//! default bipeds and vehicles (type 2) and weapons and crates (type 4, the
//! blob shadow, which skips the normal test); `always` / `blur` everything
//! but equipment and sound scenery. Halo 3's rule casts no crate, so the
//! kit's 5,087 placed crates are Halo 4's alone. The loop has no hard cap;
//! here a view takes its [`MAX_CASTERS`] nearest whose box it sees
//! `[deviation, named: a preview budget]`. The shadow alpha is taken as 1
//! `[deviation: the visibility's LOD byte is not modelled]`. The knockout
//! (`submit_visibility_and_render`'s fifth argument) is the sample's sun
//! visibility / 0.95, at most 1, in a BSP with a sun, else 0 ([`knockout`]).
//!
//! # The direction (`s_lightmap_sample::calculate_shadow_direction` X `0x83AE5680`)
//!
//! The sample's analytic light: the sun's direction (it comes from), or the
//! normalized vector from the sample to a point light; up where that points
//! down; times the light colour's brightness (`0.299 r + 0.587 g + 0.114
//! b`, Ares `real_rgb_color_brightness`); the vMF's lobe direction
//! (`s_dual_vmf_basis::GetLobeDirection` X `0x8299BF20`: both lobes, each
//! times its colour's brightness, `lobe_direction`) moved toward it by the
//! analytic visibility (`[1].w`), normalized and negated: the way from the
//! light to the object ([`shadow_direction`]).
//! With no sample, the default lighting's lobe gives straight down (the GL
//! preview's `H4ShadowCamera::DOWN`).
//!
//! # The passes
//!
//! Per caster, in order (the targets are reused caster after caster):
//! 1. **Generate** (`render_shadow_generate` X `0x83A99FA0`): the caster
//!    family's depth from the light into a [`SHADOW_SIDE`]² map. MCC
//!    renders each caster with its material's own `shadow_generate`
//!    (`render_shadow_generate` M 0x140896780: pass 3, entry 13): a part
//!    whose shader alpha-tests it (`REQUIRE_Z_PASS_PIXEL_SHADER`) casts
//!    through that pass on its own mesh
//!    ([`crate::render_methods::render_method_submit_halo4::H4Material::with_shadow_generate`]), the rest
//!    through Halo 3's depth-only mirror material (`games::halo3::shadows`),
//!    which draws the depth their depth-only technique would (a turning
//!    gear's posed each draw, `PosedShadowGenerate`). The camera is
//!    the sphere's width across, from the light plane at the sphere's near
//!    side to the game's reach past the centre ([`shadow_reach`]: 3 radii,
//!    a biped's from its height along the light, `object_shadow_visible` X
//!    `0x83A98470`); the apply box is the game's, from the centre to that
//!    reach ([`caster_view`]). (The GL preview's box stopped 1.2 diameters
//!    from the light plane, 1.4 radii past the centre: a slanting light's
//!    shadow fell past it, and what fell inside sat where the falloff had
//!    all but faded it.) One map side for every caster
//!    (`CalculateShadowMode` X `0x83A99550`, mode 8 at resolution 1: 264
//!    texels, the GL preview's) `[deviation: compute_object_shadow_
//!    resolution's per-caster size is not modelled]`.
//! 2. **Variance** (explicit 85 `shadow_generate_variance`): the
//!    horizontal blur's five depths and their squares, weighted (1, 4, 6,
//!    4, 1) / 16, then the vertical's four filtered reads at −1.5, −0.5,
//!    0.5, 1.5 texels weighted (2, 6, 6, 2) / 16 (the GL preview's
//!    `shadow_horizontal.frag` / `shadow_vertical.frag`), into
//!    [`VARIANCE_FORMAT`] (MCC's `shadow_variance` is R16G16_UNORM: half
//!    floats here).
//! 3. **Apply** (`render_shadow_apply` X `0x83A9ACE8`, explicit 84, or 87
//!    for the blob): over the caster's box, each scene pixel inside it
//!    darkened by the variance test (`ComputeVarianceAttenuation`,
//!    [`VSM`], the falloff [`FADE`]); the result `(darken, knockout +
//!    darken, darken)` kept as the least of G and B in the mask (the GL
//!    preview's `shadow_apply.frag`, min-blended).

use crate::render::render_lightmap_shadows::wgsl_stage;
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render::frame_caches_off;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use blam_sim::objects::object_edits::ObjectEdits;
use blam_sim::objects::object_placement::{LevelObjects, ObjectType};
use blam_sim::render::render_objects_static_lighting_halo4::{Halo4ObjectLight, ShadowType, halo4_shadow_type};
use blam_sim::render::render_lightmap_shadows_halo4::{FADE, SHADOW_SIDE, VSM, caster_view, knockout, shadow_direction, shadow_reach};
use blam_tags::math::real_math::unit_above;

use crate::render_methods::render_method_submit::NORMAL_TARGET;
use crate::render::views::render_player_view_halo4::SHADOW_MASK_TARGET;
use crate::render_methods::render_method_submit_halo4::normal_axis;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::{MAT4_IDENTITY, Mat4};
use crate::render_methods::render_method_submit::camera_matrices;
use crate::render::render_objects::Halo3LevelObjects;
use crate::render::render_objects::DeviceAnimations;
use crate::render::render_lightmap_shadows::CasterMaterials;
use crate::render::render_lightmap_shadows::SHADOW_GENERATE;
use crate::render::render_lightmap_shadows::SHADOW_MAP_FORMAT;
use crate::render::render_lightmap_shadows::box_transform;
use crate::render::render_lightmap_shadows::follow_moving;
use crate::render::render_lightmap_shadows::invert4;
use blam_sim::render::render_lightmap_shadows::ShadowBox;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use crate::render::render_picking::Picked;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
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
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_visibility_publish::ObjectStandIns;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;


pub mod self_shadow;
pub use self_shadow::{H4SelfShadow, H4SelfShadowApply, H4SelfShadowGenerate, SELF_SHADOW_APPLY, SELF_SHADOW_APPLY_TAGS, SELF_SHADOW_GENERATE, SELF_SHADOW_MASK_FORMAT, SELF_SHADOW_MIRROR, SELF_SHADOW_VARIANCE_FORMAT, SHADOWED_LIGHTMAP_SCALE, generate_source, generate_state, generate_view, self_shadow_targets};

/// Casters a view draws, nearest first (module doc: a preview budget).
pub const MAX_CASTERS: usize = 32;
/// The blurred moments' format.
pub const VARIANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// The mirrors' own bit (the generate stage selects it), and the apply
/// boxes' (the apply stage selects it); each with a rig bit so the frame's
/// culling and picking skip them.
pub const MIRROR_SELECT: DrawableTags = DrawableTags::H4_SHADOW_MIRROR;
pub const VOLUME_SELECT: DrawableTags = DrawableTags::H4_SHADOW_BOX;
pub const MIRROR_TAGS: DrawableTags = MIRROR_SELECT.union(DrawableTags::SHADOW_CASTER);
pub const VOLUME_TAGS: DrawableTags = VOLUME_SELECT.union(DrawableTags::SHADOW_VOLUME);
/// The apply boxes' pick kind (four bits, 1..=15: the old 16 wrapped to 0,
/// `Picked::Nothing`).
pub const SHADOW_PICK_KIND: u8 = 11;
const _: () = assert!(SHADOW_PICK_KIND != 0 && SHADOW_PICK_KIND < 16);
/// The apply's entry.
pub const H4_SHADOW_APPLY: EntryName = EntryName("halo4_shadow_apply");

/// Where a probing apply ([`H4ObjectShadows::set_probe`]) writes (0, 0, 0,
/// 0), the mask's darkest, in place of its darkening: on every fragment
/// its box rasterizes, past the depth test (`depth > 0`), past the light
/// camera's x and y (the box's sides), past its z range (the box's ends),
/// or past the darkness cut (`darkness > 0.001`). `Off` draws as the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[cfg(any(test, feature = "test-support"))]
pub enum ShadowApplyProbe {
    Off = 0,
    Rasterized = 1,
    PastDepth = 2,
    PastSides = 3,
    PastEnds = 4,
    PastDarkness = 5,
}

#[cfg(any(test, feature = "test-support"))]
impl ShadowApplyProbe {
    /// Every checkpoint, in fragment order.
    #[cfg(any(test, feature = "test-support"))]
    pub const CHECKPOINTS: [Self; 5] = [Self::Rasterized, Self::PastDepth, Self::PastSides, Self::PastEnds, Self::PastDarkness];
}

/// One caster.
#[derive(Debug, Clone)]
pub struct H4Caster {
    /// Its index in [`Halo3LevelObjects::objects`](blam_sim::objects::object_placement::LevelObjects::objects).
    pub object: u32,
    pub blob: bool,
    pub direction: [f32; 3],
    pub knockout: f32,
    pub sphere: BoundingSphere,
    pub view: View,
    pub bounds: ShadowBox,
    /// Its family's mirrors (scene indices).
    pub mirrors: Vec<u32>,
    /// Its apply box (scene index).
    pub volume: u32,
}

/// The level's object shadows, made per view.
#[derive(Debug, Clone, Default)]
pub struct H4ObjectShadows {
    pub casters: Vec<H4Caster>,
    /// The first of the three frame targets ([`Self::targets`]), set when
    /// the frame lays them out; the apply materials read it too.
    base: Arc<AtomicU32>,
    /// The blur shaders (register through `FrameDesc::shaders`).
    shaders: Vec<ShaderStage>,
    /// The applies' diagnostic probe ([`Self::set_probe`]).
    #[cfg_attr(not(any(test, feature = "test-support")), allow(dead_code, reason = "set only through the test-support probe; each apply material reads its own clone"))]
    probe: Arc<AtomicU32>,
    /// The level's hidden objects: they cast nothing.
    hidden: HiddenObjects,
    /// Each mirror by the family member it stands for.
    stand_ins: ObjectStandIns,
}

impl H4ObjectShadows {
    /// The three targets, in order: the depth map, the horizontal blur, the
    /// vertical blur.
    pub fn targets() -> Vec<TargetDesc> {
        let map = Some([SHADOW_SIDE; 2]);
        vec![
            TargetDesc { name: "halo4 object shadow", format: SHADOW_MAP_FORMAT, size: map },
            TargetDesc { name: "halo4 shadow variance across", format: VARIANCE_FORMAT, size: map },
            TargetDesc { name: "halo4 shadow variance", format: VARIANCE_FORMAT, size: map },
        ]
    }

    /// Where [`Self::targets`] start in the frame's.
    pub fn set_base(&self, base: u32) {
        self.base.store(base, Ordering::Relaxed);
    }

    pub fn target(&self, k: u32) -> TargetRef {
        TargetRef::Frame(self.base.load(Ordering::Relaxed) + k)
    }

    pub fn shaders(&self) -> Vec<ShaderStage> {
        self.shaders.clone()
    }

    /// A diagnostic for gates (0, the default, draws as the game): every
    /// apply writes (0, 0, 0, 0) instead of its darkening at a checkpoint of
    /// the fragment stage, so a gate counting the pixels each changes finds
    /// the step that drops them. See [`ShadowApplyProbe`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_probe(&self, probe: ShadowApplyProbe) {
        self.probe.store(probe as u32, Ordering::Relaxed);
    }

    /// These shadows after an edit of the level's objects, already in
    /// `objects` and `scene`: each edited caster's box goes round its family
    /// where that is now, and an object that is gone casts nothing. The
    /// mirrors move with their objects' own instances (they carry their
    /// picks). The light keeps its direction: no edit samples a Halo 4
    /// object's lighting again.
    pub fn edited(&self, scene: &mut Scene, edits: &ObjectEdits, objects: &LevelObjects) -> Self {
        let mut out = self.clone();
        out.casters.retain(|caster| !edits.gone(Some(caster.object)));
        let source: Arc<str> = Arc::from(apply_source());
        for root in objects.edited_roots(edits) {
            let Some(caster) = out.casters.iter_mut().find(|caster| caster.object == root) else { continue };
            let family = (0..objects.objects.len()).filter(|&i| objects.objects[i].root == root && !edits.gone(Some(i as u32)));
            caster.sphere = family_sphere(objects, root as usize, family);
            let BoundingSphere { center, radius } = caster.sphere;
            let reach = shadow_reach(objects.objects[root as usize].kind == ObjectType::Biped, caster.direction, radius);
            (caster.view, caster.bounds) = caster_view(caster.direction, center, radius, reach);
            let apply = H4ShadowApplyMaterial::new(caster, &source, &self.base, &self.probe);
            scene.set_volume(caster.volume, box_transform(&caster.bounds), MaterialEntry { passes: Arc::new(apply) });
        }
        out
    }

    /// The casters `view` draws: those shown whose box it sees, nearest
    /// first, at most [`MAX_CASTERS`].
    pub fn visible(&self, view: &View) -> Vec<&H4Caster> {
        let frustum = view.frustum();
        let hidden = self.hidden.current();
        let mut seen: Vec<_> = self
            .casters
            .iter()
            .enumerate()
            .filter(|(_, c)| !hidden.contains(&c.object))
            .filter(|(_, c)| {
                let b = &c.bounds;
                let radius = (b.extents[0] * b.extents[0] + b.extents[1] * b.extents[1] + b.extents[2] * b.extents[2]).sqrt();
                sphere_test(&frustum, &BoundingSphere { center: b.center, radius }) != SphereTest::Outside
            })
            .map(|(index, c)| ((0..3).map(|k| (c.sphere.center[k] - view.position[k]).powi(2)).sum::<f32>(), index, c))
            .collect();
        if frame_caches_off("campaign_h4_lights") {
            seen.sort_by(|a, b| a.0.total_cmp(&b.0));
        } else {
            // The original stable sort uses input order on equal distances.
            let compare = |a: &(f32, usize, &H4Caster), b: &(f32, usize, &H4Caster)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1));
            if seen.len() > MAX_CASTERS {
                seen.select_nth_unstable_by(MAX_CASTERS, compare);
                seen.truncate(MAX_CASTERS);
            }
            seen.sort_unstable_by(compare);
        }
        seen.into_iter().take(MAX_CASTERS).map(|(_, _, c)| c).collect()
    }

    /// `view`'s stages: per caster its generate, its two blurs, its apply.
    pub fn stages(&self, view: &View) -> Vec<StageDesc> {
        let (Some(across), Some(down)) = (self.shaders.first(), self.shaders.get(1)) else { return Vec::new() };
        let visible = self.visible(view);
        let cached = !frame_caches_off("campaign_h4_lights");
        let mut out = if cached { Vec::with_capacity(visible.len() * 4) } else { Vec::new() };
        let blur_ids = std::cell::OnceCell::new();
        for caster in visible {
            let mirrors = self.stand_ins.shown(&caster.mirrors);
            if mirrors.is_empty() {
                continue;
            }
            out.push(StageDesc {
                name: "halo4 shadow generate",
                kind: StageKind::Draw,
                targets: TargetSet { color: Vec::new(), depth: Some(self.target(0)), inputs: Vec::new() },
                clear: Some(ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: None }),
                select: Select { tags: MIRROR_SELECT, pass: PassFilter::Opaque },
                entry: SHADOW_GENERATE,
                view: Some(Arc::new(StageView { view: caster.view, visible: Some(VisibleSet { instances: mirrors, objects: Vec::new() }), viewport: Some([0, 0, SHADOW_SIDE, SHADOW_SIDE]) })),
                ..StageDesc::default()
            });
            let [across_id, down_id] = if cached {
                *blur_ids.get_or_init(|| [across.id(), down.id()])
            } else {
                [across.id(), down.id()]
            };
            for (name, shader, from, to) in [("halo4 shadow variance across", across_id, 0, 1), ("halo4 shadow variance down", down_id, 1, 2)] {
                out.push(StageDesc {
                    name,
                    kind: StageKind::FullScreen(shader),
                    targets: TargetSet { color: vec![self.target(to)], depth: None, inputs: vec![self.target(from)] },
                    select: Select { tags: DrawableTags(0), pass: PassFilter::All },
                    ..StageDesc::default()
                });
            }
            out.push(StageDesc {
                name: "halo4 shadow apply",
                kind: StageKind::Draw,
                targets: TargetSet { color: vec![SHADOW_MASK_TARGET], depth: None, inputs: Vec::new() },
                select: Select { tags: VOLUME_SELECT, pass: PassFilter::All },
                entry: H4_SHADOW_APPLY,
                view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: vec![(caster.volume, 1.0)], objects: Vec::new() }), viewport: None })),
                ..StageDesc::default()
            });
        }
        out
    }
}

/// The executor's per-draw header and the instance records (as
/// `games::halo3::shadows` declares them).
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

fn to_clip(c: vec4<f32>) -> vec4<f32> {
    var o = c;
    if (draw.params.x > 0.5) {
        o.z = (o.z + o.w) * 0.5;
    }
    o.y = -o.y;
    return o;
}

fn world_at(frag: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = vec2<f32>(frag.x / draw.params.y * 2.0 - 1.0, frag.y / draw.params.z * 2.0 - 1.0);
    var z = d;
    if (draw.params.x > 0.5) {
        z = d * 2.0 - 1.0;
    }
    let h = draw.inverse_view_proj * vec4<f32>(ndc, z, 1.0);
    return h.xyz / h.w;
}
";

/// The horizontal blur (explicit 85's first pass): from the depth map, the
/// light-plane distance `t = 1 − depth` and its square.
pub fn across_source() -> String {
    format!(
        r"@group(0) @binding(0) var depth_map: texture_2d<f32>;

fn t_at(p: vec2<i32>) -> f32 {{
    let side = {side};
    return 1.0 - textureLoad(depth_map, clamp(p, vec2<i32>(0), vec2<i32>(side - 1)), 0).r;
}}

@fragment
fn fs_across(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let at = vec2<i32>(frag.xy);
    var w = array<f32, 5>(1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0);
    var z = 0.0;
    var z2 = 0.0;
    for (var k = 0; k < 5; k++) {{
        let t = t_at(at + vec2<i32>(k - 2, 0));
        z += t * w[k];
        z2 += t * t * w[k];
    }}
    return vec4<f32>(z, z2, 0.0, 0.0);
}}
",
        side = SHADOW_SIDE as i32
    )
}

/// The vertical blur: four bilinear reads at −1.5, −0.5, 0.5, 1.5 texels,
/// each the mean of the two rows it falls between.
pub fn down_source() -> String {
    down_source_for(frame_caches_off("campaign_shadow_taps"))
}

fn down_source_for(control: bool) -> String {
    let (row, taps) = if control {
        (
            r"fn row(p: vec2<i32>) -> vec2<f32> {
    return textureLoad(across, clamp(p, vec2<i32>(0), vec2<i32>(last)), 0).xy;
}",
            r"    let t0 = 0.5 * (row(at + vec2<i32>(0, -2)) + row(at + vec2<i32>(0, -1)));
    let t1 = 0.5 * (row(at + vec2<i32>(0, -1)) + row(at));
    let t2 = 0.5 * (row(at) + row(at + vec2<i32>(0, 1)));
    let t3 = 0.5 * (row(at + vec2<i32>(0, 1)) + row(at + vec2<i32>(0, 2)));",
        )
    } else {
        (
            r"fn row(x: i32, y: i32) -> vec2<f32> {
    return textureLoad(across, vec2<i32>(x, clamp(y, 0, last)), 0).xy;
}",
            r"    // Adjacent bilinear pairs share a row.
    let x = clamp(at.x, 0, last);
    let r0 = row(x, at.y - 2);
    let r1 = row(x, at.y - 1);
    let r2 = row(x, at.y);
    let r3 = row(x, at.y + 1);
    let r4 = row(x, at.y + 2);
    let t0 = 0.5 * (r0 + r1);
    let t1 = 0.5 * (r1 + r2);
    let t2 = 0.5 * (r2 + r3);
    let t3 = 0.5 * (r3 + r4);",
        )
    };
    format!(
        r"@group(0) @binding(0) var across: texture_2d<f32>;
const last = {last}i;

{row}

@fragment
fn fs_down(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let at = vec2<i32>(frag.xy);
{taps}
    let m = (2.0 * t0 + 6.0 * t1 + 6.0 * t2 + 2.0 * t3) / 16.0;
    return vec4<f32>(m, 0.0, 0.0);
}}
",
        last = SHADOW_SIDE - 1
    )
}

/// The apply (module doc).
pub fn apply_source() -> String {
    format!(
        r"struct Draw {{
{HEADER_WGSL}    inverse_view_proj: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    // xyz: the light's way back in the normal buffer's space; w: knockout.
    shadow_dir: vec4<f32>,
    // x: the normal test; y: the shadow alpha; zw: the fade.
    settings: vec4<f32>,
    vsm: vec4<f32>,
    // x: the diagnostic probe ([`ShadowApplyProbe`]); 0 draws as the game.
    probe: vec4<f32>,
}};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var zbuffer: texture_2d<f32>;
@group(1) @binding(2) var normal_buffer: texture_2d<f32>;
@group(1) @binding(4) var variance: texture_2d<f32>;
{RECORDS_WGSL}
@vertex
fn vs_apply(@location(0) position: vec3<f32>, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {{
    return to_clip(draw.view_proj * vec4<f32>(place(records[i], position), 1.0));
}}

fn moments_at(p: vec2<f32>) -> vec2<f32> {{
    let side = {side};
    let q = p - vec2<f32>(0.5);
    let b = floor(q);
    let f = q - b;
    let lo = clamp(vec2<i32>(b), vec2<i32>(0), vec2<i32>(side - 1));
    let hi = clamp(vec2<i32>(b) + vec2<i32>(1), vec2<i32>(0), vec2<i32>(side - 1));
    let a = textureLoad(variance, vec2<i32>(lo.x, lo.y), 0).xy;
    let c = textureLoad(variance, vec2<i32>(hi.x, lo.y), 0).xy;
    let d = textureLoad(variance, vec2<i32>(lo.x, hi.y), 0).xy;
    let e = textureLoad(variance, vec2<i32>(hi.x, hi.y), 0).xy;
    return mix(mix(a, c, f.x), mix(d, e, f.x), f.y);
}}

@fragment
fn fs_apply(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let probe = i32(draw.probe.x + 0.5);
    if (probe == 1) {{
        return vec4<f32>(0.0);
    }}
    let pix = vec2<i32>(frag.xy);
    let depth = textureLoad(zbuffer, pix, 0).r;
    if (depth <= 0.0) {{
        discard;
    }}
    if (probe == 2) {{
        return vec4<f32>(0.0);
    }}
    let w = world_at(frag.xy, depth);
    let s = draw.shadow_view_proj * vec4<f32>(w, 1.0);
    let c = s.xyz / s.w;
    if (probe == 3 && abs(c.x) <= 1.0 && abs(c.y) <= 1.0) {{
        return vec4<f32>(0.0);
    }}
    if (abs(c.x) > 1.0 || abs(c.y) > 1.0 || c.z < 0.0 || c.z > 1.0) {{
        discard;
    }}
    if (probe == 4) {{
        return vec4<f32>(0.0);
    }}
    let t = 1.0 - c.z;
    var falloff = max(t * draw.settings.z + draw.settings.w, 0.0);
    falloff = falloff * falloff / 2.25;
    var darkness = draw.settings.y * (1.0 - falloff);
    let expanded = textureLoad(normal_buffer, pix, 0).xy * 2.0 - 1.0;
    let f = dot(expanded, expanded);
    let normal = vec3<f32>(expanded * sqrt(max(4.0 - 4.0 * f, 0.0)), 1.0 - 2.0 * f);
    if (draw.settings.x > 0.5) {{
        darkness *= clamp(0.65 + dot(normal, draw.shadow_dir.xyz) * 5.0, 0.0, 1.0);
    }}
    if (probe == 5) {{
        if (darkness <= 0.001) {{
            discard;
        }}
        return vec4<f32>(0.0);
    }}
    var darken = 1.0;
    if (darkness > 0.001) {{
        let z = min(t, 0.99);
        let m = moments_at(vec2<f32>((c.x + 1.0) * 0.5, (c.y + 1.0) * 0.5) * f32(side_texels()));
        var closer = 1.0;
        if (z > m.x) {{
            let spread = clamp(m.y - m.x * m.x + draw.vsm.x, 0.0, 1.0);
            let d2 = pow(z - m.x, draw.vsm.y);
            closer = pow(spread / (spread + d2), draw.vsm.z);
        }}
        darken = clamp(1.01 - darkness + closer * darkness, 0.0, 1.0);
        darken = darken * darken;
    }}
    return vec4<f32>(darken, draw.shadow_dir.w + darken, darken, 0.0);
}}

fn side_texels() -> i32 {{
    return {side};
}}
",
        side = SHADOW_SIDE as i32
    )
}

/// The box-local unit cube (−1..1), faces outward, one part.
pub fn cube_mesh(material: MaterialId) -> MeshDesc {
    let corners: Vec<[f32; 3]> = (0..8).map(|i| [if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 }]).collect();
    let faces: [[u32; 4]; 6] = [[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]];
    let mut indices = Vec::with_capacity(36);
    for f in faces {
        for t in [[f[0], f[1], f[2]], [f[0], f[2], f[3]]] {
            let [a, b, c] = t.map(|i| corners[i as usize]);
            let n = cross(std::array::from_fn(|k| b[k] - a[k]), std::array::from_fn(|k| c[k] - a[k]));
            let mid: [f32; 3] = std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0);
            if dot(n, mid) >= 0.0 { indices.extend(t) } else { indices.extend([t[0], t[2], t[1]]) }
        }
    }
    let vertices: Vec<u8> = corners.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    MeshDesc {
        layout: position_layout(),
        vertices: Arc::from(vertices),
        indices: Arc::from(indices),
        parts: vec![MeshPart { index_start: 0, index_count: 36, material, kind: PartKind::Opaque, sort: None }],
        streams: Vec::new(),
        bounds: Aabb { min: [-1.0; 3], max: [1.0; 3] },
    }
}

/// Back faces (the camera may stand inside the box), no depth, the least of
/// G and B kept (the mask's R, the floating sun's, untouched).
pub fn apply_state() -> PassState {
    let least = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Min };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: least, alpha: least })); 4],
        depth_write: false,
        cull: CullKey::FRONT,
        write_mask: [(wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8; 4],
        ..PassState::default()
    }
}

/// One caster's apply: its light camera, direction, knockout and test.
pub struct H4ShadowApplyMaterial {
    /// The layer's target base (the vertical blur is base + 2).
    base: Arc<AtomicU32>,
    shadow_view_proj: Mat4,
    direction: [f32; 3],
    knockout: f32,
    normal_test: bool,
    /// The layer's diagnostic probe ([`H4ObjectShadows::set_probe`]).
    probe: Arc<AtomicU32>,
    program: Arc<ApplyProgram>,
}

struct ApplyProgram {
    vertex: ShaderStage,
    fragment: ShaderStage,
    pass: Option<PassRef>,
}

impl ApplyProgram {
    fn new(source: &Arc<str>, cached: bool) -> Self {
        let mut program = Self {
            vertex: wgsl_stage("halo4 shadow apply", source, "vs_apply"),
            fragment: wgsl_stage("halo4 shadow apply", source, "fs_apply"),
            pass: None,
        };
        if cached {
            program.pass = Some(program.make_pass());
        }
        program
    }

    fn cached_pass(&self) -> Option<&PassRef> {
        self.pass.as_ref().filter(|_| !frame_caches_off("campaign_h4_lights"))
    }

    fn make_pass(&self) -> PassRef {
        PassRef {
            vertex: self.vertex.id(),
            fragment: Some(self.fragment.id()),
            layout: position_layout().id(),
            interface: None,
            state: apply_state(),
        }
    }
}

fn shadow_normal_axis(view: &View) -> [f32; 9] {
    let up = [view.view[0][1], view.view[1][1], view.view[2][1]];
    let (_, camera_to_world) = camera_matrices(view.forward, up, view.position);
    normal_axis(&camera_to_world)
}

#[derive(Clone, Copy)]
struct ApplyView {
    inverse: Mat4,
    axis: [f32; 9],
}

impl ApplyView {
    fn new(view: &View) -> Self {
        Self {
            inverse: invert4(&view.view_projection()).unwrap_or(MAT4_IDENTITY),
            axis: shadow_normal_axis(view),
        }
    }

    fn for_draw(view: &View) -> Self {
        if frame_caches_off("campaign_h4_lights") {
            return Self::new(view);
        }
        thread_local! {
            static LAST_VIEW: std::cell::Cell<Option<(View, ApplyView)>> = const { std::cell::Cell::new(None) };
        }
        LAST_VIEW.with(|last| {
            if let Some((previous, prepared)) = last.get()
                && super::render_lights_halo4::same_view(view, &previous)
            {
                return prepared;
            }
            let prepared = Self::new(view);
            last.set(Some((*view, prepared)));
            prepared
        })
    }
}

impl H4ShadowApplyMaterial {
    pub fn new(caster: &H4Caster, source: &Arc<str>, base: &Arc<AtomicU32>, probe: &Arc<AtomicU32>) -> Self {
        let program = Arc::new(ApplyProgram::new(source, !frame_caches_off("campaign_h4_lights")));
        Self::with_program(caster, program, base, probe)
    }

    fn with_program(caster: &H4Caster, program: Arc<ApplyProgram>, base: &Arc<AtomicU32>, probe: &Arc<AtomicU32>) -> Self {
        Self {
            base: Arc::clone(base),
            probe: Arc::clone(probe),
            shadow_view_proj: caster.view.view_projection(),
            direction: caster.direction,
            knockout: caster.knockout,
            normal_test: !caster.blob,
            program,
        }
    }

    /// The light's way back in the normal buffer's space (the GL preview's
    /// `direction_in`) for `view`.
    pub fn direction_in(&self, view: &View) -> [f32; 3] {
        self.direction_with_axis(&shadow_normal_axis(view))
    }

    fn direction_with_axis(&self, axis: &[f32; 9]) -> [f32; 3] {
        let back = self.direction.map(|c| -c);
        std::array::from_fn(|column| (0..3).map(|row| back[row] * axis[row * 3 + column]).sum())
    }
}

impl MaterialPasses for H4ShadowApplyMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == H4_SHADOW_APPLY).then(|| self.program.cached_pass().cloned().unwrap_or_else(|| self.program.make_pass()))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        let program = &self.program;
        if let Some(pass) = program.cached_pass() {
            return if id == pass.vertex {
                Some(program.vertex.clone())
            } else {
                (Some(id) == pass.fragment).then(|| program.fragment.clone())
            };
        }
        [&program.vertex, &program.fragment].into_iter().find(|s| s.id() == id).cloned()
    }

    /// The scene depth, the normal buffer, the blurred moments (all read by
    /// `textureLoad`).
    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let _ = entry;
        let point = SamplerState::point_clamp();
        vec![MaterialTexture::frame(TargetRef::Depth, point), MaterialTexture::frame(NORMAL_TARGET, point), MaterialTexture::frame(TargetRef::Frame(self.base.load(Ordering::Relaxed) + 2), point)]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        let prepared = ApplyView::for_draw(draw.view);
        let [x, y, z] = self.direction_with_axis(&prepared.axis);
        prepared.inverse.into_iter().chain(self.shadow_view_proj).chain([
            [x, y, z, self.knockout],
            [if self.normal_test { 1.0 } else { 0.0 }, 1.0, FADE[0], FADE[1]],
            [VSM[0], VSM[1], VSM[2], 0.0],
            [self.probe.load(Ordering::Relaxed) as f32, 0.0, 0.0, 0.0],
        ]).flatten().flat_map(f32::to_le_bytes).collect()
    }
}

/// What [`h4_object_shadows_layer`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H4ShadowsBuilt {
    /// Root objects whose type casts, those of them drawn (with a mesh),
    /// blob casters, and mirrors placed.
    pub casters: usize,
    pub drawn: usize,
    pub blob: usize,
    pub mirrors: usize,
    /// Opaque parts that cast through their material's own alpha-tested
    /// `shadow_generate` ([`H4Material::with_shadow_generate`]).
    ///
    /// [`H4Material::with_shadow_generate`]: crate::render_methods::render_method_submit_halo4::H4Material::with_shadow_generate
    pub own_shadow_parts: usize,
    pub notes: Vec<String>,
}

/// Whether a level `part` casts into a shadow map: opaque, and not of a
/// material that draws in the albedo pass alone
/// (`H4Submit::draws_albedo_only`: the shadow pass refuses it), which is one
/// with an albedo pass and no lit one.
pub(crate) fn part_casts(materials: &[MaterialEntry], part: &MeshPart) -> bool {
    use crate::render::views::render_player_view_halo4::{ALBEDO, STATIC_LIGHTING};
    let has = |entry| materials.get(part.material.0 as usize).is_some_and(|m| m.passes.pass(entry, VertexKind::Skinned).is_some());
    part.kind == PartKind::Opaque && (has(STATIC_LIGHTING) || !has(ALBEDO))
}

/// Whether `part`'s material casts through its own `shadow_generate`.
fn own_material(materials: &[MaterialEntry], part: &MeshPart) -> bool {
    materials.get(part.material.0 as usize).is_some_and(|m| m.passes.pass(SHADOW_GENERATE, VertexKind::Skinned).is_some())
}

/// The sphere at root object `root`'s centre holding all of its `family`.
fn family_sphere(objects: &LevelObjects, root: usize, family: impl Iterator<Item = usize>) -> BoundingSphere {
    let BoundingSphere { center, radius } = objects.objects[root].sphere;
    let radius = family
        .map(|i| {
            let s = objects.objects[i].sphere;
            ((0..3).map(|k| (s.center[k] - center[k]).powi(2)).sum::<f32>()).sqrt() + s.radius
        })
        .fold(radius, f32::max);
    BoundingSphere { center, radius }
}

/// Every casting root object of `objects` (module doc) with its mirrors and
/// apply box appended to `scene` (the caller names them). `lights` is H4-A's
/// per `Level::objects` index (`assembly.object_lights`). The level's turning
/// devices (`devices`, by object index) cast posed each draw
/// (`halo3::shadows::PosedShadowGenerate`); a mirror of an instance that
/// moves ([`Scene::moving`]) moves with it.
pub fn h4_object_shadows_layer(
    scene: &mut Scene,
    objects: &Halo3LevelObjects,
    devices: Option<DeviceAnimations>,
    lights: &[Halo4ObjectLight],
) -> (H4ObjectShadows, H4ShadowsBuilt) {
    let mut built = H4ShadowsBuilt::default();
    let cached = !frame_caches_off("campaign_h4_lights");
    let source: Arc<str> = Arc::from(apply_source());
    let across: Arc<str> = Arc::from(across_source());
    let down: Arc<str> = Arc::from(down_source());
    let base = Arc::new(AtomicU32::new(0));
    let probe = Arc::new(AtomicU32::new(0));
    let shaders = vec![wgsl_stage("halo4 shadow variance across", &across, "fs_across"), wgsl_stage("halo4 shadow variance down", &down, "fs_down")];
    // Each object instance by its object.
    let mut by_object: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    for (i, instance) in scene.instances.iter().enumerate() {
        if instance.tags.intersects(DrawableTags::OBJECT)
            && !instance.tags.intersects(DrawableTags::RIG)
            && let Picked::Object(object) = instance.pick.decode()
        {
            by_object.entry(object).or_default().push(i as u32);
        }
    }
    // Each root's family in the same original object order as the scan.
    let families = cached.then(|| {
        let mut families = vec![Vec::new(); objects.objects.len()];
        for (index, object) in objects.objects.iter().enumerate() {
            if let Some(family) = families.get_mut(object.root as usize) {
                family.push(index);
            }
        }
        families
    });
    let mut caster_materials = CasterMaterials::new(devices);
    let mut mirror_meshes: std::collections::HashMap<(u32, bool), MeshId> = std::collections::HashMap::new();
    let apply_program = std::cell::OnceCell::new();
    let apply_cube = std::cell::OnceCell::new();
    let mut casters = Vec::new();
    for (index, object) in objects.objects.iter().enumerate() {
        if object.parent.is_some() {
            continue;
        }
        let Some(definition) = object.definition.and_then(|d| objects.definitions.get(d as usize)) else { continue };
        let kind = halo4_shadow_type(object.kind, definition.lightmap_shadow_mode, definition.does_not_cast_shadow);
        if !kind.has_lightmap() {
            continue;
        }
        built.casters += 1;
        let scanned;
        let family = if let Some(families) = &families {
            &families[index]
        } else {
            scanned = objects.objects.iter().enumerate().filter(|(_, o)| o.root as usize == index).map(|(i, _)| i).collect();
            &scanned
        };
        let BoundingSphere { center, radius } = family_sphere(objects, index, family.iter().copied());
        let light = lights.get(object.created as usize);
        let direction = light.map_or([0.0, 0.0, -1.0], shadow_direction);
        let reach = shadow_reach(object.kind == ObjectType::Biped, direction, radius);
        let (view, bounds) = caster_view(direction, center, radius, reach);
        let mut mirrors = Vec::new();
        for &member in family {
            for &source_index in by_object.get(&(member as u32)).into_iter().flatten() {
                let original = scene.instances[source_index as usize].clone();
                let Some(mesh) = scene.meshes.get(original.mesh.0 as usize) else { continue };
                // Parts whose material casts through its own alpha-tested
                // `shadow_generate` ([`H4Material::with_shadow_generate`]):
                // the original mesh draws them in the generate stage (its
                // node maps key by that mesh), the rest through the shared
                // depth-only material.
                let opaque = mesh.desc.parts.iter().filter(|p| part_casts(&scene.materials, p));
                let own_parts = opaque.clone().filter(|p| own_material(&scene.materials, p)).count();
                let shared_parts = if cached {
                    opaque.count() - own_parts
                } else {
                    opaque.filter(|p| !own_material(&scene.materials, p)).count()
                };
                if own_parts > 0 {
                    built.own_shadow_parts += own_parts;
                    mirrors.push(scene.instances.len() as u32);
                    scene.instances.push(Instance {
                        mesh: original.mesh,
                        transform: original.transform,
                        lighting: InstanceLighting::None,
                        cubemap: None,
                        fade: FadeRange::default(),
                        cluster: original.cluster,
                        tags: MIRROR_TAGS,
                        pick: original.pick,
                    });
                    follow_moving(scene, source_index);
                }
                if shared_parts == 0 {
                    continue;
                }
                let posed = caster_materials.posed(original.pick);
                let key = (original.mesh.0, posed);
                let mirror_mesh = if cached && let Some(&mirror) = mirror_meshes.get(&key) {
                    mirror
                } else {
                    let layout = &scene.meshes[original.mesh.0 as usize].desc.layout;
                    let Some(material) = caster_materials.material(&mut scene.materials, layout, posed).map(MaterialId) else { continue };
                    *mirror_meshes.entry(key).or_insert_with(|| {
                        let desc = &scene.meshes[original.mesh.0 as usize].desc;
                        let copy = MeshDesc {
                            layout: desc.layout.clone(),
                            vertices: desc.vertices.clone(),
                            indices: desc.indices.clone(),
                            parts: desc.parts.iter().filter(|p| part_casts(&scene.materials, p) && !own_material(&scene.materials, p)).map(|p| MeshPart { material, sort: None, ..p.clone() }).collect(),
                            streams: Vec::new(),
                            bounds: desc.bounds,
                        };
                        scene.meshes.push(MeshEntry { desc: copy });
                        MeshId(scene.meshes.len() as u32 - 1)
                    })
                };
                mirrors.push(scene.instances.len() as u32);
                scene.instances.push(Instance {
                    mesh: mirror_mesh,
                    transform: original.transform,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: original.cluster,
                    tags: MIRROR_TAGS,
                    pick: original.pick,
                });
                follow_moving(scene, source_index);
            }
        }
        if mirrors.is_empty() {
            continue;
        }
        built.drawn += 1;
        built.mirrors += mirrors.len();
        let blob = kind == ShadowType::LightmapBlob;
        built.blob += usize::from(blob);
        let mut caster = H4Caster {
            object: index as u32,
            blob,
            direction: unit_above(direction, 1e-6).unwrap_or([0.0, 0.0, -1.0]),
            knockout: light.map_or(0.0, knockout),
            sphere: BoundingSphere { center, radius },
            view,
            bounds,
            mirrors,
            volume: 0,
        };
        let apply = if cached {
            let program = apply_program.get_or_init(|| Arc::new(ApplyProgram::new(&source, true)));
            H4ShadowApplyMaterial::with_program(&caster, program.clone(), &base, &probe)
        } else {
            H4ShadowApplyMaterial::new(&caster, &source, &base, &probe)
        };
        scene.materials.push(MaterialEntry { passes: Arc::new(apply) });
        let material = MaterialId(scene.materials.len() as u32 - 1);
        let desc = if cached {
            let mut desc = apply_cube.get_or_init(|| cube_mesh(material)).clone();
            desc.parts[0].material = material;
            desc
        } else {
            cube_mesh(material)
        };
        scene.meshes.push(MeshEntry { desc });
        caster.volume = scene.instances.len() as u32;
        scene.instances.push(Instance {
            mesh: MeshId(scene.meshes.len() as u32 - 1),
            transform: box_transform(&bounds),
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: object.cluster,
            tags: VOLUME_TAGS,
            pick: PickId::new(SHADOW_PICK_KIND, index as u32),
        });
        casters.push(caster);
    }
    if built.drawn < built.casters {
        built.notes.push(format!("object shadows: {} of {} casters have no drawn mesh", built.casters - built.drawn, built.casters));
    }
    let mut stand_ins = ObjectStandIns::default();
    stand_ins.follow(&objects.hidden);
    for &mirror in casters.iter().flat_map(|caster| &caster.mirrors) {
        stand_ins.stand_in(mirror, scene.instances[mirror as usize].pick);
    }
    (H4ObjectShadows { casters, base, shaders, probe, hidden: objects.hidden.clone(), stand_ins }, built)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;
    use blam_sim::render::render_objects_static_lighting::LightmapShadowMode;

    fn validate(label: &str, source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    }

    /// The blurs and the apply parse and validate; the cube faces out.
    #[test]
    fn the_shadow_shaders_validate() {
        validate("across", &across_source());
        validate("down (reused taps)", &down_source_for(false));
        validate("down (control)", &down_source_for(true));
        validate("apply", &apply_source());
        let cube = cube_mesh(MaterialId(0));
        assert_eq!(cube.indices.len(), 36);
        let state = apply_state();
        assert_eq!(state.write_mask[0], (wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8, "R, the floating sun's, untouched");
    }

    /// A single-pass material's part (albedo, nothing lit) casts nothing. The
    /// controls: a deferred part, one lit in a single pass, and a transparent
    /// one, which never casts.
    #[test]
    fn albedo_only_parts_cast_no_shadow() {
        use crate::render::views::render_player_view_halo4::{ALBEDO, STATIC_LIGHTING, TRANSPARENT};
        struct Entries(&'static [EntryName]);
        impl MaterialPasses for Entries {
            fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
                self.0.contains(&entry).then(|| PassRef {
                    vertex: ShaderId(1),
                    fragment: None,
                    layout: position_layout().id(),
                    interface: None,
                    state: PassState::opaque(),
                })
            }
        }
        for (entries, kind, casts) in [
            (&[ALBEDO][..], PartKind::Opaque, false),
            (&[ALBEDO, STATIC_LIGHTING][..], PartKind::Opaque, true),
            (&[STATIC_LIGHTING][..], PartKind::Opaque, true),
            (&[TRANSPARENT][..], PartKind::Transparent, false),
        ] {
            let materials = [MaterialEntry { passes: Arc::new(Entries(entries)) }];
            let part = MeshPart { index_start: 0, index_count: 3, material: MaterialId(0), kind, sort: None };
            assert_eq!(part_casts(&materials, &part), casts, "{entries:?}");
        }
    }

    /// Two crates 10 apart with an instance each, of the shadow modes given.
    fn crates(modes: [LightmapShadowMode; 2]) -> (Halo3LevelObjects, Scene) {
        use blam_sim::objects::object_definitions::Halo3ObjectDefinition;
        use blam_sim::objects::object_placement::{LevelObject, LevelObjects};
        let definitions = modes.map(|mode| Halo3ObjectDefinition { lightmap_shadow_mode: mode, ..Halo3ObjectDefinition::default() }).to_vec();
        let mut objects = Halo3LevelObjects { list: LevelObjects { definitions, ..LevelObjects::default() }, ..Halo3LevelObjects::default() };
        let object = |kind, definition: u32, at: f32, root: u32| LevelObject {
            created: root,
            placement: root,
            kind,
            definition: Some(definition),
            model: None,
            name: None,
            variant: String::new(),
            permutations: Vec::new(),
            change_colors: [[1.0; 3]; 4],
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            sphere: BoundingSphere { center: [at, 0.0, 0.0], radius: 1.0 },
            parent: None,
            root,
            bsps: Default::default(),
            cluster: None,
            device: None,
            light: 0,
            casts_shadow: false,
            cubemap: None,
            fade: Default::default(),
            pose: None,
        };
        objects.objects = vec![object(ObjectType::Crate, 0, 0.0, 0), object(ObjectType::Crate, 1, 10.0, 1)];
        let mut scene = Scene::default();
        scene.meshes.push(MeshEntry { desc: cube_mesh(MaterialId(0)) });
        for k in 0..2u32 {
            scene.instances.push(Instance {
                mesh: MeshId(0),
                transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: DrawableTags::OBJECT,
                pick: PickId::object(k),
            });
        }
        (objects, scene)
    }

    /// Crates 0 and 1, both casting in view.
    pub(crate) fn hiding_probe(hidden: &HiddenObjects) -> HidingProbe {
        let (mut objects, mut scene) = crates([LightmapShadowMode::Default; 2]);
        objects.hidden = hidden.clone();
        let (shadows, _) = h4_object_shadows_layer(&mut scene, &objects, None, &[]);
        let eye = blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x: -6.0, y: 0.0, z: 2.0 }, yaw: 0.0, pitch: -0.2, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        HidingProbe::new("lightmap shadows", move |_| {
            let stages = shadows.stages(&eye);
            let maps = stages.iter().filter(|stage| stage.entry == SHADOW_GENERATE).filter_map(|stage| stage.view.as_ref()?.visible.as_ref());
            let casters = maps.flat_map(|visible| &visible.instances).filter_map(|(mirror, _)| shadows.casters.iter().find(|caster| caster.mirrors.contains(mirror)));
            casters.map(|caster| caster.object).collect()
        })
    }

    /// A caster per casting root with a drawn instance: its mirrors on the
    /// mirror bit, its box on the volume bit; the stages per view come in
    /// fours, nearest first. The control: an object that does not cast gets
    /// nothing.
    #[test]
    fn casters_take_mirrors_and_a_box() {
        let (objects, mut scene) = crates([LightmapShadowMode::Default, LightmapShadowMode::Never]);
        let (shadows, built) = h4_object_shadows_layer(&mut scene, &objects, None, &[]);
        assert_eq!((built.casters, built.drawn, built.blob, built.mirrors), (1, 1, 1, 1), "{built:?}");
        let caster = &shadows.casters[0];
        assert!(scene.instances[caster.mirrors[0] as usize].tags.intersects(MIRROR_SELECT));
        assert!(scene.instances[caster.volume as usize].tags.intersects(VOLUME_SELECT));
        assert!(MIRROR_TAGS.intersects(DrawableTags::RIG) && VOLUME_TAGS.intersects(DrawableTags::RIG));
        assert_eq!(DrawableTags::NAMED.iter().filter(|t| t.intersects(MIRROR_SELECT.union(VOLUME_SELECT))).count(), 2);
        shadows.set_base(4);
        let eye = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: -6.0, y: 0.0, z: 2.0 },
            yaw: 0.0,
            pitch: -0.3,
            fov_y: 1.2,
            speed: 1.0,
        }
        .view([640, 360]);
        let names: Vec<&str> = shadows.stages(&eye).iter().map(|s| s.name).collect();
        assert_eq!(names, ["halo4 shadow generate", "halo4 shadow variance across", "halo4 shadow variance down", "halo4 shadow apply"]);
        assert_eq!(shadows.target(2), TargetRef::Frame(6));
        // Hidden after the layer was built, the crate casts nothing; shown
        // again, it does.
        objects.hidden.set(std::collections::HashSet::from([0]));
        assert!(shadows.stages(&eye).is_empty(), "a hidden crate casts no shadow");
        objects.hidden.set(std::collections::HashSet::new());
        assert_eq!(shadows.stages(&eye).len(), 4);
        let away = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: -6.0, y: 0.0, z: 2.0 },
            yaw: std::f32::consts::PI,
            pitch: 0.0,
            fov_y: 1.2,
            speed: 1.0,
        }
        .view([640, 360]);
        assert!(shadows.stages(&away).is_empty(), "the control: a box behind the camera draws nothing");

        // An edit moves the crate behind the camera: its box and light view
        // go with it. A crate that is gone casts nothing.
        use blam_sim::objects::object_edits::{ObjectEdit, ObjectMove};
        let mut edits = ObjectEdits::default();
        let by = ObjectMove([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -20.0, 0.0, 0.0]);
        edits.insert(0, ObjectEdit::Moved(by));
        let mut followed = objects.list.clone();
        followed.follow(&edits);
        let mut patched = crate::render::render::scene_at(&scene, 0.0);
        let moved = shadows.edited(&mut patched, &edits, &followed);
        assert_eq!(moved.casters[0].sphere, BoundingSphere { center: [-20.0, 0.0, 0.0], radius: 1.0 });
        assert_eq!(moved.casters[0].view.position, by.point(caster.view.position));
        let volume = caster.volume as usize;
        assert_eq!(patched.instances[volume].transform[9], scene.instances[volume].transform[9] - 20.0);
        assert!(moved.stages(&eye).is_empty() && moved.stages(&away).len() == 4);
        assert_eq!(shadows.stages(&eye).len(), 4, "the loaded shadows stay");
        edits.insert(0, ObjectEdit::Gone);
        assert!(moved.edited(&mut patched, &edits, &followed).casters.is_empty());
    }

}
