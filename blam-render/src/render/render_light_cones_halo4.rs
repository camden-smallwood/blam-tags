//! Halo 4's light cones on the wgpu renderer: the `structure_meta` cones H4-A
//! carries at their flags (`LevelLightCone`), each a transparent element
//! drawn with its `licn`'s material among the level's transparents.
//!
//! Read in MCC:
//! - `LightConeInstance::SubmitAll` (M `0x1403AE540`): per `scenario
//!   attached light cones` element whose flag's BSP is active (not throttled
//!   by bit 10), a transparent element at the flag's position, sphere radius
//!   `|size|`, drawn by
//! - `LightConeInstance::RenderCallback` (M `0x1403AE0F0`): intensity `I` =
//!   the element's (1 when ≤ 1e-4) × its `intensity curve` (`crvs`
//!   `function`) at the game time in seconds, range 1 (`sub_1400C94C0`,
//!   then the function's evaluate with 1.0 as its third argument);
//!   with `far fade cutoff` (`licn` +84) > 1e-4, × clamp((cutoff − |camera −
//!   flag|) / `far fade range` (+80), 0, 1); nothing when `I` ≤ 1e-4 or (flag
//!   bit 0, `disabled in split-screen`) more than one view. The material
//!   (`licn` +4, `actual material?`) on vertex type 7 (the screen vertex),
//!   entry 0, with five vectors at id 0x790000: `(flag position, 0)`,
//!   `(forward of the flag's facing, 0)`, `(I·r, I·g, I·b, a)`, `(size, 0, 0)`,
//!   `(angle fade range, angle fade cutoff)` in radians (`licn` +72, +76 ×
//!   π/180); cull mode 1; four strip vertices `(−0.5, 0 | 0, 0)`, `(0.5, 0 |
//!   1, 0)`, `(0.5, 1 | 1, 1)`, `(−0.5, 1 | 0, 1)` (position | texcoord,
//!   white).
//! - `StructureMetadata::CopyMarkers` (M `0x140162460`): `size` = (smet
//!   `width`, `length`).
//!
//! The shader (`fx/entrypoints/light_cone.fxh`, `[source]`) turns the quad to
//! face the camera about the cone's axis (`vs_position`, `vs_direction`,
//! `vs_size`), fades it by the view angle, and returns `ps_apply_exposure`
//! of its texture times the colour under the material's blend.
//!
//! The game time is the preview's clock. The material reads the view's real
//! depth and its own blending mode.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::PassScope;
use blam_sim::math::function_definitions::tag_function_at;
use blam_sim::render::camera_fx_settings::{ExposureStops, SelfIllum, WHITE_POINT_SCALE};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, embedded_shader};
use blam_sim::scenario::scenario_level_assembly::LevelLightCone;
use blam_sim::scenario::scenario_level_assembly_halo4::{LightConeFades, cone_constants};
use blam_tags::TagFunction;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{Aabb, BoundingSphere, SphereTest, sphere_test};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind, SortPoint};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, OverrideValue, PassFilter, Read, Select, StageKind, StageView, TargetRef, TargetSet};
use crate::render::render_structure::LightKind;
use crate::render::render_transparents::transparents_stage;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::gen3_entries::{EntrySpec, ShaderEntry, StateRule};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, guarded_result};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, VertexKind};
use crate::sky_atm::atmosphere_fog_halo4::fog_layout;

pub const LIGHT_CONE_PICK_KIND: u8 = 13;
const CONE_ENTRY: EntryName = EntryName("halo4_light_cone");
const CONE_ROWS: [&str; 5] = ["vs_position", "vs_direction", "vs_color", "vs_size", "vs_angleFadeRangeCutoff"];
static CONE_ENTRIES: LazyLock<[EntrySpec; 1]> = LazyLock::new(|| [EntrySpec {
    entry: CONE_ENTRY,
    shader: ShaderEntry::Technique { name: "_default", vertex_from: Some("screen") },
    vertex: VertexKind::World,
    layout: fog_layout().id(),
    when: |_| true,
    state: StateRule::Effect,
    scope: PassScope::Screen,
}]);

/// `ComputeDepthFade` reads `1 / (x + y * (1 - depth))`. Use the camera's
/// real projection (Sapien `0x140BE8F40`), including the finite far plane.
pub fn depth_constants(view: &View) -> [f32; 4] {
    let [z0, _, z1, w1] = view.depth_to_distance();
    if z0.abs() < 1e-12 {
        return [0.0, 0.0, 1.0, 0.0];
    }
    [(z1 + w1) / z0, -w1 / z0, 1.0, 0.0]
}

#[derive(Clone, Copy)]
struct Definition {
    material: MaterialId,
    fades: LightConeFades,
    blend: u8,
}

fn definition(cx: &MaterialBuild<'_>, tag: &blam_tags_definitions::runtime::TagReference, sink: &mut SceneSink) -> Result<Definition, String> {
    let loaded = cx.tags.tag(tag).map_err(|error| error.to_string())?;
    let fades = LightConeFades::read(&loaded.root());
    let shader = embedded_shader(cx.tags, loaded.key(), &MethodPlace::Embedded(Arc::from("actual material?")));
    let SurfaceShader::Material(material) = &shader else { return Err("no light cone material".to_owned()) };
    let blend = material.material.alpha_blend_mode as u8;
    let passes = guarded_result(cx.tags, Some(loaded.key()), || Gen3Material::new(cx, &shader, &*CONE_ENTRIES, LightKind::None, PrtKind::None, SurfaceInputs::default()))?;
    let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
    Ok(Definition { material, fades, blend })
}

pub const CONE_FAN: [u32; 6] = [0, 1, 2, 0, 2, 3];
const CONE_STRIDE: usize = 32;

/// The callback gives a triangle fan (`0x1408C99F0`); changing it to an
/// ordinary strip double-covers one wedge and leaves another empty.
pub fn cone_quad(material: MaterialId, centre: [f32; 3], radius: f32) -> MeshDesc {
    let corners: [[f32; 4]; 4] = [[-0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 1.0, 0.0], [0.5, 1.0, 1.0, 1.0], [-0.5, 1.0, 0.0, 1.0]];
    let mut bytes = Vec::with_capacity(4 * CONE_STRIDE);
    for [x, y, u, v] in corners {
        for value in [x, y, u, v, 1.0, 1.0, 1.0, 1.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let r = radius.max(1e-3);
    let mut part = MeshPart::new(0, 6, material);
    part.kind = PartKind::Transparent;
    part.sort = Some(SortPoint { position: centre, farther: 0.0, plane: None });
    MeshDesc::new(fog_layout(), bytes, CONE_FAN.to_vec(), vec![part], Aabb { min: centre.map(|c| c - r), max: centre.map(|c| c + r) })
}

struct Cone {
    instance: u32,
    form: LevelLightCone,
    fades: LightConeFades,
    blend: u8,
    curve: Option<Arc<TagFunction>>,
    bounds: BoundingSphere,
}

pub struct H4LightCones {
    cones: Vec<Cone>,
}

impl H4LightCones {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level.filter(|level| !level.assembly.lights.cones.is_empty()) else { return Ok(None) };
        let material = cx.materials()?;
        let mut definitions = BTreeMap::new();
        let mut curves = BTreeMap::new();
        let mut cones = Vec::new();
        for (index, form) in level.assembly.lights.cones.iter().enumerate() {
            let Some(tag) = &form.tag else { continue };
            let entry = definitions.entry(tag.path.to_ascii_lowercase()).or_insert_with(|| {
                definition(material, tag, sink).map_err(|why| cx.note(format!("light cone {}: {why}", tag.path))).ok()
            });
            let Some(definition) = *entry else { continue };
            let curve = form.curve.as_ref().and_then(|tag| {
                curves.entry(tag.path.to_ascii_lowercase()).or_insert_with(|| {
                    let curve = cx.tags.tag(tag).ok().and_then(|tag| tag.root().descend("function").and_then(|holder| tag_function_at(&holder, "function"))).map(Arc::new);
                    if curve.is_none() {
                        cx.note(format!("light cone intensity curve {} did not read", tag.path));
                    }
                    curve
                }).clone()
            });
            let [.., x, y, z] = form.transform;
            let center = [x, y, z];
            let radius = form.width.hypot(form.length);
            let mesh = sink.mesh(cone_quad(definition.material, center, radius));
            let instance = sink.instance(Instance {
                mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None, fade: Default::default(),
                cluster: None, tags: DrawableTags::LIGHT_VOLUME, pick: PickId::new(LIGHT_CONE_PICK_KIND, index as u32),
                object: None, parts: PartChoice::All, layer: Layer::LightVolumes,
            });
            cones.push(Cone { instance, form: form.clone(), fades: definition.fades, blend: definition.blend, curve, bounds: BoundingSphere { center, radius } });
        }
        Ok((!cones.is_empty()).then_some(Self { cones }))
    }
}

impl LayerOutput for H4LightCones {
    fn rebase(&mut self, at: SceneBase) {
        for cone in &mut self.cones {
            cone.instance += at.instance;
        }
    }
}

impl FrameFeature<Halo4Game> for H4LightCones {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo4ViewState, out: &mut Halo4View) {
        let frustum = cx.input.view.frustum();
        out.lights.cones = self.cones.iter().enumerate().filter_map(|(at, cone)| {
            if sphere_test(&frustum, &cone.bounds) == SphereTest::Outside {
                return None;
            }
            let curve = cone.curve.as_ref().map_or(1.0, |curve| curve.evaluate(cx.time as f32, 1.0));
            cone_constants(&cone.form, curve, &cone.fades, cx.input.view.position).map(|_| (at as u32, curve))
        }).collect();
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(view) = cx.game.halo4() else { return };
        let mut instances = Vec::new();
        let mut overrides = DrawOverrides::default();
        for &(at, curve) in &view.lights.cones {
            let cone = &self.cones[at as usize];
            let Some(rows) = cone_constants(&cone.form, curve, &cone.fades, cx.input.view.position) else { continue };
            instances.push((cone.instance, 1.0));
            overrides.values.extend(CONE_ROWS.into_iter().zip(rows).map(|(name, value)| (Some(cone.instance), name, OverrideValue::Vec4(value))));
            let mode = OverrideValue::Vec4([f32::from(cone.blend), 0.0, 0.0, 0.0]);
            overrides.values.push((Some(cone.instance), "vs_alpha_blend_mode", mode.clone()));
            overrides.values.push((Some(cone.instance), "ps_alpha_blend_mode", mode));
        }
        if instances.is_empty() {
            return;
        }
        let meter = ExposureStops {
            stops: cx.exposure.stops + view.screen.sample.settings.stops(),
            illum: SelfIllum { preferred: view.camera_effects.self_illum_preferred, scale: view.camera_effects.self_illum_scale },
        };
        let [dark, range, bright, _] = meter.exposure();
        let [illum, ..] = meter.alt_exposure();
        let (dark, bright) = (dark * WHITE_POINT_SCALE, bright * WHITE_POINT_SCALE);
        overrides.values.push((None, "vs_bungie_exposure", OverrideValue::Vec4([dark, range, bright, 1.0])));
        overrides.values.push((None, "vs_bungie_additive_scale_and_exposure", OverrideValue::Vec4([illum, illum * dark, illum * bright, 1.0])));
        let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let mut stage = transparents_stage(StageId::LightCones, targets, CONE_ENTRY);
        stage.reads.push((TargetRef::Depth, Read::Material));
        stage.depth_read_only = true;
        stage.view = Some(Arc::new(StageView { view: cx.input.view, visible: Some(VisibleSet::new(instances, Vec::new())), viewport: None }));
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.select = Select { tags: DrawableTags::LIGHT_VOLUME, pass: PassFilter::Transparent };
            draw.overrides = Some(Arc::new(overrides));
        }
        out.push(Halo4Slot::Transparents, stage);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The depth fade's constants give back a point's distance from its
    /// stored depth (the control: GL's 2z − 1 mapping does not).
    #[test]
    fn depth_constants_decode_the_level_depth() {
        let camera = blam_sim::camera::flying_camera::FlyingCamera::default();
        let view = camera.view(&blam_sim::camera::camera_rules::CameraRules::HALO4, [200, 100]).with_planes(0.2, Some(250.0));
        let p = [view.position[0] + 7.0 * view.forward[0], view.position[1] + 7.0 * view.forward[1], view.position[2] + 7.0 * view.forward[2]];
        let clip = view.clip(p);
        let d = clip[2] / clip[3];
        let k = depth_constants(&view);
        let distance = 1.0 / ((k[0] + k[1]) - k[1] * d);
        assert!((distance - view.depth_of(p)).abs() < 1e-2, "{distance} vs {}", view.depth_of(p));
        let gl = 1.0 / ((k[0] + k[1]) - k[1] * (2.0 * d - 1.0));
        assert!((gl - view.depth_of(p)).abs() > 1e-1);
    }

    /// The quad is the callback's strip: x across −0.5..0.5, y along 0..1,
    /// texcoords at the corners; one transparent part sorted at the flag,
    /// bounded by the sphere.
    #[test]
    fn the_quad_is_the_callbacks_strip() {
        let quad = cone_quad(MaterialId(3), [1.0, 2.0, 3.0], 5.0);
        let float = |at: usize| f32::from_le_bytes(quad.vertices.bytes()[at..at + 4].try_into().unwrap());
        assert_eq!((float(0), float(4), float(8), float(12)), (-0.5, 0.0, 0.0, 0.0));
        assert_eq!((float(2 * 32), float(2 * 32 + 4), float(2 * 32 + 8)), (0.5, 1.0, 1.0));
        assert_eq!(quad.parts[0].kind, PartKind::Transparent);
        assert_eq!(quad.parts[0].sort.as_ref().map(|s| s.position), Some([1.0, 2.0, 3.0]));
        assert_eq!(quad.bounds.min, [-4.0, -3.0, -2.0]);
    }

    /// The fan covers the quad once everywhere (`draw_primitive_up`'s type 4,
    /// M `0x1408C99F0`): every point of a grid over −0.5..0.5 × 0..1 lies in
    /// exactly one triangle. The control: the strip reading (0 1 2) (2 1 3),
    /// the old indices, covers part of it twice and leaves a wedge bare (the
    /// X of z11_valhalla's base light cones).
    #[test]
    fn the_cone_quad_is_covered_once() {
        let quad = cone_quad(MaterialId(0), [0.0; 3], 1.0);
        let corner = |i: u32| {
            let at = i as usize * CONE_STRIDE;
            let f = |k: usize| f32::from_le_bytes(quad.vertices.bytes()[at + k * 4..at + k * 4 + 4].try_into().unwrap());
            [f(0), f(1)]
        };
        let inside = |p: [f32; 2], t: &[u32]| {
            let [a, b, c] = [corner(t[0]), corner(t[1]), corner(t[2])];
            let side = |u: [f32; 2], v: [f32; 2]| (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]);
            let (s0, s1, s2) = (side(a, b), side(b, c), side(c, a));
            (s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0) || (s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0)
        };
        let coverage = |indices: &[u32]| {
            let mut counts = Vec::new();
            for i in 0..20 {
                for j in 0..20 {
                    // Off the diagonals, so no point sits on a shared edge.
                    let p = [-0.5 + (i as f32 + 0.37) / 20.0, (j as f32 + 0.61) / 20.0];
                    counts.push(indices.chunks(3).filter(|t| inside(p, t)).count());
                }
            }
            counts
        };
        assert_eq!(std::array::from_fn::<_, 6, _>(|i| quad.indices.get(i as u32)), CONE_FAN.map(Some));
        assert!(coverage(&CONE_FAN).iter().all(|&n| n == 1), "the fan covers each point once");
        let strip = coverage(&[0, 1, 2, 2, 1, 3]);
        assert!(strip.contains(&2) && strip.contains(&0), "the control: the strip reading double-covers and misses");
    }
}
