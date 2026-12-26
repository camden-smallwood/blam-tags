//! Halo CE's projected object shadows (MCC `0x82FDE0`, `0x85CC60`). The map is
//! blurred once by the kit's `shadow_convolve.psh` behind `convolution.vsh`: the
//! four diagonal half texels, black outside. A kit without them draws no shadow,
//! since the receivers read the blurred map.

use std::sync::Arc;

use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::objects::object_attachments_halo1::{HALO1_SHADOW_MAP_SIZE, Halo1ShadowMatrix, halo1_level_of_detail_pixels, halo1_shadow_color_sent};
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::render_lightmap_shadows::ShadowBox;
use blam_sim::render::render_view::{MAT4_IDENTITY, View};
use blam_tags::math::color_math::rgb_brightness_halo1;
use blam_tags::math::real_math::{Aabb, BoundingSphere, dot, plus_scaled};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_lights_halo1::receivers::{CeReceiverKind, CeReceiverMaterial};
use crate::render::render_mesh::MeshPart;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterRules, CasterSet, CasterShape, SHADOW_GENERATE, ShadowDraw, ShadowGenerate, ShadowKeys, ShadowMode, ShadowPass, shadow_stages};
use crate::render::render_stages::{ClearValues, Content, DrawOverrides, DrawStage, PassFilter, Read, Select, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::render_structure_halo1::{ReceiverGather, ReceiverVolume};
use crate::render::render_structure_halo1::surfaces::SurfaceGeometry;
use crate::render::screen_postprocess::ScreenQuad;
use crate::render::screen_postprocess_halo1::{blur_taps, built, convolution_rows, kit_pass, placed};
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture};

const MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMap);
const BLUR: TargetRef = TargetRef::Frame(TargetId::ShadowMapBlur);
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const BLUR_FILE: &str = "shaders\\fx\\shadow_convolve.psh";
const BLUR_ENTRY: &str = "main_T0_P0";
const BLUR_TAPS: [&str; 4] = ["s0", "s1", "s2", "s3"];
const BLUR_PASS: EntryName = EntryName("ce shadow blur");

/// A part casts by its material's own [`SHADOW_GENERATE`], `model_shadow.psh`
/// over its base map (MCC Sapien 0x6828F0): only an object's `shader_model`
/// that is not a decal has one (0x682963, 0x581EE5), and its holes are holes in
/// the shadow. Every part is drawn so, those a load stood in for and those an
/// edit added alike.
struct CeCasterRules;

impl CasterRules for CeCasterRules {
    fn shape(&self, material: &MaterialEntry, _part: &MeshPart, _layer: DrawableTags) -> Option<CasterShape> {
        casts(material).then_some(CasterShape::Cutout)
    }
}

fn casts(material: &MaterialEntry) -> bool {
    let mut own = false;
    material.passes.passes(&mut |entry, _, _| own |= entry == SHADOW_GENERATE);
    own
}

pub struct Halo1Shadows {
    walls: Arc<SurfaceGeometry>,
    casters: CasterSet,
    blur: ScreenQuad,
}

impl Halo1Shadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, walls: Option<&Arc<SurfaceGeometry>>) -> Result<Option<Self>, LoadError> {
        let Some(walls) = walls else { return Ok(None) };
        let walls = Arc::clone(walls);
        let casters = CasterSet::load(cx, sink, &CeCasterRules, false);
        let Some(mut pass) = kit_pass(cx, "convolution.vsh", BLUR_FILE, BLUR_ENTRY)? else { return Ok(None) };
        let border = SamplerState { address: [wgpu::AddressMode::ClampToBorder; 3], border: Some([0.0; 4]), ..SamplerState::LINEAR_CLAMP };
        for name in BLUR_TAPS {
            pass = pass.texture(name, MaterialTexture::frame(MAP, border));
        }
        let pass = pass.entry(BLUR_PASS).value(VERTEX_BANK, UniformValue::Rows(&convolution_rows(blur_taps(HALO1_SHADOW_MAP_SIZE))));
        let Some(pass) = built(cx, pass) else { return Ok(None) };
        let blur = placed(sink, BLUR_PASS, Layer::Shadows, pass, false);
        Ok(Some(Self { walls, casters, blur }))
    }

    fn blur_stage(&self, view: &View) -> StageDesc {
        let targets = TargetSet { color: vec![BLUR], ..TargetSet::default() };
        StageDesc { content: Content::Overwrite, ..self.blur.draw(StageId::ShadowBlurAcross, view, targets, &[MAP], DrawOverrides::default()) }
    }

    pub fn falling(&self, cx: &ViewContext<'_>, keys: &mut ShadowKeys) -> Vec<ShadowDraw> {
        let states = cx.world.objects;
        let view = &cx.input.view;
        let mut draws = Vec::new();
        for (object, row) in states.objects().iter() {
            let state = states.row(object);
            let ObjectLight::Halo1(light) = &state.light else { continue };
            // Where it stands now, not where its light was sampled.
            let Some(BoundingSphere { center, radius }) = states.lighting_sphere(object) else { continue };
            if !light.casts_shadow || (!state.shown && row.parent.is_none()) || !radius.is_finite() || radius <= 0.0 {
                continue;
            }
            let mut casters = self.casters.of_object(object).to_vec();
            casters.retain(|&slot| {
                cx.input.shows(cx.world, slot) && cx.visible.is_none_or(|visible| {
                    visible.set.contains(super::render_lightmap_shadows_halo2::caster_source(cx.world.instance(slot), slot))
                })
            });
            if casters.is_empty() {
                continue;
            }
            let matrix = Halo1ShadowMatrix::new(center, radius, light.lighting.shadow_vector);
            let fade = shadow_fade(caster_pixels(&matrix, view), light.lighting.shadow_color);
            if fade <= 0.0 {
                continue;
            }
            let bounds = ShadowBox {
                center: plus_scaled(center, matrix.up, 1.75 * radius),
                forward: matrix.up, left: matrix.forward, up: matrix.left,
                extents: [2.25 * radius, radius, radius],
            };
            draws.push(ShadowDraw {
                object: Some(object), slot: 0, view: camera(&matrix), side: HALO1_SHADOW_MAP_SIZE,
                bounds, alpha: fade, mode: ShadowMode::Projected, casters,
            });
        }
        keys.choose(cx.world, &mut draws);
        draws
    }
}

fn camera(matrix: &Halo1ShadowMatrix) -> View {
    let rows = matrix.map_constants();
    View {
        view: MAT4_IDENTITY,
        projection: std::array::from_fn(|column| std::array::from_fn(|row| rows[row][column])),
        position: matrix.position, forward: matrix.up, size: [HALO1_SHADOW_MAP_SIZE; 2],
        ..View::default()
    }
}

/// How many pixels drive the size fade (`0x82F700`).
fn caster_pixels(matrix: &Halo1ShadowMatrix, view: &View) -> f32 {
    let delta = std::array::from_fn(|axis| matrix.position[axis] - view.position[axis]);
    halo1_level_of_detail_pixels(matrix.radius, dot(delta, view.forward), view.projection[1][1], view.size[1] as f32)
}

fn shadow_fade(pixels: f32, color: [f32; 3]) -> f32 {
    let dark = 1.0 - rgb_brightness_halo1(color);
    ((pixels - 30.0) / 15.0).clamp(0.0, 1.0) * ((dark - 0.19) / 0.11).clamp(0.0, 1.0)
}

/// The game's receiver reads the map from its top row (`v = 0.5 − 0.5·left`).
/// The casters' translated vertex stage turns y at its end, so our map's rows
/// run up: its `v` is one minus the game's.
fn map_rows_up(mut constants: [[f32; 4]; 5]) -> [[f32; 4]; 5] {
    let [x, y, z, w] = constants[1];
    constants[1] = [-x, -y, -z, 1.0 - w];
    constants
}

fn shadow_volume(matrix: &Halo1ShadowMatrix) -> ReceiverVolume {
    // Tag Test 0x830720 → 0x894360: the sphere for BSP splits and
    // cluster discovery is independent of the oriented receiver box.
    let axes = [matrix.up, matrix.forward, matrix.left];
    let r = matrix.radius;
    let lateral = |k: usize| matrix.forward[k].abs() + matrix.left[k].abs();
    let low = |k: usize| -0.5 * matrix.up[k];
    let high = |k: usize| 4.0 * matrix.up[k];
    let planes = std::array::from_fn(|index| {
        let axis = index / 2;
        // Negate native's inward planes for the outward-plane test.
        let n = axes[axis].map(|value| if index % 2 == 0 { -value } else { value });
        let offset = [0.5, 4.0, 1.0, 1.0, 1.0, 1.0][index] * r;
        let d = (0..3).map(|k| n[k] * matrix.position[k]).sum::<f32>() + offset;
        [n[0], n[1], n[2], d]
    });
    ReceiverVolume {
        sphere: BoundingSphere { center: matrix.position, radius: 4.0 * r },
        bounds: Aabb {
            min: std::array::from_fn(|k| {
                let along = if k == 2 { high(k) } else { low(k).min(high(k)) };
                matrix.position[k] + r * (along - lateral(k))
            }),
            max: std::array::from_fn(|k| {
                let along = if k == 2 { low(k) } else { low(k).max(high(k)) };
                matrix.position[k] + r * (along + lateral(k))
            }),
        },
        planes: Some(planes),
    }
}

impl FrameFeature<Halo1Game> for Halo1Shadows {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo1ViewState, out: &mut Halo1View) {
        out.shadows.draws = self.falling(cx, &mut state.light.shadows);
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        // A warm frame (all clusters) asks for the passes of every shadow.
        if cx.input.all_clusters || cx.game.halo1().is_some_and(|view| !view.shadows.draws.is_empty()) {
            for id in [TargetId::ShadowMap, TargetId::ShadowMapBlur] {
                out.push(TargetDesc::sized(id, FORMAT, [HALO1_SHADOW_MAP_SIZE; 2]));
            }
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(view) = cx.game.halo1() else { return };
        let apply = |draw: &ShadowDraw| {
            let bounds = draw.bounds;
            let matrix = Halo1ShadowMatrix {
                position: draw.view.position, radius: bounds.extents[1],
                up: bounds.forward, forward: bounds.left, left: bounds.up,
            };
            let color = draw.object.and_then(|object| match &cx.world.objects.row(object).light {
                ObjectLight::Halo1(light) => Some(light.lighting.shadow_color),
                _ => None,
            }).unwrap_or([1.0; 3]);
            let [r, g, b] = halo1_shadow_color_sent(color, draw.alpha);
            let material = CeReceiverMaterial { kind: CeReceiverKind::Shadow, spot: false };
            let overrides = material.draw(map_rows_up(matrix.receiver_constants()), [1.0 - r, 1.0 - g, 1.0 - b, 1.0], None);
            let indices = self.walls.receivers(&shadow_volume(&matrix), view.surfaces.as_deref(), &mut ReceiverGather::default()).indices;
            StageDesc {
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                // The receiver entry always samples the blurred map at s0.
                // The draw plan cannot infer reads from multi-entry materials.
                reads: vec![(BLUR, Read::Sample)],
                depth_read_only: true,
                ..StageDesc::draw(StageId::ShadowApply, DrawStage {
                    entry: material.entry(),
                    select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::Opaque },
                    indices: Some(indices), overrides: Some(Arc::new(overrides)), ..DrawStage::default()
                })
            }
        };
        let pass = ShadowPass {
            map: TargetId::ShadowMap, format: FORMAT,
            generate: ShadowGenerate { entry: SHADOW_GENERATE, state: None, clear: MAP_CLEAR },
            blur: &|draw| {
                let mut blur = self.blur_stage(&draw.view);
                blur.keep = Some(super::render_lightmap_shadows_halo2::projected_key(cx, draw));
                vec![blur]
            },
            apply: &apply,
        };
        shadow_stages(cx, &pass, &view.shadows.draws, &ShadowKeys::default(), Halo1Slot::Shadows, out);
    }

    /// The opening camera may see no shadow, and the first to fall in view
    /// would wait for its pipelines: one map of every caster in the level, its
    /// blur, and the receiver over every opaque surface.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(runs) = cx.game.halo1().and_then(|view| view.surfaces.as_ref()) else { return };
        if !cx.visible.set.instances.iter().any(|&(slot, _)| cx.world.instance(slot).tags.intersects(DrawableTags::SHADOW_CASTER)) {
            return;
        }
        out.push(Halo1Slot::Shadows, StageDesc {
            targets: TargetSet { color: vec![MAP], ..TargetSet::default() },
            clear: Some(MAP_CLEAR),
            ..StageDesc::draw(StageId::ShadowMap, DrawStage {
                entry: SHADOW_GENERATE,
                select: Select { tags: DrawableTags::SHADOW_CASTER, pass: PassFilter::All },
                ..DrawStage::default()
            })
        });
        out.push(Halo1Slot::Shadows, self.blur_stage(&cx.input.view));
        let material = CeReceiverMaterial { kind: CeReceiverKind::Shadow, spot: false };
        let overrides = material.draw([[0.0; 4]; 5], [1.0; 4], None);
        out.push(Halo1Slot::Shadows, StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            reads: vec![(BLUR, Read::Sample)],
            depth_read_only: true,
            ..StageDesc::draw(StageId::ShadowApply, DrawStage {
                entry: material.entry(),
                select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::Opaque },
                indices: Some(runs.indices(crate::render_methods::render_method_submit_halo1::LIGHTMAP)),
                overrides: Some(Arc::new(overrides)),
                ..DrawStage::default()
            })
        });
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
    }
}

/// The map starts clear: no caster, no shadow.
const MAP_CLEAR: ClearValues = ClearValues { color: Some([0.0; 4]), depth: None, stencil: None };

// Casters draw by their own pass's state (`render_method_submit_halo1::
// shadow`): no depth, red, green and blue written (0x6822E0), the back faces
// culled unless the shader is two-sided (0x6829AA). The map's camera is the
// game's own c13 to c16 (`Halo1ShadowMatrix::map_constants`, no mirror), drawn
// through the object stage and its y turn as the view's objects are, whose
// back cull is the game's counter-clockwise one: the same faces are culled.

impl LayerOutput for Halo1Shadows {
    fn rebase(&mut self, at: SceneBase) {
        self.blur.rebase(at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kits_blur_has_what_the_pass_sets() {
        crate::render::screen_postprocess_halo1::assert_kit_pass("convolution.vsh", BLUR_FILE, BLUR_ENTRY, 0, &BLUR_TAPS);
    }

    /// Sapien 0x6828F0 draws a part by its shader's own pass: one whose
    /// material has a [`SHADOW_GENERATE`] casts through it, holes and all, and
    /// one without (an environment, a decal, a transparent part) casts nothing,
    /// whatever its kind.
    #[test]
    fn a_part_casts_by_its_own_shadow_pass_alone() {
        use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
        use crate::render::render_mesh::PartKind;
        use crate::render_methods::render_method_submit::{MaterialId, MaterialPasses};
        use crate::render_methods::shader_pass::ShaderPass;
        use blam_shade::stage::ShaderStage;

        let pass = || {
            let text = "@vertex fn caster(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(position, 1.0); }";
            ShaderPass::wgsl(ShaderStage::wgsl("a caster", text, "caster"), None, &[]).entry(SHADOW_GENERATE).layout(position_layout().id())
        };
        let entry = |pass: Arc<dyn MaterialPasses>| MaterialEntry { passes: pass, origin: None, wants_scope_camera: false };
        let own = entry(pass().build().expect("the pass"));
        let opaque = crate::render_methods::render_method_submit_halo1::OPAQUE;
        let other = entry(pass().entry(opaque).build().expect("the pass"));
        let part = MeshPart::new(0, 3, MaterialId(0));
        let transparent = MeshPart { kind: PartKind::Transparent, ..part.clone() };
        assert_eq!(CeCasterRules.shape(&own, &part, DrawableTags::OBJECT), Some(CasterShape::Cutout));
        assert_eq!(CeCasterRules.shape(&other, &part, DrawableTags::OBJECT), None, "no shadow pass, no shadow");
        assert_eq!(CeCasterRules.shape(&own, &transparent, DrawableTags::OBJECT), Some(CasterShape::Cutout), "the material decides");
    }

    #[test]
    fn shadows_fade_by_projected_size_and_baked_darkness() {
        assert_eq!(shadow_fade(30.0, [0.0; 3]), 0.0);
        assert_eq!(shadow_fade(37.5, [0.0; 3]), 0.5);
        assert_eq!(shadow_fade(45.0, [0.85; 3]), 0.0);
        assert_eq!(shadow_fade(45.0, [0.0; 3]), 1.0);
    }

    /// Kit levels: a caster darkens the ground it falls on, and a caster the
    /// view does not render casts nothing.
    mod kit {
        use std::sync::Arc;

        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::objects::object_states::ObjectLight;
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_tags::game::GameId;

        use crate::harness::gates::compare;
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_frame_ids::StageId;
        use crate::render::render_scene_patch::{EditView, PlacementPose, placement_of};
        use crate::render::render_stages::StageView;
        use crate::render::render_visibility::VisibleSet;
        use crate::render::views::render_view_frame::{ViewFrame, ViewInput};

        const SIZE: [u32; 2] = [640, 360];
        const LSB: f32 = 1.0 / 255.0;
        const SHADOW: [StageId; 3] = [StageId::ShadowMap, StageId::ShadowBlurAcross, StageId::ShadowApply];

        fn input(shot: &WorldShot, position: [f32; 3], yaw: f32, pitch: f32) -> ViewInput {
            let camera = FlyingCamera { position: engine_point(position), yaw, pitch, ..FlyingCamera::default() };
            shot.input(camera.view(GameRules::of(Some(GameId::HaloCe)).camera, SIZE))
        }

        fn brightness(pixels: &[u8]) -> u64 {
            pixels.as_chunks::<4>().0.iter().map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2])).sum()
        }

        fn shadows_of(frame: &ViewFrame) -> usize {
            frame.game.halo1().map_or(0, |view| view.shadows.draws.len())
        }

        /// Blood Gulch's vehicles cast (`0x82FDE0`): from above a caster, a
        /// frame stages its map, blur and apply, and the picture is darker
        /// with them than without. The control: the map's draw left out (the
        /// map stays clear) changes nothing.
        #[test]
        fn ce_object_shadows_darken_the_structure() {
            let scenario = r"levels\test\bloodgulch\bloodgulch";
            let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { return };
            let casters: Vec<([f32; 3], f32)> = {
                let states = &shot.preview.world.objects;
                states.objects().iter().filter_map(|(object, _)| match &states.row(object).light {
                    ObjectLight::Halo1(light) if light.casts_shadow => states.lighting_sphere(object).map(|sphere| (sphere.center, sphere.radius)).filter(|(_, radius)| *radius > 0.0),
                    _ => None,
                }).take(8).collect()
            };
            assert!(!casters.is_empty(), "{scenario}: no object casts a shadow");
            let mut drawn = false;
            'casters: for (center, radius) in casters {
                for step in 0..4 {
                    let yaw = step as f32 * std::f32::consts::FRAC_PI_2;
                    let back = 3.0 * radius.max(0.5);
                    let position = [center[0] - back * yaw.cos(), center[1] - back * yaw.sin(), center[2] + back];
                    let looking = input(&shot, position, yaw, -std::f32::consts::FRAC_PI_4);
                    if shadows_of(&shot.frame(&looking)) == 0 {
                        continue;
                    }
                    let with = shot.draw(&looking);
                    assert!(with.stats.pipelines_failed == 0 && with.stats.errors.is_empty(), "{scenario}: {:?}", with.stats.errors);
                    let ids: Vec<StageId> = with.frame.stages.stages.iter().map(|stage| stage.id).collect();
                    let first = ids.iter().position(|id| *id == StageId::ShadowMap).expect("a shadow map");
                    assert_eq!(ids[first..first + 3], SHADOW, "{scenario}: {ids:?}");
                    // Casters cull by their own pass, as the game's shader
                    // does (0x6829AA): no state in its place.
                    let map = &with.frame.stages.stages[first];
                    let crate::render::render_stages::StageKind::Draw(draw) = &map.kind else { panic!("the map is a draw") };
                    assert!(draw.state_override.is_none(), "{scenario}: the map overrides its casters' state");
                    let without = shot.draw_changed(&looking, |frame| frame.stages.stages.retain(|stage| !SHADOW.contains(&stage.id)));
                    if compare(&with.ldr, &without.ldr, LSB).differing <= 30 {
                        continue;
                    }
                    assert!(brightness(&with.ldr) < brightness(&without.ldr), "{scenario}: a shadow darkens");
                    let unmapped = shot.draw_changed(&looking, |frame| {
                        for stage in frame.stages.stages.iter_mut().filter(|stage| SHADOW.contains(&stage.id)) {
                            // Drawn anew, not the map kept from the picture before.
                            stage.keep = None;
                        }
                        for stage in frame.stages.stages.iter_mut().filter(|stage| stage.id == StageId::ShadowMap) {
                            if let Some(own) = stage.view.as_mut() {
                                *own = Arc::new(StageView { view: own.view, visible: Some(VisibleSet::default()), viewport: own.viewport });
                            }
                        }
                    });
                    assert_eq!(compare(&unmapped.ldr, &without.ldr, LSB).differing, 0, "{scenario}: an empty shadow map darkens nothing");
                    drawn = true;
                    break 'casters;
                }
            }
            assert!(drawn, "{scenario}: no caster's shadow darkened the picture");
        }

        /// A shadow has its caster's shape and heading. From straight above
        /// Blood Gulch's warthogs, what a shadow darkens lies along the line
        /// of its warthog, moved by the sun. A map read upside down turns the
        /// shadow across it.
        #[test]
        fn a_warthogs_shadow_lies_along_it() {
            let scenario = r"levels\test\bloodgulch\bloodgulch";
            let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { return };
            let casters: Vec<([f32; 3], [f32; 2], [f32; 3])> = {
                let states = &shot.preview.world.objects;
                states.objects().iter().filter_map(|(object, row)| match &states.row(object).light {
                    ObjectLight::Halo1(light) if row.parent.is_none() && light.casts_shadow => {
                        let sphere = states.lighting_sphere(object).filter(|sphere| sphere.radius == 1.1)?;
                        Some((sphere.center, [row.transform[0], row.transform[1]], light.lighting.shadow_vector))
                    }
                    _ => None,
                }).collect()
            };
            assert!(!casters.is_empty(), "{scenario}: no warthog casts");
            const HEIGHT: f32 = 6.0;
            // A hair off straight down, which has no up.
            const PITCH: f32 = -1.55;
            let mut middles = Vec::new();
            for (center, heading, sun) in casters {
                let above = [center[0], center[1], center[2] + HEIGHT];
                let looking = input(&shot, above, 0.0, PITCH);
                let with = shot.draw(&looking);
                let without = shot.draw_changed(&looking, |frame| frame.stages.stages.retain(|stage| !SHADOW.contains(&stage.id)));
                let projection = looking.view.projection;
                // Where the sun moves the middle of the caster to on the ground.
                let moved = [0, 1].map(|axis| -sun[axis] / sun[2] * 0.6);
                let mut across = Vec::new();
                for (at, (a, b)) in with.ldr.as_chunks::<4>().0.iter().zip(without.ldr.as_chunks::<4>().0).enumerate() {
                    if i32::from(b[1]) - i32::from(a[1]) < 8 {
                        continue;
                    }
                    // Up is +x and right is -y; the picture's rows run up.
                    let (column, row) = (at % SIZE[0] as usize, at / SIZE[0] as usize);
                    let depth = HEIGHT + 0.6;
                    let x = (2.0 * (row as f32 + 0.5) / SIZE[1] as f32 - 1.0) / projection[1][1] * depth + depth / -PITCH.tan();
                    let y = -(2.0 * (column as f32 + 0.5) / SIZE[0] as f32 - 1.0) / projection[0][0] * depth;
                    across.push(((x - moved[0]) * heading[1] - (y - moved[1]) * heading[0]).abs());
                }
                if across.len() < 200 {
                    continue;
                }
                across.sort_by(f32::total_cmp);
                let middle = across[across.len() / 2];
                println!("warthog at {center:?} heading {heading:?}: the middle dark pixel is {middle} off its line");
                middles.push(middle);
            }
            assert!(!middles.is_empty(), "{scenario}: no warthog's shadow was seen");
            // About 0.22; 0.51 with the map upside down.
            let mean = middles.iter().sum::<f32>() / middles.len() as f32;
            assert!(mean < 0.35, "{scenario}: the shadows lie {mean} off their warthogs' lines");
        }

        /// While the gizmo drags a warthog, every frame throws its shadow from
        /// where it stands and lights it on by the game's step toward the light
        /// there; put back, it has the light it had.
        #[test]
        fn a_dragged_warthogs_shadow_goes_with_it() {
            let scenario = r"levels\test\bloodgulch\bloodgulch";
            let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { return };
            let states = &shot.preview.world.objects;
            let (object, slot, from) = states.objects().iter().find_map(|(object, row)| {
                let ObjectLight::Halo1(light) = &states.row(object).light else { return None };
                let sphere = states.lighting_sphere(object).filter(|sphere| sphere.radius == 1.1)?;
                (row.parent.is_none() && light.casts_shadow).then_some((object, placement_of(states.objects(), object)?, sphere.center))
            }).expect("a warthog casts");
            let light = states.row(object).light.clone();
            let mut pose = PlacementPose::of(shot.preview.level.as_ref().expect("a level").scenario.placements.get(slot.at()).expect("its placement"));
            // Clear of its old map, which is 1.1 to a side.
            pose.position[0] += 3.0;
            let back = PlacementPose { position: [pose.position[0] - 3.0, pose.position[1], pose.position[2]], ..pose };
            let drag = |shot: &mut WorldShot, pose| {
                let edit = {
                    let world = &shot.preview.world;
                    let view = EditView {
                        assets: Arc::clone(&world.assets),
                        instances: Arc::clone(&world.instances),
                        objects: Arc::clone(&world.objects),
                        level: shot.preview.level.clone(),
                    };
                    world.game.editor().expect("a level's editor").moved(&view, &[(slot, pose)])
                };
                shot.preview.world.edit(edit).expect("the drag");
                shot.preview.world.objects.row(object).light.clone()
            };
            let first = drag(&mut shot, pose);
            let mut last = first.clone();
            for _ in 0..80 {
                last = drag(&mut shot, pose);
            }
            let level = shot.preview.level.clone().expect("a level");
            let states = Arc::clone(&shot.preview.world.objects);
            let there = level.lighter.light_one(states.objects(), object, &states.row(object).transform);
            let of = |light: &ObjectLight| match light {
                ObjectLight::Halo1(light) => light.lighting.vertex_rows(),
                _ => panic!("no Halo CE light"),
            };
            let apart = |a: &ObjectLight, b: &ObjectLight| {
                of(a).iter().flatten().zip(of(b).iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
            };
            assert!(apart(&light, &there) > 0.001, "control: the light is another there");
            assert!(apart(&light, &first) > 0.0 && apart(&light, &first) < 0.05, "one step in the first frame");
            assert!(apart(&last, &there) < 0.001, "the light of its new place: {}", apart(&last, &there));
            let looking = input(&shot, [from[0] + 3.0, from[1], from[2] + 6.0], 0.0, -1.55);
            let frame = shot.frame(&looking);
            let draws = &frame.game.halo1().expect("a Halo CE frame").shadows.draws;
            let draw = draws.iter().find(|draw| draw.object == Some(object)).expect("the dragged warthog casts");
            for (axis, by) in [3.0, 0.0, 0.0].into_iter().enumerate() {
                let off = draw.view.position[axis] - from[axis] - by;
                assert!(off.abs() < 1e-3, "axis {axis}: the shadow is thrown {off} from the warthog");
            }
            assert_eq!(of(&drag(&mut shot, back)), of(&light), "put back, it has the light it had");
        }

        /// The game shadows only the objects its walk renders: from a10's
        /// corridor at (−36.59, −12.40, 0.90) no caster casts, though casters
        /// stand in the frustum beyond the walls. The control: Blood Gulch's
        /// warthog by the red base, seen from (22, −95, 4), keeps its shadow.
        #[test]
        fn a10_casts_no_shadow_of_an_object_it_does_not_render() {
            if let Some(mut shot) = WorldShot::level(GameId::HaloCe, r"levels\a10\a10", None) {
                let corridor = input(&shot, [-36.59, -12.40, 0.90], 4.71, -0.3);
                let frame = shot.frame(&corridor);
                assert_eq!(shadows_of(&frame), 0, "a10: the corridor renders no caster");
                assert!(!frame.stages.stages.iter().any(|stage| stage.id == StageId::ShadowApply));
            }
            if let Some(mut shot) = WorldShot::level(GameId::HaloCe, r"levels\test\bloodgulch\bloodgulch", None) {
                let base = input(&shot, [22.0, -95.0, 4.0], 0.9, -0.45);
                assert!(shadows_of(&shot.frame(&base)) > 0, "bloodgulch: a caster in plain view casts");
            }
        }
    }
}
