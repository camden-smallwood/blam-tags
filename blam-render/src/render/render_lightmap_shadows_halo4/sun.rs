//! Camera-local floating sun shadows for Halo 4 and Halo 2 Anniversary.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_sim::objects::object_definitions::ObjectDefinition;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_lightmap_shadows_halo4::{SLOPE_BIAS, SunCascades, sun_cascade};
use blam_sim::render::render_view::{View, invert};
use blam_sim::scenario::scenario::{FloatingShadowCascade, FloatingShadowSettings};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::tag_files::Tags;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{Aabb, Plane, SphereTest, dot, sphere_test, unit_above};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CullKey, DepthBiasKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::rasterizer::rasterizer_wgsl::{TO_CLIP_WGSL, WORLD_AT_WGSL};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, InstanceTable, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterMap, CasterSet, SHADOW_GENERATE, ShadowGenerate, map_key};
use crate::render::render_stages::{ClearValues, DrawStage, PassFilter, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet};
use crate::render::render_structure::{InstanceOrigin, SceneOrigins};
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenQuad, quad_pass, quad_values, screen_state};
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::gen3_entries::ALBEDO;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

use super::{DEPTH_FORMAT, H4Casters, MASK, read_flags};

const MAP: TargetRef = TargetRef::Frame(TargetId::SunShadowMap);
const SUN_AGREEMENT: f32 = 0.99;

/// Decode on the edit worker using the same tag snapshot that built the rows.
pub(crate) fn mark_floating_shadow_sources(tags: &Tags, definition: Option<&ObjectDefinition>, rows: &mut [Instance]) {
    if rows.iter().any(|row| row.tags.intersects(DrawableTags::OBJECT))
        && definition.is_some_and(|definition| read_flags(tags, definition).floating)
    {
        for row in rows.iter_mut().filter(|row| row.tags.intersects(DrawableTags::OBJECT)) {
            row.tags = row.tags.union(DrawableTags::H4_FLOATING_SHADOW_SOURCE);
        }
    }
}

fn update_flagged(flagged: &mut BTreeSet<ObjectIndex>, instances: &InstanceTable, edit: &EditReport) {
    for (object, slots) in &edit.placed {
        if slots.near.iter().chain(&slots.far).any(|&(slot, _)| instances.get(slot).tags.intersects(DrawableTags::H4_FLOATING_SHADOW_SOURCE)) {
            flagged.insert(*object);
        } else {
            flagged.remove(object);
        }
    }
}

fn shown_flagged<'a>(
    flagged: &'a BTreeSet<ObjectIndex>,
    states: &'a ObjectStates,
    planes: Option<&'a [Plane]>,
) -> impl Iterator<Item = ObjectIndex> + 'a {
    flagged.iter().copied().filter(move |&object| {
        if object.at() >= states.len() {
            return false;
        }
        planes.is_none_or(|planes| {
            // Deletion keeps the object's authored membership and caster slots.
            let row = states.row(object);
            row.shown && sphere_test(planes, &row.sphere) != SphereTest::Outside
        })
    })
}

struct BspShadow {
    index: BspIndex,
    /// The way sunlight travels.
    direction: [f32; 3],
    settings: FloatingShadowSettings,
    merged: Option<u32>,
    excluded: Arc<[u32]>,
}

pub struct H4SunShadows {
    bsps: Vec<BspShadow>,
    /// Only models marked for the independent floating map.
    flagged: BTreeSet<ObjectIndex>,
    casters: CasterSet,
    excluded_slots: OnceLock<BTreeMap<BspIndex, Vec<u32>>>,
    apply: ScreenQuad,
}

impl H4SunShadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let tag = cx.tags.tag((b"scnr", level.scenario.path.as_str())).ok();
        let throttle = tag.as_ref().and_then(|tag| {
            let reference = tag.root().reference("performance throttles")?;
            cx.tags.noted(cx.tags.tag(reference))
        }).or_else(|| {
            let globals = cx.tags.tag((b"matg", "globals\\globals")).ok()?;
            let rasterizer = cx.tags.tag(globals.root().reference("rasterizer_globals_ref")?).ok()?;
            cx.tags.tag(rasterizer.root().reference("default performance throttles")?).ok()
        });
        if throttle.as_ref().and_then(|tag| tag.root().elements("performance throttles").into_iter().next())
            .and_then(|set| set.read_real("floating shadow quality lod")).is_some_and(|quality| quality <= 0.0)
        {
            return Ok(None);
        }
        let mut bsps = Vec::new();
        let mut material = None;
        for bsp in &level.bsps {
            let Some(lightmap) = bsp.lightmap.as_ref().filter(|lightmap| lightmap.floating_shadows_enabled) else { continue };
            let Some(scenario) = level.scenario.bsps.get(usize::from(bsp.index)) else { continue };
            let Some((toward_sun, _)) = level.assembly.bsp(bsp.index).and_then(|bsp| bsp.sun) else { continue };
            let Some(direction) = unit_above(toward_sun.map(|axis| -axis), 1e-6) else { continue };
            let mut merged = None;
            let mut excluded = Arc::default();
            if let Some(mesh) = &lightmap.shadow_mesh {
                excluded = Arc::clone(&mesh.excluded_instances);
                if mesh.indices.count != 0 && !lightmap.flags.iter().any(|flag| flag.eq_ignore_ascii_case("disable shadow geometry")) {
                    let material = match material {
                        Some(material) => material,
                        None => {
                            let pass = merged_pass().map_err(LoadError::Failed)?;
                            let id = sink.material(MaterialEntry { passes: pass, origin: None, wants_scope_camera: false });
                            material = Some(id);
                            id
                        }
                    };
                    let [min, max] = mesh.bounds;
                    let id = sink.mesh(MeshDesc::new(position_layout(), mesh.vertices.clone(), mesh.indices.clone(),
                        vec![MeshPart::new(0, mesh.indices.count, material)], Aabb { min, max }));
                    merged = Some(sink.instance(Instance {
                        mesh: id, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None,
                        cubemap: None, fade: Default::default(), cluster: None, tags: DrawableTags::SHADOW_CASTER,
                        pick: PickId::NONE, object: None, parts: PartChoice::All, layer: Layer::Shadows,
                    }));
                }
            }
            bsps.push(BspShadow { index: bsp.index, direction, settings: scenario.floating_shadows, merged, excluded });
        }
        if !bsps.iter().any(|bsp| bsp.settings.cascades != 0) {
            return Ok(None);
        }
        let objects = cx.states.objects();
        let flags: Vec<_> = objects.definitions.iter().map(|definition| read_flags(cx.tags, definition).floating).collect();
        let flagged = objects.iter().filter_map(|(object, row)| {
            flags.get(row.definition? as usize).copied().unwrap_or(false).then_some(object)
        }).collect();
        let casters = CasterSet::load(cx, sink, &H4Casters, false);
        let point = SamplerState::point_clamp();
        let apply = quad_pass("Halo 4 sun shadow apply", 9, &[TextureKind::D2, TextureKind::D2], &format!("{WORLD_AT_WGSL}{APPLY_WGSL}"))
            .entry(SCREEN_QUAD).texture("scene_depth", MaterialTexture::frame(TargetRef::Depth, point))
            .texture("shadow_depth", MaterialTexture::frame(MAP, point))
            .state(PassState { write_mask: [wgpu::ColorWrites::RED.bits() as u8, 0, 0, 0], ..screen_state() })
            .build().map_err(LoadError::Failed)?;
        Ok(Some(Self { bsps, flagged, casters, excluded_slots: OnceLock::new(), apply: ScreenQuad::new(sink, SCREEN_QUAD, apply) }))
    }

    fn camera_bsp(&self, index: Option<BspIndex>) -> Option<&BspShadow> {
        self.bsps.iter().find(|bsp| Some(bsp.index) == index)
    }

    fn excluded(&self, origins: &SceneOrigins) -> &BTreeMap<BspIndex, Vec<u32>> {
        self.excluded_slots.get_or_init(|| {
            let mut lists = BTreeMap::<_, Vec<_>>::new();
            for (slot, origin) in (0..).zip(&origins.instances) {
                let InstanceOrigin::Instance { bsp, index } = *origin else { continue };
                if self.camera_bsp(Some(bsp)).is_some_and(|row| row.excluded.contains(&u32::from(index))) {
                    lists.entry(bsp).or_default().push(slot);
                }
            }
            lists
        })
    }
}

impl FrameFeature<Halo4Game> for H4SunShadows {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo4ViewState, out: &mut Halo4View) {
        let Some(bsp) = self.camera_bsp(cx.visible.and_then(|visible| visible.start.map(|cluster| cluster.bsp))) else { return };
        out.shadows.sun = cascades(&cx.input.view, bsp.direction, &bsp.settings);
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if let Some(cascades) = cx.game.halo4().and_then(|view| view.shadows.sun.as_ref()) {
            out.push(TargetDesc::sized(TargetId::SunShadowMap, DEPTH_FORMAT, [cascades.side; 2]));
        } else if cx.input.all_clusters {
            out.push(TargetDesc::sized(TargetId::SunShadowMap, DEPTH_FORMAT, [800; 2]));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(cascades) = cx.game.halo4().and_then(|view| view.shadows.sun.as_ref())
            && let Some(camera) = self.camera_bsp(cx.visible.start.map(|cluster| cluster.bsp))
        {
            self.emit(cx, out, camera, cascades, false);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        // All cascades use the same pipeline formats. One uncropped set of
        // casters covers every BSP, even from a camera outside the map.
        if let Some(camera) = self.bsps.iter().find(|bsp| bsp.settings.cascades != 0)
            && let Some(maps) = cascades(&cx.input.view, camera.direction, &camera.settings)
        {
            self.emit(cx, out, camera, &maps, true);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
        update_flagged(&mut self.flagged, cx.world.instances, edit);
    }
}

impl H4SunShadows {
    fn emit(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>, camera: &BspShadow, cascades: &SunCascades, warm: bool) {
        let Some(inverse) = invert(&cx.input.view.view_projection()) else { return };
        let agreeing: Vec<_> = self.bsps.iter().filter(|bsp| warm || dot(bsp.direction, camera.direction) >= SUN_AGREEMENT).collect();
        let excluded = self.excluded(&cx.world.assets.origins);
        let meshes: Vec<_> = agreeing.iter().filter_map(|bsp| bsp.merged).collect();
        let taps = match camera.settings.quality { 1 => 12.0, 2 => 6.0, _ => 8.0 };
        let frustums = frustums(&camera.settings);

        // A closer cascade replaces the outer result only inside its own box.
        for (&view, frustum) in cascades.views.iter().zip(frustums).rev() {
            let planes = view.frustum();
            let mut flagged = Vec::new();
            for object in shown_flagged(&self.flagged, cx.world.objects, (!warm).then_some(planes.as_slice())) {
                flagged.extend(self.casters.of_object(object).iter().copied().filter(|&slot| cx.input.shows(cx.world, slot)));
            }
            let individual: Vec<_> = agreeing.iter().filter_map(|bsp| excluded.get(&bsp.index)).flatten().copied()
                .filter(|&slot| warm || sphere_test(&planes, &cx.world.sphere(slot)) != SphereTest::Outside).collect();
            let state = PassState { depth_write: true, cull: CullKey::NONE, bias: DepthBiasKey::new(0, -SLOPE_BIAS),
                write_mask: [0; 4], ..PassState::default() };
            let generate = ShadowGenerate { entry: SHADOW_GENERATE, state: Some(state.clone()),
                clear: ClearValues { depth: Some(DEPTH_CLEAR), ..ClearValues::default() } };
            let map = CasterMap { id: StageId::SunShadowMap, map: TargetId::SunShadowMap, format: DEPTH_FORMAT,
                generate: &generate, view, side: cascades.side, casters: &meshes };
            let key = map_key(cx.world, &view, cascades.side, camera.index, &meshes);
            let mut merged = map.stage(cx, key);
            if !individual.is_empty() || !flagged.is_empty() {
                merged.keep = None;
            }
            out.push(Halo4Slot::FloatingShadows, merged);
            if !individual.is_empty() {
                // These were left out of the merged Lbsp mesh precisely to
                // retain their own material's cutout (Sapien 0x140C2FC30).
                let visible = VisibleSet {
                    instances: individual.into_iter().map(|slot| (slot, 1.0)).collect(),
                    ..VisibleSet::default()
                };
                out.push(Halo4Slot::FloatingShadows, StageDesc {
                    targets: TargetSet { depth: Some(MAP), ..TargetSet::default() },
                    view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: Some([0, 0, cascades.side, cascades.side]) })),
                    ..StageDesc::draw(StageId::SunShadowMap, DrawStage {
                        select: Select { tags: DrawableTags::INSTANCE, pass: PassFilter::Opaque },
                        entry: ALBEDO, state_override: Some(state), ..DrawStage::default()
                    })
                });
            }
            if !flagged.is_empty() {
                let flags = CasterMap { casters: &flagged, ..map };
                let key = map_key(cx.world, &view, cascades.side, camera.index, &flagged);
                out.push(Halo4Slot::FloatingShadows, StageDesc { clear: None, keep: None, ..flags.stage(cx, key) });
            }
            let rows = inverse.into_iter().chain(view.view_projection())
                .chain([[frustum.bias, frustum.filter_width, taps, cascades.side as f32]]).collect();
            out.push(Halo4Slot::FloatingShadows, self.apply.draw(StageId::SunShadowApply, &cx.input.view,
                TargetSet { color: vec![MASK], ..TargetSet::default() }, &[TargetRef::Depth, MAP], quad_values(rows)));
            if warm {
                break;
            }
        }
    }
}

fn frustums(settings: &FloatingShadowSettings) -> std::slice::Iter<'_, FloatingShadowCascade> {
    settings.frustums[..usize::from(settings.cascades).min(4)].iter()
}

fn cascades(camera: &View, direction: [f32; 3], settings: &FloatingShadowSettings) -> Option<SunCascades> {
    let side = if settings.resolution == 0 { 512 } else { 800 };
    let mut views = Vec::new();
    let mut splits = Vec::new();
    for frustum in frustums(settings) {
        // The look-ahead is horizontal; sun offset moves the whole
        // projection back toward the light (Sapien 0x140C37660).
        let horizontal = [camera.forward[0], camera.forward[1], 0.0];
        let focus = std::array::from_fn(|axis| camera.position[axis] + horizontal[axis] * frustum.offset - direction[axis] * frustum.sun_offset);
        let view = sun_cascade(focus, direction, frustum.half_width, frustum.length, side)?;
        views.push(view);
        splits.push(frustum.half_width);
    }
    (!views.is_empty()).then_some(SunCascades { views, splits, direction, side })
}

fn merged_pass() -> Result<Arc<ShaderPass>, String> {
    let source = format!(r"{DRAW_WGSL}{TO_CLIP_WGSL}
@vertex fn vs_sun(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {{
    return to_clip(view.view_projection * vec4<f32>(position, 1.0));
}}");
    ShaderPass::wgsl(ShaderStage::wgsl("Halo 4 merged sun caster", source, "vs_sun"), None, &[])
        .layout(position_layout().id()).entry(SHADOW_GENERATE).state(PassState::depth_only()).build()
}

const APPLY_WGSL: &str = r"
@group(1) @binding(0) var scene_depth: texture_depth_2d;
@group(1) @binding(2) var shadow_depth: texture_depth_2d;

// Unit disk offsets from shadow_apply_poisson.fx.
const POISSON = array<vec2<f32>, 12>(
    vec2<f32>(-0.326212, -0.40581), vec2<f32>(-0.840144, -0.07358),
    vec2<f32>(-0.695914, 0.457137), vec2<f32>(-0.203345, 0.620716),
    vec2<f32>(0.96234, -0.194983), vec2<f32>(0.473434, -0.480026),
    vec2<f32>(0.519456, 0.767022), vec2<f32>(0.185461, -0.893124),
    vec2<f32>(0.507431, 0.064425), vec2<f32>(0.89642, 0.412458),
    vec2<f32>(-0.32194, -0.932615), vec2<f32>(-0.791559, -0.59771));

@fragment fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let depth = textureLoad(scene_depth, vec2<i32>(frag.xy), 0);
    if depth <= 0.0 { discard; }
    let inverse = mat4x4<f32>(rows[0], rows[1], rows[2], rows[3]);
    let light = mat4x4<f32>(rows[4], rows[5], rows[6], rows[7]);
    let world = world_at(inverse, frag.xy, depth);
    let projected = light * vec4<f32>(world, 1.0);
    let c = projected.xyz / projected.w;
    if any(abs(c.xy) >= vec2<f32>(1.0)) || c.z <= 0.0 || c.z >= 1.0 { discard; }
    let settings = rows[8];
    let side = i32(settings.w);
    let origin = (c.xy + vec2<f32>(1.0)) * settings.w * 0.5;
    let count = u32(settings.z);
    let angle = 3.14159 * fract(frag.x * 123.456 + frag.y * 321.321);
    let rotation = vec2<f32>(cos(angle), sin(angle));
    var lit = 0.0;
    for (var tap = 0u; tap < count; tap++) {
        let offset = POISSON[tap] * settings.y;
        let rotated = vec2<f32>(dot(rotation, vec2<f32>(offset.x, -offset.y)), dot(rotation, offset.yx));
        let sample = vec2<i32>(floor(origin + rotated));
        let z = textureLoad(shadow_depth, clamp(sample, vec2<i32>(0), vec2<i32>(side - 1)), 0);
        lit += step(z, c.z + settings.x);
    }
    return vec4<f32>(lit / settings.z, 0.0, 0.0, 0.0);
}";

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::animations::clip_poses::ObjectClips;
    use blam_sim::objects::object_placement::{LevelObjects, test_placed_object};
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;
    use blam_tags::{TagFieldData, TagFile, TagReferenceData};
    use crate::render::render_mesh::MeshId;
    use crate::render::render_object_layer::ObjectSlots;

    fn floating_shadow_tags(game: GameId) -> Tags {
        let directory = test_kits::definitions_root().join(game.as_str());
        let scenery = |model: &str| {
            let mut tag = TagFile::new(directory.join("scenery.json")).unwrap();
            let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"hlmt"), model.to_owned())) };
            tag.root_mut().field_path_mut("object/model").unwrap().set(TagFieldData::TagReference(reference)).unwrap();
            tag
        };
        let mut flagged = TagFile::new(directory.join("model.json")).unwrap();
        flagged.root_mut().field_mut("flags").unwrap().flag_mut("should include model in floating shadow").unwrap().set(true).unwrap();
        let ordinary = TagFile::new(directory.join("model.json")).unwrap();
        test_kits::documents(game, vec![
            (b"hlmt", "flagged", flagged), (b"hlmt", "ordinary", ordinary),
            (b"scen", "flagged", scenery("flagged")), (b"scen", "ordinary", scenery("ordinary")),
        ]).tags()
    }

    #[test]
    fn floating_casters_follow_add_replace_remove_and_undo_in_both_games() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let tags = floating_shadow_tags(game);
            let flagged_definition = tags.runtime::<ObjectDefinition>((b"scen", "flagged"), &()).unwrap();
            let ordinary_definition = tags.runtime::<ObjectDefinition>((b"scen", "ordinary"), &()).unwrap();
            assert!(read_flags(&tags, &flagged_definition).floating);
            assert!(!read_flags(&tags, &ordinary_definition).floating);
            let row = |object, definition: &ObjectDefinition| {
                let mut rows = [Instance {
                    mesh: MeshId(0), transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None,
                    cubemap: None, fade: Default::default(), cluster: None, tags: DrawableTags::OBJECT,
                    pick: PickId::NONE, object: Some(object), parts: PartChoice::All, layer: Layer::Objects,
                }];
                mark_floating_shadow_sources(&tags, Some(definition), &mut rows);
                let [row] = rows;
                row
            };
            let placed = |object, slot| (object, ObjectSlots { near: vec![(slot, 0)], ..ObjectSlots::default() });
            let replaced = ObjectIndex(0);
            let added = ObjectIndex(1);
            let restored = ObjectIndex(2);
            let mut instances = InstanceTable::from_rows(vec![row(replaced, &ordinary_definition)]);
            let mut membership = BTreeSet::new();
            let mut casters = CasterSet::default();
            let mut states = ObjectStates::new(Arc::new(LevelObjects {
                game,
                objects: (0..3).map(|index| {
                    let mut row = test_placed_object(index, "", IDENTITY_TRANSFORM);
                    row.root = ObjectIndex(index);
                    row
                }).collect(),
                ..LevelObjects::default()
            }), &ObjectClips::new(&tags));
            let fresh = |objects: &[(ObjectIndex, &ObjectDefinition)]| objects.iter()
                .filter_map(|&(object, definition)| read_flags(&tags, definition).floating.then_some(object))
                .collect::<Vec<_>>();
            let visible = |membership: &BTreeSet<ObjectIndex>, states: &ObjectStates| {
                shown_flagged(membership, states, Some(&[])).collect::<Vec<_>>()
            };
            assert_eq!(visible(&membership, &states), fresh(&[(replaced, &ordinary_definition)]));

            let slot = instances.push(row(added, &flagged_definition), &[]);
            let edit = EditReport { added: slot..slot + 1, placed: vec![placed(added, slot)], ..EditReport::default() };
            casters.edited(&instances, &edit);
            update_flagged(&mut membership, &instances, &edit);
            assert_eq!(casters.of_object(added), &[slot]);
            assert_eq!(visible(&membership, &states), fresh(&[(replaced, &ordinary_definition), (added, &flagged_definition)]));

            let edit = EditReport { rows: vec![0], placed: vec![placed(replaced, 0)], ..EditReport::default() };
            for definition in [flagged_definition.as_ref(), ordinary_definition.as_ref()] {
                instances.replace(0, row(replaced, definition));
                update_flagged(&mut membership, &instances, &edit);
                assert_eq!(visible(&membership, &states), fresh(&[(replaced, definition), (added, &flagged_definition)]));
            }

            states.set_shown(added, false);
            let edit = EditReport { objects: vec![added], ..EditReport::default() };
            update_flagged(&mut membership, &instances, &edit);
            assert_eq!(casters.of_object(added), &[slot]);
            assert_eq!(visible(&membership, &states), fresh(&[(replaced, &ordinary_definition)]));

            let slot = instances.push(row(restored, &flagged_definition), &[]);
            let edit = EditReport { added: slot..slot + 1, placed: vec![placed(restored, slot)], ..EditReport::default() };
            casters.edited(&instances, &edit);
            update_flagged(&mut membership, &instances, &edit);
            assert_eq!(casters.of_object(restored), &[slot]);
            assert_eq!(visible(&membership, &states), fresh(&[(replaced, &ordinary_definition), (restored, &flagged_definition)]));
        }
    }

    #[test]
    fn floating_shadows_follow_the_camera_bsps_authored_size() {
        let mut settings = FloatingShadowSettings {
            cascades: 2, resolution: 1,
            frustums: [FloatingShadowCascade { half_width: 3.0, length: 20.0, ..FloatingShadowCascade::default() }; 4],
            ..FloatingShadowSettings::default()
        };
        settings.frustums[1].half_width = 6.0;
        let eye = View { forward: [1.0, 0.0, 0.0], ..View::default() };
        let cascades = cascades(&eye, [0.0, 0.0, -1.0], &settings).expect("two authored cascades");
        assert_eq!(cascades.splits, [3.0, 6.0]);
        assert!(cascades.views.iter().all(|view| view.size == [800; 2]));
        assert_eq!(cascades.receiver_frustum().map(|(_, extents)| extents), Some([10.0, 6.0]));
        assert!(cascades.views[0].clip([3.5, 0.0, 0.0])[1].abs() > 1.0);
        assert!(cascades.views[1].clip([3.5, 0.0, 0.0])[1].abs() < 1.0);
    }
}
