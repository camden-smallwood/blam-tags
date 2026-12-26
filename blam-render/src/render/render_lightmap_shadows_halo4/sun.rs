//! Camera-local floating sun shadows for Halo 4 and Halo 2 Anniversary.
//!
//! For each cascade a map of the level (Sapien `0x140C37D90`: the merged mesh with
//! `shadow_geometry.fx`, what was left out of it with its own materials), then
//! the cascade's box, marked and applied as an object's is, with a
//! `shadow_apply_poisson` shader (`0x140C3A780`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, HALO4_SHADOW_APPLY_162, HALO4_SHADOW_APPLY_181, HALO4_SHADOW_APPLY_182, HALO4_SHADOW_GEOMETRY,
};
use blam_sim::objects::object_definitions::ObjectDefinition;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_lightmap_shadows_halo4::{SLOPE_BIAS, SunCascades, sun_cascade};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario::{FloatingShadowCascade, FloatingShadowSettings};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::tag_files::Tags;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{Aabb, Plane, SphereTest, dot, sphere_test, unit_above};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, DepthBiasKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, InstanceTable, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lights_halo4::shadows::POISSON_TAPS;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterMap, CasterSet, SHADOW_GENERATE, ShadowGenerate, map_key, turn_depth};
use crate::render::render_stages::{
    ClearValues, DrawOverrides, DrawStage, OverrideValue, PassFilter, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_structure::{InstanceOrigin, SceneOrigins};
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess::screen_state;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::shader_pass::ShaderPass;

use super::{BOX_PLACE, DEPTH_FORMAT, H4Casters, MaskBoxes, PARAMETERS, PIXEL_SIZE, apply_pass, box_place, position_pass, read_flags, shadow_parameters};

const MAP: TargetRef = TargetRef::Frame(TargetId::SunShadowMap);
const SUN_AGREEMENT: f32 = 0.99;

/// The shaders by the number of taps, in the order of the box's applies: 12 for
/// a level whose `floating shadow quality` is 1, 6 for 2, else 8 (`0x140C3A780`).
const APPLIES: [EngineShaderId; 3] = [HALO4_SHADOW_APPLY_162, HALO4_SHADOW_APPLY_182, HALO4_SHADOW_APPLY_181];
/// The taps of the first two (`0x140C98B10`); the last has [`POISSON_TAPS`].
const TWELVE_TAPS: [[f32; 2]; 12] = [
    [-0.791_559, 0.597_71],
    [0.519_456, -0.767_022],
    [-0.695_914, -0.457_137],
    [0.473_434, 0.480_026],
    [-0.326_212, 0.405_81],
    [-0.203_345, -0.620_716],
    [-0.321_94, 0.932_615],
    [0.962_34, 0.194_983],
    [0.896_42, -0.412_458],
    [0.185_461, 0.893_124],
    [-0.840_144, 0.073_58],
    [0.507_431, -0.064_425],
];
const SIX_TAPS: [[f32; 2]; 6] = [
    [0.405_152_4, -0.421_201_9],
    [0.445_089, 0.768_058_2],
    [-0.566_826, -0.808_657_1],
    [-0.060_729_87, 0.246_405_1],
    [-0.740_131_1, -0.115_651_8],
    [-0.227_644_5, 0.970_000_3],
];

/// Which of [`APPLIES`], and its taps.
fn apply_of(quality: u8) -> (u16, &'static [[f32; 2]]) {
    match quality {
        1 => (0, &TWELVE_TAPS),
        2 => (1, &SIX_TAPS),
        _ => (2, &POISSON_TAPS),
    }
}

/// `ps_midgraph_poisson_shadow_info` and `_taps` for a map of `side` texels
/// (`0x140C98E80`). `width`: how many texels the taps reach.
fn poisson_values(taps: &[[f32; 2]], width: f32, bias: f32, side: u32) -> ([f32; 4], [[f32; 4]; 12]) {
    let surface = side.max(1) as f32;
    let scale = width / surface;
    let mut rows = [[0.0; 4]; 12];
    for (row, [x, y]) in rows.iter_mut().zip(taps) {
        *row = [x * scale, y * scale, x * scale, -y * scale];
    }
    ([scale, bias, width, surface], rows)
}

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
    boxes: MaskBoxes,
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
                            let pass = match merged_pass(cx.materials()?) {
                                Ok(pass) => pass,
                                Err(why) => return Ok(missing(cx, &why)),
                            };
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
        let materials = cx.materials()?;
        let boxes = match apply_passes(materials).and_then(|applies| MaskBoxes::load(materials, sink, applies)) {
            Ok(boxes) => boxes,
            Err(why) => return Ok(missing(cx, &why)),
        };
        let casters = CasterSet::load(cx, sink, &H4Casters, false);
        Ok(Some(Self { bsps, flagged, casters, excluded_slots: OnceLock::new(), boxes }))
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
        let eye = &cx.input.view;
        let seen = self.boxes.0.seen_from(eye);
        let agreeing: Vec<_> = self.bsps.iter().filter(|bsp| warm || dot(bsp.direction, camera.direction) >= SUN_AGREEMENT).collect();
        let excluded = self.excluded(&cx.world.assets.origins);
        let meshes: Vec<_> = agreeing.iter().filter_map(|bsp| bsp.merged).collect();
        let (apply, taps) = apply_of(camera.settings.quality);
        let frustums = frustums(&camera.settings);

        // A closer cascade replaces the outer result only inside its own box.
        for (cascade, frustum) in cascades.views.iter().zip(frustums).rev() {
            let planes = cascade.frustum();
            // The map holds 0 at the light and 1 at the far end, as its
            // shaders read it.
            let mut view = *cascade;
            turn_depth(&mut view.projection);
            let mut flagged = Vec::new();
            for object in shown_flagged(&self.flagged, cx.world.objects, (!warm).then_some(planes.as_slice())) {
                flagged.extend(self.casters.of_object(object).iter().copied().filter(|&slot| cx.input.shows(cx.world, slot)));
            }
            let individual: Vec<_> = agreeing.iter().filter_map(|bsp| excluded.get(&bsp.index)).flatten().copied()
                .filter(|&slot| warm || sphere_test(&planes, &cx.world.sphere(slot)) != SphereTest::Outside).collect();
            let state = PassState { depth_write: true, depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual), cull: CullKey::NONE,
                bias: DepthBiasKey::new(0, SLOPE_BIAS), write_mask: [0; 4], ..PassState::default() };
            let generate = ShadowGenerate { entry: SHADOW_GENERATE, state: Some(state.clone()),
                clear: ClearValues { depth: Some(1.0), ..ClearValues::default() } };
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
                // retain their own material's cutout: the game draws them in
                // its pass 3, `shadow_generate` (Sapien 0x140C2FC30).
                let visible = VisibleSet {
                    instances: individual.into_iter().map(|slot| (slot, 1.0)).collect(),
                    ..VisibleSet::default()
                };
                out.push(Halo4Slot::FloatingShadows, StageDesc {
                    targets: TargetSet { depth: Some(MAP), ..TargetSet::default() },
                    view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: Some([0, 0, cascades.side, cascades.side]) })),
                    ..StageDesc::draw(StageId::SunShadowMap, DrawStage {
                        select: Select { tags: DrawableTags::INSTANCE, pass: PassFilter::Opaque },
                        entry: SHADOW_GENERATE, state_override: Some(state), ..DrawStage::default()
                    })
                });
            }
            if !flagged.is_empty() {
                let flags = CasterMap { casters: &flagged, ..map };
                let key = map_key(cx.world, &view, cascades.side, camera.index, &flagged);
                out.push(Halo4Slot::FloatingShadows, StageDesc { clear: None, keep: None, ..flags.stage(cx, key) });
            }
            let bounds = SunCascades::box_of(cascade);
            let (info, taps) = poisson_values(taps, frustum.filter_width, frustum.bias, cascades.side);
            let texel = 1.0 / cascades.side.max(1) as f32;
            let values = Arc::new(DrawOverrides {
                values: vec![
                    (None, BOX_PLACE, OverrideValue::Rows(Arc::new(box_place(&bounds)))),
                    (None, PARAMETERS, OverrideValue::Rows(Arc::new(shadow_parameters(eye, &view, cascades.side)))),
                    (None, PIXEL_SIZE, OverrideValue::Vec4([texel, texel, 0.0, 0.0])),
                    (None, POISSON_INFO, OverrideValue::Vec4(info)),
                    (None, POISSON_ROWS, OverrideValue::Rows(Arc::new(taps))),
                ],
                ..DrawOverrides::default()
            });
            out.push(Halo4Slot::FloatingShadows, self.boxes.marks(&seen, &values));
            out.push(Halo4Slot::FloatingShadows, StageDesc { id: StageId::SunShadowApply, ..self.boxes.apply(&seen, apply, &values, MAP) });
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

/// The merged mesh of a BSP, whose vertices are in the world.
pub(super) fn merged_pass(cx: &MaterialBuild<'_>) -> Result<Arc<ShaderPass>, String> {
    let still = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    position_pass(cx, HALO4_SHADOW_GEOMETRY, still)?.entry(SHADOW_GENERATE).state(PassState::depth_only()).build()
}

const POISSON_INFO: &str = "ps_midgraph_poisson_shadow_info";
const POISSON_ROWS: &str = "ps_midgraph_poisson_shadow_taps";

/// [`APPLIES`]. A closer cascade takes the place of what the outer ones left in
/// the red channel.
pub(super) fn apply_passes(cx: &MaterialBuild<'_>) -> Result<Vec<Arc<ShaderPass>>, String> {
    let state = PassState { cull: CullKey::FRONT, write_mask: [wgpu::ColorWrites::RED.bits() as u8, 0, 0, 0], ..screen_state() };
    APPLIES.into_iter().map(|shader| apply_pass(cx, shader, MAP, SamplerState::point_clamp(), &state)).collect()
}

/// No floating shadows: the kit's shaders are of no use.
fn missing(cx: &LoadCx<'_>, why: &str) -> Option<H4SunShadows> {
    cx.note(format!(r"no floating sun shadows (material_shaders\explicit_shaders\shadows): {why}"));
    None
}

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

    /// `shadow_apply_poisson.fx` turns a tap by `(dot(turn, tap.xw), dot(turn,
    /// tap.yx))`: with these rows a turn keeps its length.
    #[test]
    fn the_taps_turn_round_their_middle() {
        for (quality, count) in [(0, 8), (1, 12), (2, 6)] {
            let (apply, taps) = apply_of(quality);
            assert_eq!((taps.len(), usize::from(apply) < APPLIES.len()), (count, true));
            let (info, rows) = poisson_values(taps, 3.0, 0.002, 800);
            assert_eq!(info, [3.0 / 800.0, 0.002, 3.0, 800.0]);
            assert!(rows[count..].iter().all(|row| *row == [0.0; 4]));
            let (sin, cos) = 1.0_f32.sin_cos();
            for (row, [x, y]) in rows.iter().zip(taps) {
                let turned = [cos * row[0] + sin * row[3], cos * row[1] + sin * row[0]];
                let expected = [(cos * x - sin * y) * info[0], (cos * y + sin * x) * info[0]];
                assert!((0..2).all(|axis| (turned[axis] - expected[axis]).abs() < 1e-7), "{turned:?} for {expected:?}");
            }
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
