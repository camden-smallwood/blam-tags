//! What Reach's frame draws of its own: its two surfaces, the passes of the
//! structure, the objects and the sky over them, and the stipple pattern that
//! fading instances are tested against. The rest comes from the features that
//! [`ReachFrame`](super::ReachFrame) lists; [`ReachSlot`] orders them all.
//!
//! An opaque part is lit in one of two ways (MCC reach_tag_test `0x1408371C0`):
//!
//! - In one pass, color and normal at once: what cannot take two passes
//!   (foliage), and every placed instance far enough from the camera
//!   ([`Surfaces::choose`]). The single-pass mask then carries this picture into
//!   the light (Sapien, explicit shader 144).
//! - In two: albedo and normal without a clear, so that the pixels of the single
//!   pass survive (Sapien `0x140B72E20`); then, after decals and shadows, the
//!   baked light, which reads both.
//!
//! See-through parts come late: the sky's own first, in a sort of their own,
//! then everybody else's together with the effects.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::render_active_camo_reach::{ReachCamo, ReachCamoDraw};
use blam_sim::render_methods::render_method_forms::ExternTexture;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::effect_decals_reach::EffectDecals;
use blam_sim::structures::structure_instance_group_visibility_reach::instance_draws_single_pass;
use blam_tags::math::real_math::BoundingSphere;

use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, HDR_FORMAT};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_stipple_reach::{SINGLE_PASS_BITS, StipplePattern, WHOLE_LEVEL, fade_byte};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lightmap_shadows_reach::ReachShadows;
use crate::render::render_lights_reach::moving_light_spheres;
use crate::render::render_mesh::{MeshDesc, MeshId, PartKind};
use crate::render::render_objects_reach::{FUR_ALBEDO, FUR_LIT, FUR_MASK};
use crate::render::render_picking::Picked;
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_stages::{
    ClearValues, DrawOrder, DrawOverrides, DrawStage, FrameHook, HookContext, OverrideValue, PassFilter, Read, Select, StageDesc, StageKind, StageParts, StageView, StippleDraw,
    StippleMode, TargetDesc, TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_structure::{InstanceOrigin, StructureLayer};
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render::views::game_views::{ReachGame, ReachView, ReachViewState};
use crate::render_methods::gen3_entries::{ALBEDO, CAMO, CAMO_OPAQUE, DECAL, LIT, SINGLE_PASS, SINGLE_PASS_FAR, Z_PREPASS};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialTexture, VertexKind};

const ALBEDO_TARGET: TargetRef = TargetRef::Frame(TargetId::Albedo);
const NORMAL_TARGET: TargetRef = TargetRef::Frame(TargetId::Normal);
const CAMO_SOURCE: TargetRef = TargetRef::Frame(TargetId::CamoLight);

/// Clusters and what is placed in them.
const LEVEL: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE);
const MODELS: DrawableTags = DrawableTags::OBJECT.union(DrawableTags::SKY);
const SURFACES: DrawableTags = LEVEL.union(MODELS);

/// The stencil bit that keeps the structure's decals off objects
/// (`c_object_renderer::setup_per_object_render_state`, MCC `0x140885320`).
const OBJECT_BIT: u32 = 0x20;
/// What a model's own decals test against (stencil mode 31, `sub_140881EA0`).
const OBJECT_DECAL_REFERENCE: u32 = 0x80;
/// Default reference of Reach stencil modes 0x1D and 0x1E (Sapien's table
/// at 0x1423C5AE0); the coat sets this bit and the mask tests and clears it.
const FUR_STENCIL_REFERENCE: u32 = 0x10;

/// The baked light in the order of `render_static_lighting` (Sapien
/// `0x140B74900`): objects with their coat (`0x140BB19A0`), the structure
/// (`0x140B66B60`), the sky (`0x140BB2AC0`). The albedo goes the other way,
/// structure first (`0x140B72E20`). The order shows where two of them lie at
/// one depth: the lit pass takes equal depth and leaves it alone
/// (`0x140B409B0`, mode 1), so the later one's light stays. Holes do not ask
/// for it: a lit draw clips by its own alpha test, as its albedo draw does
/// (`calc_alpha_test_ps` in the kit's `entry_points`).
const LIT_ORDER: [(DrawableTags, u32, EntryName); 4] = [
    (DrawableTags::OBJECT, OBJECT_BIT | WHOLE_LEVEL, LIT),
    (DrawableTags::OBJECT, OBJECT_BIT | WHOLE_LEVEL, FUR_LIT),
    (LEVEL, WHOLE_LEVEL, LIT),
    (DrawableTags::SKY, OBJECT_BIT | WHOLE_LEVEL, LIT),
];

/// A structure instance hides others worth a depth pass: whole, larger than 0.4
/// world units, nearer than 30 and not small in the picture (reach_tag_test
/// `0x1404726E0`, read by `0x14080BF10`; the branch without counted pixels,
/// `0x140869A90`).
fn hides_others(sphere: &BoundingSphere, eye: [f32; 3], fade: f32) -> bool {
    let distance = distance_squared(sphere.center, eye).sqrt();
    fade >= 1.0 && sphere.radius > 0.4 && distance < 30.0 && sphere.radius / distance.max(0.0001) > 0.05
}

fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    let [x, y, z] = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    y * y + x * x + z * z
}

fn touch(a: &BoundingSphere, b: &BoundingSphere) -> bool {
    let reach = a.radius + b.radius;
    distance_squared(a.center, b.center) <= reach * reach
}

/// How the opaque parts of an instanced mesh can be lit, by part number.
#[derive(Debug, Clone)]
struct PartRoutes {
    /// Parts the tag flags `cannot render single pass`.
    flagged: Arc<[u16]>,
    /// Drawn in one pass when far.
    single: Arc<[u16]>,
    /// Two passes at every distance: flagged, or its material has no single
    /// pass.
    two: Arc<[u16]>,
}

impl PartRoutes {
    fn of<'a>(mesh: &MeshDesc, flagged: Arc<[u16]>, material: impl Fn(MaterialId) -> Option<&'a MaterialEntry>) -> Self {
        let (mut single, mut two) = (Vec::new(), Vec::new());
        for (number, part) in (0..=u16::MAX).zip(&mesh.parts) {
            if part.kind != PartKind::Opaque {
                continue;
            }
            let Some(material) = material(part.material) else { continue };
            let has = |entry| material.passes.pass(entry, VertexKind::Rigid).is_some();
            // Foliage has no two passes: it draws in one, near and far.
            if !has(ALBEDO) && !has(LIT) {
                continue;
            }
            if flagged.contains(&number) || !has(SINGLE_PASS_FAR) {
                two.push(number);
            } else {
                single.push(number);
            }
        }
        Self { flagged, single: single.into(), two: two.into() }
    }
}

/// A structure instance as the load placed it.
#[derive(Debug, Clone)]
struct PlacedInstance {
    transform: [f32; 12],
    /// `world bounding sphere` of the tag: what the game measures distances to.
    sphere: BoundingSphere,
    /// `single pass render distance` of the tag.
    single_pass_distance: f32,
    mesh: MeshId,
}

/// The passes of the structure, the objects and the sky.
#[derive(Default)]
pub(super) struct Surfaces {
    camouflage: Option<Arc<ReachCamo>>,
    stipple: Option<StipplePattern>,
    /// By slot; `None` for what is no structure instance.
    instances: Vec<Option<PlacedInstance>>,
    /// Only looked up, never walked for the picture.
    routes: HashMap<MeshId, PartRoutes>,
    /// Decal slots, ascending, and the structure instances the decal of the
    /// scenario lies on. A decal over several instances is several slots, and
    /// each marks all of them (Sapien keeps up to 16).
    decals: Vec<(u32, Arc<[u32]>)>,
    /// Each structure instance and a slot of it, ascending, for the decals that
    /// effects leave.
    slots: Vec<((BspIndex, u16), u32)>,
}

/// What one view draws of the instances and how.
struct Choice {
    /// Instances lit in one pass because they are far, in the view's order, and
    /// the parts of them that have that pass.
    far: Vec<(u32, f32)>,
    far_parts: Arc<StageParts>,
    /// Of the depth prepass: nothing of what hides too little.
    prepass: Arc<StageParts>,
    /// Of the two passes: a far instance keeps only what has no single pass.
    two_pass: Arc<StageParts>,
    /// Fade bytes of what is not whole.
    fades: Arc<[(u32, u8)]>,
}

impl Surfaces {
    /// `scene`: merged, every slot final. An object preview has no structure.
    pub fn new(
        scene: &Scene, level: Option<(&LoadedLevel, &StructureLayer)>, camouflage: Option<Arc<ReachCamo>>, stipple: Option<StipplePattern>,
    ) -> Self {
        let mut out = Self { camouflage, stipple, ..Self::default() };
        let Some((level, structure)) = level else { return out };
        out.instances.resize(structure.origins.instances.len(), None);
        let mut slots = HashMap::new();
        for (slot, origin) in (0u32..).zip(&structure.origins.instances) {
            let InstanceOrigin::Instance { bsp, index } = *origin else { continue };
            slots.entry((bsp, index)).or_insert_with(Vec::new).push(slot);
            let (Some(row), Some(loaded)) = (scene.instances.get(slot as usize), level.bsp(bsp)) else { continue };
            let Some(info) = loaded.structure.instances.get(usize::from(index)) else { continue };
            let center = info.world_sphere_center;
            out.instances[slot as usize] = Some(PlacedInstance {
                transform: row.transform,
                sphere: BoundingSphere { center: [center.x, center.y, center.z], radius: info.world_sphere_radius },
                single_pass_distance: loaded
                    .structure
                    .parts
                    .visibility
                    .group_tree
                    .as_ref()
                    .and_then(|tree| tree.single_pass_distances.get(usize::from(index)))
                    .copied()
                    .unwrap_or(0.0),
                mesh: row.mesh,
            });
            if out.routes.contains_key(&row.mesh) {
                continue;
            }
            let Some(mesh) = scene.meshes.get(row.mesh.0 as usize) else { continue };
            let definition = info.definition.and_then(|definition| loaded.structure.definitions.get(usize::from(definition)));
            let drawn = definition.and_then(|definition| definition.mesh).or(info.mesh).and_then(|mesh| loaded.geometry.mesh(usize::from(mesh)));
            let vetoed: HashSet<_> = drawn
                .into_iter()
                .flat_map(|mesh| mesh.pieces.iter())
                .flat_map(|piece| piece.parts.iter().zip(&piece.part_numbers))
                .filter(|(part, _)| part.flags.cannot_render_single_pass && !part.flags.transparent)
                .map(|(_, &number)| number)
                .collect();
            let flagged = (0..=u16::MAX)
                .take(mesh.desc.parts.len())
                .filter(|&number| structure.origins.part(row.mesh, usize::from(number)).is_some_and(|part| vetoed.contains(&part.number)))
                .collect();
            out.routes.insert(row.mesh, PartRoutes::of(&mesh.desc, flagged, |id| scene.materials.get(id.0 as usize)));
        }

        let mut lies_on = HashMap::<u32, Vec<_>>::new();
        for mesh in &level.assembly.decals.meshes {
            if let Some(key) = mesh.instance.map(|index| (mesh.cluster.bsp, index)).filter(|key| slots.contains_key(key)) {
                let under = lies_on.entry(mesh.scenario_decal).or_default();
                if under.len() < 16 && !under.contains(&key) {
                    under.push(key);
                }
            }
        }
        let lies_on: HashMap<u32, Arc<[u32]>> = lies_on.into_iter().map(|(decal, under)| {
            let under: Vec<_> = under.iter().filter_map(|key| slots.get(key)).flatten().copied().collect();
            (decal, under.into())
        }).collect();
        out.decals = (0u32..)
            .zip(&scene.instances)
            .filter(|(_, row)| row.layer == Layer::Decals)
            .filter_map(|(slot, row)| {
                let Picked::Other(pick_kind::DECAL, decal) = row.pick.decode() else { return None };
                Some((slot, lies_on.get(&decal)?.clone()))
            })
            .collect();
        out.slots = slots.into_iter().flat_map(|(key, slots)| slots.into_iter().map(move |slot| (key, slot))).collect();
        out.slots.sort_unstable();
        out
    }

    /// The instance the load put at `slot`, whose row is `row` now. `None` for
    /// one that an edit moved, replaced or added: nothing is known of it, so it
    /// always draws in two passes.
    fn placed(&self, slot: u32, row: &Instance) -> Option<&PlacedInstance> {
        self.instances.get(slot as usize)?.as_ref().filter(|placed| placed.transform == row.transform && placed.mesh == row.mesh)
    }

    /// The view's choice between one pass and two, instance by instance. The
    /// single-pass iterator (reach_tag_test `0x140809DC0`) takes what is far
    /// enough; the albedo and the two-pass iterators (`0x140809630`,
    /// `0x140809250`) then draw only its parts that have no single pass. What
    /// lies under a visible decal stays with two passes, as the decal goes into
    /// the albedo (`0x18015E78C`), and so does what a moving light touches
    /// (Sapien `0x14557B440`, filled by `0x1409E6180`).
    fn choose(&self, cx: &FrameContext<'_>) -> Choice {
        let eye = cx.input.view.position;
        let none: Arc<[u16]> = Arc::from([]);
        let under_decals = self.under_decals(&cx.visible.set, &cx.sim.decals);
        let lights: Vec<_> = cx.game.reach().into_iter().flat_map(moving_light_spheres).collect();
        let (mut far, mut far_parts, mut two_pass) = (Vec::new(), Vec::new(), Vec::new());
        let (mut prepass, mut fades) = (Vec::new(), Vec::new());
        for &(slot, fade) in &cx.visible.set.instances {
            let row = cx.world.instance(slot);
            if !row.tags.intersects(SURFACES) {
                continue;
            }
            let byte = fade_byte(fade);
            if byte < u8::MAX {
                fades.push((slot, byte));
            }
            let placed = self.placed(slot, row);
            if byte < u8::MAX || placed.is_some_and(|placed| !hides_others(&placed.sphere, eye, fade)) {
                prepass.push((slot, none.clone()));
            }
            let Some(placed) = placed else { continue };
            let Some(routes) = self.routes.get(&placed.mesh).filter(|routes| !routes.single.is_empty()) else { continue };
            if instance_draws_single_pass(distance_squared(placed.sphere.center, eye), placed.sphere.radius, placed.single_pass_distance)
                && under_decals.binary_search(&slot).is_err()
                && !lights.iter().any(|light| touch(light, &placed.sphere))
            {
                far.push((slot, fade));
                far_parts.push((slot, routes.single.clone()));
                two_pass.push((slot, routes.two.clone()));
            }
        }
        fades.sort_unstable();
        Choice { far, far_parts: by_slot(far_parts), prepass: by_slot(prepass), two_pass: by_slot(two_pass), fades: fades.into() }
    }

    /// Slots of the instances that visible decals lie on, ascending, with those
    /// of every decal an effect `left`.
    fn under_decals(&self, visible: &VisibleSet, left: &EffectDecals) -> Vec<u32> {
        let mut under = Vec::new();
        for piece in left.systems().flat_map(|system| &system.decals).flat_map(|decal| &decal.pieces) {
            let Some(key) = piece.instance.map(|index| (piece.cluster.bsp, index)) else { continue };
            let first = self.slots.partition_point(|(placed, _)| *placed < key);
            under.extend(self.slots[first..].iter().take_while(|(placed, _)| *placed == key).map(|(_, slot)| *slot));
        }
        let placed: &[(u32, f32)] = if self.decals.is_empty() { &[] } else { &visible.instances };
        for &(slot, fade) in placed {
            if fade > 0.0
                && let Ok(at) = self.decals.binary_search_by_key(&slot, |(slot, _)| *slot)
            {
                under.extend_from_slice(&self.decals[at].1);
            }
        }
        under.sort_unstable();
        under.dedup();
        under
    }

    /// Everything, whole, as the first frame of a view must find its shaders
    /// and pictures ready: far instances in one pass and in two.
    fn choose_all(&self, visible: &VisibleSet) -> Choice {
        let (mut far, mut far_parts) = (Vec::new(), Vec::new());
        for &(slot, fade) in &visible.instances {
            let routes = self.instances.get(slot as usize).and_then(Option::as_ref).and_then(|placed| self.routes.get(&placed.mesh));
            if let Some(routes) = routes.filter(|routes| !routes.single.is_empty()) {
                far.push((slot, fade));
                far_parts.push((slot, routes.single.clone()));
            }
        }
        Choice { far, far_parts: by_slot(far_parts), prepass: Arc::default(), two_pass: Arc::default(), fades: Arc::from([]) }
    }

    fn push(&self, cx: &FrameContext<'_>, choice: Choice, patterns: Patterns, camo: &[Camouflaged], out: &mut StageList<ReachGame>) {
        // Sapien `0x140B40B60`: the albedo to a global that nothing writes
        // (`0x145574310`, ARGB 0), the normal to ARGB FF8080FF, whose alpha
        // materials read.
        out.push(ReachSlot::Clear, clear(StageId::Clear, ALBEDO_TARGET, [0.0; 4]));
        const HALF: f64 = 128.0 / 255.0;
        out.push(ReachSlot::Clear, clear(StageId::ClearNormal, NORMAL_TARGET, [HALF, HALF, 1.0, 1.0]));

        let depth = TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() };
        let surfaces = || TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], ..depth.clone() };
        let stipple = (!choice.fades.is_empty()).then(|| StippleDraw { mode: StippleMode::Reach { inverted: false }, bytes: choice.fades.clone() });
        let opaque = |tags, entry| DrawStage { select: Select { tags, pass: PassFilter::Opaque }, entry, stipple: stipple.clone(), ..DrawStage::default() };
        let omit_camo = camo_parts(camo);

        out.push(
            ReachSlot::DepthPrepass,
            StageDesc {
                targets: depth.clone(),
                clear: Some(ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
                stencil_reference: WHOLE_LEVEL,
                ..StageDesc::draw(
                    StageId::DepthPrepass,
                    DrawStage { order: DrawOrder::FrontToBack, parts: Some(choice.prepass), stipple: None, ..opaque(SURFACES, Z_PREPASS) },
                )
            },
        );
        if let Some(stipple) = self.stipple.as_ref().filter(|_| patterns.first) {
            for stage in stipple.stages(&cx.input.view) {
                out.push(ReachSlot::StipplePattern, stage);
            }
        }

        // `0x1408371C0`: objects, the sky's opaque parts, then the structure,
        // near and far together.
        let single = |id, draw| StageDesc { targets: surfaces(), stencil_reference: SINGLE_PASS_BITS | WHOLE_LEVEL, ..StageDesc::draw(id, draw) };
        out.push(
            ReachSlot::SinglePass,
            single(StageId::SinglePassObjects, DrawStage { parts: omit_camo.clone(), ..opaque(DrawableTags::OBJECT, SINGLE_PASS) }),
        );
        out.push(ReachSlot::SinglePass, single(StageId::Sky, opaque(DrawableTags::SKY, SINGLE_PASS)));
        out.push(ReachSlot::SinglePass, single(StageId::SinglePass, opaque(LEVEL, SINGLE_PASS)));
        if !choice.far.is_empty() {
            let far = VisibleSet::new(choice.far, Vec::new());
            let view = StageView { view: cx.input.view, visible: Some(far), viewport: None };
            let draw = DrawStage { parts: Some(choice.far_parts), ..opaque(DrawableTags::INSTANCE, SINGLE_PASS_FAR) };
            out.push(ReachSlot::SinglePassFar, StageDesc { view: Some(Arc::new(view)), ..single(StageId::SinglePassFar, draw) });
        }

        // Objects mark their pixels, the structure clears the mark.
        for (tags, reference, parts) in [
            (LEVEL, WHOLE_LEVEL, Some(choice.two_pass.clone())),
            (MODELS, OBJECT_BIT | WHOLE_LEVEL, omit_camo.clone()),
        ] {
            out.push(
                ReachSlot::Albedo,
                StageDesc {
                    targets: surfaces(),
                    stencil_reference: reference,
                    ..StageDesc::draw(StageId::Albedo, DrawStage { parts, ..opaque(tags, ALBEDO) })
                },
            );
        }
        for entry in [FUR_ALBEDO, FUR_MASK] {
            out.push(ReachSlot::Albedo, StageDesc {
                targets: surfaces(),
                stencil_reference: FUR_STENCIL_REFERENCE,
                ..StageDesc::draw(StageId::Albedo, DrawStage { parts: omit_camo.clone(), ..opaque(DrawableTags::OBJECT, entry) })
            });
        }
        out.push(ReachSlot::ObjectAlbedoDecals, object_decals(omit_camo.clone()));
        if let Some(stipple) = self.stipple.as_ref().filter(|_| patterns.again) {
            for stage in stipple.stages(&cx.input.view) {
                out.push(ReachSlot::StippleAgain, stage);
            }
        }
        for (tags, reference, entry) in LIT_ORDER {
            let parts = if tags == LEVEL { Some(choice.two_pass.clone()) } else { omit_camo.clone() };
            out.push(
                ReachSlot::StaticLighting,
                StageDesc {
                    // The materials leave depth alone; the stencil stays
                    // writable for the decals drawn on the lit picture.
                    targets: TargetSet { color: vec![TargetRef::Hdr], ..depth.clone() },
                    // Both inputs are view externs. The per-material bitmap
                    // list cannot keep these attachments alive on tile GPUs.
                    reads: vec![(ALBEDO_TARGET, Read::Sample), (NORMAL_TARGET, Read::Sample)],
                    stencil_reference: reference,
                    ..StageDesc::draw(
                        StageId::StaticLighting,
                        DrawStage { order: DrawOrder::ClusterTwoPass, parts, ..opaque(tags, entry) },
                    )
                },
            );
        }
    }
}

/// The occlusion queries of the instances against the depth of both passes, and
/// where their answers are asked for (Sapien `0x140869A90`, `0x14086A4E0`).
fn push_occlusion(out: &mut StageList<ReachGame>) {
    let hook = |id| StageDesc::hook(id, Arc::new(InstanceQueries));
    out.push(ReachSlot::OcclusionTests, StageDesc { reads: vec![(TargetRef::Depth, Read::Sample)], ..hook(StageId::OcclusionTests) });
    out.push(ReachSlot::OcclusionPoll, hook(StageId::OcclusionPoll));
}

/// Marks where the queries run. The view's history of answers runs them, so
/// there is nothing to record here.
#[derive(Debug)]
struct InstanceQueries;

impl FrameHook for InstanceQueries {
    fn record(&self, _cx: &mut HookContext<'_>) -> Result<(), String> {
        Ok(())
    }
}

/// As a stage looks them up.
fn by_slot(mut parts: Vec<(u32, Arc<[u16]>)>) -> Arc<StageParts> {
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    Arc::new(StageParts(parts))
}

/// Which of its two times the pattern is laid.
#[derive(Clone, Copy)]
struct Patterns {
    first: bool,
    /// The ambient occlusion's stamp and the shadow boxes write over it, and the
    /// baked light is tested against it once more.
    again: bool,
}

fn clear(id: StageId, target: TargetRef, color: [f64; 4]) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![target], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some(color), depth: None, stencil: None }),
        ..StageDesc::clear(id)
    }
}

impl FrameFeature<ReachGame> for Surfaces {
    /// Sapien's surfaces 16 and 17 (`0x1423D2BF0`, `0x140B82960`): the first is
    /// sRGB for those who write and for those who read.
    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::Albedo, wgpu::TextureFormat::Rgba8UnormSrgb));
        out.push(TargetDesc::full(TargetId::Normal, wgpu::TextureFormat::Rgb10a2Unorm));
        if self.camouflage.is_some() {
            // A full-view HDR copy takes the actual format of its source.
            out.push(TargetDesc::full(TargetId::CamoLight, HDR_FORMAT));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let choice = self.choose(cx);
        let again = !choice.fades.is_empty();
        // Stand-ins and the two levels of a decorator divide the pixels by the
        // pattern as well.
        let first = again
            || cx.game.reach().is_some_and(|view| !view.imposters.instances.is_empty() || !view.imposters.objects.is_empty())
            || cx.visible.set.instances.iter().any(|(slot, _)| cx.world.instance(*slot).tags.intersects(DrawableTags::DECORATOR));
        let transparents = cx.input.layers.shown(Layer::Transparents);
        let camo = if transparents { self.camouflaged(cx, false) } else { Vec::new() };
        self.push(cx, choice, Patterns { first, again }, &camo, out);
        Transparents::push(transparents, camo_parts(&camo), out);
        push_camouflage(cx, &camo, out);
        if cx.game.reach().is_some_and(|view| view.instance_order.is_some()) {
            push_occlusion(out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.push(cx, self.choose_all(&cx.visible.set), Patterns { first: true, again: true }, &[], out);
        Transparents::push(true, None, out);
        let mut camouflage = self.camouflaged(cx, true);
        for opaque in [false, true] {
            for family in &mut camouflage {
                family.draw.opaque = opaque;
            }
            push_camouflage(cx, &camouflage, out);
        }
    }

    /// Another material may have, or lack, the single pass.
    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        let WorldRef { assets, .. } = cx.world;
        if edit.materials.is_empty() {
            return;
        }
        for (mesh, routes) in &mut self.routes {
            let desc = &cx.world.mesh(*mesh).desc;
            if desc.parts.iter().any(|part| edit.materials.contains(&part.material)) {
                *routes = PartRoutes::of(desc, routes.flagged.clone(), |id| assets.materials.get(id.0 as usize));
            }
        }
    }
}

/// Decals of the models themselves (`render_albedo_decals`): into the albedo,
/// on the depth it left.
fn object_decals(parts: Option<Arc<StageParts>>) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        stencil_reference: OBJECT_DECAL_REFERENCE,
        ..StageDesc::draw(
            StageId::ObjectAlbedoDecals,
            DrawStage { select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All }, entry: DECAL, parts, ..DrawStage::default() },
        )
    }
}

/// See-through parts and what sorts with them.
///
/// `c_player_view::render_transparents` (reach_tag_test `0x1408376E0`) first
/// draws the sky's blended parts in a sort of their own
/// (`submit_and_render_sky(3)`, `0x1408856C0`): the sky's origin is nobody's
/// distance, and among the others its clouds would cover the effects in front of
/// them. Then one list takes the parts of structure and objects, particles,
/// beams, contrails, light volumes, the patchy fog and shields, and sorts them
/// together.
struct Transparents;

/// What sorts with the see-through parts and is hidden by layers of its own.
const EFFECTS: DrawableTags = DrawableTags::PARTICLES.union(DrawableTags::PATCHY_FOG).union(DrawableTags::SHIELD);

impl Transparents {
    fn push(parts: bool, omit_camo: Option<Arc<StageParts>>, out: &mut StageList<ReachGame>) {
        let stage = |id, tags| {
            let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
            let mut stage = transparents_stage(id, targets, TRANSPARENT_ENTRY);
            if let StageKind::Draw(draw) = &mut stage.kind {
                draw.select = Select { tags, pass: PassFilter::Transparent };
            }
            stage
        };
        if parts {
            out.push(ReachSlot::SkyTransparents, stage(StageId::SkyTransparents, DrawableTags::SKY));
        }
        let geometry = if parts { LEVEL.union(DrawableTags::OBJECT) } else { DrawableTags::default() };
        let mut sorted = stage(StageId::Transparents, geometry.union(EFFECTS));
        if let StageKind::Draw(draw) = &mut sorted.kind {
            draw.parts = omit_camo;
        }
        out.push(ReachSlot::Transparents, sorted);
    }
}

/// One family shares the picture copied for its refraction. Partial
/// camouflage needs an albedo and a lit base; full camouflage needs neither
/// (Sapien 0x140BDF2A0).
struct Camouflaged {
    slots: Vec<(u32, f32)>,
    draw: ReachCamoDraw,
    depth: f32,
}

impl Surfaces {
    fn camouflaged(&self, cx: &FrameContext<'_>, warm: bool) -> Vec<Camouflaged> {
        let Some(curves) = &self.camouflage else { return Vec::new() };
        let studio = cx.input.camouflaged();
        let states = cx.world.objects;
        let mut families = BTreeMap::new();
        for &(slot, fade) in &cx.visible.set.instances {
            let row = cx.world.instance(slot);
            let Some(object) = row.object.filter(|_| row.tags.intersects(DrawableTags::OBJECT)) else { continue };
            let amount = if studio || warm { 1.0 } else { camouflage_amount(cx, object) };
            if amount <= 0.0 {
                continue;
            }
            let mesh = &cx.world.mesh(row.mesh).desc;
            let supported = mesh.parts.iter().any(|part| {
                let passes = &cx.world.material(part.material).passes;
                [VertexKind::Skinned, VertexKind::Rigid].into_iter().any(|vertex| passes.pass(CAMO, vertex).is_some())
            });
            if !supported {
                continue;
            }
            // The warm frame only needs to bind each kind of pass once; it
            // need not request a picture copy per family.
            let root = (!warm).then(|| states.objects().get(object).map_or(object, |row| row.root));
            let family = families.entry((root, amount.to_bits())).or_insert_with(|| Camouflaged {
                slots: Vec::new(),
                draw: curves.draw(amount),
                depth: cx.input.view.depth_of(cx.world.sphere(slot).center),
            });
            family.slots.push((slot, fade));
        }
        let mut families: Vec<_> = families.into_values().collect();
        families.sort_by(|a, b| b.depth.total_cmp(&a.depth));
        families
    }
}

fn camouflage_amount(cx: &FrameContext<'_>, object: ObjectIndex) -> f32 {
    let states = cx.world.objects;
    let mut next = Some(object);
    for _ in 0..states.len() {
        let Some(object) = next.filter(|object| object.at() < states.len()) else { break };
        // With what the effects' camo parts add to the object's byte (Reach
        // Sapien 0x1405C8BA1).
        let amount = cx.sim.effects.effect_camo_amount(object, states.row(object).camo);
        if amount > 0.0 {
            return amount;
        }
        next = states.objects().get(object).and_then(|row| row.parent);
    }
    0.0
}

fn camo_parts(families: &[Camouflaged]) -> Option<Arc<StageParts>> {
    let nothing: Arc<[u16]> = Arc::from([]);
    (!families.is_empty()).then(|| {
        by_slot(families.iter().flat_map(|family| &family.slots).map(|&(slot, _)| (slot, Arc::clone(&nothing))).collect())
    })
}

fn push_camouflage(cx: &FrameContext<'_>, families: &[Camouflaged], out: &mut StageList<ReachGame>) {
    let select = Select { tags: DrawableTags::OBJECT, pass: PassFilter::All };
    let depth = Some(TargetRef::Depth);
    for family in families {
        let mut parts: Vec<_> = family.slots.iter()
            .filter_map(|(slot, _)| Some((*slot, cx.visible.set.parts_of(*slot)?.clone()))).collect();
        parts.sort_unstable_by_key(|(slot, _)| *slot);
        let visible = VisibleSet::new(family.slots.clone(), parts);
        let view = Some(Arc::new(StageView { view: cx.input.view, visible: Some(visible), viewport: None }));
        if !family.draw.opaque {
            out.push(ReachSlot::CamoLight, StageDesc {
                view: view.clone(),
                targets: TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth, inputs: Vec::new() },
                stencil_reference: OBJECT_BIT | WHOLE_LEVEL,
                ..StageDesc::draw(StageId::Albedo, DrawStage { select, entry: ALBEDO, ..DrawStage::default() })
            });
            out.push(ReachSlot::CamoLight, StageDesc { view: view.clone(), ..object_decals(None) });
            out.push(ReachSlot::CamoLight, StageDesc {
                view: view.clone(),
                targets: TargetSet { color: vec![TargetRef::Hdr], depth, inputs: Vec::new() },
                reads: vec![(ALBEDO_TARGET, Read::Sample), (NORMAL_TARGET, Read::Sample)],
                stencil_reference: OBJECT_BIT | WHOLE_LEVEL,
                ..StageDesc::draw(StageId::CamoLight, DrawStage { select, entry: LIT, ..DrawStage::default() })
            });
        }
        out.push(ReachSlot::Transparents, StageDesc::copy(StageId::BehindCopy, TargetRef::Hdr, CAMO_SOURCE));
        let values = family.slots.iter().flat_map(|&(slot, _)| {
            let factor = OverrideValue::Vec4(family.draw.factor);
            [(Some(slot), "k_vs_active_camo_factor", factor.clone()), (Some(slot), "p_lighting_constant_9", factor)]
        }).collect();
        let overrides = Some(Arc::new(DrawOverrides {
            values,
            textures: vec![(None, TextureSlot::Role(ExternTexture::CamoSource), MaterialTexture::frame(CAMO_SOURCE, SamplerState::bilinear_clamp()))],
            ..DrawOverrides::default()
        }));
        let entry = if family.draw.opaque { CAMO_OPAQUE } else { CAMO };
        out.push(ReachSlot::Transparents, StageDesc {
            view,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth, inputs: Vec::new() },
            reads: vec![(CAMO_SOURCE, Read::Sample)],
            depth_read_only: !family.draw.opaque,
            ..StageDesc::draw(StageId::Camo, DrawStage { select, entry, overrides, ..DrawStage::default() })
        });
    }
}

/// The shadows' feature, never left out of the frame: it also clears the shadow
/// mask and lays the single pass through it into the light. With the shadows
/// hidden no view chooses any, and the mask stays white.
pub(super) struct Shadows(pub ReachShadows);

impl FrameFeature<ReachGame> for Shadows {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        self.0.step(cx, sim);
    }

    fn view(&self, cx: &ViewContext<'_>, state: &mut ReachViewState, out: &mut ReachView) {
        if cx.input.layers.shown(Layer::Shadows) {
            self.0.view(cx, state, out);
        }
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.0.targets(cx, out);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.0.stages(cx, out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.0.warm_stages(cx, out);
    }

    fn images(&self, cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        self.0.images(cx, visit);
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.0.edited(cx, edit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_large_near_whole_instance_goes_into_the_prepass() {
        let hides = |radius, distance, fade| hides_others(&BoundingSphere { center: [0.0; 3], radius }, [0.0, distance, 0.0], fade);
        assert!(hides(0.41, 0.0, 1.0));
        assert!(!hides(0.4, 0.0, 1.0));
        assert!(!hides(2.0, 30.0, 1.0));
        assert!(!hides(1.0, 20.0, 1.0));
        assert!(hides(1.0, 19.99, 1.0));
        assert!(!hides(1.0, 19.99, 0.999));
    }

    #[test]
    fn the_sky_sorts_before_everything_else() {
        let mut list = StageList::new();
        Transparents::push(true, None, &mut list);
        let stages = list.finish();
        let tags = |stage: &StageDesc| if let StageKind::Draw(draw) = &stage.kind { draw.select.tags } else { DrawableTags::default() };
        assert_eq!(stages.iter().map(|stage| stage.id).collect::<Vec<_>>(), [StageId::SkyTransparents, StageId::Transparents]);
        assert_eq!(tags(&stages[0]), DrawableTags::SKY);
        assert!(!tags(&stages[1]).intersects(DrawableTags::SKY));
    }

    /// Hiding the see-through parts leaves the effects that sort with them.
    #[test]
    fn effects_stay_without_the_see_through_parts() {
        let mut list = StageList::new();
        Transparents::push(false, None, &mut list);
        let stages = list.finish();
        assert_eq!(stages.len(), 1);
        let StageKind::Draw(draw) = &stages[0].kind else { panic!("the sort is a draw stage") };
        assert_eq!(draw.select.tags, EFFECTS);
    }
}
