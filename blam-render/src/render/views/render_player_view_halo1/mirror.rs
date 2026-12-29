//! Mirrors. A frame draws at most one: of the clusters in view the first with a
//! mirror the camera is in front of. The level is drawn a second time from the
//! reflected camera, before the picture itself, into targets of its own; the
//! surfaces that show it then look it up by their place on the screen.
//!
//! The reflected camera looks out through the mirror, so its near plane is the
//! mirror's plane (`render_camera_build_frustum`, MCC `0x827C90`), and it sees
//! what the portals behind the mirror's cluster let it see
//! (`structure_visibility_find_camera`, MCC `0x896040`). What it draws with is
//! the frame's own list of features; only fog, sky and clear color are the real
//! camera's.

use std::sync::Arc;

use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_view::{Mat4, View, look_along, mat_vec};
use blam_sim::scenario::scenario_level_assembly_halo1::halo1_render_camera_mirror;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::cluster_partitions::{engine_point, structure_clusters_in_sphere};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_portal_traversal_halo1::{CeVisibility, mirrored_visibility, visible_mirror};
use blam_tags::math::real_math::BoundingSphere;

use super::level_view;
use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, LDR_FORMAT};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::ViewContext;
use crate::render::render_instance::{DrawableTags, Instance};
use crate::render::render_layer_filter::{Layer, hide_layers};
use crate::render::render_mesh::MeshEntry;
use crate::render::render_object_layer::{ObjectLayer, ObjectView};
use crate::render::render_object_model::mesh_positions;
use crate::render::render_objects_halo1::CeModelRules;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{ClearValues, SortedGroup, StageDesc, StageKind, StageView, TargetDesc, TargetRef, TargetSet, ViewIndices};
use crate::render::render_structure_halo1::surfaces::{SurfaceFlags, SurfaceGeometry};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::render_world::WorldRef;
use crate::render::views::game_views::{Halo1View, MirrorView};
use crate::render::views::render_view_frame::ViewInput;
use crate::render_methods::render_method_submit::{MaterialEntry, VertexKind};
use crate::render_methods::render_method_submit_halo1::{MIRROR, MIRROR_GLASS};

/// The reflection, and the depth it is drawn with.
pub(super) const COLOR: TargetRef = TargetRef::Frame(TargetId::MirrorColor);
const DEPTH: TargetRef = TargetRef::Frame(TargetId::MirrorDepth);

/// How many objects a window draws (`render_objects`, MCC `0x830B60`).
const MAX_OBJECTS: usize = 512;
/// How many clusters an object is listed in.
const MAX_CLUSTERS: usize = 64;

// ---------------------------------------------------------------------------
// The camera

/// The camera a mirror on `plane` is drawn from: `view` reflected, with the
/// mirror as its near plane and depth 0 at `far` in the picture's farthest
/// corner. The picture is upside down in its target; the surfaces that show it
/// know.
fn mirror_view(view: &View, plane: [f32; 4], far: f32) -> View {
    let m = view.view;
    let up = [m[0][1], m[1][1], m[2][1]];
    let mirror = halo1_render_camera_mirror(view.position, view.forward, up, plane);
    let looked = look_along(mirror.position, mirror.forward, mirror.up);
    View {
        position: mirror.position,
        view: looked,
        projection: oblique(&view.projection, &looked, real_side(view, plane), far),
        forward: mirror.forward,
        ..*view
    }
}

/// `plane` turned to face the side the real camera is on: that half of the
/// level is what a mirror shows.
fn real_side(view: &View, plane: [f32; 4]) -> [f32; 4] {
    let [x, y, z] = view.position;
    let side = if plane[0] * x + plane[1] * y + plane[2] * z - plane[3] >= 0.0 { 1.0 } else { -1.0 };
    plane.map(|value| value * side)
}

/// `projection` with `plane` (world space, what is in front of it is kept) as
/// its near plane: depth is 1 on it and falls to 0 at `far` in that corner of
/// the picture which looks away from the plane the most, so nothing nearer than
/// `far` is cut. The game replaces the near plane the same way (`0x5400D0`).
fn oblique(projection: &Mat4, view: &Mat4, plane: [f32; 4], far: f32) -> Mat4 {
    let n = [plane[0], plane[1], plane[2]];
    let turned: [f32; 3] = std::array::from_fn(|row| view[0][row] * n[0] + view[1][row] * n[1] + view[2][row] * n[2]);
    let along: f32 = (0..3).map(|row| turned[row] * view[3][row]).sum();
    // The distance from the plane, for a point of the camera's own space.
    let distance = [turned[0], turned[1], turned[2], -along - plane[3]];
    let farthest = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0f32]]
        .into_iter()
        .map(|[x, y]| {
            let corner = [
                (x + projection[2][0]) * far / projection[0][0],
                (y + projection[2][1]) * far / projection[1][1],
                -far,
                1.0,
            ];
            distance.iter().zip(corner).map(|(a, b)| a * b).sum::<f32>()
        })
        .fold(1e-3, f32::max);
    let scale = far / farthest;
    let mut out = *projection;
    for (column, distance) in out.iter_mut().zip(distance) {
        column[2] = column[3] - distance * scale;
    }
    out
}

// ---------------------------------------------------------------------------
// The place on the screen

/// The rectangle `[x, y, width, height]` of the target's pixels that
/// `triangles` can cover, one pixel more on each side. Row 0 is the bottom of
/// the picture: that is how a scene is stored. What reaches behind the camera is
/// cut at the near plane.
fn screen_box(view: &View, triangles: impl Iterator<Item = [[f32; 3]; 3]>) -> Option<[u32; 4]> {
    const NEAR: f32 = CameraRules::HALO1.near;
    let matrix = view.view_projection();
    let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    let mut take = |[x, y, _, w]: [f32; 4]| {
        for (axis, value) in [x / w, y / w].into_iter().enumerate() {
            low[axis] = low[axis].min(value);
            high[axis] = high[axis].max(value);
        }
    };
    for triangle in triangles {
        let corners = triangle.map(|[x, y, z]| mat_vec(&matrix, [x, y, z, 1.0]));
        for (at, a) in corners.iter().enumerate() {
            let b = &corners[(at + 1) % 3];
            if a[3] >= NEAR {
                take(*a);
            }
            if (a[3] >= NEAR) != (b[3] >= NEAR) {
                let share = (NEAR - a[3]) / (b[3] - a[3]);
                let mut cut: [f32; 4] = std::array::from_fn(|k| a[k] + (b[k] - a[k]) * share);
                cut[3] = NEAR;
                take(cut);
            }
        }
    }
    let size = view.size.map(|side| side as f32);
    let pixel = |place: f32, side: f32| (place * 0.5 + 0.5) * side;
    let from: [f32; 2] = std::array::from_fn(|axis| (pixel(low[axis], size[axis]).floor() - 1.0).clamp(0.0, size[axis]));
    let to: [f32; 2] = std::array::from_fn(|axis| (pixel(high[axis], size[axis]).ceil() + 1.0).clamp(0.0, size[axis]));
    (to[0] > from[0] && to[1] > from[1]).then(|| [from[0] as u32, from[1] as u32, (to[0] - from[0]) as u32, (to[1] - from[1]) as u32])
}

/// `rectangle` of the picture as the reflection has it: the same columns, the
/// rows turned over.
fn turned_over([x, y, width, height]: [u32; 4], size: [u32; 2]) -> [u32; 4] {
    [x, size[1].saturating_sub(y + height), width, height]
}

/// What two rectangles share.
fn shared([ax, ay, aw, ah]: [u32; 4], [bx, by, bw, bh]: [u32; 4]) -> Option<[u32; 4]> {
    let (x, y) = (ax.max(bx), ay.max(by));
    let (right, bottom) = ((ax + aw).min(bx + bw), (ay + ah).min(by + bh));
    (right > x && bottom > y).then(|| [x, y, right - x, bottom - y])
}

// ---------------------------------------------------------------------------
// What there is to reflect

/// A structure part that shows the mirror's picture.
struct Receiver {
    slot: u32,
    part: u16,
    /// Of the whole mesh, in the level's space; receivers of one BSP share it.
    positions: Arc<[[f32; 3]]>,
}

/// An object's instances and the clusters it touches.
struct Reflected {
    object: ObjectIndex,
    slots: Vec<u32>,
    sphere: BoundingSphere,
    clusters: Vec<ClusterReference>,
}

/// The mirrors of a level, and the lists a reflection picks its instances from.
/// They follow the edits; what a view reflects is in its own [`MirrorView`].
pub(super) struct Mirrors {
    /// By slot and part.
    receivers: Vec<Receiver>,
    /// The structure, and what is nowhere in particular.
    everywhere: Vec<u32>,
    /// What lies in a cluster and belongs to no object: decals. By cluster,
    /// then slot.
    placed: Vec<((u8, u16), u32)>,
    /// By object.
    objects: Vec<Reflected>,
}

impl Mirrors {
    /// `None`: no cluster of the level has a mirror, or none of its surfaces
    /// would show one. `scene`: all layers, merged.
    pub(super) fn load(level: &LoadedLevel, scene: &Scene, states: &ObjectStates) -> Option<Self> {
        let assembly = level.assembly.halo1()?;
        let clusters = assembly.bsps.iter().flat_map(|bsp| &bsp.clusters);
        if !clusters.flat_map(|cluster| &cluster.mirrors).any(|mirror| !mirror.vertices.is_empty()) {
            return None;
        }
        let mut mirrors = Self { receivers: Vec::new(), everywhere: Vec::new(), placed: Vec::new(), objects: Vec::new() };
        mirrors.find_receivers((0..).zip(&scene.instances), &scene.meshes, &scene.materials);
        if mirrors.receivers.is_empty() {
            return None;
        }
        mirrors.list((0..).zip(&scene.instances), level, states);
        Some(mirrors)
    }

    fn find_receivers<'a>(&mut self, rows: impl Iterator<Item = (u32, &'a Instance)>, meshes: &[MeshEntry], materials: &[MaterialEntry]) {
        self.receivers.clear();
        for (slot, row) in rows.filter(|(_, row)| row.tags.intersects(DrawableTags::STRUCTURE)) {
            let Some(mesh) = meshes.get(row.mesh.0 as usize) else { continue };
            let shows = |number: &usize| {
                let material = materials.get(mesh.desc.parts[*number].material.0 as usize);
                material.is_some_and(|material| [MIRROR, MIRROR_GLASS].iter().any(|entry| material.passes.pass(*entry, VertexKind::World).is_some()))
            };
            let parts: Vec<usize> = (0..mesh.desc.parts.len()).filter(shows).collect();
            if parts.is_empty() {
                continue;
            }
            let positions = mesh_positions(&mesh.desc);
            self.receivers.extend(parts.into_iter().map(|part| Receiver { slot, part: part as u16, positions: Arc::clone(&positions) }));
        }
    }

    fn list<'a>(&mut self, rows: impl Iterator<Item = (u32, &'a Instance)>, level: &LoadedLevel, states: &ObjectStates) {
        self.everywhere.clear();
        self.placed.clear();
        let mut owned: Vec<(ObjectIndex, u32)> = Vec::new();
        for (slot, row) in rows {
            // The sky is the one the real camera sees.
            if row.tags.intersects(DrawableTags::SKY) {
                continue;
            }
            match (row.object, row.cluster) {
                (Some(object), _) => owned.push((object, slot)),
                (None, Some(cluster)) if !row.tags.intersects(DrawableTags::STRUCTURE) => self.placed.push((cluster, slot)),
                (None, _) => self.everywhere.push(slot),
            }
        }
        self.placed.sort_unstable();
        owned.sort_unstable();
        self.objects = owned
            .chunk_by(|(a, _), (b, _)| a == b)
            .map(|slots| {
                let object = slots[0].0;
                let sphere = states.row(object).sphere;
                let clusters = touched(level, states, object);
                Reflected { object, slots: slots.iter().map(|(_, slot)| *slot).collect(), sphere, clusters }
            })
            .collect();
    }

    /// Objects that moved touch other clusters.
    pub(super) fn step(&mut self, level: &LoadedLevel, states: &ObjectStates) {
        for reflected in &mut self.objects {
            let sphere = states.row(reflected.object).sphere;
            if sphere != reflected.sphere {
                reflected.sphere = sphere;
                reflected.clusters = touched(level, states, reflected.object);
            }
        }
    }

    /// `materials`: one of them changed, and with it who shows a mirror.
    pub(super) fn edited(&mut self, world: WorldRef<'_>, level: &LoadedLevel, materials: bool) {
        self.list(world.instances.iter(), level, world.objects);
        if materials {
            self.find_receivers(world.instances.iter(), &world.assets.meshes, &world.assets.materials);
        }
    }

    /// The triangles of `runs` on which the mirror's picture is seen, in the
    /// level's space.
    fn shown<'a>(&'a self, runs: &'a ViewIndices) -> impl Iterator<Item = [[f32; 3]; 3]> + 'a {
        runs.runs.iter().flat_map(|(slot, part, range)| {
            let at = self.receivers.binary_search_by_key(&(*slot, *part), |receiver| (receiver.slot, receiver.part)).ok();
            let positions = at.map(|at| &self.receivers[at].positions);
            let indices = runs.indices.get(range.start as usize..range.end as usize).unwrap_or_default();
            let corner = move |index: u32| positions?.get(index as usize).copied();
            indices.as_chunks::<3>().0.iter().filter_map(move |[a, b, c]| Some([corner(*a)?, corner(*b)?, corner(*c)?]))
        })
    }

    /// Where on the screen a mirror shows in `view`: over the wall that has it
    /// and the glass in front of it. `None`: the picture has no surface that
    /// would use a reflection, so none is drawn.
    pub(super) fn rectangle(&self, view: &View, out: &Halo1View) -> Option<[u32; 4]> {
        let surfaces = out.surfaces.as_ref()?;
        let runs = [MIRROR, MIRROR_GLASS].map(|entry| surfaces.indices(entry));
        screen_box(view, runs.iter().flat_map(|runs| self.shown(runs)))
    }

    /// The reflection that this view shows, `out` being all its other values.
    /// `None` without a mirror in front of the camera, and while no surface in
    /// view would show it.
    pub(super) fn reflect(
        &self,
        cx: &ViewContext<'_>,
        level: &LoadedLevel,
        geometry: &SurfaceGeometry,
        objects: Option<&ObjectLayer<CeModelRules>>,
        out: &Halo1View,
    ) -> Option<Arc<MirrorView>> {
        let main = &cx.input.view;
        let assembly = level.assembly.halo1()?;
        let real = cx.visible?;
        let camera = real.start?;
        self.rectangle(main, out)?;

        let clusters = &assembly.bsp(camera.bsp)?.clusters;
        let (start, mirror) = visible_mirror(clusters, &level.portals, camera, main, CameraRules::HALO1.near)?;
        let far = real.walk.as_ref().and_then(|walk| walk.far).unwrap_or_else(|| level_view::walk_far(assembly, camera, main));
        let view = mirror_view(main, mirror.plane, far);
        // Facing out of what is seen, as the walk takes its planes.
        let near = real_side(main, mirror.plane).map(|value| -value);
        let seen = mirrored_visibility(&level.portals, start, &view, near, far, out.sky.is_some());

        let mut visible = VisibleLevel {
            set: VisibleSet::default(),
            clusters: rendered(&seen),
            start: Some(start),
            outside: false,
            overflowed: false,
            walk: None,
        };
        visible.set.instances = self.contents(&seen, &real.set, cx.world, cx.input);
        let input = reflected_input(cx.input, view);
        let reflected = ViewContext { world: cx.world, sim: cx.sim, input: &input, time: cx.time, dt: 0.0, visible: None, exposure: cx.exposure, grain_frame: cx.grain_frame };
        let objects = objects.map(|layer| ObjectView::choose(&reflected, layer, &ObjectView::default(), &mut visible)).unwrap_or_default();
        hide_layers(&mut visible, cx.world, cx.input.layers);
        let surfaces = geometry.visible(&SurfaceFlags::of(level, &seen), None);
        let fog = out.fog.seen_from(view.position, view.forward);
        Some(Arc::new(MirrorView { view, far, visible, lighting_visibility: Some(Arc::new(seen)), surfaces, objects, fog }))
    }

    fn contents(&self, seen: &CeVisibility, real: &VisibleSet, world: WorldRef<'_>, input: &ViewInput) -> Vec<(u32, f32)> {
        let is_shown = |object: ObjectIndex, slot: u32| world.objects.row(object).shown && input.shows(world, slot);
        let sky = real.instances.iter().map(|(slot, _)| *slot).filter(|slot| world.instance(*slot).tags.intersects(DrawableTags::SKY));
        self.gather(seen, sky, is_shown).into_iter().map(|slot| (slot, 1.0)).collect()
    }

    /// Slots a window shows of what `seen` reaches: the structure, whose
    /// surfaces are picked apart from this, the sky, objects by cluster in the
    /// order they are reached, in each the newest first (`0x896430`), and decals
    /// by cluster (`render_window`, MCC `0x827110`).
    fn gather(&self, seen: &CeVisibility, sky: impl Iterator<Item = u32>, is_shown: impl Fn(ObjectIndex, u32) -> bool) -> Vec<u32> {
        let mut slots = self.everywhere.clone();
        slots.extend(sky);
        let mut taken = vec![false; self.objects.len()];
        let mut count = 0;
        for hit in &seen.clusters {
            for (reflected, taken) in self.objects.iter().zip(&mut taken).rev() {
                if *taken || count == MAX_OBJECTS || !reflected.clusters.contains(&hit.cluster) || !hit.sphere_visible(&reflected.sphere) {
                    continue;
                }
                *taken = true;
                let before = slots.len();
                slots.extend(reflected.slots.iter().copied().filter(|slot| is_shown(reflected.object, *slot)));
                count += usize::from(slots.len() != before);
            }
        }
        for cluster in rendered(seen) {
            let key = (cluster.bsp, cluster.cluster);
            let first = self.placed.partition_point(|(at, _)| *at < key);
            slots.extend(self.placed[first..].iter().take_while(|(at, _)| *at == key).map(|(_, slot)| *slot));
        }
        slots
    }
}

/// The clusters `object` touches, from the one its row names.
fn touched(level: &LoadedLevel, states: &ObjectStates, object: ObjectIndex) -> Vec<ClusterReference> {
    let row = states.row(object);
    let sphere = &row.sphere;
    row.cluster.map(|start| structure_clusters_in_sphere(&level.portals, start, engine_point(sphere.center), sphere.radius, MAX_CLUSTERS)).unwrap_or_default()
}

/// The clusters of `seen`, each once, in the order they were reached.
fn rendered(seen: &CeVisibility) -> Vec<ClusterReference> {
    let mut clusters = Vec::new();
    for hit in &seen.clusters {
        if !clusters.contains(&hit.cluster) {
            clusters.push(hit.cluster);
        }
    }
    clusters
}

/// `input` for the reflected camera. A mirror has no mirror, no flares, no
/// weather and no helpers in it.
pub(super) fn reflected_input(input: &ViewInput, view: View) -> ViewInput {
    ViewInput {
        view,
        layers: input.layers.without(Layer::Mirrors).without(Layer::Weather).without(Layer::Flares),
        color: input.color,
        all_clusters: input.all_clusters,
        app_frame: input.app_frame,
        overlay: Arc::default(),
        labels: None,
        hidden: Arc::clone(&input.hidden),
        left_out: Arc::clone(&input.left_out),
        only: input.only.clone(),
        studio: input.studio.clone(),
    }
}

// ---------------------------------------------------------------------------
// Its stages

pub(super) fn targets(depth: wgpu::TextureFormat) -> [TargetDesc; 2] {
    [TargetDesc::full(TargetId::MirrorColor, LDR_FORMAT), TargetDesc::full(TargetId::MirrorDepth, depth)]
}

/// Clears the reflection to `color`.
pub(super) fn clear(color: [f32; 3]) -> StageDesc {
    let [red, green, blue] = color.map(f64::from);
    StageDesc {
        targets: TargetSet { color: vec![COLOR], depth: Some(DEPTH), inputs: Vec::new() },
        clear: Some(ClearValues { color: Some([red, green, blue, 1.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
        ..StageDesc::clear(StageId::MirrorClear)
    }
}

/// The stages of a frame made for `mirror`'s camera, turned to the mirror's
/// targets: all of them draw what the mirror sees, inside `rectangle`, where the
/// real picture shows it. Its passes for shadow maps stay what they are.
pub(super) fn stages(mirror: &MirrorView, rectangle: [u32; 4], frame: Vec<StageDesc>) -> Vec<StageDesc> {
    let rectangle = turned_over(rectangle, mirror.view.size);
    let window = Arc::new(StageView {
        view: crop(mirror.view, rectangle),
        visible: Some(mirror.visible.set.clone()),
        viewport: Some(rectangle),
    });
    frame.into_iter().filter(|stage| stays(stage.id)).filter_map(|stage| reflected_stage(stage, &window, rectangle)).collect()
}

/// The clear is the mirror's own, and the picture's end is not repeated.
fn stays(id: StageId) -> bool {
    !matches!(id,
        StageId::Clear | StageId::MirrorClear | StageId::MirrorView | StageId::MirrorGlass
        | StageId::FogScreen | StageId::CeFogScreenDepth | StageId::CeFogScreenCoverage | StageId::WaterDepthCopy
        | StageId::Weather | StageId::FlareCount | StageId::Flares | StageId::SunGlowMask
        | StageId::SunGlowCopy | StageId::SunGlowBlur | StageId::SunGlow | StageId::ScreenShaders | StageId::ScreenBlur
        | StageId::HelpersUnder | StageId::HelpersOver
    )
}

/// Crop clip space to the smaller viewport without moving any pixel in the
/// full-sized reflection target that the mirror material will sample.
fn crop(mut view: View, [x, y, width, height]: [u32; 4]) -> View {
    let [full_width, full_height] = view.size.map(|side| side as f32);
    let [x, y, width, height] = [x, y, width, height].map(|side| side as f32);
    let scale = [full_width / width, full_height / height];
    let offset = [(full_width - 2.0 * x - width) / width, (2.0 * y + height - full_height) / height];
    for column in &mut view.projection {
        column[0] = column[0] * scale[0] + column[3] * offset[0];
        column[1] = column[1] * scale[1] + column[3] * offset[1];
    }
    view
}

fn reflected_stage(mut stage: StageDesc, window: &Arc<StageView>, scissor: [u32; 4]) -> Option<StageDesc> {
    if let StageKind::Draw(draw) = &mut stage.kind && !draw.sorted_groups.is_empty() {
        draw.sorted_groups = draw.sorted_groups.iter().map(|group| SortedGroup {
            center: group.center,
            offset: group.offset,
            stages: group.stages.iter().filter_map(|stage| reflected_stage(stage.clone(), window, scissor)).collect(),
        }).collect();
    }
    let to_mirror = |target: &mut TargetRef| match *target {
        TargetRef::Ldr => *target = COLOR,
        TargetRef::Depth => *target = DEPTH,
        TargetRef::Hdr | TargetRef::Frame(_) => {}
    };
    if let StageKind::Copy { from, to } = &mut stage.kind {
        to_mirror(from);
        to_mirror(to);
        return Some(stage);
    }
    let on_screen = stage.targets.color.iter().chain(&stage.targets.depth).any(|target| matches!(target, TargetRef::Ldr | TargetRef::Depth));
    let TargetSet { color, depth, inputs } = &mut stage.targets;
    color.iter_mut().chain(depth).chain(inputs).for_each(to_mirror);
    stage.reads.iter_mut().for_each(|(target, _)| to_mirror(target));
    if !on_screen {
        return Some(stage);
    }
    stage.view = Some(match &stage.view {
        None => Arc::clone(window),
        Some(own) => Arc::new(StageView {
            view: crop(own.view, scissor),
            visible: own.visible.clone().or_else(|| window.visible.clone()),
            viewport: Some(scissor),
        }),
    });
    stage.scissor = Some(match stage.scissor {
        Some(own) => shared(own, scissor)?,
        None => scissor,
    });
    stage.id = StageId::MirrorView;
    Some(stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_sim::render::render_view::reversed_projection;
    use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
    use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
    use blam_tags::math::{RealPoint3d, RealVector3d};

    use crate::render::render_stages::{DrawStage, Select};

    const SIZE: [u32; 2] = [200, 100];

    /// At 3 units in front of the wall `y = 5`, looking at it a little from the
    /// side.
    fn camera() -> View {
        let forward = [0.6, 0.8, 0.0];
        let position = [1.0, 2.0, 0.5];
        View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 2.0, CameraRules::HALO1.near, CameraRules::HALO1.far),
            size: SIZE,
            forward,
            ..View::default()
        }
    }

    const WALL: [f32; 4] = [0.0, 1.0, 0.0, 5.0];

    /// Depth 1 on the mirror, 0 at the far distance in the farthest corner, and
    /// nothing in between is cut.
    #[test]
    fn a_reflections_depth_runs_from_the_mirror_to_the_far_distance() {
        let far = 50.0;
        let view = mirror_view(&camera(), WALL, far);
        let depth = |point: [f32; 3]| {
            let [_, _, z, w] = view.clip(point);
            z / w
        };
        for on in [[0.0, 5.0, 0.0], [4.0, 5.0, 2.0], [-1.0, 5.0, -1.0]] {
            assert!((depth(on) - 1.0).abs() < 1e-4, "{on:?} lies on the mirror: {}", depth(on));
        }
        // It looks along (0.6, -0.8, 0) from (1, 8, 0.5).
        let corners = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0f32]].map(|[x, y]| {
            let along = |axis: usize| {
                let m = &view.view;
                let (right, up) = ([m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]]);
                let (wide, high) = (x / view.projection[0][0], y / view.projection[1][1]);
                view.position[axis] + far * (view.forward[axis] + right[axis] * wide + up[axis] * high)
            };
            depth([along(0), along(1), along(2)])
        });
        assert!(corners.iter().all(|depth| *depth >= -1e-4), "nothing nearer than the far distance is cut: {corners:?}");
        assert!(corners.iter().any(|depth| depth.abs() < 1e-3), "the farthest corner is at 0: {corners:?}");
        assert!(depth([1.0, 6.0, 0.5]) > 1.0, "control: behind the mirror is nearer than its near plane");
    }

    /// A point of the mirror itself stays in its column and changes its row.
    #[test]
    fn a_reflection_is_upside_down() {
        let (real, mirrored) = (camera(), mirror_view(&camera(), WALL, 100.0));
        let place = |view: &View, point| {
            let [x, y, _, w] = view.clip(point);
            [x / w, y / w]
        };
        for point in [[2.0, 5.0, 0.0], [4.5, 5.0, 1.5]] {
            let ([x, y], [mx, my]) = (place(&real, point), place(&mirrored, point));
            assert!((x - mx).abs() < 1e-4 && (y + my).abs() < 1e-4, "{x} {y} against {mx} {my}");
        }
        assert_eq!(turned_over([10, 5, 30, 20], SIZE), [10, 75, 30, 20]);
    }

    #[test]
    fn a_mirrors_rectangle_holds_its_triangles_and_a_pixel() {
        let view = View { view: look_along([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), forward: [0.0, 1.0, 0.0], position: [0.0; 3], ..camera() };
        // At 1 unit half the picture is tan(0.5) high and twice that wide.
        let half = 0.5f32.tan();
        let inside = [[0.0, 1.0, 0.0], [half, 1.0, 0.0], [0.0, 1.0, half * 0.5]];
        let [x, y, width, height] = screen_box(&view, [inside].into_iter()).expect("it is in front");
        assert_eq!((x, y), (99, 49));
        // To columns 150 and rows 75, and the last digit may round up.
        assert!((52..=53).contains(&width) && (27..=28).contains(&height), "{width} x {height}");
        // One corner is behind the eye: the triangle reaches the picture's edge.
        let through = [[0.0, 1.0, 0.0], [half, -1.0, 0.0], [half, 1.0, 0.0]];
        let [x, _, width, _] = screen_box(&view, [through].into_iter()).expect("half of it is in front");
        assert_eq!((x, x + width), (99, SIZE[0]));
        assert_eq!(screen_box(&view, [[[0.0, -1.0, 0.0]; 3]].into_iter()), None, "behind the camera");
        assert_eq!(screen_box(&view, std::iter::empty()), None);
    }

    fn cluster(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    fn reached(clusters: &[u16]) -> CeVisibility {
        let clusters = clusters.iter().map(|&number| VisibleCluster { cluster: cluster(number), first_volume: 0, volume_count: 0 }).collect();
        let region = VisibilityRegion { clusters, ..VisibilityRegion::default() };
        let projection = VisibilityProjection {
            position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0, 1.0],
            z_near: 0.01,
            z_far: Some(20.0),
        };
        CeVisibility::from_region(&region, &projection, 20.0)
    }

    fn standing(object: u32, slot: u32, y: f32, clusters: &[u16]) -> Reflected {
        Reflected {
            object: ObjectIndex(object),
            slots: vec![slot],
            sphere: BoundingSphere { center: [0.0, y, 0.0], radius: 0.5 },
            clusters: clusters.iter().map(|&number| cluster(number)).collect(),
        }
    }

    fn level() -> Mirrors {
        Mirrors {
            receivers: vec![Receiver { slot: 0, part: 3, positions: Arc::from([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) }],
            everywhere: vec![0],
            placed: vec![((0, 1), 10), ((0, 1), 11), ((0, 2), 12), ((1, 1), 13)],
            objects: vec![standing(0, 20, 5.0, &[1]), standing(1, 21, 5.0, &[1, 2]), standing(2, 22, 5.0, &[3]), standing(3, 23, -5.0, &[1])],
        }
    }

    /// Decals of the reflected clusters, objects in them and in front of the
    /// camera, newest first, each once.
    #[test]
    fn a_mirror_reflects_what_lies_in_its_clusters() {
        let mirrors = level();
        assert_eq!(mirrors.gather(&reached(&[2, 1]), std::iter::once(30), |_, _| true), [0, 30, 21, 20, 12, 10, 11]);
        assert_eq!(mirrors.gather(&reached(&[3]), std::iter::empty(), |_, _| true), [0, 22]);
        let hidden = mirrors.gather(&reached(&[1]), std::iter::empty(), |object, _| object != ObjectIndex(1));
        assert_eq!(hidden, [0, 20, 10, 11], "a hidden object is in no mirror");
    }

    /// A reflection needs a surface in the picture that shows it.
    #[test]
    fn only_a_receivers_triangles_show_a_mirror() {
        let mirrors = level();
        let runs = |part: u16| ViewIndices { indices: vec![0, 1, 2], runs: vec![(0, part, 0..3)], revision: 0 };
        assert_eq!(mirrors.shown(&runs(3)).count(), 1);
        assert_eq!(mirrors.shown(&runs(2)).count(), 0, "control: another part of the wall");
        assert_eq!(mirrors.shown(&ViewIndices::default()).count(), 0);
    }

    /// Everything on the screen's targets goes to the mirror's, through one view,
    /// inside the mirror's rectangle; a shadow map does not.
    #[test]
    fn the_frames_stages_turn_to_the_mirror() {
        let screen = || TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let draw = || DrawStage { select: Select { tags: DrawableTags::STRUCTURE, ..Select::default() }, ..DrawStage::default() };
        let map = TargetSet { color: vec![TargetRef::Frame(TargetId::ShadowMap)], depth: None, inputs: Vec::new() };
        let own = Arc::new(StageView { view: camera(), visible: Some(VisibleSet::default()), viewport: None });
        let frame = vec![
            StageDesc { targets: screen(), ..StageDesc::clear(StageId::Clear) },
            StageDesc { targets: screen(), view: Some(Arc::clone(&own)), ..StageDesc::draw(StageId::Sky, draw()) },
            StageDesc { targets: screen(), ..StageDesc::draw(StageId::Lightmap, draw()) },
            StageDesc { targets: map, ..StageDesc::draw(StageId::ShadowMap, draw()) },
            StageDesc { targets: screen(), scissor: Some([0, 0, 60, 60]), ..StageDesc::draw(StageId::DynamicLights, draw()) },
            StageDesc { targets: screen(), scissor: Some([0, 0, 5, 5]), ..StageDesc::draw(StageId::DynamicLights, draw()) },
            StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, TargetRef::Frame(TargetId::Behind)),
            StageDesc { targets: screen(), ..StageDesc::draw(StageId::FogScreen, draw()) },
        ];
        let visible = VisibleLevel { set: VisibleSet::default(), clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None };
        let scissor = turned_over([10, 60, 100, 30], SIZE);
        let window = Arc::new(StageView { view: crop(camera(), scissor), visible: Some(visible.set), viewport: Some(scissor) });
        let made: Vec<StageDesc> = frame.into_iter().filter(|stage| stays(stage.id)).filter_map(|stage| reflected_stage(stage, &window, scissor)).collect();

        assert_eq!(made.iter().map(|stage| stage.id).collect::<Vec<_>>(), [
            StageId::MirrorView,
            StageId::MirrorView,
            StageId::ShadowMap,
            StageId::MirrorView,
            StageId::FrameCopy,
        ]);
        let [sky, lightmap, map, lights, copy] = &made[..] else { panic!("five stages") };
        for stage in [sky, lightmap, lights] {
            assert_eq!((&stage.targets.color[..], stage.targets.depth), (&[COLOR][..], Some(DEPTH)));
        }
        assert!(sky.view.as_ref().is_some_and(|view| view.visible.is_some() && view.viewport == Some(scissor)));
        assert!(lightmap.view.as_ref().is_some_and(|view| Arc::ptr_eq(view, &window)));
        assert_eq!((lightmap.scissor, lights.scissor), (Some([10, 10, 100, 30]), Some([10, 10, 50, 30])));
        assert_eq!(map.targets.color, [TargetRef::Frame(TargetId::ShadowMap)]);
        assert!(map.view.is_none() && map.scissor.is_none());
        assert!(matches!(copy.kind, StageKind::Copy { from: COLOR, to: TargetRef::Frame(TargetId::Behind) }));
    }

    #[test]
    fn the_smaller_viewport_keeps_the_reflections_pixel_coordinates() {
        let full = mirror_view(&camera(), WALL, 50.0);
        let rectangle = [17, 10, 100, 30];
        let cropped = crop(full, rectangle);
        let pixel = |view: &View, [left, top, width, height]: [u32; 4], point| {
            let [x, y, z, w] = view.clip(point);
            [left as f32 + (1.0 + x / w) * width as f32 / 2.0, top as f32 + (1.0 - y / w) * height as f32 / 2.0, z / w]
        };
        for point in [[2.0, 5.0, 0.0], [4.5, 5.0, 1.5], [5.0, 2.0, 1.0]] {
            let main = pixel(&full, [0, 0, SIZE[0], SIZE[1]], point);
            let sub = pixel(&cropped, rectangle, point);
            assert!(main.into_iter().zip(sub).all(|(main, sub)| (main - sub).abs() < 1e-4));
        }
    }
}
