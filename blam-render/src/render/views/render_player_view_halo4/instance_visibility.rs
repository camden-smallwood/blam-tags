//! Halo 4 and H2AMP collect placed BSP instances through each walked cluster's
//! six-plane volumes (H4 tag_test `0x14077D4F0`, H2AMP Sapien `0x140B480C0`).
//! Use conservative world bounds for the two tiers of the query: the prefab
//! merge rebuilds memberships, but does not compile fresh Havok MOPPs.

use std::collections::{HashMap, HashSet};

use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_state::{Level, LoadedBsp};
use blam_sim::structures::structure_instance_groups_halo4::{InstanceGroup, InstanceGroups, structure_instance_groups_read_halo4};
use blam_sim::structures::structure_instance_imposters_reach::{ImposterBuild, ImposterRules, LevelInstanceImposters};
use blam_sim::tag_files::BackendTags;
use blam_sim::visibility::visibility_collection::{DistanceFade, FadeRange, VisibilityRegion, instance_lod_scale};
use blam_sim::visibility::visibility_projections_and_volumes::{SphereTest, VisibilityVolume};
use blam_tags::math::real_math::{Aabb, BoundingSphere, length, minus};

use crate::render::render::frame_caches_off;
use crate::render::render_structure::{InstanceOrigin, LevelScene};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render_methods::render_method_submit_halo4::ALBEDO;
use super::STATIC_LIGHTING;
use crate::structures::structure_instance_imposters_halo4::H4Imposters;
use crate::structures::structure_instance_imposters_reach::imposter_instance_fade;

#[derive(Debug)]
struct Member {
    bounds: Aabb,
    sphere: BoundingSphere,
    fade: FadeRange,
    mesh: Option<u32>,
    imposter: Option<u32>,
    stipple_mesh: bool,
}

#[derive(Debug)]
struct Group {
    bounds: Aabb,
    info: InstanceGroup,
    /// Its BSP names an `instance imposters` tag: past the group's distance
    /// the group is drawn as its imposters, however many of its members have
    /// one (Halo 4 Sapien 0x140B439C0, H2AMP Sapien 0x140B480C0).
    can_replace: bool,
}

#[derive(Debug)]
struct BspGroups {
    groups: Vec<Group>,
    members: Vec<Option<Member>>,
    /// None is a cluster without a valid render mesh.
    clusters: Vec<Option<Vec<u16>>>,
}

#[derive(Debug, Default)]
pub(super) struct InstanceVisibility {
    bsps: HashMap<u8, BspGroups>,
    /// Only grouped scene placements are replaced; leave ungrouped editor
    /// data and unrelated drawables in the generic list.
    mesh_bsps: HashMap<u32, u8>,
    mesh_bsp_index: Vec<Option<u8>>,
    lod: f32,
}

#[derive(Debug, Default)]
pub(super) struct InstanceSelection {
    authoritative: HashSet<u8>,
    meshes: Vec<(u32, f32)>,
    imposters: Vec<(u32, f32)>,
    pub(super) stipple_bytes: HashMap<u32, u8>,
}

impl InstanceSelection {
    fn covers(&self, bsp: u8) -> bool {
        self.authoritative.contains(&bsp)
    }

    pub(super) fn imposters_in(&self, imposters: &H4Imposters, view: &View, clusters: Option<&[(u8, u16)]>) -> Vec<(u32, f32)> {
        let mut result = self.imposters.clone();
        let entries = &imposters.selection.entries;
        if entries.iter().any(|entry| !self.covers(entry.bsp)) {
            result.extend(imposters.selection.drawn_in(view, clusters).into_iter().filter_map(|(i, alpha, _)| {
                // place_imposters appends entries in increasing scene order.
                let at = entries.binary_search_by_key(&i, |entry| entry.scene).ok()?;
                (!self.covers(entries[at].bsp)).then_some((i, alpha))
            }));
        }
        result
    }
}

impl InstanceVisibility {
    /// Independent kit-test oracle: check a placed card against every
    /// listing cluster and all eight corners, without collection marks.
    #[cfg(test)]
    pub(super) fn expected_card(&self, region: &VisibilityRegion, view: &View, bsp: u8, group: u16, member: u16) -> Option<bool> {
        let data = self.bsps.get(&bsp)?;
        let g = &data.groups[usize::from(group)];
        let m = data.members[usize::from(member)].as_ref()?;
        let replace = g.can_replace && blam_sim::structures::structure_instance_imposters_reach::group_draws_as_imposter(&g.info, view.position, self.lod);
        let alpha = GroupView { view, lod: self.lod, fade_scale: None }.alpha(m);
        if m.imposter.is_none() || (!replace && alpha >= 1.0) { return Some(false); }
        let intersects = |volume: &VisibilityVolume, bounds: &Aabb| volume.planes.iter().all(|p| {
            (0..8).any(|bits| {
                let at = |axis: usize| f64::from(if bits & (1 << axis) == 0 { bounds.min[axis] } else { bounds.max[axis] });
                at(0) * f64::from(p.i) + at(1) * f64::from(p.j) + at(2) * f64::from(p.k) <= f64::from(p.d)
            })
        });
        Some(region.clusters.iter().any(|c| c.cluster.bsp == bsp
            && data.clusters[usize::from(c.cluster.cluster)].as_ref().is_some_and(|list| list.contains(&group))
            && region.cluster_volumes(c).iter().any(|v| intersects(v, &g.bounds)
                && (replace || g.info.instances.len() == 1 || intersects(v, &m.bounds)))))
    }

    pub(super) fn load(provider: &BackendTags, level: &Level, scene: &LevelScene, found: &LevelInstanceImposters, imposters: &H4Imposters, lod: f32) -> Self {
        let mut out = Self { lod, ..Self::default() };
        if !lod.is_finite() || lod < 0.0 {
            return out;
        }
        let meshes: HashMap<(u8, u16), u32> = scene.origins.iter().enumerate().filter_map(|(i, origin)| match *origin {
            InstanceOrigin::Instance { bsp, index } => Some(((bsp, index), i as u32)),
            _ => None,
        }).collect();
        let placed: HashMap<_, _> = imposters.selection.entries.iter().map(|entry| ((entry.bsp, entry.imposter.instance), entry)).collect();
        for bsp in &level.bsps {
            let Some(reference) = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|b| b.structure.as_ref()) else { continue };
            let Ok(tag) = provider.read_reference_shared(reference) else { continue };
            // Prefab connection builds the runtime groups after reading the
            // loose BSP. Its original flag only describes the stored tree.
            if bsp.instance_groups.is_none() && !tag.root().field("flags").is_some_and(|f| {
                matches!((f.flag_bits(), f.option_index("has instance groups")), (Some(bits), Some(i)) if (bits >> i) & 1 != 0)
            }) {
                continue;
            }
            let stored;
            let groups = match &bsp.instance_groups {
                Some(rebuilt) => rebuilt,
                None => {
                    stored = structure_instance_groups_read_halo4(&tag);
                    &stored
                }
            };
            let has_tag = found.with_tag.contains(&bsp.index);
            let build = found.bsp(bsp.index).map(|b| &b.build);
            if has_tag && build.is_none() {
                continue; // The tag was named but could not be built.
            }
            let Some(mut data) = BspGroups::new(bsp, groups, build, |i| meshes.get(&(bsp.index, i)).copied()) else {
                #[cfg(test)]
                eprintln!("BSP {}: incomplete group data (rebuilt {}, {} groups, {} instances)", bsp.index, bsp.instance_groups.is_some(), groups.groups.len(), groups.instance_group.len());
                continue
            };
            for (i, member) in data.members.iter_mut().enumerate().filter_map(|(i, member)| member.as_mut().map(|m| (i, m))) {
                let placement = &bsp.structure.instances[i];
                let built = build.and_then(|b| Some((b.transition_distances.get(i).copied().flatten()?, b.policies.get(i).copied().flatten()?)));
                member.fade = imposter_instance_fade(ImposterRules::Halo4, has_tag, built, placement.imposter_transition_distance, lod);
                if let Some(mesh) = member.mesh
                    && let Some(instance) = scene.scene.instances.get(mesh as usize)
                    && let Some(mesh_entry) = scene.scene.meshes.get(instance.mesh.0 as usize)
                {
                    member.bounds = member.bounds.union(mesh_entry.desc.bounds.transformed(&instance.transform));
                    let desc = &mesh_entry.desc;
                    let layout = desc.layout_id();
                    // Keep the existing whole-draw fallback for a mesh with
                    // an opaque part that has no pass to stipple; the parts
                    // queued on the transparency lists follow their game
                    // (`takes_instance_byte`).
                    member.stipple_mesh = !desc.parts.is_empty() && desc.parts.iter().all(|part| {
                        let Some(material) = scene.scene.materials.get(part.material.0 as usize) else { return false };
                        let draws = |entry| material.passes.pass(entry, VertexKind::Rigid)
                            .is_some_and(|pass| pass.layout == layout && pass.fragment.is_some());
                        match part.kind {
                            PartKind::Opaque => draws(ALBEDO)
                                && (material.passes.stencil_reference(ALBEDO).is_some_and(|reference| reference & 0x80 != 0)
                                    || draws(STATIC_LIGHTING)),
                            PartKind::Transparent | PartKind::TransparentAsDecal | PartKind::ShadowedTransparent => true,
                        }
                    });
                }
                if !placement.flags.cinema_only && !placement.flags.not_for_render
                    && let Some(entry) = placed.get(&(bsp.index, i as u16))
                {
                    member.imposter = Some(entry.scene);
                    member.bounds = member.bounds.union(sphere_bounds(entry.sphere));
                }
            }
            for group in &mut data.groups {
                group.can_replace = has_tag;
            }
            // A valid hit must not replace geometry with a shader/mesh the
            // imposter layer failed to place. A member the tag authors no
            // imposter for still leaves with its group.
            if build.is_some_and(|b| b.imposters.iter().any(|i| {
                let placement = &bsp.structure.instances[usize::from(i.instance)];
                data.groups[usize::from(i.group)].info.cluster_count != 0
                    && !placement.flags.cinema_only && !placement.flags.not_for_render
                    && !placed.contains_key(&(bsp.index, i.instance))
            })) || !data.finish_bounds() {
                continue;
            }
            out.mesh_bsps.extend(data.members.iter().flatten().filter_map(|i| Some((i.mesh?, bsp.index))));
            out.bsps.insert(bsp.index, data);
        }
        out.index_mesh_bsps();
        out
    }

    /// The placements that can draw with a fade byte: every member whose
    /// distance fades it, with or without an imposter.
    pub(super) fn stipple_meshes(&self) -> impl Iterator<Item = u32> + '_ {
        self.bsps.values().flat_map(|bsp| bsp.members.iter().flatten())
            .filter(|member| member.stipple_mesh && member.fade.distance.is_some())
            .filter_map(|member| member.mesh)
    }

    fn index_mesh_bsps(&mut self) {
        if let Some(&last) = self.mesh_bsps.keys().max() {
            self.mesh_bsp_index.resize(last as usize + 1, None);
            for (&mesh, &bsp) in &self.mesh_bsps {
                self.mesh_bsp_index[mesh as usize] = Some(bsp);
            }
        }
    }

    pub(super) fn apply(&self, region: &VisibilityRegion, view: &View, visible: &mut VisibleSet) -> Option<InstanceSelection> {
        self.apply_with_control(region, view, visible, frame_caches_off("campaign_h4_view"))
    }

    fn apply_with_control(&self, region: &VisibilityRegion, view: &View, visible: &mut VisibleSet, control: bool) -> Option<InstanceSelection> {
        let mut picked = self.collect_with_control(region, view, control)?;
        if control {
            visible.instances.retain(|(i, _)| self.mesh_bsps.get(i).is_none_or(|&bsp| !picked.covers(bsp)));
        } else if !picked.authoritative.is_empty() {
            let mut replace = [false; 256];
            for &bsp in &picked.authoritative {
                replace[usize::from(bsp)] = true;
            }
            visible.instances.retain(|&(i, _)| {
                self.mesh_bsp_index.get(i as usize).copied().flatten().is_none_or(|bsp| !replace[usize::from(bsp)])
            });
        }
        visible.instances.append(&mut picked.meshes);
        Some(picked)
    }

    #[cfg(test)]
    fn collect(&self, region: &VisibilityRegion, view: &View) -> Option<InstanceSelection> {
        self.collect_with_control(region, view, frame_caches_off("campaign_h4_view"))
    }

    fn collect_with_control(&self, region: &VisibilityRegion, view: &View, control: bool) -> Option<InstanceSelection> {
        if region.overflowed || self.bsps.is_empty() || !view.position.iter().all(|x| x.is_finite()) {
            return None;
        }
        let mut result = InstanceSelection { authoritative: self.bsps.keys().copied().collect(), ..Default::default() };
        for reached in &region.clusters {
            let key = reached.cluster;
            if let Some(bsp) = self.bsps.get(&key.bsp) {
                let volumes = region.cluster_volumes(reached);
                if bsp.clusters.get(usize::from(key.cluster)).is_none()
                    || volumes.len() != usize::from(reached.volume_count) || volumes.is_empty()
                    || volumes.iter().flat_map(|v| v.planes).any(|p| ![p.i, p.j, p.k, p.d].into_iter().all(f32::is_finite))
                {
                    result.authoritative.remove(&key.bsp);
                }
            }
        }
        let query = GroupView { view, lod: self.lod, fade_scale: (!control).then(|| instance_lod_scale(view, self.lod)) };
        let mut marks: HashMap<_, _> = result.authoritative.iter().map(|&bsp| {
            (bsp, control.then(|| Marks::new(&self.bsps[&bsp])))
        }).collect();
        let mut partial = Vec::new();
        for reached in &region.clusters {
            let key = reached.cluster;
            let Some(bsp_marks) = marks.get_mut(&key.bsp) else { continue };
            let bsp = &self.bsps[&key.bsp];
            let Some(groups) = &bsp.clusters[usize::from(key.cluster)] else { continue };
            if groups.is_empty() {
                continue;
            }
            let marks = bsp_marks.get_or_insert_with(|| Marks::new(bsp));
            for source in region.cluster_volumes(reached) {
                let volume = GroupVolume { source, prepared: (!control).then(|| source.planes.map(SupportPlane::new)) };
                partial.clear();
                for &id in groups {
                    if marks.groups[usize::from(id)] {
                        continue;
                    }
                    match volume.classify(&bsp.groups[usize::from(id)].bounds) {
                        SphereTest::Inside => marks.add_group(bsp, id, None, &query, &mut result),
                        SphereTest::Partial => partial.push(id),
                        SphereTest::Outside => {}
                    }
                }
                // Native visits the complete hits before the partial hits of
                // this volume. A partial mesh query does not close the group.
                for &id in &partial {
                    if !marks.groups[usize::from(id)] {
                        marks.add_group(bsp, id, Some(&volume), &query, &mut result);
                    }
                }
            }
        }
        Some(result)
    }
}

impl BspGroups {
    fn new(bsp: &LoadedBsp, groups: &InstanceGroups, build: Option<&ImposterBuild>, mesh: impl Fn(u16) -> Option<u32>) -> Option<Self> {
        let count = bsp.structure.instances.len();
        if groups.groups.is_empty() || groups.instance_group.len() != count
            || groups.cluster_groups.len() != bsp.structure.clusters.len()
            || build.is_some_and(|b| b.groups.len() != groups.groups.len()
                || b.imposters.iter().any(|i| usize::from(i.group) >= groups.groups.len()
                    || groups.instance_group.get(usize::from(i.instance)) != Some(&Some(i.group))))
        {
            return None;
        }
        let mut members: Vec<Option<Member>> = (0..count).map(|_| None).collect();
        let mut data = Vec::with_capacity(groups.groups.len());
        for (id, info) in groups.groups.iter().enumerate() {
            let info = if let Some(build) = build {
                let rebuilt = &build.groups[id];
                if info.instances != rebuilt.instances {
                    return None;
                }
                rebuilt
            } else {
                info
            };
            if info.instances.is_empty() || info.instances.len() > 32
                || ![info.maximum_imposter_distance, info.minimum_centrifugal_distance].into_iter().all(|d| d.is_finite() && d >= 0.0)
            {
                return None;
            }
            for &i in &info.instances {
                let index = usize::from(i);
                let slot = members.get_mut(index)?;
                if slot.is_some() || groups.instance_group[index].map(usize::from) != Some(id) {
                    return None;
                }
                let instance = &bsp.structure.instances[index];
                let p = instance.world_sphere_center;
                let sphere = BoundingSphere { center: [p.x, p.y, p.z], radius: instance.world_sphere_radius };
                if !sphere.radius.is_finite() || sphere.radius < 0.0 || !sphere.center.into_iter().all(f32::is_finite)
                    || !instance.imposter_transition_distance.is_finite() {
                    return None;
                }
                *slot = Some(Member { bounds: sphere_bounds(sphere), sphere, fade: FadeRange::default(), mesh: mesh(i), imposter: None, stipple_mesh: false });
            }
            data.push(Group { bounds: Aabb::EMPTY, info: info.clone(), can_replace: false });
        }
        // A stored tree can predate a prefab merge or an editor change.
        // Check it against the assembled cluster buckets before using any
        // misses to remove meshes. A rebuilt tree gets the same ID checks.
        let mut listed = vec![0usize; data.len()];
        let clusters = bsp.structure.clusters.iter().zip(&groups.cluster_groups).map(|(cluster, ids)| {
            for &id in ids {
                *listed.get_mut(usize::from(id))? += 1;
            }
            let valid_mesh = cluster.mesh.is_some_and(|i| bsp.geometry.meshes.get(usize::from(i)).is_some());
            // The builder deliberately excludes zero-budget meshes. Those
            // placements have no group, so apply() leaves them in the
            // generic list. A stale listing for a grouped mesh is unsafe.
            if valid_mesh && cluster.instance_buckets.iter().flat_map(|b| &b.instances).any(|&i| {
                usize::from(i) >= count || (mesh(i).is_some() && groups.instance_group[usize::from(i)]
                    .is_some_and(|id| !ids.contains(&id) || members[usize::from(i)].is_none()))
            }) {
                return None;
            }
            Some(valid_mesh.then(|| ids.clone()))
        }).collect::<Option<Vec<_>>>()?;
        if listed.into_iter().zip(&data).any(|(count, group)| count != usize::from(group.info.cluster_count)) {
            return None;
        }
        Some(Self { groups: data, members, clusters })
    }

    fn finish_bounds(&mut self) -> bool {
        if self.members.iter().flatten().any(|member| !valid_bounds(&member.bounds)) {
            return false;
        }
        for group in &mut self.groups {
            let center = group.info.center;
            let radius = group.info.radius;
            if !radius.is_finite() || radius < 0.0 || ![center.x, center.y, center.z].into_iter().all(f32::is_finite) {
                return false;
            }
            group.bounds = sphere_bounds(BoundingSphere { center: [center.x, center.y, center.z], radius });
            for &i in &group.info.instances {
                let member = self.members[usize::from(i)].as_ref().expect("validated group member");
                group.bounds = group.bounds.union(member.bounds);
            }
            if !valid_bounds(&group.bounds) {
                return false;
            }
        }
        true
    }
}

fn sphere_bounds(sphere: BoundingSphere) -> Aabb {
    let min = sphere.center.map(|x| x - sphere.radius);
    let max = sphere.center.map(|x| x + sphere.radius);
    Aabb { min, max }
}

fn valid_bounds(bounds: &Aabb) -> bool {
    bounds.min.into_iter().zip(bounds.max).all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
}

/// Only reject a box when a plane excludes every point; the other support
/// vertex distinguishes complete hits. Using f64 for the support distances
/// keeps the large unbounded far plane and the boundary comparisons stable.
fn classify(volume: &VisibilityVolume, bounds: &Aabb) -> SphereTest {
    let mut hit = SphereTest::Inside;
    for p in &volume.planes {
        let mut nearest = -f64::from(p.d);
        let mut farthest = nearest;
        for (axis, n) in [p.i, p.j, p.k].into_iter().map(f64::from).enumerate() {
            let a = n * f64::from(bounds.min[axis]);
            let b = n * f64::from(bounds.max[axis]);
            nearest += a.min(b);
            farthest += a.max(b);
        }
        if nearest > 0.0 {
            return SphereTest::Outside;
        }
        if farthest >= 0.0 {
            hit = SphereTest::Partial;
        }
    }
    hit
}

struct GroupVolume<'a> {
    source: &'a VisibilityVolume,
    prepared: Option<[SupportPlane; 6]>,
}

impl GroupVolume<'_> {
    fn classify(&self, bounds: &Aabb) -> SphereTest {
        let Some(planes) = &self.prepared else { return classify(self.source, bounds) };
        let mut hit = SphereTest::Inside;
        for plane in planes {
            if plane.distance(bounds, false) > 0.0 {
                return SphereTest::Outside;
            }
            if hit == SphereTest::Inside && plane.distance(bounds, true) >= 0.0 {
                hit = SphereTest::Partial;
            }
        }
        hit
    }

    fn excludes(&self, bounds: &Aabb) -> bool {
        match &self.prepared {
            Some(planes) => planes.iter().any(|plane| plane.distance(bounds, false) > 0.0),
            None => classify(self.source, bounds) == SphereTest::Outside,
        }
    }
}

struct SupportPlane {
    normal: [f64; 3],
    offset: f64,
    negative: [bool; 3],
}

impl SupportPlane {
    fn new(plane: blam_tags::math::RealPlane3d) -> Self {
        let normal = [plane.i, plane.j, plane.k].map(f64::from);
        Self { normal, offset: -f64::from(plane.d), negative: normal.map(|n| n < 0.0) }
    }

    fn distance(&self, bounds: &Aabb, farthest: bool) -> f64 {
        // Finite planes and bounds are already checked. Select the same
        // support products before multiplying; keep the original sum order
        // and its strict outside / inclusive partial comparisons.
        let mut distance = self.offset;
        for axis in 0..3 {
            let bound = if self.negative[axis] ^ farthest { bounds.max[axis] } else { bounds.min[axis] };
            distance += self.normal[axis] * f64::from(bound);
        }
        distance
    }
}

struct GroupView<'a> {
    view: &'a View,
    lod: f32,
    fade_scale: Option<f32>,
}

impl GroupView<'_> {
    fn alpha(&self, member: &Member) -> f32 {
        // The H4 builder supplies one throttle for every transition. Reuse
        // its projection-dependent scale rather than recomputing it per mesh.
        if let Some(DistanceFade::Transition { complete, lod: Some(lod) }) = member.fade.distance
            && member.fade.start_px <= 0.0
        {
            let scale = self.fade_scale.filter(|_| lod.to_bits() == self.lod.to_bits())
                .unwrap_or_else(|| instance_lod_scale(self.view, lod));
            let distance = length(minus(member.sphere.center, self.view.position));
            return member_alpha(distance, complete * scale);
        }
        member.fade.alpha(self.view, &member.sphere)
    }
}

fn member_alpha(distance: f32, end: f32) -> f32 {
    // tag_test: H4 0x140495D10, H2AMP 0x140496E00. Keep the native subtraction
    // order before the fade is truncated to its byte.
    let band = (end * 0.15).min(3.0) + 0.0001;
    if distance >= end {
        0.0
    } else {
        let into_band = distance - (end - band);
        if into_band < 0.0 { 1.0 } else { (1.0 - into_band / band).clamp(0.0, 1.0) }
    }
}

struct Marks {
    groups: Vec<bool>,
    members: Vec<bool>,
}

impl Marks {
    fn new(bsp: &BspGroups) -> Self {
        Self { groups: vec![false; bsp.groups.len()], members: vec![false; bsp.members.len()] }
    }

    fn add_group(&mut self, bsp: &BspGroups, id: u16, partial: Option<&GroupVolume<'_>>, query: &GroupView<'_>, out: &mut InstanceSelection) {
        let group = &bsp.groups[usize::from(id)];
        let replace = group.can_replace && blam_sim::structures::structure_instance_imposters_reach::group_draws_as_imposter(&group.info, query.view.position, query.lod);
        let whole = replace || partial.is_none() || group.info.instances.len() == 1;
        self.groups[usize::from(id)] = whole;
        for &i in &group.info.instances {
            let index = usize::from(i);
            let member = bsp.members[index].as_ref().expect("validated group member");
            if self.members[index] || (!whole && partial.is_some_and(|v| v.excludes(&member.bounds))) {
                continue;
            }
            self.members[index] = true;
            if replace {
                // Only the group is listed, for the imposters it has: a
                // member without one draws nothing (Halo 4 Sapien
                // 0x140B45160, H2AMP Sapien 0x140B49860).
                if let Some(imposter) = member.imposter {
                    out.imposters.push((imposter, 1.0));
                }
                continue;
            }
            let alpha = query.alpha(member);
            if alpha > 0.0 && let Some(mesh) = member.mesh {
                out.meshes.push((mesh, alpha));
            }
            if alpha < 1.0 {
                if let Some(imposter) = member.imposter {
                    out.imposters.push((imposter, 1.0 - alpha));
                }
                if member.stipple_mesh && let Some(mesh) = member.mesh {
                    // The group route above stamps mode 9. A fading member's
                    // mesh draws with this byte whether or not it has an
                    // imposter (Halo 4 Sapien 0x140B452E0, H2AMP Sapien
                    // 0x140B499E0); its imposter draws with the same one.
                    let byte = crate::rasterizer::rasterizer_stipple_reach::fade_byte(alpha);
                    out.stipple_bytes.insert(mesh, byte);
                    if let Some(imposter) = member.imposter {
                        out.stipple_bytes.insert(imposter, byte);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_sim::visibility::visibility_collection::VisibleCluster;
    use blam_tags::math::{RealPlane3d, RealPoint3d};

    fn volume(near: f32, far: f32) -> VisibilityVolume {
        VisibilityVolume {
            planes: [
                RealPlane3d { i: 0.0, j: -1.0, k: 0.0, d: 1.0 },
                RealPlane3d { i: 0.0, j: 1.0, k: 0.0, d: 1.0 },
                RealPlane3d { i: 0.0, j: 0.0, k: -1.0, d: 1.0 },
                RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 1.0 },
                RealPlane3d { i: -1.0, j: 0.0, k: 0.0, d: -near },
                RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: far },
            ],
            ..Default::default()
        }
    }

    fn collector() -> InstanceVisibility {
        let members: Vec<_> = [0.0, 4.0].into_iter().enumerate().map(|(i, x)| {
            let sphere = BoundingSphere { center: [x, 0.0, 0.0], radius: 0.25 };
            Some(Member { bounds: sphere_bounds(sphere), sphere, fade: FadeRange::default(), mesh: Some(i as u32), imposter: Some(10 + i as u32), stipple_mesh: true })
        }).collect();
        let info = InstanceGroup {
            center: RealPoint3d { x: 2.0, y: 0.0, z: 0.0 }, radius: 2.25, cluster_count: 2,
            maximum_imposter_distance: 10.0, minimum_centrifugal_distance: 2.0,
            instances: vec![0, 1], ..Default::default()
        };
        let mut bsp = BspGroups {
            members,
            groups: vec![Group { bounds: Aabb::EMPTY, info, can_replace: true }],
            clusters: vec![Some(vec![0]), Some(vec![0]), Some(Vec::new())],
        };
        assert!(bsp.finish_bounds());
        let mut out = InstanceVisibility { bsps: [(0, bsp)].into(), mesh_bsps: [(0, 0), (1, 0)].into(), lod: 1.0, ..Default::default() };
        out.index_mesh_bsps();
        out
    }

    fn walk(cluster: u16, volumes: Vec<VisibilityVolume>) -> VisibilityRegion {
        VisibilityRegion {
            clusters: vec![VisibleCluster { cluster: ClusterReference { bsp: 0, cluster }, first_volume: 0, volume_count: volumes.len() as u16 }],
            volumes,
            overflowed: false,
        }
    }

    #[test]
    fn halo4_groups_use_six_planes_and_keep_later_partial_hits() {
        let collector = collector();
        let view = View::default();
        let first = walk(1, vec![volume(-1.0, 1.0)]);
        let second = walk(1, vec![volume(3.0, 5.0)]);
        let both = walk(1, vec![volume(-1.0, 1.0), volume(3.0, 5.0), volume(-1.0, 1.0)]);
        let draws = |region: &VisibilityRegion| collector.collect(region, &view).unwrap().meshes;
        assert_eq!(draws(&first), [(0, 1.0)], "far plane rejects member 1");
        assert_eq!(draws(&second), [(1, 1.0)], "near plane rejects member 0 at the same seed");
        assert_eq!(draws(&both), [(0, 1.0), (1, 1.0)], "partial hits don't close the group or re-add a reached member");
        assert!(draws(&walk(2, vec![volume(-1.0, 5.0)])).is_empty(), "a visible cluster without membership adds neither member");
    }

    #[test]
    fn halo4_group_imposter_replaces_meshes_past_the_unscaled_threshold() {
        let collector = collector();
        let region = walk(1, vec![volume(-1.0, 1.0)]);
        let at = |x| View { position: [x, 0.0, 0.0], ..View::default() };
        let near = collector.collect(&region, &at(-10.0)).unwrap();
        assert_eq!(near.meshes, [(0, 1.0)], "equality keeps the member query");
        assert!(near.imposters.is_empty());
        let far = collector.collect(&region, &at(-10.01)).unwrap();
        assert!(far.meshes.is_empty());
        assert_eq!(far.imposters, [(10, 1.0), (11, 1.0)], "a partial hit can replace the whole group");
        assert!(far.stipple_bytes.is_empty(), "group replacements use mode 9");
    }

    #[test]
    fn halo4_member_transition_submits_complementary_mesh_and_imposter() {
        let mut collector = collector();
        let view = View { position: [-5.5, 0.0, 0.0], ..View::default() };
        let bsp = collector.bsps.get_mut(&0).unwrap();
        bsp.members[0].as_mut().unwrap().fade = FadeRange::transition_lod(6.0 / instance_lod_scale(&view, 1.0), 1.0);
        let selection = collector.collect(&walk(1, vec![volume(-1.0, 1.0)]), &view).unwrap();
        assert_eq!(selection.meshes.len(), 1);
        assert_eq!(selection.imposters.len(), 1);
        let (mesh, alpha) = selection.meshes[0];
        assert_eq!((mesh, selection.imposters[0].0), (0, 10));
        assert!(alpha > 0.0 && alpha < 1.0);
        assert_eq!(selection.imposters[0].1, 1.0 - alpha);
        let byte = (alpha * 255.0) as u8;
        assert_eq!(selection.stipple_bytes, [(0, byte), (10, byte)].into());

        let member = collector.bsps.get_mut(&0).unwrap().members[0].as_mut().unwrap();
        member.stipple_mesh = false;
        let unpaired = collector.collect(&walk(1, vec![volume(-1.0, 1.0)]), &view).unwrap();
        assert_eq!(unpaired.meshes, selection.meshes);
        assert_eq!(unpaired.imposters, selection.imposters);
        assert!(unpaired.stipple_bytes.is_empty(), "unsupported meshes retain the original coverage");

        let member = collector.bsps.get_mut(&0).unwrap().members[0].as_mut().unwrap();
        member.stipple_mesh = true;
        member.imposter = None;
        let missing_card = collector.collect(&walk(1, vec![volume(-1.0, 1.0)]), &view).unwrap();
        assert_eq!(missing_card.meshes, selection.meshes);
        assert!(missing_card.imposters.is_empty());
        assert_eq!(missing_card.stipple_bytes, [(0, byte)].into(), "the mesh fades out by itself");
    }

    /// Past its distance a group leaves the geometry whole in a BSP that
    /// names an imposter tag, whether its members have an imposter or not.
    /// The control: a BSP with no tag keeps every mesh.
    #[test]
    fn halo4_replaced_groups_draw_no_member_geometry() {
        let mut collector = collector();
        let region = walk(1, vec![volume(-1.0, 5.0)]);
        let far = View { position: [-10.01, 0.0, 0.0], ..View::default() };
        let drawn = |collector: &InstanceVisibility| {
            let picked = collector.collect(&region, &far).unwrap();
            assert!(picked.stipple_bytes.is_empty());
            (picked.meshes, picked.imposters)
        };
        let cards = |collector: &mut InstanceVisibility, cards: [Option<u32>; 2]| {
            for (member, card) in collector.bsps.get_mut(&0).unwrap().members.iter_mut().flatten().zip(cards) {
                member.imposter = card;
            }
        };
        cards(&mut collector, [Some(10), None]);
        assert_eq!(drawn(&collector), (Vec::new(), vec![(10, 1.0)]), "the member without an imposter is gone too");
        cards(&mut collector, [None, None]);
        assert_eq!(drawn(&collector), (Vec::new(), Vec::new()), "a group with none");
        collector.bsps.get_mut(&0).unwrap().groups[0].can_replace = false;
        assert_eq!(drawn(&collector), (vec![(0, 1.0), (1, 1.0)], Vec::new()), "control: no tag");
    }

    #[test]
    fn halo4_collector_preserves_generic_fallback_on_incomplete_queries() {
        let collector = collector();
        let view = View::default();
        let generic = VisibleSet { instances: vec![(1, 0.25), (2, 1.0)], objects: Vec::new() };
        let region = walk(1, vec![volume(-1.0, 1.0)]);
        let mut visible = generic.clone();
        let selection = collector.apply(&region, &view, &mut visible).unwrap();
        assert!(selection.covers(0) && !selection.covers(1));
        assert_eq!(visible.instances, [(2, 1.0), (0, 1.0)], "remove generic-only members and restore collector-only ones without touching other draws");
        let mut malformed = region.clone();
        malformed.clusters[0].volume_count += 1;
        let mut visible = generic.clone();
        let selection = collector.apply(&malformed, &view, &mut visible).unwrap();
        assert!(!selection.covers(0), "an unavailable query is not an authoritative miss");
        assert_eq!(visible.instances, generic.instances);
        malformed.overflowed = true;
        assert!(collector.apply(&malformed, &view, &mut visible).is_none());
        assert_eq!(visible.instances, generic.instances);
    }

    #[test]
    fn halo4_group_cost_control_keeps_order_across_later_bsps() {
        let mut later = collector().bsps.remove(&0).unwrap();
        let mut collector = collector();
        for (i, member) in later.members.iter_mut().flatten().enumerate() {
            member.mesh = Some(20 + i as u32);
            member.imposter = Some(30 + i as u32);
            member.fade = FadeRange::transition_lod(6.0 / instance_lod_scale(&View::default(), 1.0), 1.0);
        }
        collector.bsps.insert(18, later);
        collector.mesh_bsps.extend([(20, 18), (21, 18)]);
        collector.index_mesh_bsps();
        let mut region = walk(0, vec![volume(-1.0, 1.0), volume(3.0, 5.0)]);
        let later = VisibleCluster { cluster: ClusterReference { bsp: 18, cluster: 1 }, first_volume: 1, volume_count: 1 };
        region.clusters.insert(0, later);
        region.clusters.push(VisibleCluster { first_volume: 0, ..later });
        let generic = VisibleSet { instances: vec![(20, 0.25), (8, 0.5), (0, 0.75), (41, 1.0)], objects: Vec::new() };
        let compare = |region: &VisibilityRegion, view: &View| {
            let sample = |control| {
                let mut visible = generic.clone();
                let picked = collector.apply_with_control(region, view, &mut visible, control).unwrap();
                let bits = |draws: Vec<(u32, f32)>| draws.into_iter().map(|(i, a)| (i, a.to_bits())).collect::<Vec<_>>();
                (picked.authoritative, bits(visible.instances), bits(picked.imposters))
            };
            let fast = sample(false);
            assert_eq!(fast, sample(true));
            fast
        };

        let default = View::default();
        let (_, meshes, _) = compare(&region, &default);
        assert_eq!(meshes.iter().map(|&(i, _)| i).collect::<Vec<_>>(), [8, 41, 21, 0, 1, 20]);
        let transition = View { position: [-5.5, 0.0, 0.0], ..default };
        let (_, _, cards) = compare(&region, &transition);
        assert_eq!(cards.iter().map(|&(i, _)| i).collect::<Vec<_>>(), [31, 30]);
        let far = View { position: [-10.01, 0.0, 0.0], ..default };
        let (_, _, cards) = compare(&region, &far);
        assert_eq!(cards.iter().map(|&(i, _)| i).collect::<Vec<_>>(), [30, 31, 10, 11]);

        // An unusable later cluster removes that BSP's authority even
        // though another cluster in the same BSP had a valid query.
        region.clusters.last_mut().unwrap().volume_count = 0;
        let (authority, meshes, _) = compare(&region, &default);
        assert!(!authority.contains(&18));
        assert_eq!(meshes.iter().map(|&(i, _)| i).collect::<Vec<_>>(), [20, 8, 41, 0, 1]);
    }

    #[test]
    fn halo4_prepared_support_planes_keep_oblique_boundary_hits() {
        let mut source = volume(-10.0, 10.0);
        source.planes[0] = RealPlane3d { i: -2.0, j: 3.0, k: -0.0, d: 2.0 };
        source.planes[5].d = f32::MAX;
        let prepared = GroupVolume { source: &source, prepared: Some(source.planes.map(SupportPlane::new)) };
        for (bounds, expected) in [
            (Aabb { min: [1.0, 0.0, -1.0], max: [1.0, 1.0, 1.0] }, SphereTest::Partial),
            (Aabb { min: [-1.0, 0.0, 0.0], max: [-1.0, 0.5, 0.5] }, SphereTest::Partial),
            (Aabb { min: [-2.0, 0.0, 0.0], max: [-2.0, 0.5, 0.5] }, SphereTest::Outside),
            (Aabb { min: [1.0, 0.0, 0.0], max: [2.0, 0.5, 0.5] }, SphereTest::Inside),
        ] {
            assert_eq!(classify(&source, &bounds), expected);
            assert_eq!(prepared.classify(&bounds), expected);
            assert_eq!(prepared.excludes(&bounds), expected == SphereTest::Outside);
        }
    }
}
