//! Halo CE's per-window light datum admission (`0x500020`),
//! without its room for 128 lights: the size of an array, no rule of a tag.

use std::sync::Arc;

use blam_sim::effects::effect_world::PartKey;
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::light_locations::{LightListing, LightPartition};
use blam_sim::objects::light_world::LightWorld;
use blam_sim::objects::object_attachments_halo1::{HALO1_SPECULAR_RADIUS_SCALE, halo1_light_bounding_sphere};
use blam_sim::structures::cluster_partitions::engine_point;
use blam_sim::visibility::visibility_portal_traversal_halo1::CeVisibility;
use blam_sim::visibility::visibility_projections_and_volumes::{SphereTest, visibility_volume_test_sphere};
use blam_tags::math::real_math::BoundingSphere;

use crate::render::views::render_view_frame::Out;
use crate::render::render_game_frame::ViewContext;
use crate::render::render_lights_screen::{ClassicLight, ClassicLights};

#[derive(Default)]
pub(super) struct CeLightAdmission {
    revision: Option<u64>,
    listed: Vec<(PartKey, Option<LightListing>)>,
    partition: LightPartition,
}

impl CeLightAdmission {
    pub(super) fn update(&mut self, world: &LightWorld, in_level: bool) {
        let revision = world.list_revision();
        if self.revision == Some(revision) {
            return;
        }
        self.revision = Some(revision);
        let current: Vec<_> = world.iter().map(|light| (light.key, light.listing.clone())).collect();
        if !in_level {
            self.partition = LightPartition::everywhere(current.len() as u32);
        } else if current.len() == self.listed.len() && current.iter().zip(&self.listed).all(|(current, old)| current.0 == old.0) {
            for (index, ((_, current), (_, old))) in current.iter().zip(&self.listed).enumerate() {
                if current != old {
                    self.partition.relist(index as u32, current.clone());
                }
            }
        } else {
            self.partition = LightPartition::new(current.iter().map(|(_, listing)| listing.clone()));
        }
        self.listed = current;
    }

    fn gathered(&self, cx: &ViewContext<'_>, size: usize, reflection: Option<&CeVisibility>) -> Vec<u32> {
        if let Some(reflection) = reflection {
            let clusters: Vec<_> = reflection.clusters.iter().map(|hit| hit.cluster).collect();
            let mut found = Vec::new();
            self.partition.collect(&clusters, &|index, bounds| reflection.clusters[index].sphere_visible(bounds), &mut found);
            found
        } else if let Some(walk) = cx.visible.and_then(|visible| visible.walk.as_deref()) {
            let clusters: Vec<_> = walk.region.clusters.iter().map(|cluster| cluster.cluster).collect();
            let sees = |index: usize, bounds: &BoundingSphere| {
                let center = engine_point(bounds.center);
                walk.region.cluster_volumes(&walk.region.clusters[index]).iter().any(|volume| {
                    visibility_volume_test_sphere(volume, center, bounds.radius) != SphereTest::Outside
                })
            };
            let mut found = Vec::new();
            self.partition.collect(&clusters, &sees, &mut found);
            found
        } else {
            (0..size as u32).filter(|&index| self.partition.is_located(index)).collect()
        }
    }
}

pub(super) fn select(cx: &ViewContext<'_>, lists: &CeLightAdmission, reflection: Option<&CeVisibility>) -> ClassicLights {
    let world = &cx.sim.effects.lights;
    let rows: Vec<_> = world.iter().collect();
    let mut found = ClassicLights::default();
    for index in lists.gathered(cx, rows.len(), reflection) {
        let Some(&row) = rows.get(index as usize) else { continue };
        let owner = row.object.and_then(|object| Some((object, cx.world.objects.objects().get(object)?)));
        let hidden = owner.is_some_and(|(at, owner)| Out::of(cx.input).leaves_out(owner.kind, at));
        if hidden && cx.input.only.is_none() {
            continue;
        }
        found.listed.push(index);
        let Some(LitLight::Halo1(light)) = &row.lit else { continue };
        let Some(LightDefinition::Halo1(definition)) = world.definition(row.key).map(Arc::as_ref) else { continue };
        if !definition.dynamic || light.color == [0.0; 3] || !light.radius.is_finite() || light.radius <= 0.0 {
            continue;
        }
        let bounds = |scale| {
            let (center, radius) = halo1_light_bounding_sphere(light.position, light.forward, light.radius * scale, definition);
            BoundingSphere { center, radius }
        };
        found.drawn.push(ClassicLight {
            light: index,
            dynamic: bounds(1.0),
            specular: (!row.policy.no_specular).then(|| bounds(HALO1_SPECULAR_RADIUS_SCALE)),
            clusters: row.listing.as_ref().map(|listing| Arc::clone(&listing.clusters)),
        });
    }
    found
}
