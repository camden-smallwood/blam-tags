//! Halo 3's player view of a level (Ares `render/views/render_player_view`). Flocks: boids appended to the level's objects as creatures.

use std::collections::HashMap;
use blam_sim::cubemaps::cubemap::ClusterCubemaps;
use blam_sim::geometry::geometry_sampling::Sh9Light;
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::tag_files::{BackendTags, TagRef};
use blam_sim::objects::object_placement::Halo3LevelObjects;
use blam_sim::objects::object_placement::LevelObject;
use blam_sim::render::render_objects_static_lighting::{Halo3ObjectLight, casts_lightmap_shadow};
use blam_sim::cubemaps::cubemap::{cluster_at, nearest_cluster_cubemap, ObjectCubemap};
use blam_sim::objects::object_definitions::halo3_object_definition;
use blam_sim::math::bounds::BoundingSphere;
use blam_sim::math::bounds::max_axis_scale;
use blam_sim::math::bounds::transform_point;
use blam_sim::render::render_objects::ObjectFade;
use blam_sim::ai::ai_flocks::FlockCreature;

/// What [`append_flock_creatures`] added.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlockPlacement {
    /// The `Halo3LevelObjects::objects` index of the first boid.
    pub first_object: u32,
    /// Boids appended (those whose creature read).
    pub objects: u32,
    /// Of them, with a model to draw.
    pub drawn: u32,
    pub warnings: Vec<String>,
}

/// Append `creatures` to `objects` as root creature objects, each with its
/// definition's default variant, initial change colours, fade, cluster and
/// cubemap, lit by one shared default sample (module doc), so
/// `halo3_place_object_meshes` places them with the level's own objects.
pub fn append_flock_creatures(
    objects: &mut Halo3LevelObjects,
    creatures: &[FlockCreature],
    level: &Level,
    cubemaps: &[Option<ClusterCubemaps>],
    p: &BackendTags,
) -> FlockPlacement {
    let mut out = FlockPlacement { first_object: objects.objects.len() as u32, ..FlockPlacement::default() };
    if creatures.is_empty() {
        return out;
    }
    // Definition and model indices per creature tag, read once each.
    let mut tables: HashMap<TagRef, Option<(u32, Option<u32>)>> = HashMap::new();
    let light = objects.lights.len() as u32;
    objects.lights.push(Halo3ObjectLight::new(Sh9Light::default_sample()));
    for creature in creatures {
        let entry = *tables.entry(creature.creature.clone()).or_insert_with(|| {
            let (mut definition, model) = halo3_object_definition(p, &creature.creature, &mut out.warnings)?;
            let model = model.map(|m| {
                objects.models.push(m);
                (objects.models.len() - 1) as u32
            });
            definition.model = model;
            objects.definitions.push(definition);
            Some(((objects.definitions.len() - 1) as u32, model))
        });
        let Some((definition, model)) = entry else { continue };
        let def = &objects.definitions[definition as usize];
        let variant = def.variant("");
        let permutations = model.and_then(|m| objects.models.get(m as usize)).map(|m| m.region_permutations(variant)).unwrap_or_default();
        // `object_change_colors` without a placement: each change colour's
        // first initial permutation fitting the default variant, its lower
        // bound.
        let mut change_colors = [[1.0; 3]; 4];
        for (slot, permutations) in change_colors.iter_mut().zip(&def.change_colors) {
            if let Some(fit) = permutations.iter().find(|e| e.variant.is_empty() || e.variant == def.variant_name("")) {
                *slot = fit.lower;
            }
        }
        let t = creature.transform;
        let sphere = BoundingSphere { center: transform_point(&t, def.bounding_offset), radius: def.bounding_radius * max_axis_scale(&t) };
        let index = objects.objects.len() as u32;
        let mut object = LevelObject {
            created: u32::MAX,
            placement: u32::MAX,
            kind: ObjectType::Creature,
            definition: Some(definition),
            model,
            name: Some(format!("flock {} boid", creature.flock)),
            variant: def.default_variant.clone(),
            permutations,
            change_colors,
            transform: t,
            sphere,
            parent: None,
            root: index,
            bsps: level.active,
            cluster: None,
            device: None,
            light,
            casts_shadow: casts_lightmap_shadow(ObjectType::Creature, def.lightmap_shadow_mode, def.does_not_cast_shadow),
            cubemap: None,
            fade: ObjectFade::Halo3 { begin: def.fade.0, disappear: def.fade.1 },
            pose: None,
        };
        if let Some((bsp, cluster)) = cluster_at(level, sphere.center) {
            object.cluster = Some((bsp, cluster));
            let lists = level.bsps.iter().position(|b| b.index == bsp).and_then(|i| cubemaps.get(i)).and_then(Option::as_ref);
            if let Some((bitmap_index, scenario_cubemap)) = lists.and_then(|l| nearest_cluster_cubemap(l, cluster, sphere.center)) {
                object.cubemap = Some(ObjectCubemap { bsp, cluster, bitmap_index, scenario_cubemap });
            }
        }
        if model.is_some() {
            out.drawn += 1;
        }
        objects.push_object(object);
        out.objects += 1;
    }
    out
}
