//! W10b's kit gates: Halo CE object attachments and device inputs at rest.
//!
//! - Attachments (`a30`, `a10`): every created object's `light` attachments,
//!   in order, are the lights CE-E's assembly attaches to it
//!   (`object_attached_lights`, read separately from the same block); the
//!   same lists paired with the next object's must disagree somewhere.
//! - Device power: a device with no power group is 0 exactly when it is
//!   `initially off`; a non-device has none.
//! - Shadow casters: each caster's shadow matrix holds its own bounding
//!   sphere centre in its receiver box, and a point 5 radii above it is not.
//!
//! Kit root from `BLAM_TEST_HCEEK` through `blam_tags::test_kits`. Release
//! only. Counts print.

use blam_sim::objects::object_attachments_halo1::{Halo1ShadowMatrix, halo1_device_power, halo1_object_attachments};
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_objects_static_lighting::placement_bounding_sphere;
use blam_sim::scenario::scenario_level_assembly_halo1::halo1_level_assembly;
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

fn kit() -> Option<BackendTags> {
    let tags = kit_tags("BLAM_TEST_HCEEK")?;
    Some(BackendTags::kit_folder(GameId::HaloCe, tags, definitions_root()))
}

#[test]
fn attachments_agree_with_the_assembly_lights() {
    let Some(kit) = kit() else {
        eprintln!("BLAM_TEST_HCEEK not set: skipped");
        return;
    };
    for path in ["levels\\a30\\a30", "levels\\a10\\a10"] {
        let level = level_load(&kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let assembly = halo1_level_assembly(&level, &kit);
        let mut warnings = Vec::new();
        let attachments = halo1_object_attachments(&level, &kit, &mut warnings);
        assert_eq!(attachments.len(), level.objects.len());
        let lights_of = |i: usize| -> Vec<String> {
            attachments[i].iter().filter(|a| a.tag.group == Some(u32::from_be_bytes(*b"ligh"))).map(|a| format!("{}@{}", a.tag.path.to_ascii_lowercase(), a.marker)).collect()
        };
        let assembled_of = |i: usize| -> Vec<String> {
            assembly.object_attached_lights[i].iter().map(|a| format!("{}@{}", assembly.lights[a.light].tag.path.to_ascii_lowercase(), a.marker)).collect()
        };
        let total: usize = attachments.iter().map(Vec::len).sum();
        let lit = (0..level.objects.len()).filter(|&i| !lights_of(i).is_empty()).count();
        let mut groups: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for a in attachments.iter().flatten() {
            *groups.entry(blam_sim::tag_files::reference_group_name(&a.tag).to_owned()).or_default() += 1;
        }
        eprintln!("{path}: {} objects, {total} attachments {groups:?}, {lit} objects with lights, warnings {}", level.objects.len(), warnings.len());
        for i in 0..level.objects.len() {
            assert_eq!(lights_of(i), assembled_of(i), "{path}: object {i}");
        }
        // The control: shifted by one object, some list disagrees.
        let shifted = (0..level.objects.len().saturating_sub(1)).any(|i| lights_of(i) != assembled_of(i + 1));
        assert!(lit == 0 || shifted, "{path}: shifting the objects changed nothing, so the lists cannot tell objects apart");

        // Device power at rest.
        let mut counts = [0usize; 3];
        for o in &level.objects {
            let p = &level.scenario.placements[o.placement as usize];
            match (halo1_device_power(&level.scenario, p), p.device.as_ref()) {
                (None, _) => {
                    assert!(!p.kind.is_device(), "{path}: a device without power");
                    counts[0] += 1;
                }
                (Some(power), Some(d)) => {
                    if d.power_group.is_none() {
                        assert_eq!(power == 0.0, d.initially_off, "{path}: placement {}", o.placement);
                    }
                    counts[if power == 0.0 { 1 } else { 2 }] += 1;
                }
                (Some(_), None) => panic!("{path}: power without device data"),
            }
        }
        eprintln!("{path}: non-devices {}, devices off {}, on {}", counts[0], counts[1], counts[2]);

        // Shadow casters' boxes, over each object's sphere (the
        // definition's bounding offset and radius: Halo CE's load reads no
        // placement bounds, so the placement's own sphere is a point).
        let mut casters = 0;
        for (i, o) in level.objects.iter().enumerate() {
            let Some(light) = assembly.object_lights.get(i).filter(|l| l.casts_shadow) else { continue };
            let (c, r) = light.sphere;
            if r <= 0.0 {
                continue;
            }
            let (_, placement_r) = placement_bounding_sphere(&level.scenario.placements[o.placement as usize]);
            assert_eq!(placement_r, 0.0, "{path}: object {i}: no Halo CE placement carries bounds (else the sphere has two sources)");
            let m = Halo1ShadowMatrix::new(c, r, light.lighting.shadow_vector);
            assert!(m.box_contains(m.position), "{path}: object {i}");
            let above = [0, 1, 2].map(|k| c[k] - light.lighting.shadow_vector[k] * 5.0 * r);
            assert!(!m.box_contains(above), "{path}: object {i}: the box must end half a radius behind the centre");
            casters += 1;
        }
        eprintln!("{path}: {casters} shadow casters with a radius");
        assert!(casters > 0, "{path}: no caster has a radius (the definitions' bounding radius went unread)");
    }
}
