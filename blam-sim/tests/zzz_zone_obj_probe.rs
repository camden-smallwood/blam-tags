//! Temporary probe (ZONE-OBJ): which created objects sit near given points.
use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::physics::collisions::BspPointQuery;
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::tag_files::KitFolder;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

#[test]
fn zone_obj_probe() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let spec = std::env::var("ZO_PROBE").unwrap_or_default();
    for item in spec.split(';').filter(|s| !s.is_empty()) {
        let mut parts = item.split('|');
        let path = parts.next().unwrap();
        let pts: Vec<[f32; 3]> = parts.map(|p| { let v: Vec<f32> = p.split(',').map(|x| x.trim().parse().unwrap()).collect(); [v[0], v[1], v[2]] }).collect();
        let mut k = KitFolder::new(GameId::HaloReach, tags.clone(), definitions_root());
        let level = level_load(&mut k, path, None, &CreationOptions::default()).unwrap();
        let m = &level.scenario;
        eprintln!("{path}: selection {:?} active {:#x}; zone sets:", level.selection, level.active.0);
        for (i, z) in m.zone_sets.iter().enumerate() { eprintln!("   zs {i} {} bsps {:#x}", z.name, z.bsps.0); }
        for (i, b) in m.bsps.iter().enumerate() { eprintln!("   bsp {i} {:?}", b.structure.as_ref().map(|r| &r.path)); }
        for c in &level.objects {
            let p = &m.placements[c.placement as usize];
            let near = pts.iter().any(|q| { let d = [(p.position.x - q[0]), (p.position.y - q[1]), (p.position.z - q[2])]; (d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt() < 12.0 });
            if !near { continue; }
            let inside = level.collision.bsp_containing(level.active, p.position);
            eprintln!("  obj p{} {:?} {} at ({:.1},{:.1},{:.1}) flags {:?} stored {:#x} manual {:#x} policy {:?} origin {:?} parent {:?} bsps {:#x} inside {:?} bounds {:?} src {:?}",
                c.placement, p.kind, p.definition.as_ref().map_or("", |d| d.path.as_str()), p.position.x, p.position.y, p.position.z,
                p.flags, p.stored_can_attach.0, p.manual_bsps.0, p.bsp_policy, p.origin_bsp, p.parent.as_ref().map(|r| r.name), c.bsps.0, inside, p.bounds, p.source);
        }
    }
}
