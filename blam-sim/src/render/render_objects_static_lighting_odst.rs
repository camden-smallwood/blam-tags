//! ODST object lighting: Halo 3's
//! ([`crate::render::render_objects_static_lighting`]) with one difference in
//! the rays.
//!
//! `lights_prepare_for_object_static_new` (ODST `atlas_tag_test`
//! `0x140B8F5D0`; Ares `objects/object_lights.cpp:178`) asks in the same order
//! (sky, air probes, named air probe, stored probe from the object's `Lbsp`,
//! rays, air probe blend, sky), by the same flags. The difference is in
//! `lights_distant_lighting_at_point_new` (ODST `0x140B8EBA0`; Ares `:455`):
//!
//! - Halo 3 casts the nine `lightmap_sample_raycast_sideways` vectors as
//!   stored (`(±10, 0, ∓5)` …, `(0, 0, −40)`);
//! - ODST multiplies each by the object's bounding radius (the table at
//!   `0x14138D7D0` holds Halo 3's nine vectors). The start stays `−0.001 ×`
//!   the vector as it is cast.
//!
//! Every other set of rays (flying, dead biped, scenery or biped, anything
//! else) is Halo 3's, read from the same function with ODST's type numbers
//! (scenery 7, biped 0, vehicle 1).
//!
//! A named air probe is looked for in the object's own BSP first, then in every
//! BSP (index assignment `0x140ACE210`; the scenario's own list, BSP byte 254,
//! resolves to a probe of the same name in the zone set, `0x1406DD230`). `all`
//! is index 65,530, Halo 3's 30,000.

/// How much longer than the table the sideways rays of an object of bounding
/// radius `radius` are (`0x140B8EBA0`). Reach and Halo 4 stretch theirs the
/// same way.
pub(crate) fn odst_sideways_stretch(radius: f32) -> f32 {
    radius.max(0.05)
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;

    use super::*;
    use crate::game::game_rules::GameRules;
    use crate::render::render_objects_static_lighting::{LightRay, sideways_rays};

    #[test]
    fn sideways_rays_scale_with_the_radius() {
        let rules = GameRules::of(Some(GameId::Halo3Odst)).objects.lighting;
        let rays = |radius: f32| -> Vec<LightRay> { sideways_rays(&rules, [0.0; 3], odst_sideways_stretch(radius), 0.001) };
        let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        let two = rays(2.0);
        assert!(close(two[0].along, [-20.0, 0.0, -10.0]), "{:?}", two[0]);
        assert!(close(two[4].along, [0.0, 0.0, -80.0]), "{:?}", two[4]);
        assert!(close(two[4].start, [0.0, 0.0, 0.08]), "{:?}", two[4]);
        // The floor: a radius under 0.05 counts as 0.05.
        assert_eq!(rays(0.0)[4].along, rays(0.05)[4].along);
        assert!((rays(0.01)[4].along[2] + 2.0).abs() < 1e-6);
        // The control: only at a radius of 1 are they the table's own.
        assert_eq!(rays(1.0)[0].along, rules.sideways[0]);
        assert_ne!(two[0].along, rules.sideways[0]);
    }
}
