//! Ares `render/render_debug_structure`: structure debug colouring, cluster boxes, pathfinding and outside-the-BSP geometry.

// ---------------------------------------------------------------------------
// The camera outside the BSP: Sapien's automatic structure wireframe
// (`render_debug_structure`'s branch `debug_structure ||
// (debug_structure_automatic && <camera lost>)`; the lost test is
// `blam_sim::structures::structures::camera_lost`).
//
// Every edge of each active structure BSP's collision BSP, green; a red box
// round the union of the active BSPs' `world bounds`; Halo CE and Halo 2
// only, each collision surface flagged invisible as a fan of triangles from
// its first vertex, red at alpha 0.25. Halo 2's lines write depth (its
// `rasterizer_debug_begin(1)`), the others' do not.

pub mod outside_bsp {
    use blam_sim::math::bounds::Aabb;
    use blam_sim::physics::collision_bsp::CollisionSurface;
    use blam_sim::scenario::scenario_zone_state::Level;
    use blam_sim::structures::structures::{fills_invisible_surfaces, lines_write_depth};
    use blam_tags::math::RealPoint3d;

    use crate::render::render_debug_commands::OverlayOut;

    /// The collision edges: `global_real_argb_green` (Halo 2 MCC `0xC76290`,
    /// Halo 3 `0x140E36A70`: argb 1, 0, 1, 0).
    pub const EDGE_COLOUR: [u8; 4] = [0, 255, 0, 255];
    /// The world bounds: `global_real_argb_red` (argb 1, 1, 0, 0).
    pub const WORLD_BOUNDS_COLOUR: [u8; 4] = [255, 0, 0, 255];
    /// Halo CE's and Halo 2's invisible surfaces: argb 0.25, 1, 0, 0 (CE
    /// Sapien's `j_0`, Halo 2 MCC `0xD958B0`).
    pub const INVISIBLE_SURFACE_COLOUR: [u8; 4] = [255, 0, 0, 64];

    fn point(p: RealPoint3d) -> [f32; 3] {
        [p.x, p.y, p.z]
    }

    /// The edges (and, Halo CE / Halo 2, the invisible surfaces) of each
    /// active BSP's structure collision.
    pub fn geometry_out<M>(level: &Level) -> OverlayOut<M> {
        let mut out = OverlayOut::default();
        let fill = fills_invisible_surfaces(level.scenario.game);
        out.lines.write_depth = lines_write_depth(level.scenario.game);
        for b in level.collision.bsps.iter().filter(|b| level.active.contains(b.index)) {
            let bsp = &b.structure;
            for edge in &bsp.edges {
                let (Some(&a), Some(&z)) = (bsp.vertices.get(edge.start_vertex as usize), bsp.vertices.get(edge.end_vertex as usize)) else { continue };
                out.lines.line(point(a), point(z), EDGE_COLOUR);
            }
            if !fill {
                continue;
            }
            for (s, surface) in bsp.surfaces.iter().enumerate() {
                if surface.flags & CollisionSurface::INVISIBLE == 0 {
                    continue;
                }
                let polygon: Vec<[f32; 3]> = bsp.surface_polygon(s as u32).into_iter().map(point).collect();
                for pair in polygon.windows(2).skip(1) {
                    out.lines.triangle(polygon[0], pair[0], pair[1], INVISIBLE_SURFACE_COLOUR);
                }
            }
        }
        out
    }

    /// What the camera outside the BSP adds: `geometry` and the bounds box.
    pub fn compose<M: Clone>(geometry: &OverlayOut<M>, bounds: Option<&Aabb>) -> OverlayOut<M> {
        let mut out = geometry.clone();
        if let Some(bounds) = bounds {
            out.lines.aabb(bounds, WORLD_BOUNDS_COLOUR);
        }
        out
    }
}
