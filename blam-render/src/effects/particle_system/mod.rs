//! Halo 2's particles in the current view, without stepping the simulation:
//! the corners that the game's CPU works out, for the particle's own shader.

use blam_sim::effects::effect_world::PartLocation;
use blam_sim::effects::particles::{ParticleCorner, ParticleLook};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::render_method::GlobalSortLayer;

use crate::effects::effect_feed::{
    CornerRecord, DefinitionId, EffectDraw, EffectFeed, EffectMaterial, EffectRecords, EffectView, FeedPart, ParticleDrawProperties, ParticleFog, RecordKind,
};
use crate::gpu_particle::contrail_gpu::{H2Stream, stream_looks};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::SortLayer;

/// View adapter for the world's particle simulation.
pub(crate) struct ParticleSetFeed;

/// The shader the look's own tag names: a sprite's by its `shader template`,
/// a model's by the model's `shader`.
pub(crate) fn particle_looks(build: &MaterialBuild<'_>, id: &DefinitionId, look: &ParticleLook) -> Vec<(DefinitionId, EffectMaterial)> {
    let stream = if look.model.is_some() { H2Stream::Model } else { H2Stream::Sprite };
    stream_looks(build, id, &look.shader.material, stream)
}

/// c12 to c15 of a system. The game takes the planar fog's density out of c15
/// around the draw of a system whose cluster isn't in that fog (`0x7858E0` with
/// `0xA9E160`).
pub(crate) fn particle_fog_rows(mut rows: [[f32; 4]; 4], outside_planar_fog: bool) -> [[f32; 4]; 4] {
    if outside_planar_fog {
        rows[3][3] = 0.0;
    }
    rows
}

/// Whether a view draws a system without a test of its sphere: one in the
/// cluster that owns the sky the view sees, reached or not (0x81D870, asked at
/// 0x786D30 and 0x786680), and one that was drawn so before (`marked`), as long
/// as its own cluster is reached or it does not ask for that (0x786D30).
/// `asked`: where the view would look for it.
fn passes_with_sky(view: &EffectView<'_>, cluster: Option<ClusterReference>, asked: PartLocation, marked: bool) -> bool {
    let ParticleFog::Halo2(fog) = &view.terms.fog else { return false };
    let reached = || match (&view.visible.walk, asked) {
        (_, PartLocation::Outside) => false,
        (Some(walk), PartLocation::Cluster(cluster)) => walk.region.contains(cluster),
        (None, _) | (_, PartLocation::Unknown) => true,
    };
    fog.owns_visible_sky(cluster, view.visible.camera_cluster()) || marked && reached()
}

impl EffectFeed for ParticleSetFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let world = &view.sim.effects.particles;
        let mut corners = Vec::new();
        for part in world.parts() {
            let look = &part.definition.look;
            let [.., x, y, z] = part.now.frame;
            let mut asked = FeedPart {
                key: part.key,
                location: part.definition.walk_location(part.pvs_location()),
                object: part.now.object,
                look: DefinitionId::of(part.definition),
                element: 0,
                bounds: Some(part.bounds),
                layer: match look.shader.sort_layer {
                    GlobalSortLayer::PrePass => SortLayer::PRE,
                    GlobalSortLayer::PostPass => SortLayer::POST,
                    GlobalSortLayer::Invalid | GlobalSortLayer::Normal => SortLayer::NORMAL,
                },
                center: world.sort_sphere(part.key).map_or([x, y, z], |sphere| sphere.center),
                offset: 0.0,
                bias: part.definition.sort,
            };
            if passes_with_sky(view, part.location.cluster(), asked.location, world.draws_with_sky(part.key)) {
                (asked.location, asked.bounds) = (PartLocation::Unknown, None);
            }
            if !seen(&asked) {
                continue;
            }
            let outside_planar_fog = matches!(&view.terms.fog, ParticleFog::Halo2(fog) if !fog.in_planar_fog(part.cluster()));
            let properties = |tint| ParticleDrawProperties { tint, outside_planar_fog, ..ParticleDrawProperties::default() };
            world.vertices_by_emitter(part.key, view.view, &mut corners, |vertices| {
                #[cfg(test)]
                if !vertices.is_empty() {
                    crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Particles, part.key);
                }
                if look.model.is_some() {
                    // A draw for each color, which the shader has as a constant.
                    for model in vertices.chunk_by(|one, next| one.color == next.color) {
                        let tint = model.first().map(|corner| corner.color);
                        let corners = model.iter().map(|corner| CornerRecord { position: corner.place, uv: corner.billboard, ..CornerRecord::default() });
                        append(out, &asked, view, RecordKind::Triangles, corners, properties(tint));
                    }
                } else {
                    append(out, &asked, view, RecordKind::Quads, vertices.as_chunks::<6>().0.iter().flat_map(|sprite| sprite_corners(sprite, look.shader.h2_plasma)), properties(None));
                }
            });
        }
    }
}

/// The corners of a sprite's two triangles, as [`quad_indices`](crate::render::render_quad_batches::quad_indices)
/// makes them again. `particle_plasma`'s vertex shader takes the corner itself
/// where the others take the first frame's place in the sheet.
fn sprite_corners(vertices: &[ParticleCorner], plasma: bool) -> impl Iterator<Item = CornerRecord> + '_ {
    // The triangles are 0, 1, 2 and 0, 2, 3; a quad's are 0, 1, 2 and 2, 1, 3.
    [1, 2, 0, 5].into_iter().filter_map(move |at| vertices.get(at)).map(move |vertex| {
        let [next_u, next_v] = vertex.next_sprite;
        CornerRecord {
            position: vertex.place,
            uv: if plasma { vertex.billboard } else { vertex.sprite },
            color: vertex.color,
            black_point: next_u,
            fade: next_v,
            palette: vertex.blend,
        }
    })
}

fn append(
    out: &mut EffectRecords, part: &FeedPart, view: &EffectView<'_>, kind: RecordKind, corners: impl Iterator<Item = CornerRecord>, properties: ParticleDrawProperties,
) {
    let first = out.corners.len();
    out.corners.extend(corners);
    let (Ok(base), Ok(count)) = (u32::try_from(first), u32::try_from(out.corners.len() - first)) else {
        out.corners.truncate(first);
        return;
    };
    if count == 0 {
        return;
    }
    let draw = EffectDraw { look: part.look.clone(), element: part.element, kind, base, count, sort: Some(part.sort(view.view)) };
    out.push_particle_draw(draw, properties);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_quad_batches::quad_indices;

    /// The four corners kept of a sprite's six make its two triangles again.
    #[test]
    fn a_sprites_corners_make_the_same_triangles() {
        // Corners 0 to 3 around the quad, as the simulation lists them.
        let listed = [0u8, 1, 2, 0, 2, 3];
        let vertices = listed.map(|corner| ParticleCorner {
            place: [f32::from(corner), 0.0, 0.0],
            sprite: [0.25, 0.5],
            next_sprite: [0.75, 1.0],
            billboard: [1.0, 0.0],
            blend: 0.5,
            ..ParticleCorner::default()
        });
        let corners: Vec<_> = sprite_corners(&vertices, false).collect();
        let drawn: Vec<_> = quad_indices(0..1).map(|index| corners[index as usize].position[0] as u8).collect();
        let turned = |triangle: &[u8]| {
            let least = (0..3).min_by_key(|&at| triangle[at]).expect("three corners");
            [0, 1, 2].map(|at| triangle[(least + at) % 3])
        };
        let mut both: Vec<_> = drawn.chunks(3).map(turned).collect();
        both.sort_unstable();
        assert_eq!(both, [[0, 1, 2], [0, 2, 3]]);
        assert_eq!([corners[0].black_point, corners[0].fade, corners[0].palette], [0.75, 1.0, 0.5]);
        assert_eq!(corners[0].uv, [0.25, 0.5]);
        assert_eq!(sprite_corners(&vertices, true).next().expect("a corner").uv, [1.0, 0.0]);
    }

    /// Outside the planar fog only its density goes; the rest of c12 to c15
    /// stays.
    #[test]
    fn a_system_outside_the_planar_fog_takes_none_of_it() {
        let rows = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [0.5, 0.0, 0.8, 0.9]];
        assert_eq!(particle_fog_rows(rows, false), rows);
        assert_eq!(particle_fog_rows(rows, true), [rows[0], rows[1], rows[2], [0.5, 0.0, 0.8, 0.0]]);
    }

    /// With `BLAM_TEST_H2EK`: a sprite, a plain model and a plasma model draw
    /// through the vertex shader their pass names for them, which takes every
    /// input from the corners.
    #[test]
    fn kit_halo_2_particles_draw_through_their_own_shaders() {
        use crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench;
        use crate::render_methods::render_method_submit::MaterialPasses;
        use blam_tags::game::GameId;
        use std::sync::Arc;
        let Some(bench) = Bench::of(GameId::Halo2) else { return };
        for (group, path) in [
            (b"prt3", r"effects\generic\sparks\ember"),
            (b"PRTM", r"effects\particle_models\leaves\alder_leaves"),
            (b"PRTM", r"effects\particle_models\mesh_fx\plasma_ring"),
        ] {
            let look = bench.tags.runtime::<ParticleLook>((group, path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            let id = DefinitionId::of(&Arc::new(()));
            let looks = bench.with(|build| particle_looks(build, &id, &look));
            assert!(!looks.is_empty(), "{path}: it draws nothing: {:?}", bench.tags.report().notes());
            for (_, material) in looks {
                let EffectMaterial::Halo2Stream(material) = material else { panic!("{path}: a shader of its own") };
                let mut passes = 0;
                material.passes(&mut |entry, _, pass| {
                    let interface = pass.interface.as_deref().expect("an interface");
                    assert!(interface.attributes.is_empty(), "{path} {}: an input is not from the corners", entry.0);
                    if look.model.is_none() {
                        let vertex = pass.vertex.source().text();
                        assert!(vertex.contains("a_BINORMAL1 = vec4((vec4(corner_words[at+9u]"), "{path} {}: the second frame\n{vertex}", entry.0);
                    }
                    passes += 1;
                });
                assert!(passes > 0, "{path}");
            }
        }
    }
}
