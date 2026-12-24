//! Particle-world records in the current view, without stepping simulation.

use blam_sim::effects::particles::{ParticleCorner, ParticleDraw, ParticleLook, particle_exposure};
use blam_tags::math::real_math::length;
use blam_sim::effects::particles::live::LiveEmitter;
use blam_sim::effects::particles::look::Billboard;
use blam_sim::effects::particles::shader::frame_variant;
use blam_sim::effects::particles::vertices::second_frame;
use blam_tags::game::GameId;
use blam_tags::render_method::GlobalSortLayer;

use crate::effects::effect_feed::{
    CornerRecord, DefinitionId, EffectDraw, EffectFeed, EffectRecords, EffectView, FeedPart, ParticleCornerDetail, ParticleDrawProperties,
    ParticleRecord, RecordKind,
};
use crate::render_methods::render_method_submit::SortLayer;

/// View adapter for the world's shared particle simulation.
pub struct ParticleSetFeed {
    pub game: GameId,
}

pub(crate) fn expands_on_gpu(look: &ParticleLook) -> bool {
    // An arbitrarily tilted local horizontal card needs both emitter axes.
    // One axis suffices for the compact record's other billboard bases.
    look.model.is_none() && look.sequences.is_empty() && look.billboard != Billboard::LocalHorizontal
}

impl ParticleSetFeed {
    pub fn new(game: GameId) -> Self {
        Self { game }
    }
}

impl EffectFeed for ParticleSetFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let world = &view.sim.effects.particles;
        let mut emitters = Vec::new();
        let mut corners = Vec::new();
        let lighting = view.terms.studio_lighting.unwrap_or_else(default_probe_lighting);
        for part in world.parts() {
            let look = &part.definition.look;
            let frame = part.now.frame;
            let centered = world.sort_sphere(part.key).map(|sphere| sphere.center);
            let asked = FeedPart {
                key: part.key,
                location: part.definition.walk_location(part.pvs_location()),
                object: part.now.object,
                look: DefinitionId::of(part.definition),
                element: 0,
                // From Halo 3 on, the world tests each emitter against the view
                // by its own radius, as `submit` does, and nothing else culls it.
                bounds: matches!(self.game, GameId::HaloCe | GameId::Halo2).then_some(part.bounds),
                layer: match look.shader.sort_layer {
                    GlobalSortLayer::PrePass => SortLayer::PRE,
                    GlobalSortLayer::PostPass => SortLayer::POST,
                    GlobalSortLayer::Invalid | GlobalSortLayer::Normal => SortLayer::NORMAL,
                },
                center: centered.unwrap_or([frame[9], frame[10], frame[11]]),
                offset: 0.0,
                bias: part.definition.sort,
            };
            if !seen(&asked) {
                continue;
            }
            let reach = self.game == GameId::HaloReach;
            if !expands_on_gpu(look) {
                let draw = ParticleDraw { view: view.view, lighting: &lighting, exposure: view.terms.exposure, fade: 1.0 };
                world.vertices_by_emitter(part.key, &draw, &mut corners, |center, bucketed, lighting, vertices| {
                    append_corners(out, &asked, view, vertices, ParticleDrawProperties {
                        center: reach.then_some(center), bucketed, lighting, ..Default::default()
                    });
                });
            } else {
                emitters.clear();
                world.live(part.key, view.view, &mut emitters);
                for emitter in &emitters {
                    let base = out.particles.len();
                    self.billboards(look, emitter, view, &mut out.particles);
                    let end = out.particles.len();
                    append_draw(out, &asked, view, RecordKind::Particles, base..end, ParticleDrawProperties {
                        center: reach.then_some(emitter.center),
                        bucketed: emitter.bucketed,
                        scroll: emitter.scroll,
                        lighting: emitter.lighting,
                        ..Default::default()
                    });
                }
            }
        }
    }
}

fn append_corners(out: &mut EffectRecords, part: &FeedPart, view: &EffectView<'_>, corners: &[ParticleCorner], mut properties: ParticleDrawProperties) {
    let base = out.corners.len();
    let detail = out.corner_details.len();
    let (Ok(first_corner), Ok(first_detail)) = (u32::try_from(base), u32::try_from(detail)) else { return };
    properties.details = Some([first_detail, first_corner]);
    out.corners.extend(corners.iter().map(|vertex| CornerRecord {
        position: vertex.place,
        uv: vertex.sprite,
        color: vertex.color,
        black_point: vertex.extra[2],
        fade: 1.0,
        palette: vertex.extra[1],
    }));
    out.corner_details.extend(corners.iter().map(|vertex| ParticleCornerDetail {
        next_sprite: vertex.next_sprite,
        billboard: vertex.billboard,
        lean: vertex.lean,
        normal: vertex.normal,
        add: vertex.add,
        frame_blend: vertex.extra[0],
    }));
    let end = out.corners.len();
    append_draw(out, part, view, RecordKind::Corners, base..end, properties);
}

fn append_draw(
    out: &mut EffectRecords,
    part: &FeedPart,
    view: &EffectView<'_>,
    kind: RecordKind,
    range: std::ops::Range<usize>,
    properties: ParticleDrawProperties,
) {
    if range.is_empty() {
        return;
    }
    let (Ok(base), Ok(count)) = (u32::try_from(range.start), u32::try_from(range.len())) else { return };
    let sort = match properties.center {
        Some(center) => crate::render::render_sort::SortKey::new(
            view.view,
            &crate::render_methods::render_method_submit::MaterialSort { layer: part.layer, offset: part.offset + part.bias.offset() },
            0,
            center,
        ),
        None => part.sort(view.view),
    };
    out.push_particle_draw(EffectDraw { look: part.look.clone(), element: part.element, kind, base, count, sort: Some(sort) }, properties);
}

impl ParticleSetFeed {
    fn billboards(&self, look: &ParticleLook, emitter: &LiveEmitter, view: &EffectView<'_>, out: &mut Vec<ParticleRecord>) {
        let count = look.frames.len();
        let cheap = matches!(self.game, GameId::HaloReach | GameId::Halo3Odst) && look.cheap;
        if count == 0 || count > 16 {
            return;
        }
        let exposure = particle_exposure(look.shader.blend, look.exposed, look.later_look, view.terms.exposure);
        let [forward, left, up, origin] = emitter.to_world;
        let turn = |[x, y, z]: [f32; 3]| std::array::from_fn(|axis| forward[axis] * x + left[axis] * y + up[axis] * z);
        for particle in &emitter.particles {
            if particle.size <= 0.0 || particle.color[3] <= 0.0 {
                continue;
            }
            let position: [f32; 3] = turn(particle.position);
            let center = std::array::from_fn(|axis| position[axis] + origin[axis]);
            let velocity = turn(particle.velocity);
            let axis = if cheap {
                [1.0, 0.0, 0.0]
            } else {
                match look.billboard {
                    Billboard::ScreenVertical => [0.0, 0.0, 1.0],
                    Billboard::LocalVertical => up,
                    Billboard::LocalHorizontal => forward,
                    Billboard::ScreenHorizontal | Billboard::World => [1.0, 0.0, 0.0],
                    Billboard::ScreenFacing | Billboard::CameraFacing | Billboard::ScreenParallel
                    | Billboard::ScreenPerpendicular | Billboard::VelocityHorizontal => velocity,
                }
            };
            let frame = frame_variant(particle.animated_frame + particle.manual_frame, count, look.one_shot, look.backwards && particle.flips[2]);
            let next = second_frame(frame, look.shader.frame_blend, look.shader.plasma_second_sprite, particle.random[2]);
            let wrap = |frame: f32| frame.floor().rem_euclid(count as f32) as u32;
            let fraction = if cheap || !look.shader.frame_blend { 0 } else { (frame.fract() * 65535.0).round() as u32 };
            let mirror = |lane: usize, enabled| u32::from(enabled && !cheap && particle.flips[lane]);
            let frames = wrap(frame) | (wrap(next) << 4) | (mirror(0, look.flip_u) << 8) | (mirror(1, look.flip_v) << 9) | (fraction << 16);
            let mut color = particle.color;
            let tint = particle.intensity * exposure;
            color[..3].iter_mut().for_each(|channel| *channel *= tint);
            if look.intensity_fades {
                color[3] *= particle.intensity;
            }
            let vertical_turn = if look.vertical && !cheap { 0.25 } else { 0.0 };
            let rotation = (particle.physical_rotation + particle.manual_rotation + vertical_turn) * std::f32::consts::TAU;
            let aspect = if cheap {
                1.0
            } else {
                particle.aspect + look.blur_aspect.map_or(0.0, |stretch| length(velocity) * stretch / (30.0 * particle.size))
            };
            out.push(ParticleRecord {
                center,
                axis,
                rotation,
                size: particle.size,
                aspect,
                frames,
                near: emitter.near,
                color,
                registration: [look.corner[0], look.corner[1]],
                black_point: particle.black_point,
                palette: if cheap { 0.5 } else { particle.palette },
            });
        }
    }
}

/// The ten lighting constants of `c_geometry_sampler::m_default_lightprobe_sample`,
/// used when no placed probe is available.
pub(super) fn default_probe_lighting() -> [[f32; 4]; 10] {
    use blam_sim::geometry::geometry_sampling::{DEFAULT_LIGHTPROBE, Sh9Light};
    use blam_sim::geometry::lightprobe_definitions::Sh9Rgb;
    let probe = Sh9Light { sh: Sh9Rgb(DEFAULT_LIGHTPROBE), ..Sh9Light::default() };
    blam_sim::render::render_objects_static_lighting::ravi_constants(&probe, 1.0)
}
