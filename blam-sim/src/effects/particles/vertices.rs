//! CPU vertex building for Halo 2, Halo 3, ODST and Reach: billboards, frames and the per-system vertex pass.

use blam_tags::math::real_math::{basis_apply, clamped_unit, cross, dot, minus, plus};

use crate::effects::particles::look::{Billboard, ParticleLighting, h2_system_color, ravi};
use crate::effects::particles::shader::{ParticleCorner, ParticleDraw, below_one, frame_variant, particle_exposure};
use crate::effects::particles::sim::EmitterNow;
use crate::effects::particles::system::ParticleSystemDefinition;
use crate::render::render_exposure::probe_of_lighting;
use crate::render::render_view::{ViewFrame, view_frame_of};

/// `billboard_basis`. Its fixed axes (`float3(0, 0, 1)` and the like) are
/// the world's, since these corners have already been transformed to world space.
fn billboard(
    style: Billboard,
    place: [f32; 3],
    velocity: [f32; 3],
    local: [[f32; 3]; 3],
    view: &ViewFrame,
) -> [[f32; 3]; 2] {
    let eye: [f32; 3] = std::array::from_fn(|axis| place[axis] - view.eye[axis]);
    let [world_x, world_y, world_z] = blam_tags::math::real_math::IDENTITY3;
    match style {
        Billboard::ScreenFacing => [view.right, view.up],
        Billboard::CameraFacing => {
            let eye = clamped_unit(eye);
            let other = if dot(eye, world_z).abs() < 0.99 {
                world_z
            } else {
                world_x
            };
            let across = clamped_unit(cross(eye, other));
            [across, clamped_unit(cross(across, eye))]
        }
        Billboard::ScreenParallel => {
            let along = clamped_unit(velocity);
            [along, clamped_unit(cross(along, eye))]
        }
        Billboard::ScreenPerpendicular => {
            let motion = clamped_unit(velocity);
            let other = if dot(motion, world_z).abs() < 0.99 {
                world_z
            } else {
                world_x
            };
            let across = clamped_unit(cross(motion, other));
            [across, cross(motion, across)]
        }
        Billboard::ScreenVertical => [world_z, clamped_unit(cross(world_z, eye))],
        Billboard::LocalVertical => [local[2], clamped_unit(cross(local[2], eye))],
        Billboard::LocalHorizontal => [local[0], local[1]],
        Billboard::ScreenHorizontal | Billboard::World => [world_x, world_y],
        Billboard::VelocityHorizontal => {
            let along = clamped_unit(velocity);
            let other = if dot(along, world_x).abs() < 0.99 {
                world_x
            } else {
                world_z
            };
            [along, clamped_unit(cross(other, along))]
        }
    }
}

/// Halo 2's model orientation (0x645A00), before applying the authored
/// rotation around model Y or Z and the independent X/Y/Z scales.
fn h2_model_basis(style: Billboard, velocity: [f32; 3], view: &ViewFrame) -> ([[f32; 3]; 3], [f32; 3]) {
    const Y: [f32; 3] = [0.0, 1.0, 0.0];
    const Z: [f32; 3] = [0.0, 0.0, 1.0];
    match style {
        Billboard::ScreenParallel | Billboard::ScreenPerpendicular => {
            let up = clamped_unit(velocity);
            let [x, y, z] = up;
            // `sub_585030` crosses with the least-aligned world axis.
            let forward = if x.abs() <= y.abs() && x.abs() <= z.abs() {
                [0.0, z, -y]
            } else if z.abs() < y.abs() {
                [y, -x, 0.0]
            } else {
                [-z, 0.0, x]
            };
            let axis = if style == Billboard::ScreenParallel { Y } else { Z };
            ([forward, cross(up, forward), up], axis)
        }
        Billboard::ScreenVertical | Billboard::ScreenHorizontal => {
            let left = cross(Z, view.forward);
            let axis = if style == Billboard::ScreenVertical { Y } else { Z };
            ([cross(left, Z), left, Z], axis)
        }
        Billboard::ScreenFacing | Billboard::CameraFacing | Billboard::LocalVertical
        | Billboard::LocalHorizontal | Billboard::World | Billboard::VelocityHorizontal => {
            let forward = view.forward.map(|component| -component);
            ([forward, cross(forward, view.up), view.up], Y)
        }
    }
}

/// `particle_render_fast.hlsl`'s `billboard_basis(…, limited = true)`: only
/// screen and camera facing, and every other style lies flat in the world.
pub fn cheap_billboard(style: Billboard) -> Billboard {
    match style {
        Billboard::ScreenFacing | Billboard::CameraFacing => style,
        _ => Billboard::World,
    }
}

/// The frame of the second sprite texcoord (`particle_render.hlsl`'s
/// `DOUBLE_SPRITE_TEXCOORD`): the next when frames blend; for Reach's
/// plasmas without, `floor(seed 1 · 16)` frames on.
pub fn second_frame(
    frame: f32,
    frame_blend: bool,
    plasma_second_sprite: bool,
    seed: f32,
) -> f32 {
    if plasma_second_sprite && !frame_blend {
        frame.floor() + (seed * 16.0).floor()
    } else {
        frame + 1.0
    }
}

/// `effect_lightprobe_get_lightmap_tint`, as `initial_color.rgb * exp2(a)`
/// comes out: the probe's constant term, with a brightness of at most 2.
pub fn lightmap_tint(lighting: &[[f32; 4]; 10]) -> [f32; 3] {
    let scale = (4.0 * std::f32::consts::PI).sqrt().recip();
    let tint: [f32; 3] = std::array::from_fn(|channel| lighting[0][channel] * scale);
    let brightest = tint[0].max(tint[1]).max(tint[2]).max(f32::EPSILON);
    let exponent = brightest.log2().clamp(0.0, 1.0);
    tint.map(|channel| (channel * 2f32.powf(-exponent)).clamp(0.0, 1.0) * 2f32.powf(exponent))
}

/// `surface_basis`, for a distortion: its corners lean away as a dome's would.
pub fn curved_lean(
    lean: [[f32; 3]; 2],
    plane: [[f32; 3]; 2],
    offset: [f32; 2],
    curvature: f32,
) -> [[f32; 3]; 2] {
    let norm = (offset[0] * offset[0] + offset[1] * offset[1]).sqrt() + 0.0001;
    let [x, y] = offset.map(|side| side / norm);
    let axis = std::array::from_fn(|axis| -y * plane[0][axis] + x * plane[1][axis]);
    let rotation = axis_rotation(axis, curvature * std::f32::consts::FRAC_PI_2);
    lean.map(|side| {
        std::array::from_fn(|column| (0..3).map(|row| side[row] * rotation[row][column]).sum())
    })
}

/// `matrix3x3_rotation_from_axis_and_angle`.
pub fn axis_rotation(axis: [f32; 3], angle: f32) -> [[f32; 3]; 3] {
    let (sin, cos) = angle.sin_cos();
    let [x, y, z] = axis;
    let rest = axis.map(|value| value * (1.0 - cos));
    [
        [
            rest[0] * x + cos,
            rest[1] * x + sin * z,
            rest[2] * x - sin * y,
        ],
        [
            rest[0] * y - sin * z,
            rest[1] * y + cos,
            rest[2] * y + sin * x,
        ],
        [
            rest[0] * z + sin * y,
            rest[1] * z - sin * x,
            rest[2] * z + cos,
        ],
    ]
}

/// `frame_texcoord`.
fn sprite_uv(frame: [f32; 4], uv: [f32; 2], scroll: [f32; 2], scale: f32) -> [f32; 2] {
    let [left, top, width, height] = frame;
    let shrink = 0.5 * (1.0 - scale);
    [
        uv[0] * width * scale + scroll[0] * width.abs() + left + shrink * width,
        uv[1] * height * scale + scroll[1] * height.abs() + top + shrink * height,
    ]
}

impl ParticleSystemDefinition {
    /// The CPU corners from one emitter, in the game's spawn order and using
    /// the same last-step state as the vertex shader's input records.
    pub(super) fn emitter_vertices(
        &self,
        now: &EmitterNow<'_>,
        draw: &ParticleDraw<'_>,
        vertices: &mut Vec<ParticleCorner>,
    ) {
        let system = self;
        let look = &*self.look;
        if system.rules.actual_material || look.frames.is_empty() {
            return;
        }
        let EmitterNow { emitter, particles, state: base, frame: (offset, turned), time, surroundings, .. } = *now;
        let view = &view_frame_of(draw.view);
        let lighting = surroundings.as_ref().map_or(draw.lighting, |light| &light.probe);
        let diffuse = surroundings.map_or([1.0; 3], |light| light.diffuse);
        let ambient = surroundings.map_or([0.25; 3], |light| light.ambient);
        let [near_range, near_cutoff] = self.near_fade(draw.view);
        let light = particle_exposure(look.shader.blend, look.exposed, look.later_look, draw.exposure);
        let initial = match (look.tint_from_lightmap, look.later_look) {
            (false, _) => [1.0; 3],
            (true, false) => lightmap_tint(lighting),
            // The effect's lightprobe: its object's sample in a Reach level.
            (true, true) => probe_of_lighting(lighting).lightmap_tint(),
        };
        // `initialize_particle` (Ares `particle_definitions.cpp:230`): `tint
        // from diffuse texture` multiplies the initial colour by the effect's
        // lighting sample's diffuse.
        let initial = if system.rules.halo2_layout {
            h2_system_color(look.h2_lighting, ambient, diffuse).map(|value| (2.0 * value).min(1.0))
        } else if look.tint_from_diffuse {
            std::array::from_fn(|k| initial[k] * diffuse[k])
        } else {
            initial
        };
        let ambient = probe_of_lighting(lighting).ambient;
        // `particle_render_fast.hlsl`: no aspect, no blur, no quarter turn.
        let style = if look.cheap {
            cheap_billboard(look.billboard)
        } else {
            look.billboard
        };
            // In the order the game draws them: Reach's GPU rows newest
            // first unless `render in spawn order` (`newest_first`).
            let count = particles.len();
            for at in 0..count {
                let particle = &particles[if system.newest_first { count - 1 - at } else { at }];
                // Hidden under the weather occlusion: `m_color.w` 0, dead to `default_vs`.
                if particle.sheltered {
                    continue;
                }
                let state = particle.state(base);
                let place = plus(offset, basis_apply(&turned, particle.position));
                let velocity = basis_apply(&turned, particle.velocity);
                let size = emitter.size.scalar(&state) * emitter.scale.scalar(&state);
                let mut aspect = if look.cheap {
                    1.0
                } else {
                    look.aspect.scalar(&state)
                };
                if let Some(stretch) = look.blur_aspect.filter(|_| !look.cheap && size != 0.0) {
                    // A baseline of 30, not the frame rate. The preview's observer is still.
                    aspect += dot(velocity, velocity).sqrt() * stretch / (30.0 * size);
                }
                let basis = billboard(style, place, velocity, turned, view);
                let manual = emitter.rotation.scalar(&state).rem_euclid(1.0);
                let turned_up = if look.vertical && !look.cheap {
                    0.25
                } else {
                    0.0
                };
                let spun = if emitter.rotation_given {
                    0.0
                } else {
                    particle.rotation
                };
                let (sin, cos) = (std::f32::consts::TAU * (spun + manual + turned_up)).sin_cos();
                let tint = emitter.tint.color(&state);
                let color = look.color.color(&state);
                let intensity = look.intensity.scalar(&state);
                let mut alpha =
                    (emitter.alpha.scalar(&state) * look.alpha.scalar(&state)).clamp(0.0, 1.0) * draw.fade;
                // `default_vs`: wholly transparent is dead, whatever the blend.
                if alpha == 0.0 {
                    continue;
                }
                if look.intensity_fades {
                    alpha *= intensity;
                }
                let rgb: [f32; 3] = std::array::from_fn(|axis| {
                    (tint[axis] * color[axis]).clamp(0.0, 1.0) * initial[axis] * intensity * light
                });
                let shading = look.shader.lighting;
                let normal_at = |planar: [f32; 2], spun: [[f32; 3]; 2]| -> [f32; 3] {
                    let normal = clamped_unit(cross(spun[0], spun[1]));
                    if shading == ParticleLighting::None {
                        return normal;
                    }
                    let tangent = (look.curvature * std::f32::consts::FRAC_PI_2).tan();
                    let bent: [f32; 3] = if tangent > 0.0 {
                        let plane: [f32; 3] = std::array::from_fn(|axis| {
                            spun[0][axis] * planar[0] + spun[1][axis] * planar[1]
                        });
                        let plane = clamped_unit(plane);
                        std::array::from_fn(|axis| normal[axis] + plane[axis])
                    } else {
                        normal
                    };
                    clamped_unit(bent)
                };
                // `per_vertex_ravi_order_0` on the vertex; order 3 on the pixel.
                // Reach's `per_vertex_ambient` is the probe's ambient, whatever
                // the normal.
                let lit_by = |normal: [f32; 3]| match shading {
                    ParticleLighting::Ambient => ravi(shading, normal, lighting),
                    ParticleLighting::PerVertexAmbient => ambient,
                    _ => [1.0; 3],
                };
                let (frames, corner) = match look.sequences.get(particle.sequence) {
                    Some((frames, corner)) => (frames, *corner),
                    None => (&look.frames, look.corner),
                };
                let count = frames.len();
                let frame_at = particle.frame + look.frame.scalar(&state).rem_euclid(1.0);
                let frame = frame_variant(
                    frame_at,
                    count,
                    look.one_shot,
                    look.backwards && particle.flip[2],
                );
                let first = frames[frame.floor().rem_euclid(count as f32) as usize % count];
                let shader = &look.shader;
                let next = second_frame(
                    frame,
                    shader.frame_blend,
                    shader.plasma_second_sprite,
                    particle.seeds[0],
                );
                let second = frames[next.floor().rem_euclid(count as f32) as usize % count];
                let blend = if shader.frame_blend && !look.cheap {
                    frame.fract()
                } else {
                    0.0
                };
                let scroll = emitter.scroll.map(|rate| rate * time as f32);
                let [from, to] = look.shader.uv_scale;
                let uv_scale = |at: f32| (from + (to - from) * at / 2.0).recip();
                let (first_scale, second_scale) = if look.shader.frame_blend {
                    (uv_scale(1.0 + blend), uv_scale(blend))
                } else {
                    (1.0, 1.0)
                };
                let black = below_one(emitter.black_point.scalar(&state));
                // The cheap shader's `palette_v` is a literal half.
                let palette = if look.cheap {
                    0.5
                } else {
                    below_one(look.palette.scalar(&state))
                };
                let [x, y, width, height] = corner;
                let at_spot = |spot: [f32; 3],
                               mut uv: [f32; 2],
                               normal: [f32; 3],
                               lit: [f32; 3],
                               lean: [[f32; 3]; 2]| {
                    // The near fade, per vertex: `particle_render_hlsl`'s
                    // vertex shader takes `depth= dot(Camera_Forward,
                    // position - Camera_Position)` of the corner (the
                    // billboard offset already added) and multiplies alpha by
                    // `saturate(m_near_range * (depth - m_near_cutoff))`
                    // (`set_shader_render_state`: `1 / near fade range`, the
                    // cutoff or its override). A tall beam whose middle is
                    // inside the cutoff keeps its far corners. Halo 3's and
                    // ODST's shader; Reach's `[inferred]` the same.
                    let depth = dot(view.forward, minus(spot, view.eye));
                    let near = near_range * (depth - near_cutoff);
                    let mut faded = alpha * if near.is_nan() { 0.0 } else { near.clamp(0.0, 1.0) };
                    if let Some([range, cutoff]) = look.edge_fade {
                        let toward = clamped_unit(minus(spot, view.eye));
                        let angle =
                            std::f32::consts::FRAC_PI_2 - dot(toward, normal).abs().min(1.0).acos();
                        faded *= (range * (angle - cutoff)).clamp(0.0, 1.0);
                    }
                    if look.flip_u && particle.flip[0] && !look.cheap {
                        uv[0] = 1.0 - uv[0];
                    }
                    if look.flip_v && particle.flip[1] && !look.cheap {
                        uv[1] = 1.0 - uv[1];
                    }
                    // The cheap shader samples every map at the quad's own uv.
                    let (sprite, next_sprite) = if look.cheap {
                        (uv, uv)
                    } else {
                        (
                            sprite_uv(first, uv, scroll, first_scale),
                            sprite_uv(second, uv, scroll, second_scale),
                        )
                    };
                    ParticleCorner {
                        place: spot,
                        sprite,
                        next_sprite,
                        billboard: uv,
                        color: [rgb[0] * lit[0], rgb[1] * lit[1], rgb[2] * lit[2], faded],
                        extra: [blend, palette, black],
                        lean,
                        normal,
                        add: [0.0; 3],
                    }
                };
                if let Some(meshes) = &look.model {
                    let variant = frame_variant(
                        frame_at,
                        meshes.len(),
                        look.one_shot,
                        look.backwards && particle.flip[2],
                    );
                    let mesh = if look.halo2.is_some() {
                        // Halo 2 `0x645A00` takes a model by the particle's number.
                        &meshes[((particle.id >> 16) % meshes.len() as u64) as usize]
                    } else {
                        &meshes[variant.floor().rem_euclid(meshes.len() as f32) as usize % meshes.len()]
                    };
                    let scales = look.halo2.as_ref().map_or([aspect, 1.0, 1.0], |h2| {
                        std::array::from_fn(|axis| h2.scale[axis].scalar(&state))
                    });
                    let (plane, axis, turns) = if look.halo2.is_some() {
                        let (plane, axis) = h2_model_basis(style, velocity, view);
                        (plane, axis, manual)
                    } else {
                        ([basis[0], basis[1], cross(basis[0], basis[1])], particle.axis, particle.rotation + manual)
                    };
                    let plane = axis_rotation(axis, std::f32::consts::TAU * turns).map(|row| basis_apply(&plane, row));
                    let along = |vector: [f32; 3]| -> [f32; 3] {
                        std::array::from_fn(|axis| {
                            (0..3).map(|at| vector[at] * plane[at][axis]).sum()
                        })
                    };
                    for triangle in mesh.as_chunks::<3>().0.iter() {
                        // Backfaces cull among the transparents.
                        let turned_away = triangle.iter().all(|vertex| {
                            let normal = along([vertex.normal.i, vertex.normal.j, vertex.normal.k]);
                            dot(normal, minus(view.eye, place)) < 0.0
                        });
                        if turned_away && !look.double_sided {
                            continue;
                        }
                        for vertex in triangle {
                            let at = std::array::from_fn(|axis| vertex.position.to_array()[axis] * scales[axis]);
                            let moved = along(at);
                            let spot = std::array::from_fn(|axis| place[axis] + moved[axis] * size);
                            let normal = vertex.normal.to_array();
                            let normal = if look.halo2.is_some() {
                                std::array::from_fn(|axis| {
                                    if scales[axis] == 0.0 { 0.0 } else { normal[axis] / scales[axis] }
                                })
                            } else {
                                normal
                            };
                            let normal = clamped_unit(along(normal));
                            let lit = lit_by(normal);
                            let lean = [plane[0], plane[1]]
                                .map(|side| side.map(|axis| axis * size * width));
                            vertices.push(at_spot(
                                spot,
                                [vertex.texcoord.x, vertex.texcoord.y],
                                normal,
                                lit,
                                lean,
                            ));
                        }
                    }
                    continue;
                }
                let corner = |shift: [f32; 2]| {
                    let planar = [(shift[0] * width + x) * aspect, shift[1] * height + y];
                    let spun: [[f32; 3]; 2] = [
                        std::array::from_fn(|axis| cos * basis[0][axis] + sin * basis[1][axis]),
                        std::array::from_fn(|axis| -sin * basis[0][axis] + cos * basis[1][axis]),
                    ];
                    let spot: [f32; 3] = std::array::from_fn(|axis| {
                        place[axis] + (spun[0][axis] * planar[0] + spun[1][axis] * planar[1]) * size
                    });
                    let lean = [
                        spun[0].map(|axis| axis * size * width),
                        spun[1].map(|axis| axis * size * height),
                    ];
                    let lean = if look.shader.distortion.is_some() {
                        curved_lean(lean, spun, planar, look.curvature)
                    } else {
                        lean
                    };
                    let normal = normal_at(planar, spun);
                    at_spot(spot, shift, normal, lit_by(normal), lean)
                };
                let quad = [
                    corner([0.0, 0.0]),
                    corner([1.0, 0.0]),
                    corner([1.0, 1.0]),
                    corner([0.0, 1.0]),
                ];
                vertices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
        }
    }
}

/// How far, in half the screen, a corner's distortion leans toward `reach`:
/// the two clip positions' difference after the divide. A point at or behind
/// the eye has no place on the screen, so the lean there is none rather than
/// a division by zero or a flip through the eye. Times the frame's size it
/// is the game's `m_tangent.xy` (or `m_binormal.xy`) times
/// `screen_constants.z` over the depth, in pixels (`particle.frag` mixes the
/// push in those, as `compute_normalized_distortion` does).
#[cfg(any(test, feature = "test-support"))]
pub fn screen_lean(
    [a, b, d]: [f32; 3],
    [x, y, _, w]: [f32; 4],
) -> [f32; 2] {
    const NEAREST: f32 = 1e-6;
    if d <= NEAREST || w <= NEAREST {
        return [0.0; 2];
    }
    [(x / w - a / d) * 0.5, (y / w - b / d) * 0.5]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use blam_tags::math::real_math::IDENTITY3;

    use crate::effects::particles::emitter::Emitter;
    use crate::effects::particles::look::ParticleLook;
    use crate::effects::particles::property::{ParticleProperty, ParticleState};
    use crate::effects::particles::rules::ParticleRules;
    use crate::effects::particles::sim::Particle;
    use crate::effects::surroundings::SurroundingLight;
    use crate::render::camera_fx_settings::ExposureStops;
    use crate::render::render_view::{View, look_along};

    #[test]
    fn a_flat_distortion_keeps_its_lean_and_a_curved_one_tilts_it() {
        let plane = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(curved_lean(plane, plane, [1.0, 0.0], 0.0)[0], plane[0]);
        let curved = curved_lean(plane, plane, [1.0, 0.0], 0.5);
        assert!(curved[0][2].abs() > 0.5, "{curved:?}");
        assert!((curved[1][1] - 1.0).abs() < 1e-3, "the axis itself stays: {curved:?}");
    }

    /// The probe's constant term over `sqrt(4π)`, brought down to a brightness
    /// of at most 2.
    #[test]
    fn a_lightmap_tint_is_the_probes_constant_and_keeps_only_two_stops() {
        let scale = (4.0 * std::f32::consts::PI).sqrt();
        let mut lighting = [[0.0; 4]; 10];
        lighting[0] = [0.5 * scale, 0.25 * scale, 0.0, 0.0];
        let tint = lightmap_tint(&lighting);
        assert!((tint[0] - 0.5).abs() < 1e-5 && (tint[1] - 0.25).abs() < 1e-5, "{tint:?}");
        lighting[0] = [16.0 * scale, 8.0 * scale, 0.0, 0.0];
        let tint = lightmap_tint(&lighting);
        assert!((tint[0] - 2.0).abs() < 1e-5, "{tint:?}");
    }

    #[test]
    fn a_turn_about_x_carries_y_to_z_and_leaves_x() {
        let turned = axis_rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2);
        assert!((turned[0][0] - 1.0).abs() < 1e-6);
        assert!((turned[1][2] - 1.0).abs() < 1e-6, "{turned:?}");
        assert!((turned[2][1] + 1.0).abs() < 1e-6, "{turned:?}");
    }

    #[test]
    fn the_cheap_shader_faces_the_screen_or_camera_or_lies_flat() {
        assert_eq!(cheap_billboard(Billboard::ScreenFacing), Billboard::ScreenFacing);
        assert_eq!(cheap_billboard(Billboard::CameraFacing), Billboard::CameraFacing);
        assert_eq!(cheap_billboard(Billboard::ScreenParallel), Billboard::World);
        assert_eq!(cheap_billboard(Billboard::LocalVertical), Billboard::World);
    }

    /// `DOUBLE_SPRITE_TEXCOORD`: the next frame when frames blend, else a
    /// Reach plasma's sixteenth of seed 1 on.
    #[test]
    fn a_reach_plasma_reads_its_second_noise_a_seeded_number_of_frames_on() {
        assert_eq!(second_frame(2.5, false, true, 0.2), 5.0, "floor(2.5) + floor(3.2)");
        assert_eq!(second_frame(2.5, true, true, 0.2), 3.5, "blending, the next");
        assert_eq!(second_frame(2.5, false, false, 0.2), 3.5, "not Reach's plasma");
    }

    /// Ten units back from the origin along y, looking at it.
    fn side_view() -> View {
        let (eye, forward, up) = ([0.0, -10.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        View { position: eye, view: look_along(eye, forward, up), forward, ..View::default() }
    }

    /// A system that draws: whole alpha, white, one frame, its near fade open
    /// from where [`side_view`] stands.
    fn drawing_system(rules: &'static ParticleRules, look: ParticleLook) -> ParticleSystemDefinition {
        let white = || ParticleProperty::fixed_color(0xFFFF_FFFF).expect("a constant colour");
        let emitter = Emitter { tint: white(), ..Emitter::for_test() };
        let look = ParticleLook { frames: vec![[0.0, 0.0, 1.0, 1.0]], color: white(), ..look };
        ParticleSystemDefinition {
            look: Arc::new(look),
            near_range: 1.0,
            near_cutoff: -100.0,
            ..ParticleSystemDefinition::for_test(rules, vec![emitter])
        }
    }

    /// Particles along x, one a unit, oldest first.
    fn particles(count: usize) -> Vec<Particle> {
        (0..count)
            .map(|at| Particle { id: at as u64, position: [at as f32, 0.0, 0.0], inverse_lifespan: 0.5, ..Particle::default() })
            .collect()
    }

    /// The corners `system` draws of `particles`, its first emitter's, from
    /// [`side_view`], lit by `surroundings`.
    fn corners(system: &ParticleSystemDefinition, particles: &[Particle], surroundings: Option<SurroundingLight>) -> Vec<ParticleCorner> {
        let view = side_view();
        let lighting = [[0.0; 4]; 10];
        let draw = ParticleDraw { view: &view, lighting: &lighting, exposure: ExposureStops::default(), fade: 1.0 };
        let now = EmitterNow {
            emitter: &system.emitters[0],
            particles,
            state: ParticleState::default(),
            frame: ([0.0; 3], IDENTITY3),
            center: [0.0; 3],
            time: 0.5,
            surroundings,
        };
        let mut out = Vec::new();
        system.emitter_vertices(&now, &draw, &mut out);
        out
    }

    /// Reach's particles draw newest first (its card rows,
    /// `c_particle_emitter_gpu::render`), unless `render in spawn order`: the
    /// spawn order reversed, quad for quad. Control: the spawn-order draw.
    #[test]
    fn a_newest_first_system_draws_its_particles_in_reverse_spawn_order() {
        let live = particles(5);
        let drawn = |newest_first: bool| {
            let system = ParticleSystemDefinition { newest_first, ..drawing_system(&ParticleRules::HALO3, ParticleLook::for_test()) };
            corners(&system, &live, None).chunks(6).map(|quad| quad[0].place).collect::<Vec<_>>()
        };
        let (forward, reversed) = (drawn(false), drawn(true));
        assert_eq!(forward.len(), live.len());
        let mut expected = forward.clone();
        expected.reverse();
        assert_eq!(reversed, expected, "the newest-first draw is the spawn order reversed");
        assert_ne!(forward, expected, "the control: the spawn order is not its own reverse");
        const { assert!(ParticleRules::REACH.draws_newest_first && !ParticleRules::HALO3.draws_newest_first) };
    }

    /// Two triangles, six corners, for each live particle; none for a wholly
    /// transparent one (`default_vs`) or for a system drawn through a material
    /// of its own (Halo 4's).
    #[test]
    fn each_live_particle_draws_six_corners() {
        let live = particles(4);
        let system = drawing_system(&ParticleRules::HALO3, ParticleLook::for_test());
        assert_eq!(corners(&system, &live, None).len(), 6 * live.len());
        let clear = ParticleLook { alpha: ParticleProperty::fixed(0.0).expect("a constant"), ..ParticleLook::for_test() };
        assert!(corners(&drawing_system(&ParticleRules::HALO3, clear), &live, None).is_empty(), "a transparent particle drew");
        let material = drawing_system(&ParticleRules::HALO4, ParticleLook::for_test());
        assert!(corners(&material, &live, None).is_empty(), "a material's system drew quads");
    }

    /// The near fade is the vertex shader's, per corner (`particle_render.hlsl`:
    /// `saturate(m_near_range * (depth - m_near_cutoff))` of each corner's
    /// depth). A world-flat quad seen along its plane spans depths: with the
    /// cutoff at its middle its far corners show and its near ones are clear.
    #[test]
    fn the_near_fade_is_per_corner() {
        let view = side_view();
        let flat = |cutoff: f32| ParticleSystemDefinition {
            near_cutoff: cutoff,
            ..drawing_system(
                &ParticleRules::HALO3,
                ParticleLook { corner: [-0.5, -0.5, 1.0, 1.0], billboard: Billboard::World, ..ParticleLook::for_test() },
            )
        };
        let live = particles(1);
        let depth = |corner: &ParticleCorner| dot(view.forward, minus(corner.place, view.position));
        let whole = corners(&flat(-100.0), &live, None);
        assert_eq!(whole.len(), 6);
        let base = whole[0].color[3];
        assert!(base > 0.0 && whole.iter().all(|corner| corner.color[3] == base), "control: the same alpha at every corner");
        let middle = whole.iter().map(depth).sum::<f32>() / 6.0;
        let (nearest, farthest) = whole.iter().map(depth).fold((f32::MAX, f32::MIN), |(a, b), d| (a.min(d), b.max(d)));
        assert!(farthest - nearest > 0.1, "the quad spans depths: {nearest}..{farthest}");
        let faded = corners(&flat(middle), &live, None);
        assert_eq!(faded.len(), whole.len());
        for corner in &faded {
            let expected = base * (depth(corner) - middle).clamp(0.0, 1.0);
            assert!((corner.color[3] - expected).abs() < 1e-4, "corner at depth {} has alpha {}, the shader's {expected}", depth(corner), corner.color[3]);
        }
        assert!(faded.iter().any(|corner| corner.color[3] == 0.0) && faded.iter().any(|corner| corner.color[3] > 0.0), "clear near and showing far");
    }

    /// With `BLAM_TEST_H3EK`: brute_mist sets `tint from diffuse texture`
    /// (its appearance flags in the kit), brute_fluid_spray does not, and a
    /// tinted particle's colour is multiplied by the lighting sample's diffuse
    /// (`initialize_particle`).
    #[test]
    fn kit_halo3_brute_mist_is_tinted_by_the_diffuse_sample() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo3) else { return };
        let tags = kit.tags();
        let look = |path: &str| tags.runtime::<ParticleLook>((b"prt3", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        assert!(look(r"fx\particles\material\blood\brute_mist").tint_from_diffuse, "brute_mist is tinted from the diffuse texture");
        assert!(!look(r"fx\particles\material\blood\brute_fluid_spray").tint_from_diffuse, "control: brute_fluid_spray is not");

        let live = particles(3);
        let colours = |tinted: bool, diffuse: [f32; 3]| -> Vec<[f32; 4]> {
            let system = drawing_system(&ParticleRules::HALO3, ParticleLook { tint_from_diffuse: tinted, ..ParticleLook::for_test() });
            let light = SurroundingLight { diffuse, ambient: [0.25; 3], probe: [[0.0; 4]; 10], intensity: None, color: None };
            corners(&system, &live, Some(light)).iter().map(|corner| corner.color).collect()
        };
        let white = colours(true, [1.0; 3]);
        let tinted = colours(true, [0.5, 0.25, 1.0]);
        assert!(!white.is_empty() && white.len() == tinted.len());
        for (w, t) in white.iter().zip(&tinted) {
            assert!(
                (t[0] - w[0] * 0.5).abs() < 1e-5 && (t[1] - w[1] * 0.25).abs() < 1e-5 && (t[2] - w[2]).abs() < 1e-5 && t[3] == w[3],
                "{w:?} → {t:?}"
            );
        }
        assert!(white.iter().any(|w| w[0] > 0.0), "something to tint");
        assert_eq!(colours(false, [0.5, 0.25, 1.0]), colours(false, [1.0; 3]), "control: no flag, no tint");
    }
}
