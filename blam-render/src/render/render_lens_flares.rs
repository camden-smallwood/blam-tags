//! Halo 3's lens flares drawn: the patch each tests for occlusion, the GPU
//! pass that measures how much of each patch is visible, the projectile
//! flares' motion and the flare quads. Where the flares are and what each
//! is are the engine's (`render::render_lens_flares`). Owned by B-7.
//!
//! Sources (1-h3-level E.6.1): `lens` attachments of objects (sky scenery
//! included: a "sun flare" is a `lens_flare` attached to the sky), lights
//! with a `Lens Flare` (`light_submit_lens_flares`, G `0x1803A046C`, Ares
//! `objects/lights.cpp:1643`), and (G-FL) the `lens_flare` parts of the
//! effects objects' attachments start (`effect_generate_lens_flares`, Ares
//! `effects/effects.cpp:5882`), as Ares' three `lens_flares_create` callers
//! submit them. An object attachment's flare takes its primary × secondary
//! scale, each named one the object's function at rest (inactive: 0; Ares
//! `render_objects.cpp:1805-1835`), and is created only when that is above
//! 0; an effect attachment starts when its primary scale is empty or active
//! (`attachments_update`, Ares `objects.cpp:10606`), and its flares take the
//! effect's scales where the part says so (`effect_generate_lens_flares`).
//!
//! Occlusion (E-6.2): the game draws a camera-facing quad at the flare
//! (radius ÷ `2^occlusion inner radius scale`, pushed `occlusion offset
//! distance` toward the viewer or along the marker's forward) against the
//! depth buffer and counts the pixels that pass; `visible = clamp(pixels /
//! expected, 0, 1)`, drawn when above 0.05, through the flare's `falloff
//! function`; `expected` is the patch's whole rectangle, not clipped to the
//! window (`lens_flare_render_internal`). wgpu's occlusion queries are
//! boolean, so the count is a resolve pass instead (proven in 3-wgpu-proof
//! §3a, 108 of 108 exact): one fragment per flare tests N×N taps of the
//! patch against the scene depth (G-FL's shared
//! `effects::flare_occlusion` taps) and writes passed / all taps, an
//! off-screen tap counting as hidden. A still has one moment: the share is
//! the same frame's, unsmoothed. Depth here is reversed: a tap passes when
//! the flare's depth is at least the scene's.
//!
//! Not done: drawing the reflections (explicit shader 46, the 156-byte
//! reflection walk with opacity feedback), the flare's distance and angle
//! fades on the patch, and `rotate occlusion testing box`.
//!
//! Lens flare occlusion for a still view, shared by every game's flare
//! layer (package G-FL).
//!
//! The games test a flare's occlusion area with a hardware occlusion query:
//! a camera-facing quad drawn depth tested against the scene, its passed
//! pixels counted and divided by the pixels the quad should cover, the
//! result smoothed over frames. A still preview has one moment and no
//! history, so the share is measured directly: N × N taps spread over the
//! area's rectangle on screen, each compared with the depth buffer, in the
//! same frame and after the opaque depth is final. Nothing reads a clock.
//!
//! The rule the games share:
//!
//! - **Halo 3** (Ares `render/render_lens_flares.cpp`, `lens_flares_render`
//!   `0x1806AF990`): `visible = clamp(pixels_visible /
//!   expected_pixel_count)`, the expected count the area's whole rectangle
//!   in pixels (`lens_flare_render_internal`, `occlusion_screen_extents`,
//!   not clipped to the window), so the share of an area hanging off the
//!   screen counts its off-screen part as hidden. ODST, Reach and Halo 4
//!   descend from it `[inferred: their own counts not read]`.
//! - **Halo 2** (`lens_flare_occlusion_callback` M `0x92DCD0`, read this
//!   round in `halo2_tag_test.exe`): the callback returns the projected
//!   square's whole area in pixels (`(2w)(2h)/4 × width × height`, not
//!   clipped) as the query's expected count; the same rule.
//! - **Halo CE** (`rasterizer_lens_flares_submit_occlusion_tests` MCC
//!   `0x83A9A0`): its count and history filter (`sub_83AD70`) were not read;
//!   W10's layer divides by the taps on screen and draws nothing when none
//!   is ([`FlareTaps::visible_on_screen`]).
//!
//! [`flare_taps_wgsl`] is the tap loop as a WGSL function each game's shader
//! includes; [`flare_taps`] is its CPU twin (the unit tests' reference), and
//! [`camera_facing_patch`] the screen rectangle of a camera-facing square of
//! a world radius (`sub_937170` in Halo 2, the same projection CE's layer
//! uses). Depth is reversed in this renderer: a tap passes when the area's
//! depth is at least the scene's (the games' `GREATEREQUAL` on their own
//! reversed buffers, `LESSEQUAL` on a forward one).

#[cfg(test)]
use std::borrow::Cow;

use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::tag_files::BackendTags;
use blam_tags::tag_function::transition_function_evaluate;

use crate::gpu_particle::light_volume_gpu::LevelFlights;
use blam_sim::objects::lights::Halo3Lights;
use crate::render::render_scene::InstanceMotion;
use std::sync::Arc;
use crate::render::render_objects::Halo3LevelObjects;
use blam_sim::render::render_lens_flares::{FlareOffset, FlareOwner, FlareSource, Halo3FlareTag, Halo3Flares, MAX_FLARES};
use blam_sim::effects::lens_flares_gen3::MINIMUM_VISIBLE;
use blam_sim::math::bounds::{dot, normalize};
use blam_sim::render::render_view::View;

#[cfg(test)]
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_textures::GpuTexture;
use crate::rasterizer::rasterizer_errors::with_error_scope;
#[cfg(test)]
use blam_sim::math::bounds::BoundingSphere;

/// Taps a side: N×N per patch.
pub const RESOLVE_TAPS: u32 = 16;
/// The resolve target's format: a texel per flare (fraction, share of taps
/// on screen, passed taps, 1).
pub const RESOLVE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// Every flare of the level (the engine's
/// `render_lens_flares::halo3_flare_sources`, under the kit's game's
/// simulation rules).
pub fn halo3_flare_sources(level: &Level, objects: &Halo3LevelObjects, lights: &Halo3Lights, time: f32, p: &BackendTags) -> Halo3Flares {
    blam_sim::render::render_lens_flares::halo3_flare_sources(level, objects, lights, time, p, &blam_sim::game::game_rules(Some(p.game())).sim)
}

/// A `lens_flare` part of a projectile's own effect (PROJ): its projectiles
/// are fired by an effect part of placed object `object`
/// ([`LevelFlights`]), and the flare rides each one while its effect runs.
pub struct ProjectileFlare {
    pub object: u32,
    pub part: u32,
    pub flare: String,
    pub flights: Arc<LevelFlights>,
    /// The projectile's effect's events, and the flare part's.
    pub times: Arc<blam_sim::effects::effects::EffectTimes>,
    pub event: usize,
}

/// Where a projectile's flare is each frame ([`InstanceMotion`]): on the
/// flight its slot shows (every `slots`-th from `slot`), at the scale
/// `effect_generate_lens_flares` gives an effect flare each frame (MCC
/// halo3.dll 0x1801536D8, Ares `effects.cpp:5894-5944`): every event not
/// stopped (event flags bit 1) draws its flares, scaled `1 − falloff(age)`
/// with `age = event->time / event->duration`. `effect_start_event`
/// (0x180152D54) runs an event's delay as a phase of its own, `time` from 0
/// over `duration` = the delay, so a flare draws through the delay too,
/// falling off over it, then again over the event's duration. Nowhere
/// while no flight of its slot flies.
struct ProjectileFlareMotion {
    flights: Arc<LevelFlights>,
    slot: usize,
    slots: usize,
    times: Arc<blam_sim::effects::effects::EffectTimes>,
    event: usize,
    falloff: u8,
}

impl InstanceMotion for ProjectileFlareMotion {
    fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
        // The scene's view time is the moment's; the level's clock is the
        // still's plus it (`advance_level`).
        let clock = blam_sim::game::game_time::STILL_TIME + time;
        let (fired, place) = self.flights.slot_at(clock, self.slot, self.slots)?;
        let since = clock - fired;
        let scale = match self.times.delay_progress(self.event, since) {
            Some(age) => 1.0 - transition_function_evaluate(self.falloff, age),
            None => {
                let age = self.times.age(self.event, since)?;
                if self.times.duration(self.event).is_some_and(|duration| duration > 0.0) {
                    1.0 - transition_function_evaluate(self.falloff, age)
                } else {
                    1.0
                }
            }
        };
        if scale <= 0.0 {
            return None;
        }
        let mut transform = place;
        transform[..9].iter_mut().for_each(|axis| *axis *= scale);
        Some(transform)
    }
}

/// Each slot of each of `parts` as a flare source of `flares` (owner
/// [`FlareOwner::Projectile`], placed where its projectiles are fired), and
/// the motion that carries its quad: the source's index and its
/// [`InstanceMotion`], for the compose to hang on the quad's instance.
pub fn add_projectile_flares(flares: &mut Halo3Flares, parts: &[ProjectileFlare], p: &BackendTags) -> Vec<(u32, Arc<dyn InstanceMotion>)> {
    let mut moving = Vec::new();
    for flare in parts {
        let tag = match flares.tags.iter().position(|tag| tag.path.eq_ignore_ascii_case(&flare.flare)) {
            Some(known) => known as u32,
            None => match p.read_tag("lens_flare", &flare.flare) {
                Ok(file) => {
                    flares.tags.push(Halo3FlareTag::read(&flare.flare, &file.root()));
                    (flares.tags.len() - 1) as u32
                }
                Err(error) => {
                    flares.warnings.push(format!("lens flare {}: {error:?}", flare.flare));
                    continue;
                }
            },
        };
        let falloff = flares.tags[tag as usize].falloff;
        let slots = crate::effects::particle_system::SetFlight::slots_for(&flare.flights.part);
        for slot in 0..slots {
            moving.push((flares.sources.len() as u32, Arc::new(ProjectileFlareMotion {
                flights: Arc::clone(&flare.flights),
                slot,
                slots,
                times: Arc::clone(&flare.times),
                event: flare.event,
                falloff,
            }) as Arc<dyn InstanceMotion>));
            flares.sources.push(FlareSource {
                owner: FlareOwner::Projectile { object: flare.object, part: flare.part, slot: slot as u32 },
                tag,
                position: flare.flights.origin(),
                forward: [0.0, 0.0, 1.0],
                tint: [1.0; 3],
                scale: 1.0,
            });
        }
    }
    moving
}

/// One flare's occlusion patch on screen.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(test)]
pub struct FlareProbe {
    /// The source's index in [`Halo3Flares::sources`].
    pub source: u32,
    /// The patch centre, pixels from the target's top-left corner.
    pub center: [f32; 2],
    /// Half its width and height, pixels.
    pub half: [f32; 2],
    /// The patch's depth as the depth buffer holds it (reversed: 1 near).
    pub depth: f32,
}


/// The patch of every flare that tests occlusion and is in front of the eye
/// (`lens_flare_render_occlusion`): its centre pushed `occlusion offset
/// distance` along its direction, its radius the drawn one (× distance
/// where the reflection asks) × the inner share, as a square on screen.
#[cfg(test)]
pub fn flare_probes(flares: &Halo3Flares, view: &View) -> Vec<FlareProbe> {
    let mut out = Vec::new();
    for (index, source) in flares.sources.iter().enumerate().take(MAX_FLARES) {
        let tag = &flares.tags[source.tag as usize];
        if !tag.tests_occlusion {
            continue;
        }
        let to_eye: [f32; 3] = std::array::from_fn(|i| view.position[i] - source.position[i]);
        let offset = match tag.offset_direction {
            FlareOffset::TowardViewer => normalize(to_eye),
            FlareOffset::MarkerForward => source.forward,
            FlareOffset::None => [0.0; 3],
        };
        let center: [f32; 3] = std::array::from_fn(|i| source.position[i] + offset[i] * tag.occlusion_offset);
        let distance = dot(view.forward, std::array::from_fn(|i| center[i] - view.position[i]));
        if distance <= 0.0 {
            continue;
        }
        let mut radius = tag.radius_at(source.scale);
        if tag.radius_by_distance {
            radius *= distance;
        }
        radius *= tag.inner_share;
        let Some((pixel, depth)) = project(view, center) else { continue };
        let half = (view.sphere_pixels(&BoundingSphere { center, radius }) * 0.5).max(0.5);
        out.push(FlareProbe { source: index as u32, center: pixel, half: [half; 2], depth });
    }
    out
}

/// What `lens_flares_render` makes of a resolved fraction: 0 at or under
/// 0.05 when tested, else through the falloff transition; a flare that does
/// not test is whole.
#[cfg(test)]
pub fn flare_visibility(tag: &Halo3FlareTag, fraction: Option<f32>) -> f32 {
    if !tag.tests_occlusion {
        return transition_function_evaluate(tag.falloff, 1.0);
    }
    let fraction = fraction.unwrap_or(0.0);
    if fraction <= MINIMUM_VISIBLE {
        return 0.0;
    }
    transition_function_evaluate(tag.falloff, fraction)
}

/// The standalone resolve's source: one fragment per probe over a
/// `count` × 1 viewport, the shared taps ([`flare_taps_wgsl`]).
#[cfg(test)]
fn resolve_wgsl() -> String {
    format!(
        r"
struct Params {{ header: vec4<u32>, flares: array<vec4<f32>, 512> }}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scene_depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}}

@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{
    let index = u32(at.x);
    if (index >= params.header.y) {{ return vec4<f32>(0.0, 0.0, 0.0, 0.0); }}
    let rect = params.flares[index * 2u];
    let depth = params.flares[index * 2u + 1u].x;
    let taps = flare_occlusion_taps(rect.xy, rect.zw, depth, params.header.x);
    return vec4<f32>(flare_occlusion_visible(taps), taps.y / taps.z, taps.x, 1.0);
}}
{taps}",
        taps = flare_taps_wgsl("scene_depth", true)
    )
}

/// The occlusion resolve: a pipeline and its target.
#[cfg(test)]
pub struct FlareResolve {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    /// `MAX_FLARES` × 1, [`RESOLVE_FORMAT`].
    pub target: GpuTexture,
}

/// Bytes of the resolve's uniform block: a header and two vectors a flare.
#[cfg(test)]
const PARAMS_BYTES: u64 = 16 + (MAX_FLARES as u64) * 32;

#[cfg(test)]
impl FlareResolve {
    #[cfg(test)]
    pub fn new(gpu: &Gpu) -> Result<Self, String> {
        with_error_scope(gpu, || {
            let device = &gpu.device;
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("flare occlusion resolve"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(resolve_wgsl())),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("flare occlusion resolve"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("flare occlusion resolve"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("flare occlusion resolve"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: RESOLVE_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            });
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("flare occlusion resolve"),
                size: PARAMS_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let size = wgpu::Extent3d { width: MAX_FLARES as u32, height: 1, depth_or_array_layers: 1 };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("flare occlusion"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: RESOLVE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let target = GpuTexture { texture, view, format: RESOLVE_FORMAT, size: [MAX_FLARES as u32, 1, 1], mips: 1 };
            Self { pipeline, layout, params, target }
        })
        .map_err(|error| error.to_string())
    }

    /// A view of `depth`'s depth aspect, as the resolve binds it.
    #[cfg(test)]
    pub fn depth_view(depth: &wgpu::Texture) -> wgpu::TextureView {
        depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() })
    }

    /// Record the resolve of `probes` (at most [`MAX_FLARES`]) against
    /// `depth` into [`Self::target`]: texel `i` is probe `i`'s (fraction,
    /// share of taps on screen, passed taps, 1). Run it after the opaque
    /// depth is final; the flares' own pass then `textureLoad`s its texel
    /// in the same frame.
    #[cfg(test)]
    pub fn encode(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, probes: &[FlareProbe]) {
        let count = probes.len().min(MAX_FLARES);
        let mut words: Vec<u32> = vec![0; (PARAMS_BYTES / 4) as usize];
        words[0] = RESOLVE_TAPS;
        words[1] = count as u32;
        for (i, probe) in probes.iter().take(count).enumerate() {
            let at = 4 + i * 8;
            for (k, v) in [probe.center[0], probe.center[1], probe.half[0], probe.half[1], probe.depth].into_iter().enumerate() {
                words[at + k] = v.to_bits();
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        gpu.queue.write_buffer(&self.params, 0, &bytes);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flare occlusion resolve"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("flare occlusion resolve"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if count > 0 {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_viewport(0.0, 0.0, count as f32, 1.0, 0.0, 1.0);
            pass.draw(0..3, 0..1);
        }
    }
}

// ---------------------------------------------------------------------------
// GPU: flares in the level frame (round 2)
//
// Two stages after the transparents, both drawing a quad per flare source
// ([`FLARE`]; the source's index in the pick id, its position, forward and
// scale in the instance transform):
//
// 1. the resolve ([`FLARE_RESOLVE`]): each quad covers texel `index` of the
//    256 × 1 occlusion target and writes (fraction, share on screen, passed
//    taps, 1) from 16 × 16 taps of the scene depth over its patch: what
//    [`FlareResolve`] does, inside the frame;
// 2. the draw ([`FLARE_DRAW`]): reflection 0 as a camera-facing quad of the
//    drawn radius at the flare, its visibility read back from that texel
//    in the vertex stage (0 at or under 0.05 when tested, else through the
//    falloff transition, sampled at 17 points), shaded by
//    `lens_flare.hlsl`'s pixel rule (`pow(c, power)·c` legacy or
//    `pow(c.g, power)`, × `1 − modulation`, plus `c·tint`; × brightness ×
//    exposure), added into the first lit target.
//
// Not done: reflections past the first, their screen-axis offsets and
// rotation (`flare_scale`/`center_rotation` were not reduced), the light
// colour tint, fades by distance and angle.

use crate::render::views::render_player_view::Halo3Layer;
use crate::render::views::render_player_view::Halo3Slot;
use crate::render::views::render_player_view::constant_texture;
use crate::render::render_lightmap_shadows::DRAW_HEADER_WGSL;
use crate::render::render_lightmap_shadows::Halo3LightingRig;
use crate::render::render_lightmap_shadows::RECORDS_WGSL;
use crate::render::render_lightmap_shadows::RigTargets;
use crate::render::render_lightmap_shadows::block;
use crate::render::render_lightmap_shadows::wgsl_stage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_mesh::VertexAttribute;
use crate::render::render_mesh::VertexFormat;
use blam_sim::math::bounds::Aabb;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_mesh::VertexLayout;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::TargetRef;

/// Flare quads, drawn only by the flare stages.
pub const FLARE: DrawableTags = DrawableTags::FLARE;
/// The occlusion resolve, into the occlusion target.
pub const FLARE_RESOLVE: EntryName = EntryName("halo3_flare_resolve");
/// Reflection 0, added into the lit target.
pub const FLARE_DRAW: EntryName = EntryName("halo3_flare_draw");

fn flare_block_wgsl() -> String {
    format!(
        r"struct Draw {{
{DRAW_HEADER_WGSL}    // x, y: radius bounds; z: occlusion offset distance; w: inner share.
    shape: vec4<f32>,
    // x: offset (0 toward the viewer, 1 marker forward, 2 none); y: radius
    // by distance; z: tests occlusion; w: legacy H3 flares.
    modes: vec4<f32>,
    // Reflection colour; w: brightness.
    color: vec4<f32>,
    // x: 1 − modulation factor; y: tint power.
    modulation: vec4<f32>,
    // The falloff transition at 0, 1/16, ..., 1.
    falloff: array<vec4<f32>, 5>,
}};
@group(0) @binding(0) var<uniform> draw: Draw;
"
    )
}

/// What every flare shader reads of its record.
const FLARE_RECORD_WGSL: &str = r"
fn flare_index(r: Record) -> u32 {
    return r.ids.w & 0x0fffffffu;
}

fn flare_center(r: Record) -> vec3<f32> {
    return vec3<f32>(r.row0.w, r.row1.w, r.row2.w);
}

fn flare_axis(r: Record) -> vec3<f32> {
    return vec3<f32>(r.row0.x, r.row1.x, r.row2.x);
}

fn drawn_radius(scale: f32, w: f32) -> f32 {
    var radius = (draw.shape.y - draw.shape.x) * scale + draw.shape.x;
    if (draw.modes.y > 0.5) {
        radius = radius * w;
    }
    return radius;
}
";

/// The resolve's source.
pub fn flare_resolve_source() -> String {
    format!(
        r"{block}@group(1) @binding(0) var zbuffer: texture_2d<f32>;
{RECORDS_WGSL}{FLARE_RECORD_WGSL}
struct VsOut {{
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) center: vec3<f32>,
    @location(1) @interpolate(flat) forward: vec3<f32>,
    @location(2) @interpolate(flat) scale: f32,
}};

@vertex
fn vs_resolve(@location(0) position: vec3<f32>, @builtin(instance_index) i: u32) -> VsOut {{
    let r = records[i];
    let index = f32(flare_index(r));
    let axis = flare_axis(r);
    var out: VsOut;
    out.clip = vec4<f32>((index + position.x * 0.5 + 0.5) / {count}.0 * 2.0 - 1.0, position.y, 0.0, 1.0);
    out.center = flare_center(r);
    out.scale = length(axis);
    out.forward = axis / max(out.scale, 1e-6);
    return out;
}}

@fragment
fn fs_resolve(i: VsOut) -> @location(0) vec4<f32> {{
    var dir = vec3<f32>(0.0);
    if (draw.modes.x < 0.5) {{
        dir = normalize(draw.eye.xyz - i.center);
    }} else if (draw.modes.x < 1.5) {{
        dir = i.forward;
    }}
    let c = i.center + dir * draw.shape.z;
    let clip = draw.view_proj * vec4<f32>(c, 1.0);
    if (clip.w <= 1e-6) {{
        return vec4<f32>(0.0);
    }}
    // A negative share is Reach's occlusion box (`lens_flare_render_internal`,
    // X 0x826A8CE0): from the inner share toward the whole flare as its
    // on-screen width + height falls under 600 px.
    var share = draw.shape.w;
    let full = drawn_radius(i.scale, clip.w);
    if (share < 0.0) {{
        let row_x = vec3<f32>(draw.view_proj[0].x, draw.view_proj[1].x, draw.view_proj[2].x);
        let row_y0 = vec3<f32>(draw.view_proj[0].y, draw.view_proj[1].y, draw.view_proj[2].y);
        let pixels = full * (length(row_x) * draw.params.y + length(row_y0) * draw.params.z) / clip.w;
        share = -share + (1.0 + share) * (1.0 - clamp(pixels / 600.0, 0.0, 1.0));
    }}
    let radius = full * share;
    let row_y = vec3<f32>(draw.view_proj[0].y, draw.view_proj[1].y, draw.view_proj[2].y);
    let extent = max(radius * length(row_y) * draw.params.z * 0.5 / clip.w, 0.5);
    let ndc = clip.xyz / clip.w;
    var depth = ndc.z;
    if (draw.params.x > 0.5) {{
        depth = ndc.z * 0.5 + 0.5;
    }}
    let center = vec2<f32>((ndc.x + 1.0) * 0.5 * draw.params.y, (ndc.y + 1.0) * 0.5 * draw.params.z);
    // Ares' share: passed pixels over the whole area (`expected_pixel_count`
    // is the unclipped rectangle), so an off-screen tap counts as hidden.
    let taps = flare_occlusion_taps(center, vec2<f32>(extent), depth, {taps}u);
    return vec4<f32>(flare_occlusion_visible(taps), taps.y / taps.z, taps.x, 1.0);
}}
{shared}",
        block = flare_block_wgsl(),
        count = MAX_FLARES,
        taps = RESOLVE_TAPS,
        shared = flare_taps_wgsl("zbuffer", false),
    )
}

/// The draw's source.
pub fn flare_draw_source() -> String {
    format!(
        r"{block}@group(1) @binding(0) var bitmap: texture_2d<f32>;
@group(1) @binding(1) var bitmap_sampler: sampler;
@group(1) @binding(2) var occlusion: texture_2d<f32>;
{RECORDS_WGSL}{FLARE_RECORD_WGSL}
fn falloff_at(k: u32) -> f32 {{
    return draw.falloff[k / 4u][k % 4u];
}}

fn falloff(x: f32) -> f32 {{
    let t = clamp(x, 0.0, 1.0) * 16.0;
    let k = u32(floor(t));
    return mix(falloff_at(k), falloff_at(min(k + 1u, 16u)), t - floor(t));
}}

struct VsOut {{
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) visible: f32,
}};

@vertex
fn vs_draw(@location(0) position: vec3<f32>, @location(2) uv: vec2<f32>, @builtin(instance_index) i: u32) -> VsOut {{
    let r = records[i];
    let index = flare_index(r);
    let clip = draw.view_proj * vec4<f32>(flare_center(r), 1.0);
    var out: VsOut;
    out.uv = uv;
    out.visible = 0.0;
    out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    if (clip.w <= 1e-6 || index >= {count}u) {{
        return out;
    }}
    var fraction = 1.0;
    if (draw.modes.z > 0.5) {{
        fraction = textureLoad(occlusion, vec2<i32>(i32(index), 0), 0).r;
    }}
    if (draw.modes.z > 0.5 && fraction <= {minimum}) {{
        return out;
    }}
    out.visible = falloff(fraction);
    let radius = drawn_radius(length(flare_axis(r)), clip.w);
    let row_x = vec3<f32>(draw.view_proj[0].x, draw.view_proj[1].x, draw.view_proj[2].x);
    let row_y = vec3<f32>(draw.view_proj[0].y, draw.view_proj[1].y, draw.view_proj[2].y);
    let extent = vec2<f32>(radius * length(row_x), radius * length(row_y)) / clip.w;
    let ndc = clip.xy / clip.w + position.xy * extent;
    out.clip = vec4<f32>(ndc.x, -ndc.y, 0.0, 1.0);
    return out;
}}

@fragment
fn fs_draw(i: VsOut) -> @location(0) vec4<f32> {{
    let c = textureSampleLevel(bitmap, bitmap_sampler, i.uv, 0.0);
    let power = vec4<f32>(draw.modulation.y);
    var nth = pow(c.gggg, power);
    if (draw.modes.w > 0.5) {{
        nth = pow(c, power) * c;
    }}
    let tint = vec4<f32>(draw.color.rgb, 1.0);
    let color = nth * draw.modulation.x + c * tint;
    let brightness = draw.color.w * draw.eye.w * i.visible;
    return vec4<f32>(color.rgb * brightness, 0.0);
}}
",
        block = flare_block_wgsl(),
        count = MAX_FLARES,
        minimum = MINIMUM_VISIBLE,
    )
}

/// The quad: (±1, ±1, 0) with texture coordinates, position at location 0
/// and the coordinates at location 2 (TEXCOORD0's).
pub fn flare_quad(material: MaterialId) -> MeshDesc {
    let corners = [([-1.0f32, -1.0], [0.0f32, 1.0]), ([1.0, -1.0], [1.0, 1.0]), ([1.0, 1.0], [1.0, 0.0]), ([-1.0, 1.0], [0.0, 0.0])];
    let vertices: Vec<u8> = corners.iter().flat_map(|(p, uv)| [p[0], p[1], 0.0, uv[0], uv[1]]).flat_map(|v| v.to_le_bytes()).collect();
    MeshDesc {
        layout: flare_layout(),
        vertices: std::sync::Arc::from(vertices),
        indices: std::sync::Arc::from(vec![0u32, 1, 2, 0, 2, 3]),
        parts: vec![MeshPart { index_start: 0, index_count: 6, material, kind: PartKind::Opaque, sort: None }],
        streams: Vec::new(),
        bounds: Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] },
    }
}

fn flare_layout() -> VertexLayout {
    VertexLayout {
        stride: 20,
        attributes: vec![
            VertexAttribute { location: 0, format: VertexFormat::Float32x3, offset: 0 },
            VertexAttribute { location: 2, format: VertexFormat::Float32x2, offset: 12 },
        ],
    }
}

/// One flare tag's passes.
pub struct FlareMaterial {
    uniforms: Vec<u8>,
    bitmap: MaterialTexture,
    targets: RigTargets,
    resolve: (ShaderStage, ShaderStage),
    draw: (ShaderStage, ShaderStage),
}

impl FlareMaterial {
    /// The block both passes read: shape, modes, colour, modulation and the
    /// falloff transition at 17 points.
    pub fn uniforms_of(tag: &Halo3FlareTag) -> Vec<u8> {
        let mode = match tag.offset_direction {
            FlareOffset::TowardViewer => 0.0,
            FlareOffset::MarkerForward => 1.0,
            FlareOffset::None => 2.0,
        };
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        let brightness = tag.brightness[1].clamp(0.0, 1.0);
        let mut values = vec![tag.radius[0], tag.radius[1], tag.occlusion_offset, tag.inner_share];
        values.extend([mode, flag(tag.radius_by_distance), flag(tag.tests_occlusion), flag(tag.legacy)]);
        values.extend([tag.color[0], tag.color[1], tag.color[2], brightness]);
        values.extend([1.0 - tag.modulation, tag.tint_power, 0.0, 0.0]);
        values.extend((0..20).map(|k| if k <= 16 { transition_function_evaluate(tag.falloff, k as f32 / 16.0) } else { 0.0 }));
        block(&values)
    }
}

impl MaterialPasses for FlareMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        let (stages, state) = if entry == FLARE_RESOLVE {
            let mut state = PassState { depth_write: false, cull: CullKey::NONE, ..PassState::opaque() };
            state.write_mask[1..].fill(0);
            (&self.resolve, state)
        } else if entry == FLARE_DRAW {
            let mut state = PassState { depth_write: false, cull: CullKey::NONE, ..PassState::blended(BlendKey::additive()) };
            state.write_mask[1..].fill(0);
            (&self.draw, state)
        } else {
            return None;
        };
        Some(PassRef { vertex: stages.0.id(), fragment: Some(stages.1.id()), layout: flare_layout().id(), interface: None, state })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.resolve.0, &self.resolve.1, &self.draw.0, &self.draw.1].into_iter().find(|s| s.id() == id).cloned()
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let point = SamplerState::point_clamp();
        if entry == FLARE_RESOLVE {
            vec![MaterialTexture::frame(self.targets.depth, point)]
        } else {
            vec![self.bitmap.clone(), MaterialTexture::frame(self.targets.flare_occlusion(), point)]
        }
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        let _ = entry;
        self.uniforms.clone()
    }
}

/// Add a quad per flare source (at most [`MAX_FLARES`]) to the rig's layer,
/// with a material per flare tag.
pub fn add_flare_quads(rig: &mut Halo3LightingRig, layer: &mut Halo3Layer, flares: &Halo3Flares, source: &blam_tags::tag_file_backends::TagSource) {
    let resolve: std::sync::Arc<str> = std::sync::Arc::from(flare_resolve_source());
    let draw: std::sync::Arc<str> = std::sync::Arc::from(flare_draw_source());
    let quad = flare_quad(MaterialId(0));
    let clamp = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], ..SamplerState::wrap() };
    let mut meshes: Vec<Option<u32>> = vec![None; flares.tags.len()];
    for (index, s) in flares.sources.iter().enumerate().take(MAX_FLARES) {
        let Some(tag) = flares.tags.get(s.tag as usize) else { continue };
        let mesh = *meshes[s.tag as usize].get_or_insert_with(|| {
            let bitmap = match &tag.bitmap {
                Some(path) => crate::render::views::render_player_view::BitmapSource {
                    source: source.clone(),
                    path: path.clone(),
                    image: tag.bitmap_index,
                    kind: blam_shade::interface::TextureKind::D2,
                }
                .texture(clamp),
                None => constant_texture(blam_shade::interface::TextureKind::D2, [255; 4]),
            };
            layer.materials.push(MaterialEntry {
                passes: std::sync::Arc::new(FlareMaterial {
                    uniforms: FlareMaterial::uniforms_of(tag),
                    bitmap,
                    targets: rig.targets.clone(),
                    resolve: (wgsl_stage("halo3 flare resolve", &resolve, "vs_resolve"), wgsl_stage("halo3 flare resolve", &resolve, "fs_resolve")),
                    draw: (wgsl_stage("halo3 flare draw", &draw, "vs_draw"), wgsl_stage("halo3 flare draw", &draw, "fs_draw")),
                }),
            });
            let mut desc = quad.clone();
            desc.parts[0].material = MaterialId((layer.materials.len() - 1) as u32);
            layer.meshes.push(MeshEntry { desc });
            (layer.meshes.len() - 1) as u32
        });
        let k = s.scale.max(1e-6);
        let f = normalize(s.forward);
        let f = if dot(f, f) > 0.5 { f } else { [1.0, 0.0, 0.0] };
        let side = if f[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
        let l = normalize(blam_sim::math::bounds::cross(side, f));
        let u = blam_sim::math::bounds::cross(f, l);
        let p = s.position;
        layer.instances.push(Instance {
            mesh: MeshId(mesh),
            transform: [f[0] * k, f[1] * k, f[2] * k, l[0] * k, l[1] * k, l[2] * k, u[0] * k, u[1] * k, u[2] * k, p[0], p[1], p[2]],
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: FLARE,
            pick: PickId::new(10, index as u32),
        });
        rig.flare_quads.push((layer.instances.len() - 1) as u32);
    }
    rig.stats.flares = rig.flare_quads.len();
}

/// This frame's flare stages: the resolve into the occlusion target, then
/// the draw.
pub fn flare_stages(rig: &Halo3LightingRig, instance_base: u32, view: &View) -> Vec<(Halo3Slot, StageDesc)> {
    if rig.flare_quads.is_empty() {
        return Vec::new();
    }
    let visible: Vec<(u32, f32)> = rig.flare_quads.iter().map(|&local| (instance_base + local, 1.0)).collect();
    let mut resolve = rig.volume_stage("halo3 flare resolve", (FLARE, FLARE_RESOLVE), view, visible.clone(), vec![rig.targets.flare_occlusion()]);
    resolve.clear = Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None });
    let lit = rig.targets.lit.first().copied().unwrap_or(TargetRef::Hdr);
    let draw = rig.volume_stage("halo3 flare draw", (FLARE, FLARE_DRAW), view, visible, vec![lit]);
    vec![(Halo3Slot::AfterTransparents, resolve), (Halo3Slot::AfterTransparents, draw)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_lens_flares::{FlareTable, attachment_scales, read_attachment_scales, flare_sources_with, sky_flare_sources};
    use blam_sim::objects::object_definitions::elements;
    use blam_sim::objects::lights::OBJECT_FUNCTION_TIME;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use crate::rasterizer::rasterizer_readback::read_back;
    use crate::harness::device::gpu_for;
    use blam_tags::math::RealPoint3d;

    fn tag() -> Halo3FlareTag {
        Halo3FlareTag {
            path: "f".into(),
            tests_occlusion: true,
            first_person_only: false,
            falloff: 0,
            occlusion_offset: 0.0,
            offset_direction: FlareOffset::TowardViewer,
            inner_share: 1.0,
            radius: [1.0, 1.0],
            radius_by_distance: false,
            bitmap: None,
            bitmap_index: 0,
            color: [1.0; 3],
            modulation: 0.0,
            tint_power: 4.0,
            brightness: [1.0; 2],
            legacy: false,
        }
    }

    #[test]
    fn a_flare_projects_where_the_view_puts_it() {
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let view = camera.view([200, 100]);
        let (pixel, depth) = project(&view, [10.0, 0.0, 0.0]).expect("in front");
        assert!((pixel[0] - 100.0).abs() < 1e-3 && (pixel[1] - 50.0).abs() < 1e-3, "{pixel:?}");
        assert!((0.0..1.0).contains(&depth));
        let (nearer, near_depth) = project(&view, [5.0, 0.0, 0.0]).unwrap();
        assert!(near_depth > depth, "reversed: nearer is deeper in the buffer");
        assert_eq!(nearer, pixel);
        assert!(project(&view, [-10.0, 0.0, 0.0]).is_none(), "behind the eye");
        let flares = Halo3Flares {
            tags: vec![tag(), Halo3FlareTag { inner_share: 0.25, ..tag() }, Halo3FlareTag { tests_occlusion: false, ..tag() }],
            sources: (0..3)
                .map(|t| FlareSource { owner: FlareOwner::Light(t), tag: t, position: [10.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], tint: [1.0; 3], scale: 1.0 })
                .collect(),
            warnings: Vec::new(),
        };
        let probes = flare_probes(&flares, &view);
        assert_eq!(probes.len(), 2, "a flare with no occlusion test has no patch");
        assert!((probes[0].half[0] - 4.0 * probes[1].half[0]).abs() < 1e-3, "the inner share shrinks the patch");
        assert_eq!(flare_visibility(&flares.tags[2], None), 1.0);
        assert_eq!(flare_visibility(&flares.tags[0], Some(0.05)), 0.0, "0.05 or less is not drawn");
        assert!((flare_visibility(&flares.tags[0], Some(0.5)) - 0.5).abs() < 1e-6, "linear falloff");
    }

    const OCCLUDER_WGSL: &str = r"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);
}
";

    /// The resolve measures what share of each patch the scene hides: an
    /// occluder at depth 0.5 over the left half of a 256² target; patches
    /// behind it (depth 0.25) read 0 over it, 1 clear of it, 0.5 straddling
    /// its edge; a patch in front of it (0.75) reads 1; a patch half off the
    /// screen counts its off-screen taps as hidden (Ares' expected count).
    #[test]
    fn the_resolve_counts_the_hidden_share_of_each_patch() {
        let Some(gpu) = gpu_for("the_resolve_counts_the_hidden_share_of_each_patch") else { return };
        let size = 256u32;
        let format = wgpu::TextureFormat::Depth32Float;
        let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flare test depth"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("occluder"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(OCCLUDER_WGSL)),
        });
        let occluder = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("occluder"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let resolve = FlareResolve::new(gpu).expect("the resolve pipeline builds");
        let depth_view = FlareResolve::depth_view(&depth);
        let probe = |x: f32, y: f32, d: f32| FlareProbe { source: 0, center: [x, y], half: [8.0, 8.0], depth: d };
        let probes = [
            probe(64.0, 128.0, 0.25),  // behind the occluder: hidden
            probe(192.0, 128.0, 0.25), // clear of it
            probe(128.0, 128.0, 0.25), // across its edge
            probe(64.0, 128.0, 0.75),  // in front of it
            probe(250.0, 128.0, 0.25), // half off the screen, clear
        ];
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare test") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occluder"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&occluder);
            pass.set_scissor_rect(0, 0, size / 2, size);
            pass.draw(0..3, 0..1);
        }
        resolve.encode(gpu, &mut encoder, &depth_view, &probes);
        gpu.queue.submit([encoder.finish()]);
        let bytes = read_back(gpu, &resolve.target.texture, wgpu::TextureAspect::All, 0, 0);
        let texel = |i: usize| -> [f32; 4] { std::array::from_fn(|k| f32::from_le_bytes(bytes[(i * 4 + k) * 4..(i * 4 + k) * 4 + 4].try_into().unwrap())) };
        let fractions: Vec<f32> = (0..probes.len()).map(|i| texel(i)[0]).collect();
        println!("flare fractions {fractions:?}, off-screen share {}", texel(4)[1]);
        assert_eq!(fractions[0], 0.0, "hidden");
        assert_eq!(fractions[1], 1.0, "clear");
        assert_eq!(fractions[2], 0.5, "half across the edge");
        assert_eq!(fractions[3], 1.0, "in front of the occluder");
        // Ares divides by the whole rectangle (`expected_pixel_count`, not
        // clipped): the off-screen columns count as hidden. The control: the
        // on-screen share alone (the old rule) would read 1.
        assert!((fractions[4] - 0.875).abs() < 1e-6, "off-screen taps count as hidden: {}", fractions[4]);
        assert_ne!(fractions[4], 1.0);
        assert!((texel(4)[1] - 0.875).abs() < 1e-6, "14 of 16 columns are on screen: {}", texel(4)[1]);
        assert_eq!(texel(5), [0.0; 4], "texels past the count stay clear");
    }

    /// A kit level and its provider, or `None` (skip printed).
    fn kit_level(path: &str) -> Option<(Level, blam_sim::tag_files::BackendTags)> {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join(format!("{}.scenario", path.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return None;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, path, None, &CreationOptions::default()).expect("the level loads");
        Some((level, provider))
    }

    /// F11-SUN: riverworld's sun is no lens flare. Its sky scenery hangs no
    /// `lens_flare`, so the sky makes no flare source; the sun is the sky
    /// render model's own parts (`sundisk`, `sun_ring`, `sun_lines`,
    /// `sun_halves`, drawn as transparents). The control: `s3d_powerhouse`'s
    /// sky hangs `m30_settlement_sun_flare` on its `sun_flare` marker, and
    /// the same walk finds it, owned by sky 0, away from the origin.
    #[test]
    fn a_sky_makes_a_flare_only_when_it_hangs_one() {
        let Some((river, river_provider)) = kit_level("levels\\multi\\riverworld\\riverworld") else { return };
        let mut table = FlareTable::default();
        let mut out = Halo3Flares::default();
        sky_flare_sources(&river, &mut table, &mut out, &river_provider);
        let sky_model = river_provider.read_tag("render_model", "levels\\multi\\riverworld\\sky\\sky").expect("riverworld's sky model");
        let methods: Vec<String> = elements(&sky_model.root(), "materials").iter().filter_map(|m| m.read_tag_ref_path("render method")).collect();
        println!("riverworld: {} sky flares ({:?}); sky model methods {methods:?}", out.sources.len(), out.warnings);
        assert!(out.sources.is_empty(), "riverworld's sky hangs no lens flare");
        for part in ["sundisk", "sun_ring", "sun_lines", "sun_halves"] {
            assert!(methods.iter().any(|m| m.ends_with(part)), "the sun is the sky model's {part}");
        }

        let Some((power, power_provider)) = kit_level("levels\\multi\\s3d_powerhouse\\s3d_powerhouse") else { return };
        let mut table = FlareTable::default();
        let mut out = Halo3Flares::default();
        sky_flare_sources(&power, &mut table, &mut out, &power_provider);
        println!(
            "s3d_powerhouse: {} sky flares {:?} at {:?} ({:?})",
            out.sources.len(),
            table.tags.iter().map(|t| t.path.as_str()).collect::<Vec<_>>(),
            out.sources.iter().map(|s| s.position).collect::<Vec<_>>(),
            out.warnings
        );
        assert_eq!(out.sources.len(), 1, "the control: s3d_powerhouse's sky hangs its sun flare");
        assert_eq!(out.sources[0].owner, FlareOwner::Sky { sky: 0, attachment: 0 });
        assert!(table.tags[out.sources[0].tag as usize].path.ends_with("m30_settlement_sun_flare"));
        // sky_settlement's render model has no `sun_flare` marker: the game
        // falls back to the object's root node (`internal_object_get_markers_by_string_id`).
        assert!(dot(out.sources[0].position, out.sources[0].position) < 1e-6, "at the sky object's root: its model has no sun_flare marker");
    }

    /// F14-GLOW: no parked vehicle in riverworld makes a lens flare at rest.
    /// In the game an idle, empty warthog, mongoose or banshee shows no
    /// glow: their flares and flare-carrying effects all hang on functions
    /// that read 0 with nobody in the driver's seat (warthog `headlights`
    /// effect on `headlights` = `driver_seat_power` × `flashlights_allowed`
    /// and `tail_lights` flare; mongoose `headlights` effect on
    /// `driver_seat_power`; banshee `running_lights` and `pod_flare` flares
    /// on `driver_seat_power`). The scale names were read at the tag's root,
    /// where the block is not, so every attachment read as unscaled and the
    /// effects' flares (warthog `fx_headlight`, mongoose `fx_headlights`) and
    /// the banshee's flares drew at 1.
    ///
    /// Prints, per vehicle definition, every attachment with its kind,
    /// marker, scale names and their values at rest, and the flares made.
    /// Controls: the root holds no `attachments` block (the old read); with
    /// every function forced on, each of the three vehicles makes flares.
    #[test]
    fn riverworld_parked_vehicles_make_no_flares_at_rest() {
        use crate::render::render_objects::halo3_level_objects;
        use blam_sim::objects::object_placement::Halo3ObjectInputs;
        use blam_sim::geometry::geometry_sampling::object_struct;
        use blam_sim::objects::object_placement::ObjectType;
        let Some((level, provider)) = kit_level("levels\\multi\\riverworld\\riverworld") else { return };
        let objects = halo3_level_objects(&level, &Halo3ObjectInputs::default(), &provider);
        let path_of = |i: usize| objects.definition_of(i).map(|d| d.tag.path.to_ascii_lowercase()).unwrap_or_default();

        // The read: the warthog's names come from its `object` struct.
        {
            let warthog = provider.read_tag("vehicle", "objects\\vehicles\\warthog\\warthog").expect("the warthog reads");
            assert!(elements(&warthog.root(), "attachments").is_empty(), "control: the tag's root holds no attachments block");
            let object = object_struct(warthog.root(), 0).expect("the warthog's object struct");
            let names = read_attachment_scales(&object);
            let primaries: Vec<&str> = names.iter().map(|n| n.primary.as_str()).collect();
            assert_eq!(primaries, ["headlights", "headlights", "tail_lights", "sound_engine_power", "sound_engine_power", "sound_engine_power"]);
        }

        let vehicles: Vec<usize> = (0..objects.objects.len()).filter(|&i| objects.objects[i].kind == ObjectType::Vehicle).collect();
        let mut listed = std::collections::HashSet::new();
        for &v in &vehicles {
            let Some(definition) = objects.definition_of(v) else { continue };
            if !listed.insert(path_of(v)) {
                continue;
            }
            let names = attachment_scales(&provider, &definition.tag);
            println!("{} (object {v}):", definition.tag.path);
            for (k, a) in definition.attachments.iter().enumerate() {
                let n = names.get(k).cloned().unwrap_or_default();
                let at = |name: &str| objects.function_at_rest(v, name, OBJECT_FUNCTION_TIME);
                println!(
                    "  [{k}] {}:{} at {:?}: primary {:?} = {:?}, secondary {:?} = {:?}",
                    a.kind.group,
                    a.kind.path,
                    a.marker,
                    n.primary,
                    at(&n.primary),
                    n.secondary,
                    at(&n.secondary)
                );
            }
        }

        let object_of = |owner: FlareOwner| match owner {
            FlareOwner::Object { object, .. } | FlareOwner::Effect { object, .. } => Some(object as usize),
            _ => None,
        };
        let on_vehicles = |flares: &Halo3Flares| -> Vec<(String, FlareOwner, String)> {
            flares
                .sources
                .iter()
                .filter_map(|s| object_of(s.owner).filter(|o| vehicles.contains(o)).map(|o| (path_of(o), s.owner, flares.tags[s.tag as usize].path.clone())))
                .collect()
        };
        let at_rest = halo3_flare_sources(&level, &objects, &Halo3Lights::default(), 0.0, &provider);
        let lit = on_vehicles(&at_rest);
        println!("riverworld: {} vehicles, {} flares at rest on them: {lit:?} ({:?})", vehicles.len(), lit.len(), at_rest.warnings);
        assert!(at_rest.warnings.iter().all(|w| !w.contains("attachment scales")), "every definition's names read: {:?}", at_rest.warnings);
        assert!(lit.is_empty(), "no parked vehicle makes a flare at rest: {lit:?}");

        // Control: the same attachments with every function on draw.
        let forced = flare_sources_with(&level, &objects, &Halo3Lights::default(), 0.0, &provider, &blam_sim::game::game_rules(Some(provider.game())).sim, true, &|_: usize, _: &str| (1.0, true));
        let lit = on_vehicles(&forced);
        println!("with every function on: {} flares on vehicles: {lit:?}", lit.len());
        for vehicle in ["objects\\vehicles\\warthog\\warthog", "objects\\vehicles\\mongoose\\mongoose", "objects\\vehicles\\banshee\\banshee"] {
            assert!(lit.iter().any(|(path, ..)| path == vehicle), "control: {vehicle} makes flares when its functions are on");
        }
        assert!(
            lit.iter().any(|(path, owner, _)| path.ends_with("warthog") && matches!(owner, FlareOwner::Effect { .. })),
            "control: the warthog's headlights effect makes its flares"
        );
        assert!(
            lit.iter().any(|(path, owner, flare)| path.ends_with("banshee") && matches!(owner, FlareOwner::Object { .. }) && flare.ends_with("running_lights")),
            "control: the banshee's running lights"
        );
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/object_flares.rs

// Halo 3's (and ODST's) object lens flares on the wgpu renderer (OF-H3):
// the GL preview's `SpritePass::draw_flares` (`gen3/sprites.rs`), the last
// of the object's sprites (`SpriteStage::Rest`: after the shield impact,
// before the bloom), over FL-CORE's occlusion resolve
// ([`crate::rasterizer::rasterizer_occlusion_queries`]).
//
// - **Which flares.** Each of `gen3.flares` the panel shows
//   (`GEN3_FLARES`), its object's function values, change colours and
//   pose, the onset of its scale from an [`EffectOnsets`] kept across
//   bakes (the GL slot's `effect_onsets`), its event time; a light's own
//   flare goes out with its light (`FlareLight::state` none).
// - **Occlusion.** `occlusion_patch` (Halo 3's `lens_flare_render_occlusion`,
//   halo3.dll 0x1806AFC60: the drawn radius at an opacity of 1, the inner
//   share) gives the patch, or none for a flare that takes no test (its
//   share is 1, as the GL's `None => Some(1.0)`). The GL counts the patch
//   drawn as `sprite_quad` makes it with two samples-passed queries
//   (`sprite_occlusion_late`); here each patch is FL-CORE's
//   `FlarePatch::sprite` of it, counted by the resolve pass the frame
//   encodes before the flares' stage ([`Halo3ObjectFlares::frame_pass`]),
//   whose result texel the draw reads (`flare_share`: −1 with no sample on
//   screen, which draws nothing, as the GL's `None` skips the flare).
// - **The sprite from the share.** Halo 3's sprite is not linear in its
//   share: `occlusion_fraction` runs it through the flare's falloff
//   transition (none at or under the minimum visible), and with `radius
//   scaled by occlusion` the radius takes the transitioned fraction twice
//   (Ares `render/render_lens_flares.cpp` 441-446). So the GPU does not
//   rework it: the GL preview's own `Gen3FlareAt::sprite` is run on the CPU
//   at the share of 1 (the reference quad: centre, corners, colour, turn)
//   and across the shares where it draws, from the cut (found by bisection:
//   the largest share that draws nothing) to 1 in [`TABLE_STEPS`] steps,
//   each step's alpha and radius against the reference's; the vertex stage
//   reads the counted share, gives nothing at or under the cut, and
//   otherwise interpolates the table and scales the reference quad about
//   its centre. Nothing else of the sprite depends on the share (its
//   centre, turn, colour and tint do not: `sprite`).
// - **Quad.** `sprite_quad`'s: the corners in the view's plane about the
//   centre, turned, each brought to the centre's clip depth and `w`
//   (`corner_scale`, a corner's `w` held at the near fraction).
// - **Fragment** (`flare.frag`'s tint branch, which Halo 3's sprite takes:
//   `tint = (modulation, tint power)`): `lifted = map^power · map`,
//   `rgb = (lifted · modulation + map · colour) · alpha`, alpha 1; a power
//   of 0 takes the plain colour-times-map branch.
// - **State** (`begin_flares`, `flares_state`): `SRC_ALPHA, ONE` into
//   colour, no depth test (Halo 3's sprites are never depth tested), the
//   shared quads' [`QuadLook::Flare`].

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

use blam_sim::camera::orbiting_camera::PERSPECTIVE_NEAR_FRACTION;
use blam_sim::render::render_view::sprite_pixels;
use blam_sim::models::model_features::paths::GEN3_FLARES;
use blam_sim::effects::lens_flares::FlareSprite;
use blam_sim::render::render_view::ViewFrame;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use blam_sim::effects::lens_flares_gen3::Gen3FlareAt;
use blam_sim::effects::lens_flares_gen3::Gen3FlareFrame;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::rasterizer::rasterizer_occlusion_queries::FlarePatch;
use crate::rasterizer::rasterizer_occlusion_queries::FlareResolvePass;
use crate::rasterizer::rasterizer_occlusion_queries::MAX_FLARES as MAX_FLARE_QUERIES;
use crate::rasterizer::rasterizer_occlusion_queries::flare_counts_wgsl;
use crate::rasterizer::rasterizer_occlusion_queries::result_target;
use crate::effects::particle_emitter_material::map_texture;
use crate::effects::particle_emitter::particle_layout;
use crate::render::render_sprite_dx9::QuadLook;
use crate::render::render_sprite_dx9::flare_corners;
use crate::render::render_sprite_dx9::quad_state;
use crate::render::views::render_object_view::FramePass;
use blam_sim::math::bounds::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetSet;
use crate::render::render_stages::FrameDesc;

/// The flares' entry.
pub const HALO3_OBJECT_FLARES: EntryName = EntryName("halo3 object flares");
/// The flares' stage.
pub const FLARE_STAGE: &str = "lens flares";
/// Steps of a flare's table from its cut to a share of 1.
pub const TABLE_STEPS: usize = 256;
/// Bisection steps finding a flare's cut.
const CUT_STEPS: usize = 24;
/// Floats in a corner's record (five `vec4`s).
pub const FLARE_RECORD_FLOATS: usize = 20;
/// A quad's two triangles in strip order.
const STRIP_TRIANGLES: [usize; 6] = [0, 1, 2, 2, 1, 3];

/// How a flare's share comes to its draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlareShare {
    /// No test: the share is 1 (`occlusion_patch` none).
    Untested,
    /// Patch `index` of the frame's resolve.
    Counted(u32),
}

/// One flare's draw this bake: its reference sprite (at a share of 1) and
/// its table.
#[derive(Debug, Clone, PartialEq)]
pub struct FlareDraw {
    pub reference: FlareSpriteParts,
    pub share: FlareShare,
    /// The largest share that draws nothing (0 for an untested flare).
    pub cut: f32,
    /// `TABLE_STEPS + 1` entries from the cut to 1: alpha, and the radius
    /// over the reference's; empty for an untested flare.
    pub table: Vec<[f32; 2]>,
}

/// What the draw needs of a `FlareSprite` (kept apart so the tests can make
/// one).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareSpriteParts {
    pub center: [f32; 3],
    pub extent: [f32; 2],
    pub rotation: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    /// `(modulation, tint power)`; a power of 0 draws colour times map.
    pub tint: [f32; 2],
}

impl FlareSpriteParts {
    pub fn of(sprite: &FlareSprite) -> Self {
        Self { center: sprite.center, extent: sprite.extent, rotation: sprite.rotation, color: sprite.color, alpha: sprite.alpha, tint: sprite.tint.unwrap_or([0.0; 2]) }
    }

    fn sprite(&self) -> FlareSprite {
        FlareSprite {
            center: self.center,
            extent: self.extent,
            rotation: self.rotation,
            color: self.color,
            alpha: self.alpha,
            image: 0,
            highlight: None,
            tint: Some(self.tint),
            depth_tested: false,
        }
    }
}

/// A sprite's radius against `reference`'s (by the wider of its axes).
fn radius_ratio(sprite: &FlareSprite, reference: &FlareSpriteParts) -> f32 {
    let axis = usize::from(reference.extent[1].abs() > reference.extent[0].abs());
    if reference.extent[axis] == 0.0 { 0.0 } else { sprite.extent[axis] / reference.extent[axis] }
}

/// The table of a flare whose sprite at share `s` is `sprite_at(s)`, given
/// its reference at 1 (module doc): the cut (bisection between a share of 0,
/// which never draws, and 1), then [`TABLE_STEPS`] + 1 steps from just above
/// the cut to 1. None where the reference does not draw.
pub fn flare_table(sprite_at: impl Fn(f32) -> Option<FlareSprite>) -> Option<(FlareSpriteParts, f32, Vec<[f32; 2]>)> {
    let reference = FlareSpriteParts::of(&sprite_at(1.0)?);
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..CUT_STEPS {
        let middle = (lo + hi) * 0.5;
        if sprite_at(middle).is_some() {
            hi = middle;
        } else {
            lo = middle;
        }
    }
    let table = (0..=TABLE_STEPS)
        .map(|step| {
            let share = if step == 0 { hi } else { lo + (1.0 - lo) * step as f32 / TABLE_STEPS as f32 };
            sprite_at(share).map_or([0.0; 2], |sprite| [sprite.alpha, radius_ratio(&sprite, &reference)])
        })
        .collect();
    Some((reference, lo, table))
}

/// The table read as the vertex stage reads it: none at or under the cut,
/// else the entries either side interpolated (the shader's twin).
#[cfg(test)]
pub fn table_at(cut: f32, table: &[[f32; 2]], share: f32) -> Option<[f32; 2]> {
    if share <= cut || table.len() < 2 {
        return None;
    }
    let steps = (table.len() - 1) as f32;
    let t = ((share - cut) / (1.0 - cut)).clamp(0.0, 1.0) * steps;
    let k = (t.floor() as usize).min(table.len() - 2);
    let f = t - k as f32;
    let (a, b) = (table[k], table[k + 1]);
    Some([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f])
}

/// A flare's six records (`FLARE_RECORD_FLOATS` each): corner and patch,
/// map coordinates with its table's start and steps, colour and reference
/// alpha, centre and cut, tint and a share fixed on the CPU (`fixed`: the
/// gates' count of the drawn depth; none reads the resolve).
pub fn flare_records(draw: &FlareDraw, view: &ViewFrame, table_start: u32, fixed: Option<Option<f32>>, out: &mut Vec<f32>) {
    let sprite = draw.reference.sprite();
    let corners = flare_corners(&sprite, view);
    let patch = match draw.share {
        FlareShare::Untested => -1.0,
        FlareShare::Counted(index) => index as f32,
    };
    let steps = if draw.table.is_empty() { 0.0 } else { (draw.table.len() - 1) as f32 };
    let (fixed_share, fixed_on) = match fixed {
        Some(share) => (share.unwrap_or(-1.0), 1.0),
        None => (-1.0, 0.0),
    };
    let [red, green, blue] = draw.reference.color;
    let [x, y, z] = draw.reference.center;
    for corner in STRIP_TRIANGLES {
        let [cx, cy, cz, u, v] = corners[corner];
        out.extend_from_slice(&[cx, cy, cz, patch]);
        out.extend_from_slice(&[u, v, table_start as f32, steps]);
        out.extend_from_slice(&[red, green, blue, draw.reference.alpha]);
        out.extend_from_slice(&[x, y, z, draw.cut]);
        out.extend_from_slice(&[draw.reference.tint[0], draw.reference.tint[1], fixed_share, fixed_on]);
    }
}

/// The flare program (module doc).
pub fn flare_wgsl() -> String {
    let counts = flare_counts_wgsl("occlusion");
    format!(
        r#"
struct Draw {{
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    // x: 1 when the matrix writes OpenGL depth (apply the fix-up).
    params: vec4<f32>,
}};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var map: texture_2d<f32>;
@group(1) @binding(1) var map_sampler: sampler;
@group(1) @binding(2) var occlusion: texture_2d<f32>;

struct Record {{
    // w: the patch (below 0: untested).
    position: vec4<f32>,
    // The map coordinates, the table's start and steps.
    uv: vec4<f32>,
    // The colour, and the reference alpha.
    color: vec4<f32>,
    // The centre; w: the cut.
    center: vec4<f32>,
    // The tint (modulation, power); a share fixed on the CPU (below 0:
    // none on screen), used when w is 1.
    tint: vec4<f32>,
}};
@group(2) @binding(0) var<storage, read> records: array<Record>;
@group(2) @binding(1) var<storage, read> table: array<vec4<f32>>;
{counts}
const NEAR: f32 = {PERSPECTIVE_NEAR_FRACTION:?};

struct VsOut {{
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) tint: vec2<f32>,
}};

@vertex
fn vs_flare(@location(0) unused: f32, @builtin(vertex_index) index: u32) -> VsOut {{
    var out: VsOut;
    out.position = vec4<f32>(0.0, 0.0, 0.0, 1.0) + vec4<f32>(unused * 0.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.tint = vec2<f32>(0.0);
    if (index >= arrayLength(&records)) {{
        return out;
    }}
    let r = records[index];
    var alpha = r.color.a;
    var ratio = 1.0;
    if (r.position.w >= 0.0) {{
        var share = flare_share(u32(r.position.w + 0.5));
        if (r.tint.w > 0.5) {{
            share = r.tint.z;
        }}
        let cut = r.center.w;
        if (share < 0.0 || share <= cut) {{
            return out;
        }}
        let steps = r.uv.w;
        let t = clamp((share - cut) / (1.0 - cut), 0.0, 1.0) * steps;
        let k = min(floor(t), steps - 1.0);
        let f = t - k;
        let start = u32(r.uv.z + 0.5) + u32(k);
        let entry = mix(table[start], table[start + 1u], vec4<f32>(f));
        alpha = entry.x;
        ratio = entry.y;
        if (alpha <= 0.0 || ratio <= 0.0) {{
            return out;
        }}
    }}
    let center = r.center.xyz;
    let world = center + (r.position.xyz - center) * ratio;
    // `sprite_quad`: the corner brought to the centre's w and depth.
    let middle = draw.view_proj * vec4<f32>(center, 1.0);
    let k = draw.view_proj * vec4<f32>(world, 1.0);
    let scale = middle.w / max(k.w, NEAR);
    var clip = vec4<f32>(k.xy * scale, middle.z, middle.w);
    if (draw.params.x > 0.5) {{
        clip.z = (clip.z + clip.w) * 0.5;
    }}
    clip.y = -clip.y;
    out.position = clip;
    out.uv = r.uv.xy;
    out.color = vec4<f32>(r.color.rgb, alpha);
    out.tint = r.tint.xy;
    return out;
}}

// `flare.frag`'s tint branch, or colour times map with no power.
@fragment
fn fs_flare(i: VsOut) -> @location(0) vec4<f32> {{
    let m = textureSample(map, map_sampler, i.uv);
    let c = i.color;
    if (i.tint.y > 0.0) {{
        let lifted = pow(m, vec4<f32>(i.tint.y)) * m;
        return vec4<f32>((lifted.rgb * i.tint.x + m.rgb * c.rgb) * c.a, 1.0);
    }}
    return vec4<f32>(c.rgb * m.rgb, c.a * m.a);
}}
"#
    )
}

#[derive(Default)]
struct FeedState {
    /// Per flare, this bake's draw (none: nothing drawn).
    draws: Vec<Option<FlareDraw>>,
    /// The camera's frame the records were made from.
    view: Option<ViewFrame>,
    /// Per flare, its records and table (none: nothing drawn).
    storage: Vec<Option<(StorageData, StorageData)>>,
    patches: Vec<FlarePatch>,
    /// Per patch, a share fixed on the CPU (the gates).
    fixed: Option<Vec<Option<f32>>>,
    onsets: EffectOnsets,
}

impl FeedState {
    /// Each flare's storage from its draw.
    fn restore(&mut self) {
        let Some(view) = self.view else { return };
        self.storage = self
            .draws
            .iter()
            .map(|draw| {
                let draw = draw.as_ref()?;
                let fixed = match (draw.share, &self.fixed) {
                    (FlareShare::Counted(index), Some(shares)) => Some(shares.get(index as usize).copied().flatten()),
                    _ => None,
                };
                let mut records = Vec::with_capacity(6 * FLARE_RECORD_FLOATS);
                flare_records(draw, &view, 0, fixed, &mut records);
                // At least one entry: a storage array is never empty.
                let mut table: Vec<f32> = draw.table.iter().flat_map(|&[alpha, ratio]| [alpha, ratio, 0.0, 0.0]).collect();
                table.extend_from_slice(&[0.0; 4]);
                let bytes = |floats: &[f32]| StorageData::new(Arc::from(floats.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>()));
                Some((bytes(&records), bytes(&table)))
            })
            .collect();
    }
}

struct FlareFeed {
    state: Mutex<FeedState>,
    /// The frame target the resolve writes, as the frame last placed it.
    target: AtomicU32,
}

impl FlareFeed {
    fn lock(&self) -> std::sync::MutexGuard<'_, FeedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn storage(&self, index: usize) -> Option<(StorageData, StorageData)> {
        self.lock().storage.get(index).cloned().flatten()
    }
}

/// One flare's material: its map, this bake's records.
pub struct Halo3FlareMaterial {
    index: usize,
    feed: Arc<FlareFeed>,
    vertex: ShaderStage,
    fragment: ShaderStage,
    map: MaterialTexture,
    state: PassState,
}

impl MaterialPasses for Halo3FlareMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        if entry != HALO3_OBJECT_FLARES {
            return None;
        }
        self.feed.storage(self.index)?;
        Some(PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: particle_layout().id(), interface: None, state: self.state.clone() })
    }

    /// Its map, and the resolve's result target.
    fn draw_textures(&self, entry: EntryName, _draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if entry != HALO3_OBJECT_FLARES {
            return Vec::new();
        }
        let target = TargetRef::Frame(self.feed.target.load(Ordering::Relaxed));
        vec![self.map.clone(), MaterialTexture::frame(target, SamplerState::point_clamp())]
    }

    fn draw_storage(&self, entry: EntryName, _draw: &DrawContext<'_>) -> Vec<StorageData> {
        if entry != HALO3_OBJECT_FLARES {
            return Vec::new();
        }
        match self.feed.storage(self.index) {
            Some((records, table)) => vec![records, table],
            None => vec![StorageData::new(Arc::from(Vec::new())), StorageData::new(Arc::from(vec![0u8; 16]))],
        }
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// The object's lens flares in a scene (module doc).
pub struct Halo3ObjectFlares {
    feed: Arc<FlareFeed>,
    /// The flares' scene instance.
    pub instance: u32,
    /// The resolve pass for the result target it writes (made again when
    /// the frame moves the target).
    pass: Mutex<Option<(TargetRef, Arc<FlareResolvePass>)>>,
    pub notes: Vec<String>,
}

impl Halo3ObjectFlares {
    /// `frame`'s flares as one mesh of a part each (six records' indices),
    /// one instance tagged `OBJECT` at the identity; none without flares.
    pub fn attach(frame: &ModelGpuFrame, scene: &mut Scene) -> Option<Self> {
        let flares = &frame.preview.gen3.flares;
        if flares.is_empty() {
            return None;
        }
        let feed = Arc::new(FlareFeed { state: Mutex::new(FeedState::default()), target: AtomicU32::new(0) });
        let source: Arc<str> = Arc::from(flare_wgsl());
        let vertex = ShaderStage { label: "halo3 object flares", source: StageSource::Wgsl(Arc::clone(&source)), entry: "vs_flare".to_owned() };
        let fragment = ShaderStage { label: "halo3 object flares", source: StageSource::Wgsl(source), entry: "fs_flare".to_owned() };
        let mut parts = Vec::with_capacity(flares.len());
        let mut indices = Vec::with_capacity(flares.len() * 6);
        for (index, at) in flares.iter().enumerate() {
            let material = Arc::new(Halo3FlareMaterial {
                index,
                feed: Arc::clone(&feed),
                vertex: vertex.clone(),
                fragment: fragment.clone(),
                map: map_texture(Some(at.bitmap()), None),
                state: quad_state(QuadLook::Flare { depth_tested: false }),
            });
            let id = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: material });
            let start = indices.len() as u32;
            indices.extend(0..6u32);
            parts.push(MeshPart { index_start: start, index_count: 6, material: id, kind: PartKind::Transparent, sort: Some(SortPoint { position: [0.0; 3], farther: 0.0, plane: None }) });
        }
        let reach = 1.0e5;
        scene.meshes.push(MeshEntry {
            desc: MeshDesc { layout: particle_layout(), vertices: Arc::from(vec![0u8; 6 * 4]), indices: Arc::from(indices), parts, streams: Vec::new(), bounds: Aabb { min: [-reach; 3], max: [reach; 3] } },
        });
        scene.instances.push(Instance {
            mesh: MeshId(scene.meshes.len() as u32 - 1),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::NONE,
        });
        let mut notes = Vec::new();
        if flares.len() > MAX_FLARES as usize {
            notes.push(format!("{} flares; the resolve counts the first {MAX_FLARE_QUERIES} patches", flares.len()));
        }
        Some(Self { feed, instance: scene.instances.len() as u32 - 1, pass: Mutex::new(None), notes })
    }

    /// The instance for the frame's visible set, drawn whole.
    pub fn visible(&self) -> Vec<(u32, f32)> {
        vec![(self.instance, 1.0)]
    }

    /// `frame` drawn at `size` (module doc): each flare's patch, reference
    /// sprite and table.
    pub fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        let view = camera_view_frame(&frame.camera);
        let gpu_view = View::of_orbit(&frame.camera, size);
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let viewport = [size[0] as i32, size[1] as i32];
        let pixels = |center: [f32; 3], half: [f32; 2]| sprite_pixels(&frame.camera, viewport, center, half);
        let mut state = self.feed.lock();
        let mut draws = Vec::with_capacity(frame.preview.gen3.flares.len());
        let mut patches = Vec::new();
        for (index, at) in frame.preview.gen3.flares.iter().enumerate() {
            let draw = flare_draw(frame, index, at, &view, bones, &pixels, &mut state.onsets, |patch| {
                if patches.len() >= MAX_FLARES as usize {
                    return None;
                }
                patches.push(FlarePatch::sprite(&gpu_view, &view, patch));
                Some(patches.len() as u32 - 1)
            });
            draws.push(draw);
        }
        state.draws = draws;
        state.patches = patches;
        state.view = Some(view);
        state.fixed = None;
        state.restore();
    }

    /// The flares drawing this bake, and how many take a test.
    #[cfg(test)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn counts(&self) -> (usize, usize) {
        let state = self.feed.lock();
        (state.draws.iter().flatten().count(), state.patches.len())
    }

    /// This bake's patches, in resolve order.
    pub fn patches(&self) -> Vec<FlarePatch> {
        self.feed.lock().patches.clone()
    }

    /// Fix each patch's share on the CPU (the gates' count of the drawn
    /// depth, FL-CORE's `count_patch`) in place of the resolve's.
    #[cfg(test)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn fix_shares(&self, shares: Vec<Option<f32>>) {
        let mut state = self.feed.lock();
        state.fixed = Some(shares);
        state.restore();
    }

    /// The resolve's target and the flares' stage into `desc`: the target
    /// after the frame's own, the stage after everything that lights the
    /// scene and before the bloom (`SpriteStage::Rest`, then the bloom, in
    /// `Gen3State::draw`). Call it after every other target is added.
    pub fn add_flare_stage(&self, desc: &mut FrameDesc) {
        let target = desc.targets.len() as u32;
        desc.targets.push(result_target());
        self.feed.target.store(target, Ordering::Relaxed);
        let at = desc
            .stages
            .iter()
            .position(|stage| stage.name == "camo bloom source" || crate::render::views::object_view::features::is_bloom_stage(stage.name) || stage.name == "composite")
            .unwrap_or(desc.stages.len());
        desc.stages.insert(at, flare_stage());
    }

    /// The resolve, encoded right before the flares' stage of `desc` (a
    /// frame [`Self::add_flare_stage`] placed them in), with this bake's
    /// patches; none without the stage or a patch.
    pub fn frame_pass(&self, desc: &FrameDesc) -> Option<(usize, Arc<dyn FramePass>)> {
        let stage = desc.stages.iter().position(|stage| stage.name == FLARE_STAGE)?;
        let target = desc.target_named("flare occlusion")?;
        let patches = self.patches();
        if patches.is_empty() {
            return None;
        }
        let mut held = self.pass.lock().unwrap_or_else(PoisonError::into_inner);
        let pass = match &*held {
            Some((known, pass)) if *known == target => Arc::clone(pass),
            _ => {
                let pass = Arc::new(FlareResolvePass::new(target, TargetRef::Depth));
                *held = Some((target, Arc::clone(&pass)));
                pass
            }
        };
        pass.set_patches(patches);
        Some((stage, pass as Arc<dyn FramePass>))
    }
}

/// `draw_flares` for flare `index` (module doc): none when it draws nothing
/// this frame; `count` takes its patch into the resolve and hands back its
/// index (none past the resolve's room).
#[allow(clippy::too_many_arguments)]
fn flare_draw(
    frame: &ModelGpuFrame,
    index: usize,
    at: &Gen3FlareAt,
    view: &ViewFrame,
    bones: Option<&[[f32; 4]]>,
    pixels: &dyn Fn([f32; 3], [f32; 2]) -> f32,
    onsets: &mut EffectOnsets,
    count: impl FnOnce(&FlareSprite) -> Option<u32>,
) -> Option<FlareDraw> {
    if !frame.shown.is(GEN3_FLARES, index) {
        return None;
    }
    let values = frame.function_values_of_object(at.object);
    let onset = onsets.of(at.object, at.scale_name(), values, frame.time);
    let event_time = at.event_time(frame.time, onset);
    // A light's own flare goes out with its light.
    let colors = frame.change_colors_of_object(at.object);
    let light = match at.light().map(|light| light.state(values, &colors, frame.time, onset)) {
        Some(None) => return None,
        state => state.flatten(),
    };
    let flare_at = Gen3FlareFrame { light, values, bones, view, time: event_time };
    match at.occlusion_patch(flare_at, pixels) {
        None => {
            let sprite = at.sprite(flare_at, 1.0, 0)?;
            Some(FlareDraw { reference: FlareSpriteParts::of(&sprite), share: FlareShare::Untested, cut: 0.0, table: Vec::new() })
        }
        Some(patch) => {
            let (reference, cut, table) = flare_table(|share| at.sprite(flare_at, share, 0))?;
            let share = FlareShare::Counted(count(&patch)?);
            Some(FlareDraw { reference, share, cut, table })
        }
    }
}

/// The flares' stage: their entry into the accumulation, the depth attached
/// read only (no test: their state compares always).
pub fn flare_stage() -> StageDesc {
    StageDesc {
        name: FLARE_STAGE,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::Transparent },
        entry: HALO3_OBJECT_FLARES,
        order: DrawOrder::StateSorted,
        depth_read_only: true,
        ..StageDesc::default()
    }
}

#[cfg(test)]
mod tests_object_flares {
    use super::*;

    fn sprite(alpha: f32, radius: f32) -> FlareSprite {
        FlareSprite { center: [0.0, 10.0, 0.0], extent: [radius * 2.0, radius], rotation: 0.3, color: [1.0, 0.5, 0.25], alpha, image: 0, highlight: None, tint: Some([0.5, 2.0]), depth_tested: false }
    }

    /// Halo 3's shape (module doc): nothing at or under a minimum, the
    /// fraction a smooth curve, the alpha by it and the radius by
    /// `(1 + f) / 2 · f`.
    fn halo3_like(share: f32) -> Option<FlareSprite> {
        if share <= 0.05 {
            return None;
        }
        let fraction = share * share * (3.0 - 2.0 * share);
        Some(sprite(0.8 * fraction, ((1.0 + fraction) * 0.5).clamp(0.0, 1.0) * fraction))
    }

    /// The table finds the cut and reads back the sprite between its steps
    /// within a byte of its alpha and a thousandth of its radius; at and
    /// under the cut nothing. The control: a linear read of the share (the
    /// shared quads' trick) misses Halo 3's sprite by far more.
    #[test]
    fn the_table_follows_a_sprite_not_linear_in_its_share() {
        let (reference, cut, table) = flare_table(halo3_like).expect("draws at 1");
        assert!((cut - 0.05).abs() < 1e-5, "{cut}");
        assert_eq!(table.len(), TABLE_STEPS + 1);
        assert_eq!(reference.alpha, 0.8);
        assert_eq!(table_at(cut, &table, cut), None, "at the cut");
        assert_eq!(table_at(cut, &table, 0.01), None);
        assert!(table_at(cut, &table, 0.0501).is_some(), "just past it");
        let mut linear_miss = 0.0f32;
        for k in 1..200 {
            let share = 0.051 + 0.949 * k as f32 / 200.0;
            let want = halo3_like(share).unwrap();
            let [alpha, ratio] = table_at(cut, &table, share).unwrap();
            assert!((alpha - want.alpha).abs() < 0.5 / 255.0, "{share}: {alpha} against {}", want.alpha);
            assert!((ratio - want.extent[1] / reference.extent[1]).abs() < 1e-3, "{share}");
            linear_miss = linear_miss.max((reference.alpha * share - want.alpha).abs());
        }
        assert!(linear_miss > 10.0 / 255.0, "the control: {linear_miss}");
    }

    /// A flare whose reference does not draw has no table.
    #[test]
    fn a_flare_dark_at_one_has_no_table() {
        assert!(flare_table(|_| None).is_none());
    }

    /// The records carry the corner, the patch, the table's place, the
    /// reference colour and alpha, the centre and cut, the tint and the
    /// fixed share; an untested flare names no patch.
    #[test]
    fn records_carry_the_draw() {
        let view = ViewFrame { eye: [0.0; 3], forward: [0.0, 1.0, 0.0], right: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0] };
        let draw = FlareDraw { reference: FlareSpriteParts::of(&sprite(0.8, 1.0)), share: FlareShare::Counted(3), cut: 0.05, table: vec![[0.0; 2]; TABLE_STEPS + 1] };
        let mut out = Vec::new();
        flare_records(&draw, &view, 0, Some(Some(0.5)), &mut out);
        assert_eq!(out.len(), 6 * FLARE_RECORD_FLOATS);
        assert_eq!(out[3], 3.0);
        assert_eq!(out[7], TABLE_STEPS as f32);
        assert_eq!(&out[8..12], &[1.0, 0.5, 0.25, 0.8]);
        assert_eq!(&out[12..16], &[0.0, 10.0, 0.0, 0.05]);
        assert_eq!(&out[16..20], &[0.5, 2.0, 0.5, 1.0]);
        let untested = FlareDraw { share: FlareShare::Untested, table: Vec::new(), ..draw };
        let mut plain = Vec::new();
        flare_records(&untested, &view, 0, None, &mut plain);
        assert_eq!((plain[3], plain[7], plain[19]), (-1.0, 0.0, 0.0));
    }

    /// The program validates; the stage adds into the accumulation.
    #[test]
    fn the_program_validates() {
        let source = flare_wgsl();
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("the flare WGSL validates");
        let stage = flare_stage();
        assert_eq!((stage.entry, stage.targets.color.clone()), (HALO3_OBJECT_FLARES, vec![TargetRef::Hdr]));
        assert!(stage.depth_read_only);
    }
}

/// The flare gate: the Warthog (its running headlights) and the Sentinel
/// constructor (its eye light's flare), each flare's scale forced on. The
/// share is FL-CORE's CPU count (`count_patch`) of the depth the object
/// frame drew, fixed into the draw; the GPU resolve has FL-CORE's own GPU
/// test, and the host runs it ([`Halo3ObjectFlares::frame_pass`]).
///
/// The constructor is looked at from in front (yaw −1). Its `eyelight`
/// flare (`fx\eyelight\eyelight`) has a falloff angle of 60° and a cutoff
/// of 120° about its marker's forward, which is the body's +x (the marker
/// turns 15° about y, undoing `root_body`'s rest turn). The shots' usual
/// yaw (0.6, pitch 0.25) puts the eye at (−0.55, −0.80, 0.25) of the
/// way out, 123° off that forward: past the cutoff, so
/// `lens_flare_evaluate_parameters`' cone (Ares `render_lens_flares.cpp`
/// 831-866; `Gen3FlareAt::parameters` here and in the GL) leaves it no
/// brightness, and neither picture drew it (switch failures 5: the off
/// control matched 100%). From yaw −1 the eye is 35° off (51° turned by
/// the control's 0.3), inside the falloff.
#[cfg(all(test, target_os = "macos"))]
mod gate {
    use crate::gpu_particle::light_volume_gpu::sprite_gate::Attached;
    use crate::gpu_particle::light_volume_gpu::sprite_gate::SpriteCase;
    use crate::gpu_particle::light_volume_gpu::sprite_gate::run_sprite_cases;
    use super::*;
    use crate::harness::object_shot::SHOT_SIZE;
    use crate::rasterizer::rasterizer_occlusion_queries::count_patch;
    use crate::rasterizer::rasterizer_readback::read_back_depth;
    use crate::rasterizer::rasterizer::Gpu;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use blam_tags::game::GameId;

    fn flare_scales(frame: &ModelGpuFrame) -> Vec<String> {
        frame.preview.gen3.flares.iter().flat_map(|at| at.scale_names().map(str::to_owned)).filter(|name| !name.is_empty()).collect()
    }

    fn attach(built: &mut crate::render::views::object_view::Halo3ObjectScene, frame: &ModelGpuFrame) -> Result<Attached, String> {
        let flares = Arc::new(Halo3ObjectFlares::attach(frame, &mut built.scene).ok_or_else(|| "the object has no flares".to_owned())?);
        let mut notes = flares.notes.clone();
        notes.push(format!("{} flares", frame.preview.gen3.flares.len()));
        let (baked, staged, counted, fixed) = (Arc::clone(&flares), Arc::clone(&flares), Arc::clone(&flares), Arc::clone(&flares));
        Ok(Attached {
            instances: flares.visible(),
            bake: Box::new(move |frame: &ModelGpuFrame| baked.bake(frame, SHOT_SIZE)),
            stages: Box::new(move |desc: &mut FrameDesc| staged.add_flare_stage(desc)),
            off_stages: None,
            drawn: Box::new(move || counted.counts().0),
            between: Some(Box::new(move |gpu: &Gpu, targets: &SceneTargets, view: &View| {
                let depth = read_back_depth(gpu, &targets.depth);
                let size = targets.size;
                let at = |texel: [i32; 2]| depth.get(texel[1] as usize * size[0] as usize + texel[0] as usize).copied().unwrap_or(0.0);
                let shares = fixed.patches().iter().map(|patch| count_patch(at, size, patch, view.depth).and_then(|counts| counts.share())).collect();
                fixed.fix_shares(shares);
            })),
            notes,
        })
    }

    #[test]
    fn halo3_object_flares_match_the_gl_preview() {
        run_sprite_cases(
            "halo3_object_flares_match_the_gl_preview",
            GameId::Halo3,
            &[
                SpriteCase { model: "objects\\vehicles\\warthog\\warthog", kind: "vehicle", keep: &["gen3.flares"], force: flare_scales, time: 0.0, yaw: 0.6, aim: None },
                SpriteCase {
                    model: "objects\\levels\\multi\\s3d_edge\\sentinel_edge\\sentinel_constructor_edge",
                    kind: "creature",
                    keep: &["gen3.flares"],
                    force: flare_scales,
                    time: 0.0,
                    // In front, inside its flare's cone (the gate's doc).
                    yaw: -1.0,
                    aim: None,
                },
            ],
            &attach,
        );
    }
}

// ---- merged from the other branch (add/add) ----

use blam_sim::render::render_view::DepthConvention;

/// Taps a side the gen3 games and Halo 2 take (Halo 3's resolve, proven in
/// 3-wgpu-proof §3a).
pub const TAPS: u32 = 16;

/// An occlusion area on screen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OcclusionPatch {
    /// Its centre, pixels from the target's top-left corner (row = (ndc y +
    /// 1) / 2 × height: the renderer's shaders turn y at the end).
    pub center: [f32; 2],
    /// Half its width and height, pixels.
    pub half: [f32; 2],
    /// Its depth as the depth buffer holds it.
    pub depth: f32,
}

/// What the taps of one area found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(test, feature = "test-support"))]
pub struct FlareTaps {
    /// Taps on screen the scene does not hide.
    pub passed: u32,
    /// Taps on screen.
    pub on_screen: u32,
    /// Every tap (N × N).
    pub total: u32,
}

#[cfg(any(test, feature = "test-support"))]
impl FlareTaps {
    /// The games' share: passed over the whole area, off-screen taps
    /// hidden (module doc).
    #[cfg(any(test, feature = "test-support"))]
    pub fn visible(&self) -> f32 {
        if self.total == 0 { 0.0 } else { self.passed as f32 / self.total as f32 }
    }

    /// The share of the taps on screen, none when no tap is (Halo CE's
    /// layer).
    #[cfg(any(test, feature = "test-support"))]
    pub fn visible_on_screen(&self) -> Option<f32> {
        (self.on_screen > 0).then(|| self.passed as f32 / self.on_screen as f32)
    }
}

/// Where world point `p` lands in `view`'s target: pixels from the top-left
/// and buffer depth, none behind the eye. Depth is `z / w` (direct) or
/// `(z / w + 1) / 2` (the GL form).
pub fn project(view: &View, p: [f32; 3]) -> Option<([f32; 2], f32)> {
    let c = view.clip(p);
    if c[3] <= 1e-6 {
        return None;
    }
    let ndc = [c[0] / c[3], c[1] / c[3], c[2] / c[3]];
    let depth = match view.depth {
        DepthConvention::Direct => ndc[2],
        DepthConvention::GlFixup => (ndc[2] + 1.0) * 0.5,
    };
    let [w, h] = view.size.map(|s| s as f32);
    Some(([(ndc[0] + 1.0) * 0.5 * w, (ndc[1] + 1.0) * 0.5 * h], depth))
}

/// The screen rectangle of a camera-facing square of half side `radius`
/// (world units) centred at `center`: half extents `radius · P₀₀ / w` and
/// `radius · P₁₁ / w` of the half screen (`sub_937170`'s `a4`), none behind
/// the eye or with no extent.
pub fn camera_facing_patch(view: &View, center: [f32; 3], radius: f32) -> Option<OcclusionPatch> {
    if radius <= 0.0 {
        return None;
    }
    let (pixel, depth) = project(view, center)?;
    let [width, height] = view.size.map(|s| s as f32);
    // `P₀₀ / w` and `P₁₁ / w` of a standard projection, measured through the
    // view's own matrix (`shader::unit_spans`) over the distance along the
    // view, which holds for the object view too (its `P₁₁` is 0 centred,
    // and its w is not the distance).
    let frame = blam_sim::render::render_view::view_frame_of(view);
    let distance: f32 = (0..3).map(|k| (center[k] - frame.eye[k]) * frame.forward[k]).sum();
    if distance <= f32::EPSILON {
        return None;
    }
    let [across, up] = crate::effects::particle_emitter::unit_spans(view);
    let half = [radius * across / distance * width * 0.5, radius * up / distance * height * 0.5];
    Some(OcclusionPatch { center: pixel, half, depth })
}

/// Tap `(x, y)`'s texel over `patch` (`n` a side): the WGSL's rule.
#[cfg(any(test, feature = "test-support"))]
fn tap_texel(patch: &OcclusionPatch, x: u32, y: u32, n: u32) -> [i32; 2] {
    std::array::from_fn(|k| {
        let i = if k == 0 { x } else { y };
        let t = (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        (patch.center[k] + t * patch.half[k]).floor() as i32
    })
}

/// [`flare_taps_wgsl`] on the CPU: `depth_at` reads the buffer at a texel of
/// a `size` target.
#[cfg(any(test, feature = "test-support"))]
pub fn flare_taps(depth_at: impl Fn([i32; 2]) -> f32, size: [u32; 2], patch: &OcclusionPatch, n: u32) -> FlareTaps {
    let mut taps = FlareTaps { passed: 0, on_screen: 0, total: n * n };
    for y in 0..n {
        for x in 0..n {
            let texel = tap_texel(patch, x, y, n);
            if texel[0] >= 0 && texel[1] >= 0 && texel[0] < size[0] as i32 && texel[1] < size[1] as i32 {
                taps.on_screen += 1;
                if patch.depth >= depth_at(texel) {
                    taps.passed += 1;
                }
            }
        }
    }
    taps
}

/// The tap loop as WGSL, reading the module-scope texture `depth` (a
/// `texture_depth_2d` when `depth_texture`, else a `texture_2d<f32>` whose
/// red channel is the depth): `flare_occlusion_taps(center, half,
/// patch_depth, n)` returns (passed, on screen, total) as floats, the
/// arguments as in [`OcclusionPatch`]. Callable from any stage.
pub fn flare_taps_wgsl(depth: &str, depth_texture: bool) -> String {
    let channel = if depth_texture { "" } else { ".r" };
    format!(
        r"
// Lens flare occlusion taps (effects::flare_occlusion): n x n taps over the
// area's rectangle; an off-screen tap is not on screen and does not pass;
// reversed depth: a tap passes when the area is at least as near as the scene.
fn flare_occlusion_taps(center: vec2<f32>, half: vec2<f32>, patch_depth: f32, n: u32) -> vec3<f32> {{
    let dims = vec2<i32>(textureDimensions({depth}));
    var passed = 0u;
    var on_screen = 0u;
    for (var y = 0u; y < n; y++) {{
        for (var x = 0u; x < n; x++) {{
            let t = (vec2<f32>(f32(x), f32(y)) + 0.5) / f32(n) * 2.0 - 1.0;
            let texel = vec2<i32>(floor(center + t * half));
            if (all(texel >= vec2<i32>(0)) && all(texel < dims)) {{
                on_screen++;
                if (patch_depth >= textureLoad({depth}, texel, 0){channel}) {{
                    passed++;
                }}
            }}
        }}
    }}
    return vec3<f32>(f32(passed), f32(on_screen), f32(n * n));
}}

// The games' share (passed over the whole area); 0 for no taps.
fn flare_occlusion_visible(taps: vec3<f32>) -> f32 {{
    if (taps.z <= 0.0) {{
        return 0.0;
    }}
    return taps.x / taps.z;
}}
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall(texel: [i32; 2]) -> f32 {
        // A wall at depth 0.5 over the left half of a 256² target; open
        // (cleared, depth 0) on the right.
        if texel[0] < 128 { 0.5 } else { 0.0 }
    }

    fn patch(x: f32, y: f32, depth: f32) -> OcclusionPatch {
        OcclusionPatch { center: [x, y], half: [8.0, 8.0], depth }
    }

    /// Behind the wall nothing passes; clear of it all; across its edge half;
    /// in front of it all. Half off the screen the games' share counts the
    /// off-screen half hidden (14 of 16 columns on screen: 0.875), where the
    /// on-screen share (CE's) says 1: the control that the two rules differ.
    #[test]
    fn taps_measure_the_visible_share_of_the_whole_area() {
        let size = [256, 256];
        let at = |p: OcclusionPatch| flare_taps(wall, size, &p, TAPS);
        assert_eq!(at(patch(64.0, 128.0, 0.25)).visible(), 0.0, "behind the wall");
        assert_eq!(at(patch(192.0, 128.0, 0.25)).visible(), 1.0, "clear of it");
        assert_eq!(at(patch(128.0, 128.0, 0.25)).visible(), 0.5, "across its edge");
        assert_eq!(at(patch(64.0, 128.0, 0.75)).visible(), 1.0, "in front of it");
        let edge = at(patch(250.0, 128.0, 0.25));
        assert_eq!((edge.on_screen, edge.total), (224, 256));
        assert!((edge.visible() - 0.875).abs() < 1e-6, "{edge:?}");
        assert_eq!(edge.visible_on_screen(), Some(1.0));
        let gone = at(patch(-100.0, 128.0, 0.25));
        assert_eq!((gone.visible(), gone.visible_on_screen()), (0.0, None), "wholly off screen");
    }

    /// A camera-facing square straight ahead lands at the centre with the
    /// projection's extent; behind the eye or of no radius there is none.
    #[test]
    fn a_square_ahead_projects_to_the_centre() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_tags::math::RealPoint3d;
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let view = camera.view([200, 100]);
        let p = camera_facing_patch(&view, [10.0, 0.0, 0.0], 1.0).expect("ahead");
        assert!((p.center[0] - 100.0).abs() < 1e-3 && (p.center[1] - 50.0).abs() < 1e-3, "{p:?}");
        // fov 90° vertical: P11 = 1, so 1 unit at 10 is 1/10 of the half height.
        assert!((p.half[1] - 5.0).abs() < 1e-3, "{p:?}");
        let near = camera_facing_patch(&view, [5.0, 0.0, 0.0], 1.0).unwrap();
        assert!((near.half[1] - 2.0 * p.half[1]).abs() < 1e-3 && near.depth > p.depth, "nearer: larger, and deeper in the reversed buffer");
        assert!(camera_facing_patch(&view, [-10.0, 0.0, 0.0], 1.0).is_none());
        assert!(camera_facing_patch(&view, [10.0, 0.0, 0.0], 0.0).is_none());
    }

    /// Under the object view (`View::of_orbit`, whose depth sits in
    /// eye y) the patch spans what the sphere's edge projects to: one radius
    /// up from the centre, along the camera's up, lands `half[1]` pixels
    /// away. The control: the standard reading `P₁₁ / w` gives nothing for a
    /// centred object view.
    #[test]
    fn the_patch_holds_for_the_object_view() {
        use blam_sim::camera::orbiting_camera::OrbitProjection;
        const SIZE: [u32; 2] = [800, 600];
        let camera = ModelGpuCamera {
            center: [1.0, -2.0, 0.5],
            scale: 1.0,
            yaw: 0.6,
            pitch: 0.25,
            clip_scale: [2.0 * 300.0 / SIZE[0] as f32, 2.0 * 300.0 / SIZE[1] as f32],
            clip_offset: [0.0, 0.0],
            depth_scale: 0.02,
            depth_map: [0.9, -0.1],
            perspective: 0.08,
        };
        let view = View::of_orbit(&camera, SIZE);
        let frame = blam_sim::render::render_view::view_frame_of(&view);
        let center = camera.center;
        let radius = 0.05;
        let p = camera_facing_patch(&view, center, radius).expect("in view");
        let edge: [f32; 3] = std::array::from_fn(|k| center[k] + frame.up[k] * radius);
        let (low, high) = (view.clip(center), view.clip(edge));
        let pixels = (high[1] / high[3] - low[1] / low[3]).abs() * SIZE[1] as f32 * 0.5;
        assert!(pixels > 1.0, "the edge moves on screen: {pixels}");
        assert!((p.half[1] - pixels).abs() < 0.02 * pixels, "the patch's {} px, the edge's {pixels}", p.half[1]);
        let standard = radius * view.projection[1][1].abs() / low[3] * SIZE[1] as f32 * 0.5;
        assert!((standard - pixels).abs() > 0.5 * pixels, "the old reading {standard} must miss the edge's {pixels}");
    }

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    }

    const PROBE_WGSL: &str = r"
struct Params { count: vec4<u32>, patches: array<vec4<f32>, 16> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scene_depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let index = u32(at.x);
    if (index >= params.count.x) { return vec4<f32>(0.0); }
    let rect = params.patches[index * 2u];
    let depth = params.patches[index * 2u + 1u].x;
    let taps = flare_occlusion_taps(rect.xy, rect.zw, depth, params.count.y);
    return vec4<f32>(flare_occlusion_visible(taps), taps.y / taps.z, taps.x, 1.0);
}
";

    fn probe_source() -> String {
        format!("{PROBE_WGSL}{}", flare_taps_wgsl("scene_depth", true))
    }

    /// The function validates over both texture kinds.
    #[test]
    fn the_tap_function_validates() {
        validate(&probe_source());
        let float = format!(
            "@group(0) @binding(0) var zbuffer: texture_2d<f32>;\n{}\n@fragment fn fs() -> @location(0) vec4<f32> {{ return vec4<f32>(flare_occlusion_visible(flare_occlusion_taps(vec2<f32>(4.0), vec2<f32>(2.0), 0.5, 8u))); }}\n",
            flare_taps_wgsl("zbuffer", false)
        );
        validate(&float);
    }

    const OCCLUDER_WGSL: &str = r"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);
}
";

    /// GPU gate: a wall at depth 0.5 over the left half of a 256² depth
    /// buffer. An area behind it reads 0 (the flare draws nothing); the same
    /// area moved clear of it reads 1 (it draws: the control that must
    /// disagree); across the edge 0.5; in front of the wall 1; half off the
    /// screen 0.875 by the games' rule. Each matches the CPU twin.
    #[test]
    fn a_wall_hides_the_area_and_the_open_screen_does_not() {
        use std::borrow::Cow;
        let Some(gpu) = crate::harness::device::gpu_for("a_wall_hides_the_area_and_the_open_screen_does_not") else { return };
        let device = &gpu.device;
        let size = 256u32;
        let format = wgpu::TextureFormat::Depth32Float;
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flare occlusion test depth"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let occluder_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("occluder"), source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(OCCLUDER_WGSL)) });
        let occluder = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("occluder"),
            layout: None,
            vertex: wgpu::VertexState { module: &occluder_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let probe_source = probe_source();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flare taps probe"), source: wgpu::ShaderSource::Wgsl(Cow::Owned(probe_source)) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flare taps probe"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("flare taps probe"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let out_format = wgpu::TextureFormat::Rgba32Float;
        let probe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("flare taps probe"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: out_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let patches = [patch(64.0, 128.0, 0.25), patch(192.0, 128.0, 0.25), patch(128.0, 128.0, 0.25), patch(64.0, 128.0, 0.75), patch(250.0, 128.0, 0.25)];
        let mut words = vec![0u32; 4 + 16 * 4];
        words[0] = patches.len() as u32;
        words[1] = TAPS;
        for (i, p) in patches.iter().enumerate() {
            let at = 4 + i * 8;
            for (k, v) in [p.center[0], p.center[1], p.half[0], p.half[1], p.depth].into_iter().enumerate() {
                words[at + k] = v.to_bits();
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flare taps probe"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&params, 0, &bytes);
        let out = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flare taps out"),
            size: wgpu::Extent3d { width: 8, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: out_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flare taps probe"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth_view) },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare taps test") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occluder"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&occluder);
            pass.set_scissor_rect(0, 0, size / 2, size);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("flare taps probe"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&probe);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let read = crate::rasterizer::rasterizer_readback::read_back(gpu, &out, wgpu::TextureAspect::All, 0, 0);
        let texel = |i: usize| -> [f32; 4] { std::array::from_fn(|k| f32::from_le_bytes(read[(i * 4 + k) * 4..(i * 4 + k) * 4 + 4].try_into().unwrap())) };
        let visible: Vec<f32> = (0..patches.len()).map(|i| texel(i)[0]).collect();
        println!("flare occlusion gate: visible {visible:?}, edge on-screen share {}", texel(4)[1]);
        assert_eq!(visible[0], 0.0, "behind the wall: the flare draws nothing");
        assert_eq!(visible[1], 1.0, "clear of the wall: the flare draws (the control)");
        assert_eq!(visible[2], 0.5, "across the wall's edge");
        assert_eq!(visible[3], 1.0, "in front of the wall");
        assert!((visible[4] - 0.875).abs() < 1e-6, "half off the screen counts its off-screen part hidden: {}", visible[4]);
        assert!((texel(4)[1] - 0.875).abs() < 1e-6);
        for (i, p) in patches.iter().enumerate() {
            assert_eq!(visible[i], flare_taps(wall, [size, size], p, TAPS).visible(), "patch {i}: the GPU and its CPU twin agree");
        }
    }
}
