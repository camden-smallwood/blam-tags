//! Halo 3's lights drawn: the expensive lights' GPU pass (their volumes,
//! the apply shader and the stages the lighting rig adds). Which lights a
//! level has is the engine's `objects::lights`, which a view draws
//! `render::render_lights`. Owned by B-7.

use blam_sim::objects::lights::Halo3Lights;
use blam_sim::render::camera_fx_settings::DARK_COLOR_MULTIPLIER;

// ---------------------------------------------------------------------------
// GPU: expensive lights (round 2)
//
// Per drawing expensive light (`allow shadows and gels`, a frustum), as
// `c_lights_view::render` orders it: if it casts, its shadow map from its
// shadow camera (every caster mirror whose sphere meets the light's
// frustum, objects and structure alike; G `0x18039EC5C`'s camera, 512²),
// then its light added into both lit targets, the dark one's share divided
// by `DARK_COLOR_MULTIPLIER` (`default_dynamic_light_ps` ends in
// `convert_to_render_target`; Halo 3 Sapien 0x14083F110 passes surfaces 15
// and 16 on, ODST Sapien 0x1408C7390 the same). The engine re-draws the
// lit geometry with each material's `dynamic_light` entry; here a volume
// round the light (its bounding sphere's cube, back faces) lights each
// pixel from the frame's own targets instead: world position from the
// depth, albedo and normal from the albedo pass's targets (`normal × 2 −
// 1`, as `shadow_apply.hlsl` reads the normal buffer), the light's
// `s_simple_light` rows (`simple_lights_fx`'s falloff) and its shadow map
// (bias 0.0008, one tap). `[inferred]`: no specular and no gel (each
// material's own). The per-frame scale rides in the instance record's fade.

use std::sync::Arc;

use crate::render::render_lightmap_shadows::DRAW_HEADER_WGSL;
use crate::render::render_lightmap_shadows::Halo3LightingRig;
use crate::render::render_lightmap_shadows::RECORDS_WGSL;
use crate::render::render_lightmap_shadows::RigFrame;
use crate::render::render_lightmap_shadows::RigTargets;
use crate::render::render_lightmap_shadows::WORLD_AT_WGSL;
use crate::render::render_lightmap_shadows::block;
use crate::render::render_lightmap_shadows::invert4;
use crate::render::render_lightmap_shadows::mat4_floats;
use crate::render::render_lightmap_shadows::volume_mesh;
use crate::render::render_lightmap_shadows::wgsl_stage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::views::render_player_view::Halo3Layer;
use crate::render::views::render_player_view::Halo3Slot;

/// Expensive lights' volumes, drawn only by light-apply stages.
pub const LIGHT_VOLUME: DrawableTags = DrawableTags::LIGHT_VOLUME;
/// The volume pass that adds a light.
pub const LIGHT_APPLY: EntryName = EntryName("halo3_light_apply");
/// The light pass's shadow comparison bias (`render_lights`' z mode 4:
/// bias 0.0008).
pub const LIGHT_SHADOW_BIAS: f32 = 0.0008;

/// The light pass's source.
pub fn light_apply_source() -> String {
    format!(
        r"struct Draw {{
{DRAW_HEADER_WGSL}    inverse_view_proj: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    rows: array<vec4<f32>, 5>,
    // x: casts a shadow; y: albedo bound; z: normal bound; w: map side.
    settings: vec4<f32>,
}};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var zbuffer: texture_2d<f32>;
@group(1) @binding(2) var shadow_map: texture_2d<f32>;
@group(1) @binding(4) var albedo_buffer: texture_2d<f32>;
@group(1) @binding(6) var normal_buffer: texture_2d<f32>;
{RECORDS_WGSL}
{WORLD_AT_WGSL}
struct VsOut {{
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) scale: f32,
}};

@vertex
fn vs_light(@location(0) position: vec3<f32>, @builtin(instance_index) i: u32) -> VsOut {{
    let r = records[i];
    var out: VsOut;
    out.clip = to_clip(draw.view_proj * vec4<f32>(place(r, position), 1.0));
    out.scale = r.fade.x;
    return out;
}}

// `accum_pixel` (`render_target.fx`): the main lit target's light and the
// dark target's.
struct FsOut {{
    @location(0) color: vec4<f32>,
    @location(1) dark_color: vec4<f32>,
}};

@fragment
fn fs_light(i: VsOut) -> FsOut {{
    let pix = vec2<i32>(i.clip.xy);
    let d = textureLoad(zbuffer, pix, 0).r;
    if (d <= 0.0) {{
        discard;
    }}
    let w = world_at(i.clip.xy, d);
    let toward = draw.rows[0].xyz - w;
    let d2 = dot(toward, toward);
    if (d2 >= draw.rows[4].x) {{
        discard;
    }}
    let l = normalize(toward);
    let fx = max(1e-4, (1.0 / (draw.rows[0].w + d2)) * draw.rows[3].x + draw.rows[3].z);
    let fy = max(1e-4, dot(l, draw.rows[1].xyz) * draw.rows[3].y + draw.rows[3].w);
    let falloff = clamp(fx, 0.0, 1.0) * clamp(pow(fy, draw.rows[2].w) + draw.rows[1].w, 0.0, 1.0);
    var n = l;
    if (draw.settings.z > 0.5) {{
        n = normalize(textureLoad(normal_buffer, pix, 0).xyz * 2.0 - 1.0);
    }}
    var shadow = 1.0;
    if (draw.settings.x > 0.5) {{
        let s = draw.shadow_view_proj * vec4<f32>(w, 1.0);
        if (s.w <= 0.0) {{
            discard;
        }}
        let q = s.xyz / s.w;
        if (any(abs(q.xy) > vec2<f32>(1.0)) || q.z < 0.0 || q.z > 1.0) {{
            discard;
        }}
        let side = draw.settings.w;
        let t = clamp(floor((q.xy + 1.0) * 0.5 * side), vec2<f32>(0.0), vec2<f32>(side - 1.0));
        let stored = textureLoad(shadow_map, vec2<i32>(t), 0).r;
        shadow = select(0.0, 1.0, stored <= q.z + {bias});
    }}
    var albedo = vec3<f32>(1.0);
    if (draw.settings.y > 0.5) {{
        albedo = textureLoad(albedo_buffer, pix, 0).rgb;
    }}
    let rgb = draw.rows[2].rgb * i.scale * falloff * max(dot(n, l), 0.0) * shadow * albedo * draw.eye.w;
    return FsOut(vec4<f32>(rgb, 0.0), vec4<f32>(rgb / {dark:?}, 0.0));
}}
",
        bias = LIGHT_SHADOW_BIAS,
        dark = DARK_COLOR_MULTIPLIER,
    )
}

/// Back faces, no depth, added into both lit targets.
pub fn light_apply_state() -> PassState {
    PassState { depth_write: false, cull: CullKey::FRONT, ..PassState::blended(BlendKey::additive()) }
}

/// One expensive light's pass: its rows at rest (scale 1) and its shadow
/// camera's matrix.
pub struct LightApplyMaterial {
    rows: [[f32; 4]; 5],
    shadow_view_proj: blam_sim::render::render_view::Mat4,
    shadow_casting: bool,
    targets: RigTargets,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl MaterialPasses for LightApplyMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == LIGHT_APPLY).then(|| PassRef {
            vertex: self.vertex.id(),
            fragment: Some(self.fragment.id()),
            layout: crate::rasterizer::rasterizer_vertex_definitions::position_layout().id(),
            interface: None,
            state: light_apply_state(),
        })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|s| s.id() == id).cloned()
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let _ = entry;
        let point = SamplerState::point_clamp();
        let t = &self.targets;
        vec![
            MaterialTexture::frame(t.depth, point),
            MaterialTexture::frame(t.light_shadow(), point),
            MaterialTexture::frame(t.albedo.unwrap_or(t.depth), point),
            MaterialTexture::frame(t.normal.unwrap_or(t.depth), point),
        ]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        let inverse = invert4(&draw.view.view_projection()).unwrap_or(blam_sim::render::render_view::MAT4_IDENTITY);
        let mut values: Vec<f32> = mat4_floats(&inverse).chain(mat4_floats(&self.shadow_view_proj)).collect();
        values.extend(self.rows.iter().flatten());
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        values.extend([flag(self.shadow_casting), flag(self.targets.albedo.is_some()), flag(self.targets.normal.is_some()), blam_sim::render::render_lightmap_shadows::SHADOW_RESOLUTION as f32]);
        block(&values)
    }
}

/// A unit cube (−1..1), outward faces.
pub fn cube_mesh(material: MaterialId) -> crate::render::render_mesh::MeshDesc {
    let positions: Vec<[f32; 3]> = (0..8).map(|i| [if i & 1 != 0 { 1.0 } else { -1.0 }, if i & 2 != 0 { 1.0 } else { -1.0 }, if i & 4 != 0 { 1.0 } else { -1.0 }]).collect();
    let faces: [[u32; 4]; 6] = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
    let triangles: Vec<[u32; 3]> = faces.iter().flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]]).collect();
    volume_mesh(&positions, &triangles, material)
}

/// Light `index`'s pass and where its volume stands (its sphere); none for
/// a light that is not the drawing expensive kind.
pub fn light_volume(lights: &Halo3Lights, index: usize, targets: &RigTargets, source: &Arc<str>) -> Option<(MaterialEntry, [f32; 12])> {
    let at_rest = lights.expensive_at_rest(index, 0.0)?;
    let sphere = lights.lights[index].sphere();
    let passes = Arc::new(LightApplyMaterial {
        rows: at_rest.rows,
        shadow_view_proj: at_rest.shadow_view.view_projection(),
        shadow_casting: at_rest.shadow_casting,
        targets: targets.clone(),
        vertex: wgsl_stage("halo3 light apply", source, "vs_light"),
        fragment: wgsl_stage("halo3 light apply", source, "fs_light"),
    });
    let r = sphere.radius.max(1e-3);
    let c = sphere.center;
    Some((MaterialEntry { passes }, [r, 0.0, 0.0, 0.0, r, 0.0, 0.0, 0.0, r, c[0], c[1], c[2]]))
}

/// Add a volume per drawing expensive light from the `first`th to the rig's
/// layer.
pub fn add_light_volumes(rig: &mut Halo3LightingRig, layer: &mut Halo3Layer, lights: &Halo3Lights, first: usize) {
    let source: Arc<str> = Arc::from(light_apply_source());
    let cube = cube_mesh(MaterialId(0));
    for index in first..lights.lights.len() {
        let Some((material, transform)) = light_volume(lights, index, &rig.targets, &source) else { continue };
        layer.materials.push(material);
        let mut desc = cube.clone();
        desc.parts[0].material = MaterialId((layer.materials.len() - 1) as u32);
        layer.meshes.push(MeshEntry { desc });
        layer.instances.push(Instance {
            mesh: MeshId((layer.meshes.len() - 1) as u32),
            transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: LIGHT_VOLUME,
            pick: PickId::new(12, index as u32),
        });
        rig.light_volumes.insert(index as u32, (layer.instances.len() - 1) as u32);
    }
    rig.stats.light_volumes = rig.light_volumes.len();
}

/// This frame's expensive-light stages: per light the view draws, its
/// shadow map (if it casts) then its volume.
pub fn light_stages(rig: &Halo3LightingRig, instance_base: u32, frame: &RigFrame<'_>) -> Vec<(Halo3Slot, crate::render::render_stages::StageDesc)> {
    let mut out = Vec::new();
    let lights = frame.lights.for_view(frame.view, frame.caps);
    let hidden = frame.objects.hidden.current();
    for e in &lights.expensive {
        let Some(&volume) = rig.light_volumes.get(&e.light) else { continue };
        if e.shadow_casting {
            let planes = e.shadow_view.frustum();
            let casters: Vec<(u32, f32)> = rig.mirrors_in(&planes, &hidden).into_iter().map(|local| (instance_base + local, 1.0)).collect();
            out.push((Halo3Slot::Lights, rig.generate_stage("halo3 light shadow", rig.targets.light_shadow(), e.shadow_view, casters, blam_sim::render::render_lightmap_shadows::SHADOW_RESOLUTION)));
        }
        out.push((Halo3Slot::Lights, rig.volume_stage("halo3 light apply", (LIGHT_VOLUME, LIGHT_APPLY), frame.view, vec![(instance_base + volume, e.scale)], rig.targets.lit.clone())));
    }
    out
}

#[cfg(test)]
mod tests {
    use blam_sim::objects::lights::*;
    use blam_sim::render::render_lights::*;
    use blam_tags::math::real_math::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    /// PROJ: riverworld's tower pulses (`tower_pulse.effect`, events in
    /// parallel, parts reused) make their `tower_pulse.light` (a 0.2 s
    /// sphere) at the effect's first firing only: `event_generate_part`
    /// makes a light only while its event is not `_event_running_already`
    /// (MCC halo3.dll 0x180154288, event flags bit 2), which
    /// `effect_start_event` (0x180152D54) sets after the first start. So
    /// it is lit just after the level's clock starts (2 s before the still)
    /// and never at a later firing. Control: lit at the first firing.
    #[test]
    fn riverworld_tower_pulse_lights_once() {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::render::render_objects_static_lighting::stored_object_probe;
        use blam_sim::geometry::geometry_sampling::Sh9Light;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        use crate::render::render_objects::halo3_level_objects;
        use blam_sim::objects::object_placement::Halo3ObjectInputs;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, "levels\\multi\\riverworld\\riverworld", None, &CreationOptions::default()).expect("riverworld loads");
        let lighting: Vec<Sh9Light> = level.objects.iter().map(|o| stored_object_probe(&level, o).unwrap_or_else(Sh9Light::default_sample)).collect();
        let inputs = Halo3ObjectInputs { lighting: &lighting, cubemaps: &[] };
        let objects = halo3_level_objects(&level, &inputs, &provider);
        let lights = halo3_level_lights(&level, &[], Some(&objects), &provider);
        let towers: Vec<&Halo3Light> = lights.lights.iter().filter(|l| matches!(l.source, LightSource::Effect { .. }) && lights.tags[l.tag as usize].path.ends_with("tower_pulse")).collect();
        println!("riverworld: {} tower pulse lights", towers.len());
        assert_eq!(towers.len(), 2, "both towers' effects make their light");
        for tower in towers {
            let clock = tower.effect.as_ref().expect("an effect light runs on its effect's clock");
            assert!(clock.first_only, "a parallel effect reusing its parts lights once");
            // The level's time 0 is the still's moment, 2 s after the clock starts.
            let first = -OBJECT_FUNCTION_TIME + 0.1;
            println!("  at the first firing {:?}, at the second {:?}", lights.color(tower, first), lights.color(tower, 49.0 - OBJECT_FUNCTION_TIME + 0.1));
            assert_ne!(lights.color(tower, first), [0.0; 3], "control: lit at the first firing");
            assert_eq!(lights.color(tower, 49.0 - OBJECT_FUNCTION_TIME + 0.1), [0.0; 3], "not made again at the next firing");
        }
    }

    /// s3d_turf's `sparks_large` effect scenery makes its `hangar_light`
    /// (part 0 of its event) at its marker; the level's lights list it as an
    /// effect light there. Its effect runs in parallel and reuses its parts,
    /// so only its first pass makes the flash, before the still. The view's
    /// simple lights take it where a pass does make one (a copy that does
    /// not reuse parts). Control: the steam effect scenery's effect has no
    /// light part and adds none.
    #[test]
    fn s3d_turf_sparks_make_their_light() {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::render::render_objects_static_lighting::stored_object_probe;
        use blam_sim::geometry::geometry_sampling::Sh9Light;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        use crate::render::render_objects::halo3_level_objects;
        use blam_sim::objects::object_placement::Halo3ObjectInputs;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/multi/s3d_turf/s3d_turf.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, "levels\\multi\\s3d_turf\\s3d_turf", None, &CreationOptions::default()).expect("s3d_turf loads");
        let lighting: Vec<Sh9Light> = level.objects.iter().map(|o| stored_object_probe(&level, o).unwrap_or_else(Sh9Light::default_sample)).collect();
        let inputs = Halo3ObjectInputs { lighting: &lighting, cubemaps: &[] };
        let objects = halo3_level_objects(&level, &inputs, &provider);
        let lights = halo3_level_lights(&level, &[], Some(&objects), &provider);
        let effect_lights: Vec<&Halo3Light> = lights.lights.iter().filter(|l| matches!(l.source, LightSource::Effect { .. })).collect();
        for light in &effect_lights {
            println!("effect light {} at {:?}, colour at the still {:?}", lights.tags[light.tag as usize].path, light.position, lights.color(light, 0.0));
        }
        let sparks = [10.702675_f32, -4.1337395, 5.98931];
        let hangar = effect_lights.iter().find(|l| lights.tags[l.tag as usize].path.ends_with("hangar_light")).expect("the sparks make their hangar light");
        assert!(length(std::array::from_fn(|k| hangar.position[k] - sparks[k])) < 0.5, "at the sparks: {:?}", hangar.position);
        // The level's time 0 is the still's moment. The sparks' passes are
        // rolled from their effect's seed (0.5 to 3.5 s each, FX-AUDIT
        // `effects::rolls`): the light is on for `destroy light after`
        // (0.5 s) from each pass's start, out for the rest of it.
        let clock = hangar.effect.as_ref().expect("an effect light runs on its effect's clock");
        let destroy = lights.tags[hangar.tag as usize].destroy_after;
        // `sparks_large` runs its events in parallel and reuses its parts:
        // the flash is made at the effect's first pass only (as the object
        // is made, 2 s before the still), so the level never shows it.
        assert!(clock.first_only, "a parallel effect reusing its parts lights once");
        let next = clock.times.begins_within(clock.event, OBJECT_FUNCTION_TIME, OBJECT_FUNCTION_TIME + 10.0).expect("a later pass") - OBJECT_FUNCTION_TIME;
        println!("hangar light: the next pass after the still at {next}");
        assert_eq!(lights.color(hangar, 0.0), [0.0; 3], "out at the still");
        assert_eq!(lights.color(hangar, next + 0.1), [0.0; 3], "no new light at a later pass");
        assert!(effect_lights.iter().all(|l| lights.tags[l.tag as usize].path.ends_with("hangar_light")), "control: no other effect here makes a light");

        // The view the lit passes read: from just off the sparks the flash
        // is among `simple_lights` while it is on (a simple light: not
        // `allow shadows and gels`), lighting the ground under it; once
        // `destroy light after` is past it is not. Control: the rows with it gone light the ground
        // only as much as the rest of the pick does.
        let camera = FlyingCamera { position: RealPoint3d { x: 12.5, y: -2.0, z: 3.0 }, yaw: -2.24, pitch: -0.75, fov_y: 1.2, speed: 1.0 };
        let view = camera.view([1280, 720]);
        let has_hangar = |rows: &SimpleLightRows| (0..rows.count as usize).any(|slot| {
            let p = rows.rows[slot * 5];
            length([p[0] - hangar.position[0], p[1] - hangar.position[1], p[2] - hangar.position[2]]) < 1e-3
        });
        let ground = [10.7_f32, -4.1, 0.0];
        let lit_at = |rows: &SimpleLightRows, point: [f32; 3]| -> f32 {
            (0..rows.count as usize)
                .map(|slot| {
                    let mut five = [[0.0; 4]; 5];
                    five.copy_from_slice(&rows.rows[slot * 5..slot * 5 + 5]);
                    simple_light_radiance(&five, point, [0.0, 0.0, 1.0]).iter().sum::<f32>()
                })
                .sum()
        };
        let lit = |rows: &SimpleLightRows| lit_at(rows, ground);
        // On just after the next pass starts; out once `destroy light after`
        // is past (still within that pass).
        // The view path, through a copy whose effect did not reuse its
        // parts (a light at every pass): on just after the next pass, out
        // once `destroy light after` is past. The real one is never among
        // them (control).
        let mut every_pass = lights.clone();
        let index = every_pass.lights.iter().position(|l| l.position == hangar.position && l.effect.is_some()).expect("the flash");
        if let Some(effect) = every_pass.lights[index].effect.as_mut() {
            effect.first_only = false;
        }
        // A rolled pass may be shorter than the flash (0.5 to 3.5 s): take
        // the first from `next` that outlasts it, so "out" is still inside it.
        let mut pass = next;
        let mut passes = Vec::new();
        let long = loop {
            let following = clock.times.begins_within(clock.event, OBJECT_FUNCTION_TIME + pass + 0.01, OBJECT_FUNCTION_TIME + pass + 10.0).expect("a pass after") - OBJECT_FUNCTION_TIME;
            passes.push((pass, following));
            if following > pass + destroy + 0.1 {
                break Some(pass);
            }
            if passes.len() >= 32 {
                break None;
            }
            pass = following;
        };
        let pass = long.unwrap_or_else(|| panic!("precondition: a rolled pass outlasts the flash among {passes:?}"));
        println!("hangar light: the pass tested starts at {pass}");
        // Its colour runs on its age over `destroy light after`
        // (`light_update_state`), so the flash may ramp up from dark: take
        // the brightest of the flash's moments as "on".
        let copy = &every_pass.lights[index];
        let copy_clock = copy.effect.as_ref().expect("the copy's clock");
        #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
        let samples: Vec<(f32, Option<f32>, Option<f32>, [f32; 3])> = (1..10)
            .map(|k| pass + destroy * k as f32 / 10.0)
            .map(|t| (t, copy_clock.age(OBJECT_FUNCTION_TIME + t, destroy), copy_clock.times.since_begun(copy_clock.event, OBJECT_FUNCTION_TIME + t), every_pass.color(copy, t)))
            .collect();
        for (t, age, since, color) in &samples {
            println!("copy at {t:.3}: age {age:?}, since begun {since:?}, colour {color:?}");
        }
        let brightest = samples.iter().map(|&(t, _, _, c)| (t, c[0].max(c[1]).max(c[2]))).max_by(|a, b| a.1.total_cmp(&b.1)).expect("samples");
        assert!(brightest.1 > 0.08, "the copy's light is on (brighter than 0.08) at some moment of its flash: {samples:?}");
        let (on_at, off_at) = (brightest.0, pass + destroy + 0.05);
        let on = every_pass.for_view(&view, &LightCaps { time: on_at, ..LightCaps::default() }).simple_rows();
        let off = every_pass.for_view(&view, &LightCaps { time: off_at, ..LightCaps::default() }).simple_rows();
        let real = lights.for_view(&view, &LightCaps { time: on_at, ..LightCaps::default() }).simple_rows();
        assert!(!has_hangar(&real), "control: the game's light is not made again");
        println!("simple lights on {} (ground {:.3}), off {} (ground {:.3})", on.count, lit(&on), off.count, lit(&off));
        assert!(has_hangar(&on), "the flash is among the view's simple lights");
        assert!(!has_hangar(&off), "control: out after half a second");
        // `hangar_light` is a sharp flash (its colour 0.95 at 0.06 s, 0.03
        // at 0.11 s, then dark) reaching 15 m: the floor 6 m under the
        // ceiling crack gets a little of it (0.066 summed over the channels
        // on build 20:27), the concrete round the crack much more.
        let ceiling = [hangar.position[0], hangar.position[1], hangar.position[2] - 1.0];
        println!("lit under the crack 1 m: on {:.3}, off {:.3}", lit_at(&on, ceiling), lit_at(&off, ceiling));
        assert!(lit(&on) > lit(&off) + 0.02, "it lights the ground under the sparks");
        assert!(lit_at(&on, ceiling) > 4.0 * lit(&on), "and the concrete by the crack far more than the floor");
        assert_eq!(lit_at(&off, ceiling), 0.0, "control: nothing once it is out");
    }
    /// 040_voi's light volumes (4 in the kit census): read, aimed and typed.
    #[test]
    fn voi_light_volumes_are_placed() {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/solo/040_voi/040_voi.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, "levels\\solo\\040_voi\\040_voi", None, &CreationOptions::default()).expect("040_voi loads");
        let lights = halo3_level_lights(&level, &[], None, &provider);
        println!(
            "040_voi: {} light volumes, {} lights, {} tags, {} lightmap-only, {} warnings",
            level.scenario.light_volumes.len(),
            lights.lights.len(),
            lights.tags.len(),
            lights.lightmap_only,
            lights.warnings.len()
        );
        for w in &lights.warnings {
            println!("  warning: {w}");
        }
        assert_eq!(lights.lights.len() + lights.lightmap_only, level.scenario.light_volumes.iter().filter(|l| l.definition.is_some()).count());
        for light in &lights.lights {
            assert!((length(light.forward) - 1.0).abs() < 1e-3);
            assert!(light.geometry.radius >= 0.0);
        }
    }
}
