//! Halo 4's water: the kit's `WaterTessellationCS` splits the triangles of
//! each part for the view on the card, and the material's passes draw what it
//! wrote.
//!
//! Sapien `render_water` (0x140C420E0) clears the counts of all visible parts,
//! runs explicit shader 239 once a part, then draws them, the color first and
//! the depth after, each with an indirect draw (0x140C21290) of the vertices
//! that the shader counted. Halo 2 Anniversary's (0x140C417A0) does the same.
//!
//! One pair of buffers a part serves every view: a view's dispatch comes just
//! before its draws in the same encoder.

use std::sync::Arc;

use blam_shade::uniform_writer::UniformValue;
use blam_sim::geometry::water::{WaterPart, water_records_halo4};
use blam_sim::render::render_view::{View, invert};
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::game::GameId;
use blam_tags::math::real_math::Aabb;

use crate::main::preview_load::LoadCx;
use crate::rasterizer::Gpu;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, FrameHook, HookContext, IndirectArgs, OverrideValue};
use crate::render::render_structure::LightKind;
use crate::render_methods::gen3_entries::{H2A_WATER, H4_WATER, H4_WATER_WITH_RIPPLES};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::hook_shader::{HookCompute, HookValues};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, guarded_result};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{MaterialEntry, StorageData};

use super::render_water::{RIPPLE_RADIUS, diagonal_sin, matrix};

/// The shader's `numthreads`: a thread a triangle.
const THREADS: u32 = 64;
/// What Sapien passes at 0x140C42804.
const WAVE_TESSELLATION_LEVEL: i32 = 4;
/// The most vertices the shader makes of a triangle, 64 triangles.
const VERTICES_PER_TRIANGLE: u64 = 192;
/// `s_water_render_vertex_out`.
const VERTEX_BYTES: u64 = 64;
/// The vertices of the game's buffer a part (0x140C43980), 21845 triangles.
/// Direct3D drops what is written past it.
const MOST_VERTICES: u64 = 0xFFFF;

/// One part's buffers.
#[derive(Debug)]
pub(super) struct Tessellation {
    triangles: u32,
    /// `s_water_in_triangle` records.
    input: StorageData,
    vertices: StorageData,
    pub(super) counts: Arc<IndirectArgs>,
}

impl Tessellation {
    fn new(part: &WaterPart) -> Option<Self> {
        // One vertex more than the game's: wgpu may move an access past the end
        // to the last vertex, which then no whole triangle shares.
        let vertices = (part.triangles.len() as u64 * VERTICES_PER_TRIANGLE).min(MOST_VERTICES) + 1;
        Some(Self {
            triangles: u32::try_from(part.triangles.len()).ok()?,
            input: StorageData::new(Arc::from(water_records_halo4(part).bytes())),
            vertices: StorageData::filled_by_a_shader(vertices * VERTEX_BYTES),
            counts: Arc::default(),
        })
    }
}

#[expect(clippy::too_many_arguments, reason = "the water part shares the caller's load and material contexts and needs the surface's material inputs")]
pub(super) fn surface(
    cx: &LoadCx<'_>, build: &MaterialBuild<'_>, sink: &mut SceneSink, part: &WaterPart, shader: &SurfaceShader,
    origin: Option<MaterialOrigin>, light: LightKind, ripples: bool, mut inputs: SurfaceInputs,
) -> Option<(MeshDesc, Tessellation)> {
    let tessellation = Tessellation::new(part)?;
    inputs.storage.push(("vertexInputTriangles", tessellation.vertices.clone()));
    let shader_key = origin.as_ref().map(|origin| &origin.shader);
    let entries = match build.game {
        GameId::Halo2Amp => H2A_WATER,
        _ if ripples => H4_WATER_WITH_RIPPLES,
        _ => H4_WATER,
    };
    let passes = match guarded_result(build.tags, shader_key, || Gen3Material::new(build, shader, entries, light, PrtKind::None, inputs)) {
        Ok(passes) => passes,
        Err(error) => { cx.note(error); return None; }
    };
    let id = sink.material(MaterialEntry { passes, origin, wants_scope_camera: false });
    // The BSP's own water bounds include this vertical margin (0x1404E0DB0).
    let [[x0, y0, z0], [x1, y1, z1]] = part.bounds;
    let bounds = Aabb { min: [x0, y0, z0 - 0.15], max: [x1, y1, z1 + 0.15] };
    // The stages draw by the shader's count; the mesh only holds the place.
    let mesh = MeshDesc::new(placeholder_layout(), vec![0u8; 12], vec![0u32, 1, 2], vec![MeshPart::new(0, 3, id)], bounds);
    Some((mesh, tessellation))
}

/// Splits the triangles of the parts that a view sees.
#[derive(Debug)]
pub(super) struct Tessellate {
    shader: Arc<HookCompute>,
    view: View,
    parts: Vec<Arc<Tessellation>>,
}

impl Tessellate {
    pub(super) fn new(shader: &Arc<HookCompute>, view: &View, parts: Vec<Arc<Tessellation>>) -> Self {
        Self { shader: Arc::clone(shader), view: *view, parts }
    }

    fn run(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) -> Result<(), String> {
        let counts = self.parts.iter().map(|part| part.counts.buffer(gpu)).collect::<Result<Vec<_>, _>>().map_err(|why| why.to_string())?;
        for counts in &counts {
            encoder.clear_buffer(counts, 0, None);
        }
        let [x, y, z] = self.view.position;
        let [forward_x, forward_y, forward_z] = self.view.forward;
        // The sine and cosine of half the picture's diagonal (0x140C43440).
        let sine = diagonal_sin(&self.view);
        for (part, counts) in self.parts.iter().zip(&counts) {
            let uniforms = [
                ("k_vs_tess_camera_position", UniformValue::Vec4([x, y, z, 0.0])),
                ("k_vs_tess_camera_forward", UniformValue::Vec4([forward_x, forward_y, forward_z, 0.0])),
                ("k_vs_tess_camera_diagonal", UniformValue::Vec4([sine, (1.0 - sine * sine).max(0.0).sqrt(), 0.0, 0.0])),
                // The game's input is the whole mesh's, ours the part's.
                ("water_index_offset", UniformValue::Int(0)),
                ("num_input_triangles", UniformValue::Int(part.triangles as i32)),
                ("wave_tessellation_level", UniformValue::Int(WAVE_TESSELLATION_LEVEL)),
            ];
            let (input, vertices) = (part.input.buffer(gpu), part.vertices.buffer(gpu));
            let buffers = [("inputTriangles", &*input), ("outputVertices", &*vertices), ("outputIndirect", &**counts)];
            let values = HookValues { uniforms: &uniforms, textures: &[], buffers: &buffers };
            self.shader.dispatch(gpu, encoder, [part.triangles.div_ceil(THREADS), 1, 1], values)?;
        }
        Ok(())
    }
}

impl FrameHook for Tessellate {
    fn warm(&self, gpu: &Gpu, _: &GraphCaps) {
        self.shader.warm(gpu);
    }

    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        self.run(cx.gpu, cx.encoder)
    }
}

pub(super) fn view_values(view: &View, ripple_center: [f32; 2]) -> DrawOverrides {
    let mut out = DrawOverrides::default();
    if let Some(inverse) = invert(&view.view_projection()) {
        out.values.push((None, "k_ps_water_view_xform_inverse", OverrideValue::Matrix(matrix(inverse))));
    }
    let [x, y] = ripple_center;
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    out.values.extend([
        (None, "k_ps_water_player_view_constant", OverrideValue::Vec4([0.0, 0.0, 1.0, 1.0])),
        (None, "k_ripple_buffer_radius", OverrideValue::Vec4([RIPPLE_RADIUS, 0.0, 0.0, 0.0])),
        (None, "k_view_dependent_buffer_center_shifting", OverrideValue::Vec4([x, y, 0.0, 0.0])),
        (None, "ps_pixel_size", OverrideValue::Vec4([1.0 / w, 1.0 / h, 0.0, 0.0])),
        (None, "ps_textureSize", OverrideValue::Vec4([w, h, 0.0, 0.0])),
    ]);
    out
}

#[cfg(test)]
mod tests {
    use blam_shade::interface::BlockLifetime;
    use blam_shade::shader_library::engine_shaders::HALO4_WATER_TESSELLATION;
    use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::geometry::water::water_parts;
    use blam_sim::objects::object_placement::CreationOptions;
    use blam_sim::render::render_view::{look_along, reversed_projection};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs};
    use blam_sim::tag_files::test_kits;

    use super::*;

    fn minus(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { std::array::from_fn(|i| a[i] - b[i]) }

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a.into_iter().zip(b).map(|(a, b)| a * b).sum() }

    fn length(a: [f32; 3]) -> f32 { dot(a, a).sqrt() }

    /// `FaceVisibilityTest`; `sine` is `cameraDiagonal.x`.
    fn is_kept(eye: [f32; 3], forward: [f32; 3], sine: f32, corners: [[f32; 3]; 3]) -> bool {
        let center: [f32; 3] = std::array::from_fn(|i| corners.iter().map(|corner| corner[i]).sum::<f32>() / 3.0);
        let radius = corners.iter().map(|corner| length(minus(*corner, center))).fold(0.0, f32::max);
        let away = minus(center, eye);
        let distance = length(away);
        if radius > distance { return true; }
        let sphere_sine = radius / distance;
        let sphere_cosine = (1.0 - sphere_sine * sphere_sine).sqrt();
        let center_cosine = dot(away, forward) / distance;
        let center_sine = (1.0 - center_cosine * center_cosine).max(0.0).sqrt();
        let bound_sine = center_sine * sphere_cosine - center_cosine * sphere_sine;
        let bound_cosine = center_cosine * sphere_cosine + center_sine * sphere_sine;
        bound_sine < 0.0 || bound_cosine >= 0.0 && bound_sine <= sine
    }

    /// `EdgeTessellationLevel` of the first edge, whose whole part counts for
    /// all three.
    fn level(eye: [f32; 3], sine: f32, [a, b, _]: [[f32; 3]; 3]) -> f32 {
        let center: [f32; 3] = std::array::from_fn(|i| (a[i] + b[i]) * 0.5);
        let radius = length(minus(a, center));
        let distance = length(minus(center, eye)).max(0.001);
        if radius > distance { return 4.0; }
        let near = (1.0 - distance / 40.0).clamp(0.0, 1.0);
        (radius / distance * (40.0 * near * near * 4.0) / sine).min(4.0)
    }

    /// `tesselate`: levels 3 and 4 both make 64 triangles.
    fn vertices(level: f32) -> u32 {
        match level.floor() as u32 {
            0 => 3,
            1 => 12,
            2 => 48,
            _ => 192,
        }
    }

    /// The least and the most that the rule allows where the card rounds in
    /// another way than we do.
    fn expected(view: &View, triangles: &[[[f32; 3]; 3]]) -> [u32; 2] {
        let sine = diagonal_sin(view);
        [1.0 - 1e-3, 1.0 + 1e-3].map(|slack| {
            let kept = triangles.iter().filter(|corners| is_kept(view.position, view.forward, sine * slack, **corners));
            kept.map(|corners| vertices(level(view.position, sine, *corners) * slack)).sum()
        })
    }

    fn view(eye: [f32; 3], at: [f32; 3]) -> View {
        let rules = CameraRules::HALO4;
        let away = minus(at, eye);
        let forward = away.map(|side| side / length(away));
        View {
            view: look_along(eye, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(rules.field_of_view.to_radians() * rules.render_factor, rules.aspect, rules.near, rules.far),
            position: eye,
            forward,
            ..View::default()
        }
    }

    #[test]
    fn a_near_edge_makes_more_triangles_than_a_far_one() {
        let face = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(vertices(level([0.0; 3], 0.6, face)), 192);
        assert_eq!(vertices(level([0.0, 0.0, 42.0], 0.6, face)), 3);
        assert!(is_kept([0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 0.6, face));
        assert!(!is_kept([0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 0.6, face), "behind the eye");
    }

    /// With `BLAM_TEST_H4EK` and a GPU: the kit's shader counts, for the largest
    /// part of z11_valhalla's river, the vertices that its text's rule gives:
    /// near, far off, and with the part behind the eye. A second run starts
    /// again from nothing.
    #[test]
    fn the_kits_shader_counts_what_its_rule_says() {
        let Some(kit) = test_kits::kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let inputs = LevelInputs {
            scenario: r"levels\multi\z11_valhalla\z11_valhalla", selection: None, creation: CreationOptions::default(), previous: None, threads: 4,
        };
        let level = Level::load(&tags, &inputs).unwrap_or_else(|error| panic!("z11_valhalla: {error:?}"));
        let parts = water_parts(&level, &tags);
        let part = parts.iter().max_by_key(|part| part.triangles.len()).expect("the river");
        let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
        let program = session.compute(&HALO4_WATER_TESSELLATION).unwrap_or_else(|fault| panic!("{fault:?}"));
        let interface = &program.interface;
        let written: Vec<&str> =
            interface.buffers.iter().filter(|buffer| interface.written.contains(&buffer.binding)).map(|buffer| buffer.name.as_str()).collect();
        assert!(written.contains(&"outputVertices") && written.contains(&"outputIndirect") && written.len() == 2, "{written:?}");
        let members: Vec<&str> =
            BlockLifetime::ALL.into_iter().filter_map(|lifetime| interface.block(lifetime)).flat_map(|block| &block.members).map(|member| member.name.as_str()).collect();
        for name in ["k_vs_tess_camera_position", "k_vs_tess_camera_forward", "k_vs_tess_camera_diagonal", "num_input_triangles", "wave_tessellation_level"] {
            assert!(members.contains(&name), "{name} is not in {members:?}");
        }

        let Some(gpu) = crate::harness::device::gpu_for("the_kits_shader_counts_what_its_rule_says") else { return };
        let shader = Arc::new(HookCompute::new(&program, &[]));
        let split = Arc::new(Tessellation::new(part).expect("a part of few triangles"));
        let triangles: Vec<[[f32; 3]; 3]> = part.triangles.iter().map(|corners| corners.map(|corner| corner.position)).collect();
        let [x, y, z] = triangles[triangles.len() / 2][0];
        let near = view([x - 6.0, y, z + 4.0], [x, y, z]);
        let far = view([x, y, z + 500.0], [x + 1.0, y, z]);
        let away = view([x, y, z + 500.0], [x + 1.0, y, z + 1000.0]);
        let mut counted = Vec::new();
        for (name, view) in [("near", near), ("far", far), ("away", away)] {
            let hook = Tessellate::new(&shader, &view, vec![Arc::clone(&split)]);
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for _ in 0..2 {
                hook.run(gpu, &mut encoder).unwrap_or_else(|why| panic!("{name}: {why}"));
            }
            let words = read_words(gpu, encoder, &split.counts.buffer(gpu).expect("indirect draws"));
            let [least, most] = expected(&view, &triangles);
            eprintln!("{name}: {} vertices of {} triangles, by the rule {least} to {most}", words[0], triangles.len());
            assert!((least..=most).contains(&words[0]), "{name}: {} vertices, by the rule {least} to {most}", words[0]);
            assert!(most - least <= most / 50, "{name}: too many triangles lie on a limit of the rule");
            assert_eq!(words[1..], [1, 0, 0], "{name}: one instance, from the first vertex");
            counted.push(words[0]);
        }
        let untouched = triangles.len() as u32 * 3;
        assert_eq!(counted[1..], [untouched, 0], "whole from afar, nothing behind the eye");
        assert!(counted[0] > 0, "nothing near the eye");
    }

    fn read_words(gpu: &Gpu, mut encoder: wgpu::CommandEncoder, from: &wgpu::Buffer) -> [u32; 4] {
        let to = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counts read back"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(from, 0, &to, 0, 16);
        encoder.map_buffer_on_submit(&to, wgpu::MapMode::Read, .., |result| result.expect("the counts map"));
        let submission = gpu.queue.submit([encoder.finish()]);
        let wait = wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(std::time::Duration::from_secs(30)) };
        gpu.device.poll(wait).expect("the dispatch ends");
        let mapped = to.slice(..).get_mapped_range().expect("mapped");
        bytemuck::pod_read_unaligned(&mapped)
    }
}
