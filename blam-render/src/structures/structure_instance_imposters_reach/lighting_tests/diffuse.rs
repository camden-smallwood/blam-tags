//! Tap the original static draw's translated kit shader. The vertex shader,
//! textures, constants, depth test and material code are the normal ones.

use super::{FrameDesc, Gpu, LightmapKind, LevelSource, OriginalLighting, ResourceCaches, Sample, Scene, SceneTargets, View, VisibleSet, draw_until_ready, half_to_f32, rgb_quantiles, sample_rgba8, source_read_tag};
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render::render::scene_at;
use crate::render::views::{render_player_view::curve_reads_srgb, render_player_view_reach::STATIC_LIGHTING};
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, PassRef, StorageData, VertexKind};
use blam_tags::bitmap::{Bitmap, BitmapFormat, P8Palette, decode::decode_to_rgba8};
use std::f32::consts::PI;
use std::sync::Arc;

const LIGHTING: &str = "calc_output_color_with_explicit_light_quadratic";
// First assignment, inside the lighting block just before the authored BSDF.
const BEFORE_MATERIAL: &str = "(l_envmap_area_specular_only =";
// Two encoded steps cover block decode and bilinear/filtering precision.
const BC_STEP: f32 = 2.0 / 255.0;
const HALF_STEP: f32 = 1.0 / 1024.0;

#[allow(clippy::too_many_arguments)]
pub(super) fn check(
    gpu: &Gpu, targets: &SceneTargets, caches: &mut ResourceCaches, source: &LevelSource,
    scene: &Scene, frame: &FrameDesc, visible: &VisibleSet, view: &View, original: u32, baseline: &Sample,
    interior: &[usize], expected: &OriginalLighting, lightmap: &LightmapKind,
) {
    let pixels: Vec<_> = interior.iter().copied().step_by((interior.len() / 96).max(1)).take(96).collect();
    let mut tap = |function: &str, marker: &str, expression: &str| {
        let mut held = scene_at(scene, scene.constants.view.time);
        let mesh = scene.instances[original as usize].mesh;
        assert_eq!(scene.instances.iter().filter(|instance| instance.mesh == mesh).count(), 1);
        for part in &mut held.meshes[mesh.0 as usize].desc.parts {
            let inner = held.materials[part.material.0 as usize].passes.clone();
            let fragment = inner.pass(STATIC_LIGHTING, VertexKind::Rigid).and_then(|pass| pass.fragment).expect("original's static lighting pass");
            let stage = inner.stage(fragment).expect("original's static fragment shader");
            part.material = MaterialId(held.materials.len() as u32);
            held.materials.push(MaterialEntry { passes: Arc::new(Tap { inner, stage: instrument(stage, function, marker, expression) }) });
        }
        let stats = draw_until_ready(gpu, frame, &held, visible, caches, view, targets);
        assert_eq!(stats.draws_waiting, 0);
        assert_eq!(stats.pipelines_failed, 0, "diagnostic fragment for {expression}: {:?}", stats.errors);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        let shot = Sample::read(gpu, targets);
        pixels.iter().map(|&p| {
            assert_eq!(shot.depth[p], baseline.depth[p], "tap changed original depth at pixel {p}");
            let values: [f32; 4] = std::array::from_fn(|c| half_to_f32(shot.hdr[4*p+c]));
            assert!(values.iter().all(|x| x.is_finite()), "nonfinite {expression} at pixel {p}: {values:?}");
            values
        }).collect::<Vec<_>>()
    };
    let normals = tap(LIGHTING, BEFORE_MATERIAL, "vec4(l_bump_normal, 2.0 + l_shadow_mask.r)");
    let diffuse = tap(LIGHTING, BEFORE_MATERIAL, "vec4(l_diffuse_radiance, l_lighting_coefficients[0].w)");
    let material = tap(LIGHTING, "(l_out_color.xyz =", "vec4(l_diffuse_radiance * l_albedo.xyz, 1.0)");
    let read = |path: &str| source_read_tag(&source.tag_source(), path, "bitmap", *b"bitm").expect("authored diffuse input");
    let table = super::decoded_bitmap_level(&read("rasterizer\\diffusetable"), 0, 0).expect("dual vMF lookup");
    let card = expected.per_pixel.as_ref().map(|_| {
        let LightmapKind::ReachDualVmf { a, b, scale } = lightmap else { unreachable!() };
        let size = [1536, 1536];
        // This CPU decoder exposes the two stored BC5 halves in R/A; the
        // DX11 texture exposes those same halves in R/G.
        let [direction] = raw_layers::<1>(&read(&a.path), BitmapFormat::DxnMonoAlpha, size);
        let layers = raw_layers::<3>(&read(&b.path), BitmapFormat::Dxt5, size);
        let uv = tap("static_per_pixel_ps", "_sample_lightprobe_texture(",
            "vec4(floor(l_lightmap_texcoord * 1536.0), fract(l_lightmap_texcoord * 1536.0))");
        let lobe = tap(LIGHTING, BEFORE_MATERIAL, "l_lighting_coefficients[1]");
        (size, direction, layers, *scale, uv, lobe)
    });
    let probe = card.is_none().then(|| {
        let eye = tap(LIGHTING, BEFORE_MATERIAL, "vec4(l_fragment_to_camera_world, l_shadow_mask.a)");
        let light = tap(LIGHTING, BEFORE_MATERIAL, "vec4(l_light_direction, l_light_intensity.r)");
        (eye, light)
    });
    let mut controls = [0; 2];
    for (i, &pixel) in pixels.iter().enumerate() {
        let [nx, ny, nz, shadow] = normals[i];
        assert!((2.0..=3.0).contains(&shadow), "the original normal tap did not own pixel {pixel}");
        let normal = [nx, ny, nz];
        let (terms, error, direct) = if let Some((size, direction, layers, scale, uvs, lobe)) = &card {
            // A half holds each integer texel coordinate exactly. Storing UV
            // undivided in HDR would lose up to half a lightmap texel.
            let [x, y, u, v] = uvs[i];
            let uv = [(x + u) / size[0] as f32, (y + v) / size[1] as f32];
            let [exponent, _, _, mask] = sample_rgba8(direction, *size, uv, false);
            let layers = layers.each_ref().map(|layer| sample_rgba8(layer, *size, uv, false));
            let (terms, rgb_error) = decode(exponent, layers, *scale);
            assert!((diffuse[i][3] - mask).abs() <= BC_STEP + HALF_STEP, "BC5 visibility at pixel {pixel}");
            let matches_lobe = |candidate: [[f32; 4]; 4], error: [f32; 3]| {
                (0..3).all(|c| (lobe[i][c] - candidate[1][c]).abs() <= error[c] + HALF_STEP * candidate[1][c].abs())
            };
            assert!(matches_lobe(terms, rgb_error), "BC3 dominant colour at pixel {pixel}: CPU {:?}, GPU {:?}", terms[1], lobe[i]);
            let bandwidth = terms[1][3];
            assert!((lobe[i][3] - bandwidth).abs() <= 2.0 * 3.0_f32.sqrt() * BC_STEP + HALF_STEP, "BC3 alpha slices at pixel {pixel}");
            let (swapped, swapped_error) = decode(mask, layers, *scale);
            let (reversed, reversed_error) = decode(exponent, [layers[2], layers[1], layers[0]], *scale);
            controls[0] += usize::from(!matches_lobe(swapped, swapped_error));
            controls[1] += usize::from(!matches_lobe(reversed, reversed_error));
            (terms, rgb_error, [0.0; 3])
        } else {
            let (eye, light) = probe.as_ref().expect("probe taps");
            let delta = std::array::from_fn(|c| expected.light.direction[c] - view.position[c] + eye[i][c]);
            let distance = dot(delta, delta).sqrt();
            let direction = delta.map(|x| x / distance);
            let [lx, ly, lz, red] = light[i];
            let actual = [lx, ly, lz];
            // Bound direction error from rounding the camera-relative vector
            // in the tap, then rounding the resulting unit vector.
            let error = 2.0 * HALF_STEP * dot(xyz(eye[i]), xyz(eye[i])).sqrt() / distance + HALF_STEP;
            assert!((0..3).all(|c| (direction[c] - actual[c]).abs() <= error), "omni direction at pixel {pixel}: CPU {direction:?}, GPU {actual:?}");
            let intensity = expected.light.intensity;
            assert!((red - intensity[0]).abs() <= HALF_STEP * intensity[0], "omni intensity at pixel {pixel}");
            let fixed = expected.light.direction.map(|x| x / dot(expected.light.direction, expected.light.direction).sqrt());
            controls[0] += usize::from((0..3).any(|c| (fixed[c] - actual[c]).abs() > error));
            controls[1] += usize::from((red - intensity[0] / distance.powi(2)).abs() > HALF_STEP * intensity[0]);
            let terms = expected.light.dual_vmf;
            let mask = terms[0][3] * eye[i][3]; // white gel for this uber light
            let direct = intensity.map(|x| x * dot(normal, direction).clamp(0.0, 1.0) * mask.powi(2) / PI);
            (terms, [0.0; 3], direct)
        };
        let bandwidth_error = if card.is_some() { 2.0 * 3.0_f32.sqrt() * BC_STEP } else { 0.0 };
        let bandwidth = terms[1][3];
        let u = 0.5 + 0.5 * dot(xyz(terms[0]), normal);
        // Below the BC error radius the direction is unconstrained.
        let u_error = if bandwidth > bandwidth_error { bandwidth_error / bandwidth + HALF_STEP } else { 1.0 };
        let [low, high] = lut_bounds(&table, [u, bandwidth], [u_error, bandwidth_error]);
        let shadow = shadow - 2.0;
        for c in 0..3 {
            let dominant = terms[1][c];
            let ambient = 0.25 * terms[3][c];
            let endpoints = [low * dominant, high * dominant];
            let rounding = error[c] + HALF_STEP * (dominant.abs() + ambient.abs() + 2.0 * direct[c].abs()) + f32::EPSILON;
            let lower = (shadow * endpoints[0].min(endpoints[1]) + ambient - rounding) / PI + direct[c];
            let upper = (shadow * endpoints[0].max(endpoints[1]) + ambient + rounding) / PI + direct[c];
            assert!((lower..=upper).contains(&diffuse[i][c]), "original diffuse pixel {pixel}, channel {c}: expected {lower}..={upper}, GPU {}", diffuse[i][c]);
        }
    }
    let control_names = if card.is_some() { ["swapped BC5 channels", "reversed BC3 slices"] } else { ["constant direction", "inverse-square falloff"] };
    for (name, count) in control_names.into_iter().zip(controls) {
        assert!(count > 0, "original diffuse did not reject {name}");
        eprintln!("original diffuse rejected {name} at {count}/{} samples", pixels.len());
    }
    let indices: Vec<_> = (0..pixels.len()).collect();
    let post_bsdf = rgb_quantiles(&indices, |i| xyz(material[i]));
    eprintln!("{} original diffuse samples; authored BSDF diffuse × albedo p10/p50/p90 {post_bsdf:?}", pixels.len());
}

fn xyz([x, y, z, _]: [f32; 4]) -> [f32; 3] { [x, y, z] }

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { (0..3).map(|c| a[c] * b[c]).sum() }

fn raw_layers<const N: usize>(tag: &blam_tags::TagFile, format: BitmapFormat, size: [u32; 2]) -> [Vec<u8>; N] {
    let bitmap = Bitmap::new(tag).expect("lightmap bitmap");
    let image = bitmap.image(0).expect("lightmap image");
    let [width, height] = size;
    assert_eq!((image.format().unwrap(), image.width(), image.height(), image.depth()), (format, width, height, N as u32));
    assert!(image.mipmap_levels() <= 1, "fixture uses mip 0 only");
    assert!(!curve_reads_srgb(image.curve(), format), "fixture lightmaps are sampled in linear space");
    let bytes = image.pixel_bytes().expect("raw lightmap blocks");
    let stride = format.level_bytes(width, height) as usize;
    assert_eq!(bytes.len(), stride * N);
    std::array::from_fn(|i| decode_to_rgba8(format, width, height, &bytes[i*stride..(i+1)*stride], P8Palette::Halo2).expect("CPU block decode"))
}

/// Kit lightmap_sampling.fx's decompression, with a propagated RGB error
/// from filtering the unsigned BC samples before applying the exponent.
fn decode(exponent: f32, [a, b, c]: [[f32; 4]; 3], scale: f32) -> ([[f32; 4]; 4], [f32; 3]) {
    let axis = [a[3], b[3], c[3]].map(|x| x * 2.0 - 1.0);
    let bandwidth = dot(axis, axis).sqrt();
    let [x, y, z] = if bandwidth > 0.0 { axis.map(|x| x / bandwidth) } else { [0.0, 0.0, 1.0] };
    let gain = scale * (-6.238_325 * exponent).exp();
    let dominant: [f32; 3] = std::array::from_fn(|i| a[i] + 2.0 * b[i] - 1.0);
    let [r, g, b] = dominant.map(|x| x * gain);
    let [ar, ag, ab] = xyz(c).map(|x| x * gain);
    let relative_gain = (6.238_325 * BC_STEP).exp() - 1.0;
    let error = std::array::from_fn(|i| gain * (BC_STEP * 3.25 * (1.0 + relative_gain) + relative_gain * (dominant[i].abs() + 0.25 * c[i])));
    ([[x, y, z, 0.0], [r, g, b, bandwidth], [0.0; 4], [ar, ag, ab, 0.0]], error)
}

/// Bilinear filtering is a convex average of the texels touched by this
/// coordinate interval; include all of them in the independent LUT bound.
fn lut_bounds(table: &super::DecodedBitmapLevel, uv: [f32; 2], error: [f32; 2]) -> [f32; 2] {
    let axis = |i: usize, size: u32| {
        let texel = |u: f32| (u * size as f32 - 0.5).clamp(0.0, (size - 1) as f32);
        texel(uv[i] - error[i]).floor() as usize..=texel(uv[i] + error[i]).ceil() as usize
    };
    let xs = axis(0, table.width);
    let ys = axis(1, table.height);
    let mut bounds = [1.0_f32, 0.0_f32];
    for y in ys {
        for x in xs.clone() {
            let alpha = f32::from(table.rgba[(y * table.width as usize + x) * 4 + 3]) / 255.0;
            bounds = [bounds[0].min(alpha), bounds[1].max(alpha)];
        }
    }
    bounds
}

struct Tap {
    inner: Arc<dyn MaterialPasses>,
    stage: ShaderStage,
}

fn instrument(mut stage: ShaderStage, function: &str, marker: &str, expression: &str) -> ShaderStage {
    let StageSource::Glsl { source, fragment: true } = &stage.source else { panic!("translated Reach fragment shader") };
    let signature = format!("_{function}(");
    let declaration = source.lines().find(|line| line.contains(&signature) && line.ends_with(") {")).expect("kit function");
    let start = source.find(declaration).unwrap();
    let rest = &source[start + declaration.len()..];
    let line = rest.lines().find(|line| line.contains(marker)).unwrap_or_else(|| panic!("{function} has no {marker} tap"));
    let insert = start + declaration.len() + rest.find(line).unwrap();
    let end = source.rfind('}').expect("end of fragment main");
    let main = &source[insert..end];
    assert!(main.contains("void main()") && main.contains("o_target0 ="), "expected one translated colour output after the tap");
    stage.source = StageSource::Glsl {
        source: format!("{}vec4 sword_trace;\n{}sword_trace = {expression};\n{}o_target0 = sword_trace;\n{}", &source[..start], &source[start..insert], &source[insert..end], &source[end..]).into(),
        fragment: true,
    };
    stage
}

impl MaterialPasses for Tap {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let mut pass = self.inner.pass(entry, vertex)?;
        if entry == STATIC_LIGHTING {
            pass.fragment = Some(self.stage.id());
            pass.state.write_mask[0] = wgpu::ColorWrites::ALL.bits() as u8;
        }
        Some(pass)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        if id == self.stage.id() { Some(self.stage.clone()) } else { self.inner.stage(id) }
    }

    fn merges_instances(&self, entry: EntryName) -> bool { self.inner.merges_instances(entry) }
    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> { self.inner.draw_block(entry, draw) }
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> { self.inner.draw_textures(entry, draw) }
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> { self.inner.draw_uniforms(entry, draw) }
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> { self.inner.draw_storage(entry, draw) }
    fn sort_layer(&self) -> crate::render_methods::render_method_submit::SortLayer { self.inner.sort_layer() }
}
