//! The level's `final_composite`: screen controls, filmic tone, gamma 2, then
//! grading. The FXAA input keeps the native alpha; the viewport is opaque.

use super::{
    COMPOSITE_BLOCK, GRADING_SAMPLER, Gen3ScreenSettings, Gen3Value, H4Composite, H4CompositeSettings, Image, InterfaceTextureKind, MaterialTexture, PassRef,
    SamplerState, ShaderStage, StageDesc, StageKind, StageSource, TargetRef, UniformBlock, ValueType, composite_draw_interface, composite_state,
    composite_vertex_stage, grading_texture, literal, sampler_binding, screen_quad_layout, texture_binding,
};
use crate::rasterizer::rasterizer_states::{BlendKey, PassState};
use crate::render::color_grading_halo4::{GradingLookup, LevelCompositeBindings};
use crate::render::screen_postprocess_halo4::H4BloomSettings;
use crate::render_methods::render_method_submit::{MemberValue, write_member};
use blam_shade::interface::UniformMember;
use std::sync::Arc;

const LOOKUP_SLOTS: [usize; 2] = [1, 2];
const BLOOM_SLOT: u32 = 3;

impl H4Composite {
    pub(crate) fn for_level(
        settings: &H4CompositeSettings,
        grading: Option<Arc<Image>>,
        bloom: Option<TargetRef>,
        fxaa: bool,
    ) -> Self {
        let vertex = composite_vertex_stage();
        let fragment = level_fragment(settings, bloom.is_some(), fxaa);
        let block_layout = level_block_layout();
        let mut block = vec![0; block_layout.size as usize];
        let grading_constants = grading.as_ref().map(|_| (settings.grading_scale, settings.grading_offset, 1.0));
        for (name, value) in level_constants(settings.filmic, grading_constants, &Gen3ScreenSettings::default()) {
            let member = block_layout.members.iter().find(|member| member.name == name).expect("level composite uniform");
            write_member(&mut block, member, &value);
        }
        let bindings = [
            ("accumulation", InterfaceTextureKind::D2),
            ("grading0", InterfaceTextureKind::D3),
            ("grading1", InterfaceTextureKind::D3),
            ("bloom", InterfaceTextureKind::D2),
        ];
        let pass = PassRef {
            vertex: vertex.id(),
            fragment: Some(fragment.id()),
            layout: screen_quad_layout().id(),
            interface: Some(Arc::new(composite_draw_interface(block_layout, &bindings[..if bloom.is_some() { 4 } else { 3 }]))),
            state: PassState { blend: [BlendKey::NONE; 4], ..composite_state() },
        };
        let mut textures = vec![
            MaterialTexture::frame(TargetRef::Hdr, SamplerState::point_clamp()),
            grading_texture(grading),
            grading_texture(None),
        ];
        if let Some(bloom) = bloom {
            textures.push(MaterialTexture::frame(bloom, GRADING_SAMPLER));
        }
        Self { vertex, fragment, pass, textures, block }
    }
}

/// Both LUT slots always exist in the material. The stage changes only the
/// active prefix and its uniforms, so the pipeline survives LUT transitions.
pub(crate) fn set_level_composite(
    stage: &mut StageDesc,
    filmic: [f32; 5],
    lookups: &[(&GradingLookup, f32)],
    screen: &Gen3ScreenSettings,
    bloom: Option<H4BloomSettings>,
) {
    let lookups = &lookups[..lookups.len().min(LOOKUP_SLOTS.len())];
    let constants = level_constants(filmic, lookups.iter().map(|&(lookup, weight)| (lookup.bloom.scale, lookup.bloom.offset, weight)), screen);
    let textures = LOOKUP_SLOTS.into_iter().zip(lookups).map(|(slot, (lookup, _))| (slot, lookup.texture.clone())).collect();
    stage.kind = StageKind::LevelComposite(Arc::new(LevelCompositeBindings {
        filmic,
        screen: *screen,
        lookups: lookups.iter().map(|&(lookup, weight)| (lookup.clone(), weight)).collect(),
        bloom,
        constants: Arc::from(constants),
        textures,
    }));
}

fn level_block_layout() -> UniformBlock {
    // The shared vertex shader reads the depth from the first vec4.
    let fields = [
        ("filmic", ValueType::Vec4, COMPOSITE_BLOCK as u32, 1),
        ("filmic_tail", ValueType::Float, 32, 1),
        ("exponent", ValueType::Float, 36, 1),
        ("apply_matrix", ValueType::UInt, 40, 1),
        ("lookup_count", ValueType::UInt, 44, 1),
        ("color_matrix", ValueType::Mat4, 48, 1),
        ("scale_weight", ValueType::Vec4, 112, 2),
        ("offset", ValueType::Vec4, 144, 2),
    ];
    UniformBlock {
        size: 176,
        members: fields.into_iter().map(|(name, ty, offset, count)| UniformMember {
            name: name.to_owned(), ty, offset, count, stride: if count == 1 { 0 } else { 16 },
        }).collect(),
    }
}

fn level_constants(
    [a, b, c, d, e]: [f32; 5],
    lookups: impl IntoIterator<Item = ([f32; 3], [f32; 3], f32)>,
    screen: &Gen3ScreenSettings,
) -> [(&'static str, MemberValue); 8] {
    let mut scale_weight = vec![[0.0; 4]; LOOKUP_SLOTS.len()];
    let mut offset = vec![[0.0; 4]; LOOKUP_SLOTS.len()];
    let mut count = 0;
    for ((scale_weight, offset), ([r, g, b], [x, y, z], weight)) in scale_weight.iter_mut().zip(&mut offset).zip(lookups) {
        *scale_weight = [r, g, b, weight];
        *offset = [x, y, z, 0.0];
        count += 1;
    }
    let matrix = screen.color_matrix();
    let apply_matrix = matrix != Gen3ScreenSettings::default().color_matrix();
    let gamma_delta = screen.gamma() - 1.0;
    let exponent = if gamma_delta.abs() >= 1.0e-4 { gamma_delta } else { 0.0 };
    let floats = |v| MemberValue::Value(Gen3Value::Floats(v));
    let int = |v| MemberValue::Value(Gen3Value::Integer(v));
    [
        ("filmic", floats([a, b, c, d])),
        ("filmic_tail", floats([e, 0.0, 0.0, 0.0])),
        ("exponent", floats([exponent, 0.0, 0.0, 0.0])),
        ("apply_matrix", int(i32::from(apply_matrix))),
        ("lookup_count", int(count)),
        ("color_matrix", MemberValue::Matrix(std::array::from_fn(|i| matrix[i % 4][i / 4]))),
        ("scale_weight", MemberValue::Value(Gen3Value::FloatArray(scale_weight))),
        ("offset", MemberValue::Value(Gen3Value::FloatArray(offset))),
    ]
}

fn level_fragment(settings: &H4CompositeSettings, bloom: bool, fxaa: bool) -> ShaderStage {
    let bloom_bindings = if bloom {
        format!(
            "@group(1) @binding({}) var bloom: texture_2d<f32>;\n@group(1) @binding({}) var bloom_sampler: sampler;",
            texture_binding(BLOOM_SLOT), sampler_binding(BLOOM_SLOT),
        )
    } else {
        String::new()
    };
    let source = format!(
        r#"
struct LevelCompositeBlock {{
    misc: vec4<f32>,
    filmic: vec4<f32>,
    filmic_tail: f32,
    exponent: f32,
    apply_matrix: u32,
    lookup_count: u32,
    color_matrix: mat4x4<f32>,
    scale_weight: array<vec4<f32>, 2>,
    offset: array<vec4<f32>, 2>,
}}
@group(0) @binding(0) var<uniform> block: LevelCompositeBlock;
@group(1) @binding({hdr}) var accumulation: texture_2d<f32>;
@group(1) @binding({hdr_sampler}) var accumulation_sampler: sampler;
@group(1) @binding({lut0}) var grading0: texture_3d<f32>;
@group(1) @binding({lut0_sampler}) var grading0_sampler: sampler;
@group(1) @binding({lut1}) var grading1: texture_3d<f32>;
@group(1) @binding({lut1_sampler}) var grading1_sampler: sampler;
{bloom_bindings}

// Like final_composite_functions.fxh, a single lookup replaces RGBA
// regardless of weight. For two, blend toward the weighted sum (no normalization).
fn grade(color: vec4<f32>) -> vec4<f32> {{
    if block.lookup_count == 0u {{
        return color;
    }}
    let first = block.scale_weight[0];
    let graded0 = textureSampleLevel(grading0, grading0_sampler, color.rgb * first.xyz + block.offset[0].xyz, 0.0);
    if block.lookup_count == 1u {{
        return graded0;
    }}
    let second = block.scale_weight[1];
    var accumulated = graded0 * first.w;
    var weight = first.w;
    if second.w > 0.0 {{
        let graded1 = textureSampleLevel(grading1, grading1_sampler, color.rgb * second.xyz + block.offset[1].xyz, 0.0);
        accumulated += graded1 * second.w;
        weight += second.w;
    }}
    return mix(color, accumulated, weight);
}}

@fragment
fn fs_h4_level_composite(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let size = vec2<f32>(textureDimensions(accumulation));
    let place = (frag.xy / size - vec2<f32>(0.5)) * {view_scale} + vec2<f32>(0.5);
    let scene = max(textureSampleLevel(accumulation, accumulation_sampler, place, 0.0), vec4<f32>(0.0));
    var combined = scene.rgb * {dark}{bloom_term};
    if block.apply_matrix != 0u {{
        combined = (vec4<f32>(combined, 1.0) * block.color_matrix).rgb;
    }}
    // Keep black when a negative contrast exponent would produce 0 * infinity.
    if block.exponent != 0.0 && any(combined != vec3<f32>(0.0)) {{
        let luminance = dot(combined, vec3<f32>(0.333));
        combined *= pow(luminance, block.exponent);
    }}
    let f = block.filmic;
    let mapped = combined * (combined * f.x + f.y) / (combined * (combined * f.z + f.w) + block.filmic_tail);
    let graded = grade(vec4<f32>(sqrt(max(mapped, vec3<f32>(0.0))), scene.a * 32.0));
    return vec4<f32>(graded.rgb, {alpha});
}}
"#,
        hdr = texture_binding(0),
        hdr_sampler = sampler_binding(0),
        lut0 = texture_binding(LOOKUP_SLOTS[0] as u32),
        lut0_sampler = sampler_binding(LOOKUP_SLOTS[0] as u32),
        lut1 = texture_binding(LOOKUP_SLOTS[1] as u32),
        lut1_sampler = sampler_binding(LOOKUP_SLOTS[1] as u32),
        view_scale = literal(settings.view_scale),
        dark = literal(settings.dark_multiplier),
        bloom_term = if bloom { " + textureSampleLevel(bloom, bloom_sampler, place, 0.0).rgb" } else { "" },
        alpha = if fxaa { "graded.a" } else { "1.0" },
    );
    ShaderStage {
        label: "halo4 level composite",
        source: StageSource::Wgsl(Arc::from(source)),
        entry: "fs_h4_level_composite".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{Budget, ResourceCaches};
    use crate::rasterizer::{Gpu, SceneTargets, rasterizer_readback::read_back};
    use crate::render::render::draw_until_ready;
    use crate::render::render_instance::DrawableTags;
    use crate::render::render_mesh::{MeshEntry, MeshId};
    use crate::render::render_scene::Scene;
    use crate::render::render_stages::{ClearValues, FrameDesc, PassFilter, Select, TargetDesc, TargetSet};
    use crate::render::render_visibility::VisibleSet;
    use crate::render::screen_postprocess_halo2::{screen_instance, screen_quad};
    use crate::render::screen_postprocess_halo4::BloomGrading;
    use crate::render::views::object_view_halo4::COMPOSITE;
    use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};
    use blam_sim::camera::flying_camera::FlyingCamera;

    const IDENTITY_FILMIC: [f32; 5] = [0.0, 1.0, 0.0, 0.0, 1.0];
    const SIZE: [u32; 2] = [2, 2];
    const RESULT: TargetRef = TargetRef::Frame(0);
    const BLOOM: TargetRef = TargetRef::Frame(1);

    fn settings() -> H4CompositeSettings {
        H4CompositeSettings {
            filmic: IDENTITY_FILMIC,
            ..H4CompositeSettings::new(&Gen3ScreenSettings::default(), None)
        }
    }

    fn draw(
        gpu: &Gpu,
        composite: H4Composite,
        hdr: [f64; 4],
        bloom: [f64; 4],
    ) -> impl FnMut(&dyn Fn(&mut StageDesc)) -> [f32; 4] + '_ {
        let scene = Scene {
            meshes: vec![MeshEntry { desc: screen_quad(&[MaterialId(0)]) }],
            instances: vec![screen_instance(MeshId(0))],
            materials: vec![MaterialEntry { passes: Arc::new(composite) }],
            ..Scene::default()
        };
        let clear = |target, color| StageDesc {
            targets: TargetSet { color: vec![target], ..TargetSet::default() },
            clear: Some(ClearValues { color: Some(color), ..ClearValues::default() }),
            ..StageDesc::default()
        };
        let mut frame = FrameDesc {
            targets: vec![
                TargetDesc { name: "composite float probe", format: wgpu::TextureFormat::Rgba32Float, size: None },
                TargetDesc { name: "composite bloom probe", format: wgpu::TextureFormat::Rgba16Float, size: None },
            ],
            stages: vec![clear(TargetRef::Hdr, hdr), clear(BLOOM, bloom), StageDesc {
                kind: StageKind::Draw,
                entry: COMPOSITE,
                select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
                // A nonzero destination catches inadvertent premultiplied blending.
                ..clear(RESULT, [1.0; 4])
            }],
            shaders: Vec::new(),
        };
        let targets = SceneTargets::new(gpu, SIZE);
        let visible = VisibleSet { instances: vec![(0, 1.0)], objects: Vec::new() };
        let view = FlyingCamera::default().view(SIZE);
        let mut caches = ResourceCaches::new(gpu, Budget::default());
        move |configure| {
            configure(&mut frame.stages[2]);
            let stats = draw_until_ready(gpu, &frame, &scene, &visible, &mut caches, &view, &targets);
            assert!(stats.errors.is_empty() && stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0, "{stats:?}");
            let (format, extent, nth) = frame.targets_for_output(gpu, &targets)[0];
            let output = caches.meshes.frame.target_nth(gpu, format, extent, nth);
            let bytes = read_back(gpu, &output.texture, wgpu::TextureAspect::All, 0, 0).expect("read composite");
            let (pixel, _) = bytes.split_first_chunk::<16>().expect("first pixel");
            let (channels, _) = pixel.as_chunks::<4>();
            std::array::from_fn(|i| f32::from_le_bytes(channels[i]))
        }
    }

    fn assert_pixel(actual: [f32; 4], expected: [f32; 4]) {
        for (got, want) in actual.into_iter().zip(expected) {
            assert!((got - want).abs() < 2.0e-6, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn level_composite_zero_lookup_and_native_alpha_on_gpu() {
        let Some(gpu) = crate::harness::device::gpu_for("level composite zero lookup") else { return };
        let hdr = [0.03125, 0.0703125, -0.125, 0.046875];
        let raw = H4Composite::for_level(&settings(), None, None, true);
        let direct = H4Composite::for_level(&settings(), None, None, false);
        // Native unchecked alpha 1.5; display conversion is the target's job.
        assert_pixel(draw(gpu, raw, hdr, [0.0; 4])(&|_| {}), [0.5, 0.75, 0.0, 1.5]);
        assert_pixel(draw(gpu, direct, hdr, [0.0; 4])(&|_| {}), [0.5, 0.75, 0.0, 1.0]);
    }

    #[test]
    fn a_pending_palette_volume_keeps_the_previous_composite_visible() {
        use crate::rasterizer::read_back_rgba8;
        use crate::render::render::run_frame;
        let Some(gpu) = crate::harness::device::gpu_for("pending palette volume") else { return };
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        let composite = H4Composite::for_level(&settings(), None, None, true);
        let scene = Scene {
            meshes: vec![MeshEntry { desc: screen_quad(&[MaterialId(0)]) }],
            instances: vec![screen_instance(MeshId(0))],
            materials: vec![MaterialEntry { passes: Arc::new(composite) }],
            ..Scene::default()
        };
        let mut frame = FrameDesc {
            stages: vec![
                StageDesc {
                    targets: TargetSet { color: vec![TargetRef::Hdr], ..Default::default() },
                    clear: Some(ClearValues { color: Some([0.0; 4]), ..Default::default() }),
                    ..Default::default()
                },
                StageDesc {
                    name: "composite",
                    entry: COMPOSITE,
                    select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
                    targets: TargetSet { color: vec![TargetRef::Ldr], ..Default::default() },
                    clear: Some(ClearValues { color: Some([0.0; 4]), ..Default::default() }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        crate::render::screen_postprocess_halo4::fxaa::append(&mut frame);
        let view = FlyingCamera::default().view(SIZE);
        let target = SceneTargets::new(gpu, SIZE);
        let visible = VisibleSet { instances: vec![(0, 1.0)], objects: Vec::new() };
        let bind = |stage: &mut StageDesc, texel: [u8; 4]| {
            let lookup = GradingLookup {
                texture: grading_texture(Some(Arc::new(Image::volume_of(1, 1, 1, texel.to_vec())))),
                bloom: BloomGrading::from_rgba([1; 3], &texel, [0.0; 3], [0.5; 3]),
            };
            set_level_composite(stage, IDENTITY_FILMIC, &[(&lookup, 1.0)], &Gen3ScreenSettings::default(), None);
        };
        let red = [255, 0, 0, 255];
        let blue = [0, 0, 255, 255];
        bind(&mut frame.stages[1], red);
        let stats = draw_until_ready(gpu, &frame, &scene, &visible, &mut caches, &view, &target);
        assert!(!stats.picture_held && stats.errors.is_empty(), "{stats:?}");
        assert_eq!(read_back_rgba8(gpu, &target.ldr), red.repeat(4));

        let (done, ready) = std::sync::mpsc::channel();
        let hook: crate::rasterizer::rasterizer_states::DoneHook = Arc::new(move || { let _ = done.send(()); });
        caches.textures.decode_on_workers(1, Some(&hook));
        bind(&mut frame.stages[1], blue);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let waiting = run_frame(gpu, &frame, &scene, &visible, &mut caches, &view, &mut encoder, &target);
        gpu.queue.submit([encoder.finish()]);
        assert_eq!((waiting.picture_held, waiting.stages, waiting.waiting_textures), (true, 0, 1), "{waiting:?}");
        assert_eq!(read_back_rgba8(gpu, &target.ldr), red.repeat(4));
        ready.recv_timeout(std::time::Duration::from_secs(30)).expect("the LUT decoded");
        caches.textures.upload_decoded(gpu, u64::MAX);
        let stats = draw_until_ready(gpu, &frame, &scene, &visible, &mut caches, &view, &target);
        assert!(!stats.picture_held && stats.errors.is_empty(), "{stats:?}");
        assert_eq!(read_back_rgba8(gpu, &target.ldr), blue.repeat(4));
    }

    #[test]
    fn a_refused_palette_volume_is_omitted_from_bloom_and_composite() {
        use crate::rasterizer::read_back_rgba16f;
        use crate::render::screen_postprocess_halo4::{BloomIntensity, H4BloomLayer, bloom_targets};
        use blam_tags::math::floating_point_tools::half_to_f32;

        let Some(gpu) = crate::harness::device::gpu_for("refused palette volume") else { return };
        let mut restricted = gpu.clone();
        restricted.limits.max_texture_dimension_3d = gpu.limits.max_texture_dimension_3d.min(16);
        let volume = |width, texel: [u8; 4]| {
            let bytes = texel.repeat(width);
            GradingLookup {
                bloom: BloomGrading::from_rgba([width, 1, 1], &bytes, [0.0; 3], [0.5; 3]),
                texture: grading_texture(Some(Arc::new(Image::volume_of(width, 1, 1, bytes)))),
            }
        };
        let refused = volume(32, [255, 0, 0, 204]);
        let survivor = volume(1, [0, 0, 255, 51]);
        let bloom = H4BloomSettings { highlight: 1.0, ..H4BloomSettings::NONE };
        let layer = H4BloomLayer::for_palette(0, bloom, &[], &[BloomIntensity::Graded(refused.bloom.clone())]);
        let mut targets = bloom_targets();
        let result = TargetRef::Frame(targets.len() as u32);
        targets.push(TargetDesc { name: "graded composite probe", format: wgpu::TextureFormat::Rgba32Float, size: None });
        let curve_output = layer.chain(None).stages[1].targets.color[0];
        let scene = Scene {
            meshes: vec![MeshEntry { desc: screen_quad(&[MaterialId(0)]) }],
            instances: vec![screen_instance(MeshId(0))],
            materials: vec![MaterialEntry { passes: Arc::new(H4Composite::for_level(&settings(), None, None, true)) }],
            ..Default::default()
        };
        let mut frame = FrameDesc {
            targets,
            stages: vec![StageDesc {
                targets: TargetSet { color: vec![TargetRef::Hdr], ..Default::default() },
                clear: Some(ClearValues { color: Some([0.03125, 0.03125, 0.03125, 0.015625]), ..Default::default() }),
                ..Default::default()
            }],
            shaders: layer.shaders(),
        };
        frame.stages.extend(layer.chain(None).stages[..2].iter().cloned());
        frame.stages.push(StageDesc {
            kind: StageKind::Draw,
            entry: COMPOSITE,
            select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
            targets: TargetSet { color: vec![result], ..Default::default() },
            ..Default::default()
        });
        let out = SceneTargets::new(&restricted, SIZE);
        let layout = frame.targets_for_output(&restricted, &out);
        let view = FlyingCamera::default().view(SIZE);
        let visible = VisibleSet { instances: vec![(0, 1.0)], objects: Vec::new() };
        let mut caches = ResourceCaches::new(&restricted, Budget::UNLIMITED);
        let screen = Gen3ScreenSettings::default();
        for (lookups, expected_color, expected_intensity) in
            [(&[(&refused, 1.0)][..], [0.5, 0.5, 0.5, 0.5], 1.0 / 64.0), (&[(&refused, 0.75), (&survivor, 0.25)][..], [0.0, 0.0, 1.0, 0.2], 0.2)]
        {
            layer.set_curve(&mut frame, None, lookups);
            set_level_composite(frame.stages.last_mut().unwrap(), IDENTITY_FILMIC, lookups, &screen, Some(bloom));
            let stats = draw_until_ready(&restricted, &frame, &scene, &visible, &mut caches, &view, &out);
            assert!(!stats.picture_held && stats.draws_waiting == 0 && stats.draws == 1, "{stats:?}");
            assert_eq!(stats.missing_textures, 0, "{stats:?}");
            assert_eq!(stats.errors.len(), 1, "{stats:?}");
            assert!(stats.errors[0].contains("level color grading LUT omitted"), "{stats:?}");
            let mut target = |reference| {
                let TargetRef::Frame(index) = reference else { unreachable!() };
                let (format, size, ordinal) = layout[index as usize];
                caches.meshes.frame.target_nth(&restricted, format, size, ordinal)
            };
            let rgba = read_back(&restricted, &target(result).texture, wgpu::TextureAspect::All, 0, 0).unwrap();
            let channels = rgba.as_chunks::<4>().0;
            assert_pixel(std::array::from_fn(|i| f32::from_le_bytes(channels[i])), expected_color);
            let bloom_pixels = read_back_rgba16f(&restricted, &target(curve_output));
            assert!((half_to_f32(bloom_pixels[3]) - expected_intensity).abs() < 0.0002, "{bloom_pixels:?}");
        }
    }

    #[test]
    fn level_composite_lut_weights_and_transitions_on_gpu() {
        let Some(gpu) = crate::harness::device::gpu_for("level composite LUT weights") else { return };
        let rgba = [255, 0, 0, 51];
        let image = Arc::new(Image::volume_of(1, 1, 1, rgba.to_vec()));
        let first = GradingLookup {
            texture: grading_texture(Some(Arc::clone(&image))),
            bloom: BloomGrading::from_rgba([1; 3], &rgba, [0.0; 3], [0.5; 3]),
        };
        // At encoded red 0.5, this lookup's independent scale and offset
        // select the center of the green texel, not the blue one or a blend.
        let texels = [0, 0, 255, 204, 0, 255, 0, 102].repeat(4);
        let second = GradingLookup {
            bloom: BloomGrading::from_rgba([2; 3], &texels, [0.5; 3], [0.5, 0.25, 0.25]),
            texture: grading_texture(Some(Arc::new(Image::volume_of(2, 2, 2, texels)))),
        };
        let hdr = [0.03125, 0.0703125, 0.0078125, 0.0625];
        let raw = H4Composite::for_level(&settings(), Some(image), None, true);
        let mut probe = draw(gpu, raw, hdr, [0.0; 4]);
        let screen = Gen3ScreenSettings::default();
        let encoded = [0.5, 0.75, 0.25, 2.0];
        let graded0 = [1.0, 0.0, 0.0, 0.2];
        let graded1 = [0.0, 1.0, 0.0, 0.4];
        assert_pixel(probe(&|_| {}), graded0);
        assert_pixel(probe(&|stage| set_level_composite(stage, IDENTITY_FILMIC, &[(&second, 0.2)], &screen, None)), graded1);
        for (w0, w1) in [(0.25, 0.75), (0.25, 0.5), (0.25, 0.0), (0.0, 0.75)] {
            let total = w0 + w1;
            let expected = std::array::from_fn(|i| encoded[i] * (1.0 - total) + (graded0[i] * w0 + graded1[i] * w1) * total);
            assert_pixel(probe(&|stage| set_level_composite(stage, IDENTITY_FILMIC, &[(&first, w0), (&second, w1)], &screen, None)), expected);
        }
        assert_pixel(probe(&|stage| set_level_composite(stage, IDENTITY_FILMIC, &[], &screen, None)), encoded);
    }

    #[test]
    fn level_composite_screen_controls_and_gamma_threshold_on_gpu() {
        let Some(gpu) = crate::harness::device::gpu_for("level composite screen controls") else { return };
        let material = H4Composite::for_level(&settings(), None, Some(BLOOM), true);
        let mut probe = draw(gpu, material, [0.015625, 0.03125, 0.0625, 0.015625], [0.0625, 0.125, 0.25, 1.0]);
        let combined: [f32; 3] = [0.1875, 0.375, 0.75];
        for change in [0.00005f32, -0.00005, 0.0002, -0.0002] {
            let screen = Gen3ScreenSettings { gamma_enhance: change.max(0.0), gamma_reduce: (-change).max(0.0), ..Gen3ScreenSettings::default() };
            let exponent = if change.abs() < 1.0e-4 { 0.0 } else { screen.gamma() - 1.0 };
            let gain = (combined.iter().sum::<f32>() * 0.333).powf(exponent);
            let expected = std::array::from_fn(|i| combined.get(i).map_or(0.5, |v| (v * gain).sqrt()));
            assert_pixel(probe(&|stage| set_level_composite(stage, IDENTITY_FILMIC, &[], &screen, None)), expected);
        }
        let screen = Gen3ScreenSettings {
            hue_right: 15.0,
            desaturate: 0.25,
            color_filter: [0.75, 0.5, 1.0],
            color_floor: [0.0625, 0.0, 0.03125],
            gamma_reduce: 0.25,
            ..Gen3ScreenSettings::default()
        };
        let matrix = screen.color_matrix();
        let corrected: [f32; 3] = std::array::from_fn(|i| matrix[3][i] + (0..3).map(|row| combined[row] * matrix[row][i]).sum::<f32>());
        let gain = (corrected.iter().sum::<f32>() * 0.333).powf(-0.25);
        let filmic = [0.2, 0.4, 0.3, 0.5, 0.25];
        let expected = std::array::from_fn(|i| corrected.get(i).map_or(0.5, |&v| {
            let x = v * gain;
            (x * (x * filmic[0] + filmic[1]) / (x * (x * filmic[2] + filmic[3]) + filmic[4])).max(0.0).sqrt()
        }));
        assert_pixel(probe(&|stage| set_level_composite(stage, filmic, &[], &screen, None)), expected);
    }
}
