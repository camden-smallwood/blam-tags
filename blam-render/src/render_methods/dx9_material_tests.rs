use std::{path::Path, sync::Arc};

use blam_shade::engine_constants::{ConstantFamily, PassScope};
use blam_shade::interface::{BlockLifetime, TextureKind, UniformBlock, UniformMember, ValueType, WgpuInterface};
use blam_shade::shader_library::{Halo2Vertex, PassRequest, ShaderFile, TranslatedPass};
use blam_shade::stage::ShaderStage;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::material_rules::MaterialRules;
use blam_sim::render_methods::render_method_definitions_halo2::{Dx9Pass, H2Extern, H2ShaderLighting, Halo2Shader, Halo2ShaderLevel};
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::{StoreId, TagKey};

use super::dx9_material::{CeCarryState, CeCarryWrites, Dx9Material, Dx9Part, Dx9Place, Dx9Rules, animated_pixel, ce_phase, compile_rows, descriptions, halo2_part_pixels, layer_entry, sampler};
use super::render_method_submit_dx9::{Dx9Address, Dx9Depth, Dx9DrawPass, Dx9DrawTexture, Dx9Target, Dx9TextureSource};
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;

#[test]
fn depth_bias_truncates_and_reverses_under_both_games() {
    for rules in [Dx9Rules::HALO1, Dx9Rules::HALO2] {
        let model = (rules.depth_bias)(-0.000055, 0.0).state();
        assert_eq!((model.constant, model.slope_scale), (922, 0.0));
        let transparent = (rules.depth_bias)(-0.00005, -0.05).state();
        assert_eq!((transparent.constant, transparent.slope_scale), (838, 0.05));
        let away = (rules.depth_bias)(0.00005, 0.05).state();
        assert_eq!((away.constant, away.slope_scale), (-838, -0.05));
    }
}

#[test]
fn halo2_volume_address_keeps_w_and_filter_anisotropy() {
    let mut volume = Dx9DrawTexture::of(0, TextureKind::D3, Dx9TextureSource::Falloff);
    volume.address = Some([Dx9Address::Wrap, Dx9Address::Clamp, Dx9Address::Mirror]);
    volume.filter = Filter::Anisotropic;
    volume.anisotropy = 8;
    let bound = sampler(&Dx9Rules::HALO2, &volume);
    assert_eq!(bound.address, [wgpu::AddressMode::Repeat, wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::MirrorRepeat]);
    assert_eq!(bound.anisotropy, 8);
    volume.kind = TextureKind::Cube;
    assert_eq!(sampler(&Dx9Rules::HALO2, &volume).address, [wgpu::AddressMode::ClampToEdge; 3]);
}

#[test]
fn halo2_ordinary_samplers_keep_the_border_axes_and_argb_color() {
    let mut texture = Dx9DrawTexture::of(0, TextureKind::D2, Dx9TextureSource::FrameCopy);
    texture.address = Some([Dx9Address::Clamp, Dx9Address::Mirror, Dx9Address::Wrap]);
    texture.halo2_border = Some(([true, false, false], 0x00FF0080));
    let bound = sampler(&Dx9Rules::HALO2, &texture);
    assert_eq!(bound.address, [wgpu::AddressMode::ClampToBorder, wgpu::AddressMode::MirrorRepeat, wgpu::AddressMode::Repeat]);
    assert_eq!(bound.border, Some([1.0, 0.0, 128.0 / 255.0, 0.0]));
}

#[test]
fn halo2_kit_holo_glass_biases_its_illumination_map_only() {
    use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
    use blam_shade::stage::StageSource;
    use blam_sim::tag_files::test_kits::kit;
    use blam_tags::bitmap::{BitmapGroupFlags, BitmapHeader};
    use blam_tags::game::GameId;

    use crate::cache::texture_table::TextureTable;
    use crate::main::load_pool::RequestSink;
    use crate::render::render_world::MaterialStores;
    use crate::render_methods::material_build::{PassStore, SurfaceInputs};
    use crate::render_methods::render_method_submit::MaterialPasses;

    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let flagged = |name: &str| tags.runtime::<BitmapHeader>((b"bitm", name), &()).unwrap()
        .flags.contains(BitmapGroupFlags::OgXboxMipmapSelection);
    assert!(flagged(r"scenarios\bitmaps\solo\spacestation\panel_int_holo_glass_tall"));
    assert!(!flagged(r"scenarios\bitmaps\reflection_maps\glass"));

    let stores = MaterialStores {
        shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
        passes: PassStore::default(),
        textures: TextureTable::new(kit),
        anisotropy_level: 1.0,
        sink: RequestSink::none(),
    };
    let session = stores.session(&tags);
    let cx = stores.build(GameId::Halo2, &tags, &session);
    let shader = tags.runtime::<Halo2Shader>((b"shad", r"scenarios\shaders\solo\spacestation\int_holo_glass_tall"), &()).unwrap();
    let material = Dx9Material::new(&cx, &SurfaceShader::Halo2(shader), Dx9Place::Structure, SurfaceInputs::default()).unwrap();
    let mut saw_glass = false;
    material.passes(&mut |_, _, pass| {
        let Some(fragment) = pass.fragment.as_ref() else { return };
        let StageSource::Glsl { source, .. } = fragment.source() else { return };
        if source.contains("h2_xbox_sample(s2,") {
            saw_glass = true;
            assert!(source.contains("texture(s0,"), "the unflagged environment map keeps its ordinary sample");
            assert!(!source.contains("h2_xbox_sample(s0,"));
            assert!(pass.interface.as_ref().unwrap().block(BlockLifetime::View).is_some());
        }
    });
    assert!(saw_glass, "the ordinary material must use the biased variant for the illumination map");
}

#[test]
fn halo1_point_filter_never_inherits_anisotropy_or_a_water_mip_limit() {
    let mut texture = Dx9DrawTexture::of(0, TextureKind::D2, Dx9TextureSource::FrameCopy);
    texture.filter = Filter::Point;
    texture.anisotropy = 8;
    let bound = sampler(&Dx9Rules::HALO1, &texture);
    assert_eq!(bound.filter, Filter::Point);
    assert_eq!(bound.anisotropy, 1);
    assert_eq!(bound.lod, [None, None]);
}

#[test]
fn halo2_animated_pixel_constants_clamp_without_rounding_to_a_byte() {
    let precision = MaterialRules::HALO2.pixel_constants;
    let value = [-2.0, 0.5, 1.5, 0.0];
    assert_eq!([0, 1, 2, 3].map(|lane| animated_pixel(precision, lane, value)), [0.0, 0.5, 1.0, 0.0]);
}

#[test]
fn a_register_that_can_become_zero_has_no_material_value_in_any_lane() {
    let members = vec![
        UniformMember { name: "c0".to_owned(), ty: ValueType::Vec4, offset: 0, stride: 0, count: 1 },
        UniformMember { name: "c1".to_owned(), ty: ValueType::Vec4, offset: 16, stride: 0, count: 1 },
    ];
    let block = UniformBlock { members, size: 32 };
    let shader = TranslatedPass {
        vertex: ShaderStage::wgsl("test", "", "main"),
        fragment: None,
        interface: Arc::new(WgpuInterface {
            blocks: [None, Some(block.clone()), None, Some(block)],
            ..WgpuInterface::default()
        }),
        family: ConstantFamily::Dx9,
        scope: PassScope::Surface,
        unknown: Box::default(),
        registers: Box::default(),
        samplers: Box::default(),
    };
    let request = PassRequest::Halo2 {
        vertex: Halo2Vertex::World, file: ShaderFile::Kit("test.psh".to_owned()), cases: Box::default(), alpha_test: None,
        og_xbox_mip_slots: 0,
    };
    let layer = Dx9Layer::Lightmap;
    let mut draw = Dx9DrawPass::new(layer_entry(layer), layer, request, Dx9Depth::default());
    draw.constants = vec![(0, [1.0; 4]), (1, [0.5; 4])];
    draw.externs = vec![(Dx9Target::Constant { register: 0, component: 1 }, H2Extern::CamouflageAmount)];
    let (fixed, changing) = compile_rows(&draw, &shader);
    assert_eq!(&fixed[..16], &[0; 16]);
    assert_eq!(&fixed[16..20], &0.5f32.to_ne_bytes());
    assert_eq!(changing.len(), 1);
    assert_eq!(changing[0].lifetime, BlockLifetime::Draw);
    assert_eq!(changing[0].member.offset, 0);
}

#[test]
fn object_phase_is_stable_but_differs_between_objects() {
    assert_eq!(ce_phase(0), f64::from(1_013_904_223u32 >> 16) / 65_535.0);
    assert_ne!(ce_phase(0), ce_phase(1));
    assert!(ce_phase(u32::MAX) <= 1.0);
}

#[test]
fn live_ce_glass_bank_keeps_partial_writes_and_zero_is_a_write() {
    let mut device = CeCarryState::default();
    let model = std::array::from_fn(|at| Some([at as f32 + 1.0; 4]));
    device.apply(CeCarryWrites { vertex_c15_c25: model, ..CeCarryWrites::default() });
    let mut lightmap = CeCarryWrites::default();
    lightmap.vertex_c15_c25[0] = Some([0.0; 4]);
    lightmap.vertex_c15_c25[1] = Some([40.0; 4]);
    device.apply(lightmap);
    let mut specular = CeCarryWrites::default();
    specular.vertex_c15_c25[2] = Some([80.0; 4]);
    device.apply(specular);
    assert_eq!(device.vertex_c15_c25[..4], [[0.0; 4], [40.0; 4], [80.0; 4], [4.0; 4]]);
    assert_eq!(device.vertex_c15_c25[6..], [[7.0; 4], [8.0; 4], [9.0; 4], [10.0; 4], [11.0; 4]]);
}

#[test]
fn ce_water_cap_is_retained_until_another_reflection_sets_it() {
    use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;

    let mut device = CeCarryState::default();
    let ordinary = SamplerState::wrap();
    assert_eq!(device.stage0_sampler(ordinary).lod, [None, None]);
    device.apply(CeCarryWrites { stage0_max_lod: Some(0), ..CeCarryWrites::default() });
    device.apply(CeCarryWrites::default());
    assert_eq!(device.stage0_sampler(ordinary).lod, [None, Some(0)]);
    assert_eq!(ordinary.lod, [None, None]);
    device.apply(CeCarryWrites { stage0_max_lod: Some(3), ..CeCarryWrites::default() });
    assert_eq!(device.stage0_sampler(ordinary).lod, [None, Some(3)]);
}

#[test]
fn halo2_turns_stay_in_template_order_at_each_lod() {
    let level = |max_pixels, passes: &[&str]| {
        let mut layers: [Box<[Dx9Pass]>; blam_sim::render::render_layers_dx9::DX9_LAYER_COUNT] = std::array::from_fn(|_| Box::default());
        layers[Dx9Layer::Transparent as usize] = passes.iter().map(|&path| Dx9Pass { path: path.to_owned(), ..Dx9Pass::default() }).collect();
        Halo2ShaderLevel { max_pixels, layers }
    };
    let shader = SurfaceShader::Halo2(Arc::new(Halo2Shader {
        template: TagKey::kit_file(StoreId::of(Path::new("dx9 material"), None, None), "test"),
        lighting: H2ShaderLighting { specular_brightness: 0.25, ambient_bias: 0.6 },
        levels: Box::new([level(f32::INFINITY, &["near0", "near1"]), level(48.0, &["far0"])]),
        flags: 0, group: 0, sort_layer: 1, available_layers: 1 << 15, missing: Box::default(),
    }));
    let part = Dx9Part::default();
    assert_eq!(Dx9Material::turns(&shader, Dx9Place::Structure, &part), 3);
    let passes = descriptions(&shader, Dx9Place::Structure, &part);
    let selected = |pixels| passes.iter().filter(|(_, pass)| pass.pixels.contains(&pixels)).map(|(turn, pass)| {
        (*turn, pass.template.as_ref().map(|pass| pass.path.as_str()))
    }).collect::<Vec<_>>();
    assert_eq!(selected(48.0), [(0, Some("near0")), (1, Some("near1"))]);
    assert_eq!(selected(10.0), [(2, Some("far0"))]);
    for (place, is_instance, sizes) in [
        (Dx9Place::Object, false, [115.5, 116.5]),
        (Dx9Place::Structure, false, [115.5, 116.5]),
        (Dx9Place::Structure, true, [66.0, 66.5]),
    ] {
        let passes = descriptions(&shader, place, &part);
        for height in [480, 1080] {
            // Scale 0.5 requires 116 normalized pixels to reach 48.
            // A small placed BSP instance reaches it earlier, at 116 / 1.75.
            for (size, expected) in [(sizes[0], &[2][..]), (sizes[1], &[0, 1][..]), (sizes[0], &[2][..])] {
                let pixels = halo2_part_pixels(size * height as f32 / 480.0, height, 0.1, is_instance, 0.5);
                let selected: Vec<_> = passes.iter()
                    .filter(|(_, pass)| pass.entry == layer_entry(Dx9Layer::Transparent) && pass.pixels.contains(&pixels))
                    .map(|(turn, _)| *turn)
                    .collect();
                assert_eq!(selected, expected);
            }
        }
    }
}

#[test]
fn halo2_part_diameter_packs_before_scaling_and_only_boosts_small_bsp_instances() {
    assert_eq!(halo2_part_pixels(7.99, 480, 0.12, false, 2.0), 8.0 * 0.85);
    assert_eq!(halo2_part_pixels(7.99, 480, 0.12, true, 2.0), 24.0 * 0.85);
    assert_eq!(halo2_part_pixels(7.99, 480, 0.13, true, 2.0), 8.0 * 0.85);
    assert_eq!(halo2_part_pixels(4096.0, 480, 1.0, false, 1.0), 1020.0 * 0.85);
}

#[test]
fn halo2_sky_uses_only_layer_fifteen_even_when_the_shader_has_camouflage() {
    use super::render_method_submit_dx9::{Dx9Compare, Dx9Cull};
    use crate::render::views::render_player_view_halo2::entries::SKY;

    let level = |max_pixels, sky: &str| {
        let mut layers: [Box<[Dx9Pass]>; blam_sim::render::render_layers_dx9::DX9_LAYER_COUNT] = std::array::from_fn(|_| Box::default());
        let pass = |path: &str| Dx9Pass { path: path.to_owned(), ..Dx9Pass::default() };
        layers[Dx9Layer::ActiveCamo as usize] = Box::new([pass("camo")]);
        layers[Dx9Layer::Transparent as usize] = Box::new([pass(sky)]);
        Halo2ShaderLevel { max_pixels, layers }
    };
    let shader = SurfaceShader::Halo2(Arc::new(Halo2Shader {
        template: TagKey::kit_file(StoreId::of(Path::new("dx9 material"), None, None), "test"),
        lighting: H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 },
        levels: Box::new([level(f32::INFINITY, "sky"), level(48.0, "low")]),
        flags: 0, group: 0, sort_layer: 0, available_layers: 1 << 15, missing: Box::default(),
    }));
    let passes = descriptions(&shader, Dx9Place::Sky, &Dx9Part::default());
    let [(turn, pass)] = passes.as_slice() else { panic!("expected one sky pass, found {}", passes.len()) };
    assert_eq!((*turn, pass.entry, pass.layer), (0, SKY, Dx9Layer::Transparent));
    assert_eq!(pass.template.as_ref().unwrap().path, "sky");
    assert!(pass.pixels.contains(&0.0) && pass.pixels.contains(&480.0));
    assert_eq!(pass.cull, Dx9Cull::None);
    assert_eq!(pass.depth, Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: false });
}

#[test]
fn halo2_studio_lights_keep_the_authored_diffuse_and_specular_passes() {
    use crate::render::views::render_player_view_halo2::entries;

    let mut layers: [Box<[Dx9Pass]>; blam_sim::render::render_layers_dx9::DX9_LAYER_COUNT] = std::array::from_fn(|_| Box::default());
    layers[Dx9Layer::LightDiffuse as usize] = Box::new([
        Dx9Pass { path: "diffuse0".to_owned(), ..Dx9Pass::default() },
        Dx9Pass { path: "diffuse1".to_owned(), ..Dx9Pass::default() },
    ]);
    layers[Dx9Layer::LightDiffuseHigh as usize] = Box::new([Dx9Pass { path: "high".to_owned(), ..Dx9Pass::default() }]);
    layers[Dx9Layer::LightSpecular as usize] = Box::new([Dx9Pass { path: "specular".to_owned(), ..Dx9Pass::default() }]);
    let shader = SurfaceShader::Halo2(Arc::new(Halo2Shader {
        template: TagKey::kit_file(StoreId::of(Path::new("dx9 material"), None, None), "test"),
        lighting: H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 },
        levels: Box::new([Halo2ShaderLevel { max_pixels: f32::INFINITY, layers }]),
        flags: 0, group: 0, sort_layer: 0, available_layers: 0, missing: Box::default(),
    }));
    let part = Dx9Part::default();
    let object = descriptions(&shader, Dx9Place::Object, &part);
    let structure = descriptions(&shader, Dx9Place::Structure, &part);
    for [diffuse, specular] in entries::DEFAULT_LIGHT_ENTRIES.into_iter().chain([entries::DEFAULT_KEY_OUTSIDE_SHADOW]) {
        let passes = |entry| object.iter().filter(|(_, pass)| pass.entry == entry)
            .map(|(turn, pass)| (*turn, pass.template.as_ref().unwrap().path.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(passes(diffuse), [(0, "diffuse0"), (1, "diffuse1")]);
        assert_eq!(passes(specular), [(0, "specular")]);
        assert!(structure.iter().all(|(_, pass)| pass.entry != diffuse && pass.entry != specular));
    }
}
