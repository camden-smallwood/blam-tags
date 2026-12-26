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

use super::dx9_material::{CeCarryState, CeCarryWrites, Dx9Material, Dx9Part, Dx9Place, Dx9Rules, animated_pixel, ce_phase, compile_rows, descriptions, halo2_part_pixels, layer_entry, sampler, water_rows};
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
        depth_target: false,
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

/// A queued generic (MCC Sapien `0x753E10`, `0x7B1800`): the lights first, then
/// its maps' transforms over c15 to c20, which glass drawn next then reads.
#[test]
fn a_groups_maps_lie_over_the_lights_it_uploads() {
    let rows: [[f32; 4]; 8] = std::array::from_fn(|row| [100.0 + row as f32; 4]);
    let lights = CeCarryWrites { vertex_c15_c25: std::array::from_fn(|at| Some([at as f32 + 1.0; 4])), ..CeCarryWrites::default() };
    let after = |written: usize| {
        let mut writes = lights;
        writes.maps(&rows[..written]);
        let mut device = CeCarryState::default();
        device.apply(writes);
        device.vertex_c15_c25.map(|row| row[0])
    };
    // c13 and c14, the first map's, are not among the carried registers.
    assert_eq!(after(8), [102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
    // A plasma writes c13 to c18; a generic without maps nothing.
    assert_eq!(after(6), [102.0, 103.0, 104.0, 105.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
    assert_eq!(after(0), std::array::from_fn(|at| at as f32 + 1.0));
    // One drawn at once uploads no lights: c21 to c25 keep what was there.
    let mut device = CeCarryState { vertex_c15_c25: [[0.5; 4]; 11], stage0_max_lod: None };
    let mut writes = CeCarryWrites::default();
    writes.maps(&rows);
    device.apply(writes);
    assert_eq!((device.vertex_c15_c25[5], device.vertex_c15_c25[6..].to_vec()), ([107.0; 4], vec![[0.5; 4]; 5]));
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

/// A pass of a template that a surface draws.
fn surface_pass(path: &str) -> Dx9Pass {
    Dx9Pass { path: path.to_owned(), vertex_shader: "test".to_owned(), ..Dx9Pass::default() }
}

#[test]
fn halo2_turns_stay_in_template_order_at_each_lod() {
    let level = |max_pixels, passes: &[&str]| {
        let mut layers: [Box<[Dx9Pass]>; blam_sim::render::render_layers_dx9::DX9_LAYER_COUNT] = std::array::from_fn(|_| Box::default());
        layers[Dx9Layer::Transparent as usize] = passes.iter().map(|&path| surface_pass(path)).collect();
        Halo2ShaderLevel { max_pixels, layers, available_layers: 0 }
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
        layers[Dx9Layer::ActiveCamo as usize] = Box::new([surface_pass("camo")]);
        layers[Dx9Layer::Transparent as usize] = Box::new([surface_pass(sky)]);
        Halo2ShaderLevel { max_pixels, layers, available_layers: 0 }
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
        surface_pass("diffuse0"),
        surface_pass("diffuse1"),
    ]);
    layers[Dx9Layer::LightDiffuseHigh as usize] = Box::new([surface_pass("high")]);
    layers[Dx9Layer::LightSpecular as usize] = Box::new([surface_pass("specular")]);
    let shader = SurfaceShader::Halo2(Arc::new(Halo2Shader {
        template: TagKey::kit_file(StoreId::of(Path::new("dx9 material"), None, None), "test"),
        lighting: H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 },
        levels: Box::new([Halo2ShaderLevel { max_pixels: f32::INFINITY, layers, available_layers: 0 }]),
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

/// An object's lit layers also answer the self shadow's entries, the same
/// passes drawn again where the shadow falls: its object lightmap as
/// `h2 lightmap shadowed`, its radiance transfer as `h2 prt shadowed`. Layer 17
/// answers the bloom's entry. The controls: a level surface has no shadow on
/// itself, and an object without radiance transfer has no transfer pass.
#[test]
fn halo2_objects_answer_the_self_shadow_and_bloom_entries() {
    use crate::render::render_object_model::PrtKind;
    use crate::render::views::render_player_view_halo2::entries;

    let mut layers: [Box<[Dx9Pass]>; blam_sim::render::render_layers_dx9::DX9_LAYER_COUNT] = std::array::from_fn(|_| Box::default());
    for (layer, path) in [(Dx9Layer::ObjectLightmap, "object lightmap"), (Dx9Layer::Prt, "prt"), (Dx9Layer::Bloom, "bloom")] {
        layers[layer as usize] = Box::new([surface_pass(path)]);
    }
    let shader = SurfaceShader::Halo2(Arc::new(Halo2Shader {
        template: TagKey::kit_file(StoreId::of(Path::new("dx9 material"), None, None), "test"),
        lighting: H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 },
        levels: Box::new([Halo2ShaderLevel { max_pixels: f32::INFINITY, layers, available_layers: 0 }]),
        flags: 0, group: 0, sort_layer: 0, available_layers: 0, missing: Box::default(),
    }));
    let paths = |passes: &[(u16, Dx9DrawPass)], entry| passes.iter().filter(|(_, pass)| pass.entry == entry)
        .map(|(_, pass)| pass.template.as_ref().unwrap().path.clone())
        .collect::<Vec<_>>();
    let object = descriptions(&shader, Dx9Place::Object, &Dx9Part { prt: PrtKind::Halo2, ..Dx9Part::default() });
    assert_eq!(paths(&object, entries::OBJECT_LIGHTMAP), ["object lightmap"]);
    assert_eq!(paths(&object, entries::LIGHTMAP_SHADOWED), ["object lightmap"]);
    assert_eq!(paths(&object, entries::PRT), ["prt"]);
    assert_eq!(paths(&object, entries::PRT_SHADOWED), ["prt"]);
    assert_eq!(paths(&object, entries::SELFIBLOOMINATION), ["bloom"]);

    let without_transfer = descriptions(&shader, Dx9Place::Object, &Dx9Part::default());
    assert!(paths(&without_transfer, entries::PRT).is_empty() && paths(&without_transfer, entries::PRT_SHADOWED).is_empty());
    let structure = descriptions(&shader, Dx9Place::Structure, &Dx9Part::default());
    assert!(structure.iter().all(|(_, pass)| pass.entry != entries::LIGHTMAP_SHADOWED && pass.entry != entries::PRT_SHADOWED));
}

/// A pass translated with `block` as both its material and its draw block.
fn translated_with(block: UniformBlock) -> TranslatedPass {
    TranslatedPass {
        vertex: ShaderStage::wgsl("test", "", "main"),
        fragment: None,
        interface: Arc::new(WgpuInterface { blocks: [None, Some(block.clone()), None, Some(block)], ..WgpuInterface::default() }),
        family: ConstantFamily::Dx9,
        scope: PassScope::Surface,
        unknown: Box::default(),
        registers: Box::default(),
        samplers: Box::default(),
    }
}

fn halo2_lightmap_draw() -> Dx9DrawPass {
    let request = PassRequest::Halo2 {
        vertex: Halo2Vertex::World, file: ShaderFile::Kit("test.psh".to_owned()), cases: Box::default(), alpha_test: None,
        og_xbox_mip_slots: 0,
        depth_target: false,
    };
    Dx9DrawPass::new(layer_entry(Dx9Layer::Lightmap), Dx9Layer::Lightmap, request, Dx9Depth::default())
}

/// Row `at` of a block of rows of four.
fn row_at(bytes: &[u8], at: usize) -> [f32; 4] {
    std::array::from_fn(|lane| f32::from_ne_bytes(bytes[at * 16 + lane * 4..at * 16 + lane * 4 + 4].try_into().unwrap()))
}

/// `Vn10` to `Vn15` all reach the stage's six tint rows: in the material
/// block where nothing changes them, per draw where an extern fills one.
#[test]
fn halo2_vn10_to_vn15_reach_the_stage() {
    let member = UniformMember { name: "u_tints".to_owned(), ty: ValueType::Vec4, offset: 0, stride: 16, count: 6 };
    let shader = translated_with(UniformBlock { members: vec![member], size: 96 });
    let mut draw = halo2_lightmap_draw();
    for (register, value) in draw.tints.values.iter_mut().enumerate() {
        *value = [register as f32 + 1.0; 4];
    }
    draw.externs = vec![(Dx9Target::Tint { register: 5, component: 0 }, H2Extern::SpecularColor)];
    let (fixed, changing) = compile_rows(&draw, &shader);
    for register in 0..5 {
        assert_eq!(row_at(&fixed, register), [register as f32 + 1.0; 4], "Vn{}", register + 10);
    }
    assert_eq!(row_at(&fixed, 5), [0.0; 4]);
    assert_eq!(changing.len(), 1);
    assert_eq!((changing[0].lifetime, changing[0].member.offset), (BlockLifetime::Draw, 80));
}

/// A Halo 2 kit vertex stage reads Halo 2's bank (MCC Sapien `0xA6E660`,
/// `0xA7ED5A`, `0xA7ECAB`); a Halo CE one keeps Halo CE's.
#[test]
fn halo2_kit_vertex_banks_have_halo2s_layout_and_halo_ce_keeps_its_own() {
    let member = UniformMember { name: "vertex_c".to_owned(), ty: ValueType::Vec4, offset: 0, stride: 16, count: 208 };
    let shader = translated_with(UniformBlock { members: vec![member], size: 208 * 16 });
    let mut draw = halo2_lightmap_draw();
    draw.texture_rows[0] = [2.0, 3.0, 4.0, 5.0];
    draw.tints.values[3] = [0.25; 4];
    let (fixed, changing) = compile_rows(&draw, &shader);
    assert_eq!(row_at(&fixed, 18), [2.0, 3.0, 4.0, 5.0]);
    assert_eq!(row_at(&fixed, 10), [0.0; 4]);
    assert_eq!(row_at(&fixed, 172), [1.0, 1.0, 0.0, 0.0]);
    assert_eq!(row_at(&fixed, 170), [1.0, 1.0, 1.0, 0.0]);
    assert_eq!(row_at(&fixed, 205), [0.25; 4]);
    let drawn: Vec<u32> = changing.iter().map(|row| row.member.offset / 16).collect();
    assert_eq!(drawn, (0..8).collect::<Vec<u32>>());

    draw.request = PassRequest::Halo1 {
        vertex: blam_shade::shader_library::Halo1Vertex::Kit("environment_lightmap.vsh".to_owned()),
        file: "test.psh".to_owned(), entry: "main".to_owned(), alpha_reference: None,
    };
    let (fixed, changing) = compile_rows(&draw, &shader);
    assert_eq!(row_at(&fixed, 10), [2.0, 3.0, 4.0, 5.0]);
    assert_eq!(row_at(&fixed, 18), [0.0; 4]);
    assert_eq!(row_at(&fixed, 172), [0.0; 4]);
    // Halo CE's view upload writes c0 to c5, the eye rows c4 and c5 among
    // them (MCC Sapien `0x4C2990`, `0x4C2AC3`), and the fog rows c6 to c9.
    let drawn: Vec<u32> = changing.iter().map(|row| row.member.offset / 16).collect();
    assert_eq!(drawn, (0..10).collect::<Vec<u32>>());
}

/// The view's water rows reach the sections of a `water` shader only (MCC
/// Sapien `0xAA7CF2`), through a member the draw fills.
#[test]
fn halo2_water_rows_reach_only_a_water_shader() {
    let shader = |flags| SurfaceShader::Halo2(Arc::new(Halo2Shader {
        template: TagKey::kit_file(StoreId::of(Path::new("dx9 material"), None, None), "test"),
        lighting: H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 },
        levels: Box::new([]),
        flags, group: 0, sort_layer: 0, available_layers: 0, missing: Box::default(),
    }));
    // `water` is the first of the shader's flags.
    let (water, plain) = (shader(1), shader(0));
    let rows = [[1.0, -1.0, -1.0, 0.5], [2.0; 4], [3.0; 4], [4.0; 4], [5.0; 4]];
    let view = crate::render::views::game_views::Halo2View { water_vertex_rows: Some(rows), ..Default::default() };
    assert_eq!(water_rows(&water, Some(&view)), Some(rows));
    assert_eq!(water_rows(&plain, Some(&view)), None);
    assert_eq!(water_rows(&water, Some(&Default::default())), None);
    assert_eq!(water_rows(&water, None), None);

    let member = UniformMember { name: "u_water_rows".to_owned(), ty: ValueType::Vec4, offset: 0, stride: 16, count: 5 };
    let (fixed, changing) = compile_rows(&halo2_lightmap_draw(), &translated_with(UniformBlock { members: vec![member], size: 80 }));
    assert!(fixed.iter().all(|byte| *byte == 0));
    assert_eq!(changing.len(), 1);
    assert_eq!(changing[0].lifetime, BlockLifetime::Draw);
}

/// Every pass of a `water` shader takes pixel c0 to c2 per draw, over its
/// own values, whatever the grid does (MCC Sapien `0xAA8208` → `0x812340`);
/// c3 and the passes of other shaders keep their own.
#[test]
fn halo2_water_sections_take_c0_to_c2_every_draw() {
    let member = UniformMember { name: "c".to_owned(), ty: ValueType::Vec4, offset: 0, stride: 16, count: 4 };
    let shader = translated_with(UniformBlock { members: vec![member], size: 64 });
    let mut draw = halo2_lightmap_draw();
    draw.constants = (0..4).map(|register| (register, [register as f32 + 1.0; 4])).collect();
    let (fixed, changing) = compile_rows(&draw, &shader);
    assert!(changing.is_empty());
    assert_eq!(row_at(&fixed, 3), [4.0; 4]);

    draw.water_section = true;
    let (fixed, changing) = compile_rows(&draw, &shader);
    let drawn: Vec<(BlockLifetime, u32)> = changing.iter().map(|row| (row.lifetime, row.member.offset / 16)).collect();
    assert_eq!(drawn, [(BlockLifetime::Draw, 0), (BlockLifetime::Draw, 1), (BlockLifetime::Draw, 2)]);
    assert_eq!(row_at(&fixed, 3), [4.0; 4]);
}

/// With the Halo 2 kit, every vertex shader that draws a surface links for a
/// level's vertices, a mesh of one node and a skinned one, and hands on its clip
/// position, which the materials' second target is made from.
#[test]
fn every_halo_2_surface_stage_links() {
    use blam_shade::hlsl::emit::Stage;
    use blam_shade::hlsl::naga_check::naga_check;
    use blam_shade::link_dx9::link_dx9;
    use blam_shade::shader_library::ShaderSources;
    use blam_shade::translate::Dx9Pixel;
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits::{kit, kit_tags, tags_under};
    use blam_tags::game::GameId;

    let Some(kit) = kit(GameId::Halo2) else { return };
    let files = TagShaderFiles::new(&kit.tags());
    let sources: &dyn ShaderSources = &*files;
    let varyings = ["v_color0", "v_color1", "v_tc0", "v_tc1", "v_tc2", "v_tc3", "v_tc4", "v_tc5", "v_tc6", "v_tc7"];
    let declared: String = varyings.iter().map(|name| format!("in vec4 {name};\n")).collect();
    let pixel = Dx9Pixel {
        text: format!("{declared}in float v_fog;\nlayout(location = 0) out vec4 out_color;\nvoid main() {{\n    out_color = {} + vec4(v_fog);\n}}\n", varyings.join(" + ")),
        interface: WgpuInterface::default(),
        registers: Box::default(),
        samplers: Box::default(),
    };
    let root = kit_tags(GameId::Halo2);
    let mut surfaces = 0;
    for name in tags_under(&root, &root.join("rasterizer").join("vertex_shaders_dx9"), "vertex_shader") {
        for field in ["geometry classifications dx11[0]/code", "geometry classifications dx11[1]/code", "geometry classifications dx11[6]/code"] {
            let vertex = Halo2Vertex::Translated(ShaderFile::Tag { group: *b"vrtx", name: name.clone(), field });
            // The rest keep their bank, and the classifications they have.
            if vertex.link_rules().kit_clip {
                continue;
            }
            let text = vertex.text(sources).unwrap_or_else(|fault| panic!("{name} {field}: {:?}", fault.why));
            assert!(!text.contains("uniform vec4 c["), "{name}: {text}");
            assert!(text.contains("v_tc7 = "), "{name}: {text}");
            let linked = link_dx9(&text, &pixel, &vertex.link_rules()).unwrap_or_else(|why| panic!("{name} {field}: {why}"));
            naga_check(&linked.vertex, Stage::Vertex).unwrap_or_else(|why| panic!("{name} {field}: {why}\n{}", linked.vertex));
            let nodes = linked.interface.attributes.iter().any(|attribute| attribute.semantic == "BLENDWEIGHT0");
            assert_eq!(nodes, field.contains("[6]"), "{name} {field}");
            surfaces += 1;
        }
    }
    assert!(surfaces >= 3 * 52, "{surfaces} stages");
}
