use super::*;
use blam_shade::interface::{UniformMember, ValueType};
use blam_sim::render::render_water_halo2::Halo2Water;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

fn pass_with_constants() -> H2LevelPass {
    let pixel = "#version 330\nin vec4 v_color0;\nin vec4 v_tc0;\n\nout vec4 out_color;\nuniform vec4 c7;\nuniform sampler2D s0;\nvec4 pixel_main() {\n    return texture(s0, v_tc0.xy) * c7;\n}\nvoid main() { out_color = pixel_main(); }\n";
    let mut pass = Dx9DrawPass::new(Dx9VertexStage::Lightmap, pixel.to_owned(), Default::default());
    pass.constants = vec![(7, [9.0; 4]), (7, [-0.0, 2.0, 3.0, f32::from_bits(0x7fc0_1234)]), (15, [8.0; 4])];
    H2LevelPass {
        layer: Dx9Layer::LightSpecular,
        pass,
        lightmap_slot: None,
        object_externs: Vec::new(),
        extern_textures: Vec::new(),
        named: vec![("alias".to_owned(), 7), ("alias".to_owned(), 15), ("c7".to_owned(), 15)],
        flipbooks: Vec::new(),
        carried_bumpenv: vec![1, 15],
    }
}

fn material(level_pass: &H2LevelPass, members: &[(&str, u32)], fog: Option<H2FogShared>) -> H2LevelPassMaterial {
    let source = TagSource::LooseFolder { root: Default::default(), game: None, definitions_root: Default::default() };
    let mut material = H2LevelPassMaterial::with_externs(
        level_pass, EntryName("test"), 1.0, 0, H2Placement::Instance, H2Instances::default(),
        lightmap_texture(&source, DEFAULT_LIGHTMAP, 0), &[], fog,
    ).unwrap();
    // Feed the writer synthetic members so the byte checks don't depend on the linker's layout.
    let mut block = UniformBlock { size: HEADER_BYTES as u32, members: Vec::new() };
    for &(name, count) in members {
        block.members.push(UniformMember { name: name.to_owned(), ty: ValueType::Vec4, offset: block.size, stride: 16, count });
        block.size += 16 * count;
    }
    material.pixel_constants = PixelConstant::bindings(&block, level_pass);
    Arc::make_mut(&mut material.stages.interface).block = Some(block);
    material
}

fn compare_paths(material: &H2LevelPassMaterial, view: &View, data: Option<&H2InstanceData>) -> Vec<u8> {
    let fast = material.block_for_with_control(view, &IDENTITY_TRANSFORM, 0.5, data, false);
    let reference = material.block_for_with_control(view, &IDENTITY_TRANSFORM, 0.5, data, true);
    assert_eq!(fast, reference);
    fast
}

fn row(bytes: &[u8], at: usize) -> [u32; 4] {
    std::array::from_fn(|component| {
        let offset = at + 4 * component;
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    })
}

#[test]
fn level_static_constants_keep_register_precedence_and_float_bits() {
    let pass = pass_with_constants();
    let material = material(&pass, &[("c7", 1), ("alias", 1), ("c15", 1), ("c500", 1)], None);
    let view = View::default();
    let bytes = compare_paths(&material, &view, None);
    let expected = pass.pass.constants[1].1.map(f32::to_bits);
    assert_eq!(row(&bytes, 0), expected);
    assert_eq!(row(&bytes, 16), expected);
    assert_eq!(row(&bytes, 32), [8.0f32.to_bits(); 4]);
    assert_eq!(row(&bytes, 48), [0; 4]);

    crate::render::render::FRAME_PART_OFF.with(|part| {
        let previous = part.replace(Some("campaign_h2_structure"));
        let reference = material.block_for(&view, &IDENTITY_TRANSFORM, 0.5, None);
        part.set(previous);
        assert_eq!(reference, bytes);
    });
}

/// A receiver's light reaches its passes at the level its view draws it, an
/// effect's light as well as a placed one. The control: with no level all of
/// it does.
#[test]
fn a_receivers_light_draws_at_its_level() {
    use blam_sim::objects::lights_halo2::{H2Light, H2PointLight};
    let placed = H2DrawLight { position: [1.0; 3], radius: 2.0, diffuse: [1.0, 0.5, 0.25], specular: [0.5; 3] };
    let light = H2Light {
        interpolation: Default::default(),
        size: [1.0; 2],
        specular: [[0.0; 3]; 2],
        diffuse: [[0.75; 3]; 2],
        brightness: [0.5; 2],
        color_animation: None,
        brightness_animation: None,
        diffuse_layer: Dx9Layer::LightDiffuse,
        radius: 3.0,
        specular_radius: 3.0,
        effect_duration: 0.0,
        effect_falloff: 0,
        path: String::new(),
    };
    let point = H2PointLight { object: 0, node: 0, position: [0.0; 3], scale_by: String::new(), light, effect: None, only_under: None };
    let effect = Arc::new(H2LevelEffectLight { point, values: None, rows: None, transform: IDENTITY_TRANSFORM });
    let lit = effect.draw_light(0.5).expect("lit");
    for (receiver, whole) in [
        (H2InstanceData { light: Some(placed), ..Default::default() }, placed),
        (H2InstanceData { light: Some(placed), effect_light: Some(effect), ..Default::default() }, lit),
    ] {
        assert_eq!(receiver.drawn_light(0.5), Some(whole));
        let level = Arc::new(H2LightLevel::default());
        let leveled = H2InstanceData { light_level: Some(Arc::clone(&level)), ..receiver };
        assert_eq!(leveled.drawn_light(0.5), Some(whole), "all of it until a view says");
        level.set(0.25);
        assert_eq!(leveled.drawn_light(0.5), Some(H2DrawLight { diffuse: whole.diffuse.map(|c| c * 0.25), ..whole }));
    }
}

/// A flipbook shows one image at a time, and a level loads them all ahead.
#[test]
fn a_flipbook_lists_every_image_it_can_show() {
    use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
    let source = TagSource::LooseFolder { root: Default::default(), game: None, definitions_root: Default::default() };
    let sampler = SamplerState::point_clamp();
    let frames: Vec<_> = (0..3).map(|image| bitmap_texture(&source, "water", image, sampler)).collect();
    let keys: Vec<_> = frames.iter().map(|frame| frame.key.clone()).collect();
    let function = blam_tags::TagFunction::parse_encoded(FunctionEncoding::H2, &H2Function::new(FunctionType::Identity).to_bytes()).unwrap();
    let mut material = material(&pass_with_constants(), &[], None);
    let listed = |material: &H2LevelPassMaterial| {
        let mut listed = Vec::new();
        material.animated_images(&mut |texture, kind| listed.push((texture.key, kind)));
        listed
    };
    assert!(listed(&material).is_empty());
    material.flipbooks = vec![(0, frames, IndexAnimation { function, period: 1.0 })];
    let kind = material.stages.interface.textures[0].kind;
    assert_eq!(listed(&material), keys.into_iter().map(|key| (key, kind)).collect::<Vec<_>>());
}

#[test]
fn level_draw_sources_match_with_water_fog_lighting_and_prt() {
    let mut pass = pass_with_constants();
    pass.pass.change_colors.push((7, 0, 0));
    pass.pass.light_colors.extend([(7, 0), (7, 1)]);
    pass.object_externs.push((7, 0, "FOG sky density".to_owned()));
    let mut fog = H2FogView { vertex: [[0.25; 4]; 4], ..Default::default() };
    fog.fog.sky_fog_alpha = 0.75;
    let water = Arc::new(Halo2Water { refraction_bump_scale: 0.25, ..Default::default() });
    let members = [("c7", 1), ("c1", 1), ("c15", 1), ("u_h2_fog", 4), ("u_prt", 2), ("c", 208)];
    let mut material = material(&pass, &members, Some(Arc::new(Mutex::new(fog))))
        .with_carried_water(Some(Arc::clone(&water)));
    // Use the turned bank from a translated water vertex shader.
    material.pass.stage = Dx9VertexStage::Water;
    material.pass.vertex_source = Some(Arc::from("translated vertex stage"));
    let view = View::default();
    let data = H2InstanceData {
        light: Some(H2DrawLight { position: [1.0; 3], radius: 2.0, diffuse: [0.125; 3], specular: [0.5; 3] }),
        prt: Some(Arc::new(H2PrtLighting { clusters: vec![[0.125; 4]], light: [1.0; 3] })),
        ..Default::default()
    };
    let bytes = compare_paths(&material, &view, Some(&data));
    assert_eq!(row(&bytes, 0), [0.75, 0.5, 3.0, f32::from_bits(0x7fc0_1234)].map(f32::to_bits));
    let turns = crate::render::render_water_halo2::water_pixel_constants(&water, view.forward);
    assert_eq!(row(&bytes, 16), turns[1].map(f32::to_bits));
    assert_eq!(row(&bytes, 32), [0; 4], "active carry suppresses the pass row even when the water has no such row");
    assert_eq!(row(&bytes, 48), [0.25f32.to_bits(); 4]);
    assert_eq!(row(&bytes, 112), [0.125f32.to_bits(); 4]);
    assert_eq!(row(&bytes, 128), [0; 4], "PRT rows beyond the object's data stay zero");
    let bank_row = engine_bank(&view, &bone_rows(&IDENTITY_TRANSFORM), &pass.pass.texture_rows, view_axes(&view).2)[1];
    assert_eq!(row(&bytes, 160), bank_row.map(|v| (-v).to_bits()));
    let absent = compare_paths(&material, &view, None);
    assert_eq!(row(&absent, 112), [0; 4]);
}
