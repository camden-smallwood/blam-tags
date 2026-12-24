use super::bake::postprocess_flags;
use super::*;

/// An unranged constant function whose value is `value`.
fn constant(value: f32) -> TagFunction {
    let mut bytes = vec![0x01, 0x20, 0x00, 0x00];
    bytes.extend_from_slice(&value.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
    bytes.extend_from_slice(&[0; 20]);
    TagFunction::parse(&bytes).unwrap()
}

fn function(kind: MaterialFunctionType, curve: TagFunction) -> MaterialFunctionParameter {
    MaterialFunctionParameter {
        kind,
        input_name: String::new(),
        range_name: String::new(),
        output_modifier: MaterialOutputModifier::None,
        output_modifier_input: String::new(),
        time_period: 0.0,
        function: Some(curve),
    }
}

fn parameter(name: &str, kind: MaterialParameterType) -> MaterialParameter {
    MaterialParameter {
        index: 0,
        name: name.to_owned(),
        kind,
        bitmap: None,
        bitmap_path: String::new(),
        color: [0.0; 4],
        real: 0.0,
        vector: [0.0; 3],
        int_bool: 0,
        bitmap_flags: 0,
        bitmap_filter_mode: 0,
        bitmap_address_mode: 0,
        bitmap_address_mode_x: 0,
        bitmap_address_mode_y: 0,
        bitmap_sharpen_mode: 0,
        bitmap_extern_mode: 0,
        bitmap_min_mipmap: 0,
        bitmap_max_mipmap: 0,
        render_phases_used: 0,
        functions: Vec::new(),
        display_minimum: 0.0,
        display_maximum: 0.0,
        register_index: 0,
        register_offset: 0,
        register_count: 0,
        register_set: RegisterSet::Bool,
    }
}

fn real(name: &str, register: u8, offset: u8, count: u8, values: [f32; 4]) -> MaterialParameter {
    MaterialParameter {
        real: values[0],
        vector: [values[1], values[2], values[3]],
        register_index: register,
        register_offset: offset,
        register_count: count,
        register_set: RegisterSet::Float,
        ..parameter(name, MaterialParameterType::Real)
    }
}

fn sampler(name: &str, register: u8, scale: [f32; 4]) -> MaterialParameter {
    MaterialParameter {
        real: scale[0],
        vector: [scale[1], scale[2], scale[3]],
        register_index: register,
        register_count: 1,
        register_set: RegisterSet::Sampler,
        ..parameter(name, MaterialParameterType::Bitmap)
    }
}

fn shader(parameters: Vec<MaterialParameter>) -> MaterialShader {
    MaterialShader { flags: 0, parameters, vertex_shader_hashes: Vec::new() }
}

fn material(parameters: Vec<MaterialParameter>) -> Material {
    Material { shader: "shaders\\material_shaders\\materials\\srf_blinn".to_owned(), parameters, ..Material::default() }
}

/// Every bitmap exists, none is a cube.
fn any_bitmap(_: &str, _: &str) -> Option<bool> {
    Some(false)
}

#[test]
fn values_come_from_the_material_and_registers_from_the_shader() {
    let shader = shader(vec![real("tint", 161, 1, 3, [0.5, 0.5, 0.5, 0.0]), real("gloss", 160, 3, 1, [0.25, 0.0, 0.0, 0.0])]);
    // The material's copy carries no registers: they must be the shader's.
    let material = material(vec![MaterialParameter { real: 0.9, vector: [0.8, 0.7, 0.0], ..parameter("tint", MaterialParameterType::Real) }]);
    let baked = bake(&material, &shader, &any_bitmap);
    assert_eq!(baked.real_vectors[1], [0.0, 0.9, 0.8, 0.7]);
    // Not overridden: the shader's own value.
    assert_eq!(baked.real_vectors[0], [0.0, 0.0, 0.0, 0.25]);
}

#[test]
fn a_constant_function_overrides_the_stored_real() {
    let shader = shader(vec![real("diffuse_intensity", 160, 0, 1, [1.0, 0.0, 0.0, 0.0])]);
    let override_ = MaterialParameter {
        real: 0.3,
        functions: vec![function(MaterialFunctionType::Value, constant(0.7))],
        ..parameter("diffuse_intensity", MaterialParameterType::Real)
    };
    let baked = bake(&material(vec![override_]), &shader, &any_bitmap);
    assert_eq!(baked.real_vectors[0][0], 0.7, "the function's value, not `real` (0.3)");
    assert!(baked.functions.is_empty(), "a constant function is not queued");
}

#[test]
fn colors_degamma_and_keep_alpha_only_in_a_fourth_lane() {
    let color = |name: &str, register: u8, count: u8| MaterialParameter {
        register_index: register,
        register_count: count,
        register_set: RegisterSet::Float,
        ..parameter(name, MaterialParameterType::Color)
    };
    let shader = shader(vec![color("rgb", 160, 3), color("rgba", 161, 4)]);
    let set = |name: &str| MaterialParameter { color: [0.5, 0.5, 1.0, 0.0], ..parameter(name, MaterialParameterType::Color) };
    let baked = bake(&material(vec![set("rgb"), set("rgba")]), &shader, &any_bitmap);
    let half = 0.5f32.powf(2.2);
    assert_eq!(baked.real_vectors[0], [half, 1.0, 0.0, 0.0]);
    assert_eq!(baked.real_vectors[1], [half, 1.0, 0.0, 0.5]);
}

#[test]
fn a_texture_keeps_its_own_transform_only_without_functions_or_zero_scale() {
    let shader = shader(vec![
        sampler("color_map", 0, [1.0, 1.0, 0.0, 0.0]),
        sampler("detail_map", 1, [4.0, 4.0, 0.0, 0.0]),
        sampler("other_map", 2, [2.0, 2.0, 0.0, 0.0]),
    ]);
    let own = MaterialParameter { real: 3.0, vector: [5.0, 0.5, 0.25], ..parameter("color_map", MaterialParameterType::Bitmap) };
    let zero = MaterialParameter { real: 3.0, vector: [0.0, 0.5, 0.25], ..parameter("detail_map", MaterialParameterType::Bitmap) };
    let animated = MaterialParameter {
        real: 3.0,
        vector: [5.0, 0.0, 0.0],
        functions: vec![function(MaterialFunctionType::OffsetU, constant(0.125))],
        ..parameter("other_map", MaterialParameterType::Bitmap)
    };
    let baked = bake(&material(vec![own, zero, animated]), &shader, &any_bitmap);
    assert_eq!(baked.texture_constants[0], [3.0, 5.0, 0.5, 0.25]);
    assert_eq!(baked.texture_constants[1], [4.0, 4.0, 0.0, 0.0], "a zero scale takes the shader's");
    // A function makes the shader's transform the base, then writes its lane.
    assert_eq!(baked.texture_constants[2], [2.0, 2.0, 0.125, 0.0]);
}

#[test]
fn bitmaps_fall_back_from_reference_to_paths_to_white() {
    let exists = |_: &str, path: &str| matches!(path, "objects\\a\\found" | "shaders\\default_bitmaps\\bitmaps\\gray_50" | "objects\\cube").then_some(path == "objects\\cube");
    let shader_parameter = |name: &str, register: u8, path: &str| MaterialParameter {
        bitmap_path: path.to_owned(),
        ..sampler(name, register, [1.0, 1.0, 0.0, 0.0])
    };
    let shader = shader(vec![
        shader_parameter("by_reference", 0, ""),
        shader_parameter("by_cut_path", 1, ""),
        shader_parameter("by_default_folder", 2, ""),
        shader_parameter("by_shader_path", 3, "objects\\a\\found.tif"),
        shader_parameter("nothing", 4, "nowhere"),
        shader_parameter("cube", 5, ""),
    ]);
    let set = |name: &str, bitmap: Option<&str>, path: &str| MaterialParameter {
        bitmap: bitmap.map(str::to_owned),
        bitmap_path: path.to_owned(),
        ..parameter(name, MaterialParameterType::Bitmap)
    };
    let material = material(vec![
        set("by_reference", Some("objects\\a\\found"), ""),
        set("by_cut_path", Some("objects\\missing"), "objects\\a\\found.bitmap.tif"),
        set("by_default_folder", None, "art\\textures\\gray_50.tif"),
        set("by_shader_path", None, ""),
        set("nothing", None, "missing"),
        set("cube", Some("objects\\cube"), ""),
    ]);
    let baked = bake(&material, &shader, &exists);
    let bitmaps: Vec<&str> = baked.textures.iter().map(|texture| texture.bitmap.as_str()).collect();
    assert_eq!(
        bitmaps,
        [
            "objects\\a\\found",
            "objects\\a\\found",
            "shaders\\default_bitmaps\\bitmaps\\gray_50",
            "objects\\a\\found",
            crate::render_method::DEFAULT_BITMAP,
            "objects\\cube",
        ]
    );
    // A cube clamps and biases its mips by mode 10; anything else wraps at 8.
    assert_eq!((baked.textures[5].address_u, baked.textures[5].address_v, baked.textures[5].mip_bias_mode), (1, 1, 10));
    assert_eq!((baked.textures[0].address_u, baked.textures[0].address_v, baked.textures[0].mip_bias_mode), (0, 0, 8));
}

#[test]
fn bitmap_flags_override_sampler_state() {
    let shader = shader(vec![sampler("a", 0, [1.0, 1.0, 0.0, 0.0]), sampler("b", 1, [1.0, 1.0, 0.0, 0.0])]);
    let set = |name: &str, flags: u16| MaterialParameter {
        bitmap_flags: flags,
        bitmap_filter_mode: 4,
        bitmap_address_mode: 2,
        bitmap_address_mode_x: 1,
        bitmap_address_mode_y: 3,
        bitmap_sharpen_mode: 11,
        bitmap_min_mipmap: 2,
        bitmap_max_mipmap: 5,
        ..parameter(name, MaterialParameterType::Bitmap)
    };
    // 0x21: filter and sharpen, as the assault rifle's metal.
    let baked = bake(&material(vec![set("a", 0x21), set("b", 0x2 | 0x8 | 0x80 | 0x100)]), &shader, &any_bitmap);
    let a = &baked.textures[0];
    assert_eq!((a.filter, a.mip_bias_mode, a.address_u, a.address_v, a.min_mip), (4, 11, 0, 0, -1));
    let b = &baked.textures[1];
    // 0x2 sets both axes, 0x8 then takes v from `address mode y`.
    assert_eq!((b.filter, b.mip_bias_mode, b.address_u, b.address_v, b.min_mip, b.max_mip), (0, 8, 2, 3, 2, 5));
}

#[test]
fn dynamic_functions_are_queued_and_constant_ones_are_not() {
    let shader = shader(vec![real("a", 160, 0, 1, [0.0; 4]), real("b", 160, 1, 1, [0.0; 4])]);
    let mut modified = function(MaterialFunctionType::Value, constant(1.0));
    modified.output_modifier = MaterialOutputModifier::Multiply;
    modified.output_modifier_input = "shield_vitality".to_owned();
    let a = MaterialParameter { functions: vec![modified], ..parameter("a", MaterialParameterType::Real) };
    let b = MaterialParameter { functions: vec![function(MaterialFunctionType::Value, constant(1.0))], ..parameter("b", MaterialParameterType::Real) };
    let baked = bake(&material(vec![a, b]), &shader, &any_bitmap);
    assert_eq!(baked.functions.len(), 1, "only the modified constant runs per draw");
    assert_eq!(baked.functions[0].parameter, "a");
    assert_eq!(baked.functions[0].function.time_period, 1.0, "a zero period reads as one second");
    assert_ne!(baked.flags & postprocess_flags::PIXEL_CONSTANT_FUNCTIONS, 0);
}

#[test]
fn fresnel_power_stays_in_its_display_range() {
    let clamped = |name: &str| MaterialParameter { display_minimum: 0.5, display_maximum: 4.0, ..real(name, 160, 0, 1, [0.0; 4]) };
    let mut fresnel = clamped("fresnelpower");
    fresnel.register_index = 160;
    let mut other = clamped("glossiness");
    other.register_index = 161;
    let shader = shader(vec![fresnel, other]);
    let set = |name: &str| MaterialParameter {
        display_minimum: 0.5,
        display_maximum: 4.0,
        // A material's copy carries no registers; the clamp reads the shader's.
        register_count: 0,
        functions: vec![function(MaterialFunctionType::Value, constant(9.0))],
        ..parameter(name, MaterialParameterType::Real)
    };
    let baked = bake(&material(vec![set("fresnelpower"), set("glossiness")]), &shader, &any_bitmap);
    assert_eq!(baked.real_vectors[0][0], 4.0);
    assert_eq!(baked.real_vectors[1][0], 9.0, "only the fresnel names clamp");
}

#[test]
fn bools_set_their_bits_and_phase_masks_by_register() {
    let flag = |name: &str, register: u8, phases: u8| MaterialParameter {
        register_index: register,
        register_count: 1,
        render_phases_used: phases,
        ..parameter(name, MaterialParameterType::Bool)
    };
    let shader = shader(vec![flag("a", 3, 4), flag("b", 5, 0), flag("v", 41, 1)]);
    let on = |name: &str| MaterialParameter { int_bool: 1, ..parameter(name, MaterialParameterType::Bool) };
    let baked = bake(&material(vec![on("a"), on("v")]), &shader, &any_bitmap);
    assert_eq!(baked.bools.values, 1 << 3);
    assert_eq!(baked.bools.used, (1 << 3) | (1 << 5));
    assert_eq!(baked.bools.phase_mask, u32::MAX, "a parameter with no phases opens every phase");
    assert_eq!((baked.vertex_bools.values, baked.vertex_bools.used, baked.vertex_bools.phase_mask), (1 << 1, 1 << 1, 1));
}

/// E08-a-S6-01: a bool at a register outside both banks writes no bit, but
/// `update_related` still runs, so `wireframe_outline` still sets its flag.
#[test]
fn a_bool_outside_both_banks_still_updates_related_properties() {
    let outline = MaterialParameter {
        register_index: 35,
        register_count: 1,
        ..parameter("wireframe_outline", MaterialParameterType::Bool)
    };
    let shader = shader(vec![outline]);
    let on = MaterialParameter { int_bool: 1, ..parameter("wireframe_outline", MaterialParameterType::Bool) };
    let baked = bake(&material(vec![on]), &shader, &any_bitmap);
    assert_eq!((baked.bools.used, baked.vertex_bools.used), (0, 0), "no bank holds register 35");
    assert_ne!(baked.flags & postprocess_flags::WIREFRAME_OUTLINE, 0);
}

#[test]
fn sort_layer_and_single_pass_follow_the_shader() {
    // The test runs per parameter (`UpdateRelatedPostprocessProperties`), so
    // the shader needs one.
    let mut single = shader(vec![real("a", 160, 0, 1, [0.0; 4])]);
    single.vertex_shader_hashes = vec![vec![], vec![12345], vec![], vec![], vec![], vec![], vec![], vec![-1]];
    let baked = bake(&material(Vec::new()), &single, &any_bitmap);
    assert_eq!(baked.sort_layer, GlobalSortLayer::Normal, "an invalid layer is normal outside screen materials");
    assert_ne!(baked.flags & postprocess_flags::FORCE_SINGLE_PASS, 0);

    let mut lit = single;
    lit.vertex_shader_hashes[7] = vec![678];
    let mut screen = material(Vec::new());
    screen.shader = "shaders\\material_shaders\\screen\\tint_alpha".to_owned();
    let baked = bake(&screen, &lit, &any_bitmap);
    assert_eq!(baked.sort_layer, GlobalSortLayer::Invalid, "a screen material keeps layer 0");
    assert_eq!(baked.flags & postprocess_flags::FORCE_SINGLE_PASS, 0, "it has a per-vertex lit entry");
}

/// A set layer passes through the bake, and a volume-fog shader draws
/// added whatever blend its material names.
#[test]
fn a_set_layer_is_kept_and_volume_fog_adds() {
    let shader_with = |flags: u32| MaterialShader { flags, ..shader(vec![real("a", 160, 0, 1, [0.0; 4])]) };
    let post = Material {
        sort_layer: GlobalSortLayer::PostPass,
        alpha_blend_mode: AlphaBlendMode::AlphaBlend,
        ..material(Vec::new())
    };
    let baked = bake(&post, &shader_with(0), &any_bitmap);
    assert_eq!(baked.sort_layer, GlobalSortLayer::PostPass);
    assert_eq!(baked.alpha_blend_mode, AlphaBlendMode::AlphaBlend);
    let baked = bake(&post, &shader_with(shader_flags::IS_VOLUME_FOG), &any_bitmap);
    assert_eq!(baked.alpha_blend_mode, AlphaBlendMode::Additive);
}

/// The blend enum is the definitions' `alpha_blend_mode_enum`, every option
/// by name in order, so a value read by name keeps the index the game and the
/// effect shaders' `BLEND_MODE_*` defines use; its first 13 are Gen3's
/// runtime modes.
#[test]
fn the_blend_enum_names_every_definition_option() {
    let options = [
        "opaque", "additive", "multiply", "alpha_blend", "double_multiply", "pre_multiplied_alpha", "maximum",
        "multiply_add", "add_src_times_dstalpha", "add_src_times_srcalpha", "inv_alpha_blend", "motion_blur_static",
        "motion_blur_inhibit", "apply_shadow_into_shadow_mask", "alpha_blend_constant", "overdraw_apply",
        "wet_screen_effect", "minimum", "revsubtract", "forge_lightmap", "forge_lightmap_inv", "replace_all_channels",
        "alpha_blend_max", "opaque_alpha_blend", "alpha_blend_additive_transparent",
    ];
    assert_eq!(AlphaBlendMode::HALO4_COUNT, options.len());
    for (index, name) in options.iter().enumerate() {
        let mode = <AlphaBlendMode as std::str::FromStr>::from_str(name).unwrap_or_else(|_| panic!("{name}"));
        assert_eq!(mode as usize, index, "{name}");
        assert_eq!(<&str>::from(mode), *name);
        if index < crate::render_method::AlphaBlendMode::COUNT {
            let runtime = crate::render_method::AlphaBlendMode::from_index(index as i128);
            assert_eq!(runtime, name.parse().ok(), "Gen3's runtime mode {index}");
        }
    }
    assert!(<AlphaBlendMode as std::str::FromStr>::from_str("no_such_mode").is_err());
}

/// The generated `alpha_blend_mode_enum` converts to the one blend enum by
/// name, each option to the variant of its own index.
#[test]
fn the_generated_blend_options_convert_by_name() {
    use blam_tags_definitions::dx9::materials::material::MaterialStructAlphaBlendMode;
    use blam_tags_definitions::runtime::TagOptionList;
    assert_eq!(MaterialStructAlphaBlendMode::VARIANTS.len(), AlphaBlendMode::HALO4_COUNT);
    for &option in MaterialStructAlphaBlendMode::VARIANTS {
        let mode = AlphaBlendMode::try_from(option).unwrap_or_else(|_| panic!("{}", option.name()));
        assert_eq!(mode as u32, option.index(), "{}", option.name());
    }
}

#[test]
fn entry_points_submit_their_phases() {
    assert_eq!(entry_point_phase_mask(1), 1);
    assert_eq!(entry_point_phase_mask(8), 2);
    assert_eq!(entry_point_phase_mask(23), 4);
    assert_eq!(entry_point_phase_mask(12), 0);
}

/// The kit's own tags read and bake: the Chief's helmet keeps its color map
/// and the shader's registers.
#[test]
fn kit_materials_read_and_bake() {
    let Some(tags) = std::env::var_os("BLAM_TEST_H4EK").map(std::path::PathBuf::from) else {
        eprintln!("skipping kit_materials_read_and_bake: set BLAM_TEST_H4EK");
        return;
    };
    let tags = if tags.join("tags").is_dir() { tags.join("tags") } else { tags };
    let read = |path: &str| crate::TagFile::read(tags.join(path)).unwrap_or_else(|error| panic!("{path}: {error}"));
    let material = Material::from_tag(&read(
        "objects/characters/storm_masterchief/materials/storm_masterchief_default/storm_masterchief_default_armor_helm.material",
    ));
    assert!(!material.shader.is_empty());
    let shader = MaterialShader::from_tag(&read(&format!("{}.material_shader", material.shader.replace('\\', "/"))));
    assert!(!shader.parameters.is_empty());
    assert!(shader.parameters.iter().any(|parameter| parameter.register_index != 0), "the shader holds the registers");
    let exists = |_: &str, path: &str| tags.join(format!("{}.bitmap", path.replace('\\', "/"))).is_file().then_some(false);
    let baked = bake(&material, &shader, &exists);
    assert!(!baked.textures.is_empty());
    let white = crate::render_method::DEFAULT_BITMAP;
    assert!(baked.textures.iter().any(|texture| texture.bitmap != white), "{:?}", baked.textures);
    eprintln!("NOTE shader {} flags {:#x} blend {:?} layer {:?}", material.shader, baked.flags, baked.alpha_blend_mode, baked.sort_layer);
    for texture in &baked.textures {
        eprintln!("NOTE tex s{} {} {} addr {}/{} filter {} bias {}", texture.sampler, texture.parameter, texture.bitmap, texture.address_u, texture.address_v, texture.filter, texture.mip_bias_mode);
    }
    for (index, vector) in baked.real_vectors.iter().enumerate() {
        eprintln!("NOTE c{} {:?}", 160 + index, vector);
    }
    for (index, vector) in baked.texture_constants.iter().enumerate() {
        eprintln!("NOTE xform s{index} {vector:?}");
    }
    for function in &baked.functions {
        eprintln!("NOTE fn {} {:?} input {:?}", function.parameter, function.function.kind, function.function.input_name);
    }
}

/// Every material in the kit reads and bakes against its shader, and nearly
/// every texture finds a real bitmap.
#[test]
fn every_kit_material_bakes() {
    let Some(tags) = std::env::var_os("BLAM_TEST_H4EK").map(std::path::PathBuf::from) else {
        eprintln!("skipping every_kit_material_bakes: set BLAM_TEST_H4EK");
        return;
    };
    let tags = if tags.join("tags").is_dir() { tags.join("tags") } else { tags };
    let mut stack = vec![tags.clone()];
    let mut paths = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|extension| extension == "material") {
                paths.push(path);
            }
        }
    }
    assert!(paths.len() > 6000, "kit materials: {}", paths.len());
    let mut shaders: std::collections::HashMap<String, Option<MaterialShader>> = std::collections::HashMap::new();
    let exists = |_: &str, path: &str| tags.join(format!("{}.bitmap", path.replace('\\', "/"))).is_file().then_some(false);
    let (mut baked_count, mut missing_shader, mut textures, mut white) = (0, 0, 0, 0);
    for path in &paths {
        let material = Material::from_tag(&crate::TagFile::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display())));
        let shader = shaders
            .entry(material.shader.clone())
            .or_insert_with(|| {
                let file = tags.join(format!("{}.material_shader", material.shader.replace('\\', "/")));
                crate::TagFile::read(file).ok().map(|tag| MaterialShader::from_tag(&tag))
            })
            .as_ref();
        let Some(shader) = shader else {
            missing_shader += 1;
            continue;
        };
        let baked = bake(&material, shader, &exists);
        baked_count += 1;
        textures += baked.textures.len();
        white += baked.textures.iter().filter(|texture| texture.bitmap == crate::render_method::DEFAULT_BITMAP).count();
    }
    eprintln!("NOTE baked {baked_count}, missing shader {missing_shader}, textures {textures}, white {white}");
    assert!(baked_count > 6000);
    assert!(white * 10 < textures, "most textures resolve: {white} of {textures} fell to white");
}

/// An identity curve mapped onto `min..max`.
fn ramp(min: f32, max: f32) -> TagFunction {
    let mut blob = crate::tag_function::BlobFunction::new(crate::tag_function::FunctionType::Identity);
    blob.set_flag(crate::tag_function::FunctionFlags::GPU, true);
    blob.set_clamp_range(min, max);
    blob.into()
}

/// The names the tests' functions read; a draw tells them apart by place.
const NAMES: [&str; 4] = ["a", "b", "cortana_lgt_key_forward", "scenario_interpolator3"];

fn key(name: &str) -> usize {
    NAMES.iter().position(|known| *known == name).unwrap_or_else(|| panic!("{name} is not in NAMES"))
}

struct Object {
    values: Vec<(&'static str, f32)>,
    /// Without an object behind the draw a name has no value.
    placed: bool,
    interpolator: f32,
    index: u32,
    time: f64,
}

impl Object {
    fn at(time: f64, values: Vec<(&'static str, f32)>) -> Self {
        Self { values, placed: true, interpolator: 0.0, index: 0, time }
    }
}

impl FunctionContext for Object {
    type Name = usize;

    fn object_function(&self, name: usize) -> Option<f32> {
        self.placed.then(|| self.values.iter().find(|(known, _)| *known == NAMES[name]).map_or(0.0, |(_, value)| *value))
    }
    fn interpolator(&self, _: usize) -> f32 {
        self.interpolator
    }
    fn time(&self) -> f64 {
        self.time
    }
    fn object_index(&self) -> u32 {
        self.index
    }
}

fn run(function: &MaterialFunctionParameter, object: &Object) -> [f32; 4] {
    let mut lanes = [9.0; 4];
    evaluate_function_output(function, &FunctionInputs::of(function, key), object, |lane, value| lanes[lane] = value);
    lanes
}

/// The input lambda (X360 0x83B06B48): a name is the object's value; no name
/// runs on the clock over the period, wrapped to 0..1.
#[test]
fn a_function_reads_its_objects_value_or_else_the_clock() {
    let mut named = function(MaterialFunctionType::Value, ramp(-100.0, 100.0));
    named.input_name = "cortana_lgt_key_forward".to_owned();
    named.time_period = 1.0;
    let object = Object::at(7.0, vec![("cortana_lgt_key_forward", 0.25)]);
    assert_eq!(run(&named, &object)[0], -50.0);
    let mut clocked = function(MaterialFunctionType::Value, ramp(0.0, 1.0));
    clocked.time_period = 2.0;
    assert_eq!(run(&clocked, &Object::at(3.0, Vec::new()))[0], 0.5, "3 s over 2 s wraps to 0.5");
}

/// H4-A13 (Halo 4 Sapien 0x140C26550): with no object behind the draw a
/// function that names one of its functions runs on the clock. The control:
/// the same function on an object that lacks the name stands still at 0.
#[test]
fn a_function_with_no_object_behind_it_runs_on_the_clock() {
    let mut named = function(MaterialFunctionType::Value, ramp(0.0, 1.0));
    named.input_name = "a".to_owned();
    named.time_period = 2.0;
    let level = |time: f64| Object { placed: false, ..Object::at(time, Vec::new()) };
    assert_eq!(run(&named, &level(1.0))[0], 0.5);
    assert_eq!(run(&named, &level(3.5))[0], 0.75);
    assert_eq!(run(&named, &Object::at(1.0, Vec::new()))[0], 0.0);
    let inputs = FunctionInputs::of(&named, key);
    assert!(inputs.moves(&named, false) && !inputs.moves(&named, true));
}

/// H4-A14 (0x1406EAB60): a scenario interpolator answers with an object and
/// without one, and holds still.
#[test]
fn a_scenario_interpolator_answers_with_and_without_an_object() {
    let mut named = function(MaterialFunctionType::Value, ramp(0.0, 1.0));
    named.input_name = "scenario_interpolator3".to_owned();
    named.time_period = 1.0;
    let inputs = FunctionInputs::of(&named, key);
    assert_eq!(inputs.input, FunctionInput::Interpolator(3));
    for placed in [false, true] {
        let object = Object { placed, interpolator: 0.75, ..Object::at(4.25, Vec::new()) };
        assert_eq!(run(&named, &object)[0], 0.75);
        assert!(!inputs.moves(&named, placed));
    }
}

/// `unique_id` on a curve that is not periodic is the object's number, spread
/// by 1.37317 and wrapped, whatever the time.
#[test]
fn unique_id_holds_still_off_a_periodic_curve() {
    let mut spread = function(MaterialFunctionType::Value, ramp(0.0, 1.0));
    spread.input_name = "unique_id".to_owned();
    spread.time_period = 1.0;
    let object = |time: f64| Object { index: 0x1001, ..Object::at(time, Vec::new()) };
    assert!((run(&spread, &object(0.0))[0] - 0.37317).abs() < 1e-5, "the low 12 bits: 1");
    assert_eq!(run(&spread, &object(0.0)), run(&spread, &object(7.3)));
    let inputs = FunctionInputs::of(&spread, key);
    assert!(!inputs.moves(&spread, true) && inputs.follows_object());
}

/// `EvaluateFunction`: a modifier with an input scales or offsets what the
/// curve maps to.
#[test]
fn an_output_modifier_scales_or_offsets_the_mapped_value() {
    let mut scaled = function(MaterialFunctionType::Value, ramp(0.0, 10.0));
    scaled.input_name = "a".to_owned();
    scaled.output_modifier = MaterialOutputModifier::Multiply;
    scaled.output_modifier_input = "b".to_owned();
    scaled.time_period = 1.0;
    let object = Object::at(0.0, vec![("a", 0.5), ("b", 0.5)]);
    assert_eq!(run(&scaled, &object)[0], 2.5);
    scaled.output_modifier = MaterialOutputModifier::Add;
    assert_eq!(run(&scaled, &object)[0], 5.5);
}

/// `EvaluateFunctionOutput`: each kind writes its own lanes from the
/// register's lane, and a colour degammas into three.
#[test]
fn each_kind_writes_its_own_lanes() {
    let object = Object::at(0.0, vec![("a", 0.5)]);
    let at = |kind| {
        let mut function = function(kind, ramp(0.0, 1.0));
        function.input_name = "a".to_owned();
        function.time_period = 1.0;
        run(&function, &object)
    };
    assert_eq!(at(MaterialFunctionType::ScaleUniform), [0.5, 0.5, 9.0, 9.0]);
    assert_eq!(at(MaterialFunctionType::ScaleV), [9.0, 0.5, 9.0, 9.0]);
    assert_eq!(at(MaterialFunctionType::OffsetU), [9.0, 9.0, 0.5, 9.0]);
    assert_eq!(at(MaterialFunctionType::OffsetV), [9.0, 9.0, 9.0, 0.5]);
    assert_eq!(at(MaterialFunctionType::Alpha), [0.5, 9.0, 9.0, 9.0]);
    let gray = 0.5f32.powf(2.2);
    assert_eq!(at(MaterialFunctionType::Color), [gray, gray, gray, 9.0], "a scalar graph is gray");
}

/// `MaterialSubmitGetBitmapIndex`: the mapped value wraps by the image count;
/// one image, or another kind, picks the first.
#[test]
fn a_frame_index_function_picks_an_image_by_its_value() {
    let mut frames = function(MaterialFunctionType::FrameIndex, ramp(0.0, 10.0));
    frames.input_name = "a".to_owned();
    frames.time_period = 1.0;
    let at = |value: f32, count: usize| bitmap_index(&frames, &FunctionInputs::of(&frames, key), &Object::at(0.0, vec![("a", value)]), count);
    assert_eq!(at(0.25, 4), 2, "2.5 of 4 images");
    assert_eq!(at(0.65, 4), 2, "6.5 wraps to 2.5");
    assert_eq!(at(0.65, 1), 0, "one image");
    let mut value = frames.clone();
    value.kind = MaterialFunctionType::Value;
    assert_eq!(bitmap_index(&value, &FunctionInputs::of(&value, key), &Object::at(0.0, vec![("a", 0.5)]), 4), 0);
}

#[test]
fn a_real_whose_register_offset_is_past_the_lanes_writes_nothing_rather_than_panicking() {
    let shader = shader(vec![real("tint", 160, 5, 1, [0.5, 0.0, 0.0, 0.0]), real("gloss", 161, 3, 4, [0.25, 0.75, 0.0, 0.0])]);
    let baked = bake(&material(Vec::new()), &shader, &any_bitmap);
    assert_eq!(baked.real_vectors[0], [0.0; 4]);
    // A count that runs past the last lane stops at it.
    assert_eq!(baked.real_vectors[1], [0.0, 0.0, 0.0, 0.25]);
}

/// A bitmap's frame-index function picks the image and leaves the sampler's
/// scale alone; a scroll beside it writes its lane. An entry point runs the
/// functions of its own phases, 0 runs all.
#[test]
fn a_flipbook_owns_no_constant_and_phases_choose_the_functions() {
    let queued = |kind: MaterialFunctionType, parameter_kind: MaterialParameterType| BakedFunction {
        parameter: "color_map".to_owned(),
        parameter_kind,
        function: function(kind, ramp(0.0, 10.0)),
        phase_mask: 1,
        register_index: 0,
        register_offset: 0,
        vertex: false,
    };
    assert!(!queued(MaterialFunctionType::FrameIndex, MaterialParameterType::Bitmap).writes_constant());
    let scroll = queued(MaterialFunctionType::OffsetU, MaterialParameterType::Bitmap);
    assert!(scroll.writes_constant());
    assert!(scroll.runs_in(0) && scroll.runs_in(1) && !scroll.runs_in(4), "albedo only, not in a single pass");
}

/// The output modifier and register set resolve by the definitions' option
/// names, the modifier's blank first option included, and a name neither
/// has is refused rather than read as a position.
#[test]
fn output_modifier_and_register_set_resolve_by_option_name() {
    use crate::typed_enums::SchemaEnum;
    assert_eq!(MaterialOutputModifier::from_schema_name(" "), Some(MaterialOutputModifier::None));
    assert_eq!(MaterialOutputModifier::from_schema_name("Add"), Some(MaterialOutputModifier::Add));
    assert_eq!(MaterialOutputModifier::from_schema_name("Multiply"), Some(MaterialOutputModifier::Multiply));
    assert_eq!(MaterialOutputModifier::from_schema_name("Subtract"), None);
    assert_eq!(RegisterSet::from_schema_name("sampler"), Some(RegisterSet::Sampler));
    assert_eq!(RegisterSet::from_schema_name("vertex_float"), Some(RegisterSet::VertexFloat));
    assert_eq!(RegisterSet::from_schema_name("texture"), None);
    assert!(RegisterSet::VertexBool.is_vertex() && !RegisterSet::Sampler.is_vertex());
}
