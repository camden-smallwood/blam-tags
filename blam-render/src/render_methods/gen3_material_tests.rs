//! What a material of the later games makes of a shader: the passes of one a
//! game, what an edit costs, and the rules that go by a name.
//!
//! The tests of the first two kinds read an editing kit and skip without it.

use std::sync::Arc;

use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_shade::stage::StageSource;
use blam_sim::render_methods::render_method_forms::{
    BitmapUse, DefaultImage, ExternTexture, FinishedMaterial, FinishedParameter, FinishedRenderMethod, MethodPlace,
};
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_sim::tag_files::Tags;
use blam_sim::tag_files::test_kits::kit;
use blam_tags::game::GameId;
use blam_tags::render_method::GlobalRenderMethodFlags;

use crate::cache::texture_table::TextureTable;
use crate::main::load_pool::RequestSink;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::PassState;
use crate::render::render_object_model::PrtKind;
use crate::render::render_structure::LightKind;
use crate::render::render_world::MaterialStores;
use crate::render_methods::dressed::{Dressed, EntryRest};
use crate::render_methods::gen3_entries::{ALBEDO, DECAL, EntrySpec, H4_OBJECT, HALO3_DECAL, HALO3_OBJECT, LIT, ODST_OBJECT, REACH_OBJECT};
use crate::render_methods::gen3_material::{Gen3Material, MaterialChange, engine_role, mask_unwritten_targets, names_texture, phase_mask, role_sampler};
use crate::render_methods::material_build::{PassStore, SurfaceInputs};
use crate::render_methods::render_method_submit::{EntryName, MaterialPasses, PassRef, VertexKind, ViewVariant};

/// A kit with the stores a load has.
struct Bench {
    game: GameId,
    tags: Tags,
    stores: MaterialStores,
}

impl Bench {
    fn of(game: GameId) -> Option<Self> {
        let kit = kit(game)?;
        let tags = kit.tags();
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        Some(Self { game, tags, stores })
    }

    fn method(&self, group: [u8; 4], name: &str) -> FinishedRenderMethod {
        let form = self.tags.runtime::<FinishedRenderMethod>((&group, name), &MethodPlace::Tag);
        FinishedRenderMethod::clone(&form.unwrap_or_else(|error| panic!("{name}: {error}")))
    }

    fn made(&self, shader: &SurfaceShader, entries: &'static [EntrySpec]) -> Arc<Gen3Material> {
        let session = self.stores.session(&self.tags);
        let cx = self.stores.build(self.game, &self.tags, &session);
        Gen3Material::new(&cx, shader, entries, LightKind::Probe, PrtKind::None, SurfaceInputs::default()).expect("a pass is left")
    }

    fn again(&self, material: &Gen3Material, shader: &SurfaceShader) -> (Arc<Gen3Material>, MaterialChange) {
        let session = self.stores.session(&self.tags);
        let cx = self.stores.build(self.game, &self.tags, &session);
        material.again(&cx, shader).expect("a pass is left")
    }
}

fn surface(method: &FinishedRenderMethod) -> SurfaceShader {
    SurfaceShader::Method(Arc::new(method.clone()))
}

fn edited(method: &FinishedRenderMethod, name: &str, edit: impl FnOnce(&mut FinishedParameter)) -> SurfaceShader {
    let mut method = method.clone();
    let parameter = method.parameters.iter_mut().find(|parameter| &*parameter.name == name);
    edit(parameter.unwrap_or_else(|| panic!("the shader has a {name}")));
    SurfaceShader::Method(Arc::new(method))
}

fn passes(material: &Gen3Material) -> Vec<(EntryName, VertexKind, PassRef)> {
    let mut found = Vec::new();
    material.passes(&mut |entry, vertex, pass| found.push((entry, vertex, Arc::clone(pass))));
    found
}

/// Whether each pass of one is the very pass of the other.
fn same_passes(one: &Gen3Material, other: &Gen3Material) -> bool {
    let (one, other) = (passes(one), passes(other));
    one.len() == other.len() && one.iter().zip(&other).all(|(one, other)| (one.0, one.1) == (other.0, other.1) && Arc::ptr_eq(&one.2, &other.2))
}

/// The first lane a material keeps for a member of its block.
fn kept(material: &Gen3Material, entry: EntryName, name: &str) -> Option<f32> {
    let plan = material.entry(entry, VertexKind::Skinned)?;
    let block = plan.pass.interface.as_deref()?.block(BlockLifetime::Material)?;
    let member = block.members.iter().find(|member| member.name == name)?;
    let at = member.offset as usize;
    let bytes = plan.kept_bytes().get(at..at + 4)?;
    Some(f32::from_ne_bytes(bytes.try_into().ok()?))
}

const EQUIPMENT: &str = r"objects\characters\marine\shaders\equipment";
const SPARTAN: &str = r"objects\characters\spartans\shaders\spartan_armor";

/// The three games of render methods with a shader of an object's.
fn method_games() -> impl Iterator<Item = (Bench, FinishedRenderMethod, &'static [EntrySpec])> {
    let games: [(GameId, &str, &'static [EntrySpec]); 3] =
        [(GameId::Halo3, EQUIPMENT, HALO3_OBJECT), (GameId::Halo3Odst, EQUIPMENT, ODST_OBJECT), (GameId::HaloReach, SPARTAN, REACH_OBJECT)];
    games.into_iter().filter_map(|(game, name, entries)| {
        let bench = Bench::of(game)?;
        let method = bench.method(*b"rmsh", name);
        Some((bench, method, entries))
    })
}

/// The two games of materials with one of an object's.
fn material_games() -> impl Iterator<Item = (Bench, SurfaceShader)> {
    let games = [
        (GameId::Halo4, r"objects\characters\storm_masterchief\materials\storm_masterchief_fp_arms_techsuit"),
        (GameId::Halo2Amp, r"objects\characters\storm_masterchief\materials\storm_masterchief_techsuit\storm_masterchief_techsuit"),
    ];
    games.into_iter().filter_map(|(game, name)| {
        let bench = Bench::of(game)?;
        let form = bench.tags.runtime::<FinishedMaterial>((b"mat ", name), &MethodPlace::Tag).unwrap_or_else(|error| panic!("{name}: {error}"));
        Some((bench, SurfaceShader::Material(form)))
    })
}

/// An opaque surface has its albedo and its light. Made again from the same
/// shader it is the same: every pass is the one of before, whatever the
/// revision says.
#[test]
fn a_shader_draws_its_albedo_and_its_light() {
    let methods = method_games().map(|(bench, method, entries)| (bench, surface(&method), entries));
    let materials = material_games().map(|(bench, shader)| (bench, shader, H4_OBJECT));
    for (bench, shader, entries) in methods.chain(materials) {
        let material = bench.made(&shader, entries);
        for entry in [ALBEDO, LIT] {
            let pass = material.pass(entry, VertexKind::Skinned).unwrap_or_else(|| panic!("{:?} has no {entry:?}", bench.game));
            assert!(pass.interface.is_some());
            assert!(material.pass(entry, VertexKind::World).is_none(), "an object's list has no level vertices");
        }
        let (same, change) = bench.again(&material, &shader);
        assert_eq!(change, MaterialChange::None, "{:?}", bench.game);
        assert_ne!(same.revision(), material.revision());
        assert!(same_passes(&material, &same));
    }
}

#[test]
fn draw_callback_requirement_follows_the_original_gen3_pass_through_a_wrapper() {
    let methods = method_games().map(|(bench, method, entries)| (bench, surface(&method), entries));
    let materials = material_games().map(|(bench, shader)| (bench, shader, H4_OBJECT));
    let renamed = EntryName("test_draw_callback");
    for (bench, shader, entries) in methods.chain(materials) {
        let material = bench.made(&shader, entries);
        for (entry, vertex, pass) in passes(&material) {
            let no_draw = pass.interface.as_deref().and_then(|names| names.block(BlockLifetime::Draw)).is_none();
            assert_eq!(material.draw_callback_is_noop(entry, &pass), no_draw);

            let mut wrapper = Dressed::new(material.clone());
            wrapper.entries = Box::new([(renamed, entry)]);
            wrapper.rest = EntryRest::Nothing;
            wrapper.state = Some(|_, mut state| {
                state.depth_write = !state.depth_write;
                state
            });
            let wrapper = wrapper.build();
            let dressed_pass = wrapper.pass(renamed, vertex).unwrap();
            assert!(!Arc::ptr_eq(&pass, &dressed_pass));
            assert_eq!(wrapper.draw_callback_is_noop(renamed, &dressed_pass), no_draw);
        }
    }
}

/// A number that nothing moves is in the bytes a draw copies, and an edit of it
/// costs neither a pass nor a texture. A picture costs a texture.
#[test]
fn an_edit_costs_what_it_changes() {
    for (bench, method, entries) in method_games() {
        let game = bench.game;
        let material = bench.made(&surface(&method), entries);
        let still = method.parameters.iter().filter(|parameter| parameter.bitmap.is_none() && parameter.animations.is_empty());
        let (number, before) = still
            .filter(|parameter| matches!(parameter.value, Gen3Value::Floats(_)) && &*parameter.name != "debug_tint")
            .find_map(|parameter| Some((&*parameter.name, kept(&material, LIT, &format!("UserParameter_{}", parameter.name))?)))
            .unwrap_or_else(|| panic!("{game:?}: the light reads a number of the shader"));
        let value = method.parameter(number).map(|parameter| parameter.value.clone());
        assert!(matches!(value, Some(Gen3Value::Floats(lanes)) if lanes[0] == before), "{game:?}, {number}: {before}, {value:?}");

        let after = before + 0.25;
        let (changed, change) = bench.again(&material, &edited(&method, number, |parameter| parameter.value = Gen3Value::Floats([after; 4])));
        assert_eq!(change, MaterialChange::Values, "{game:?}, {number}");
        assert_eq!(kept(&changed, LIT, &format!("UserParameter_{number}")), Some(after));
        assert!(same_passes(&material, &changed));

        let interfaces: Vec<_> = passes(&material).iter().filter_map(|(.., pass)| pass.interface.clone()).collect();
        let bound = |name: &str| {
            let texture = format!("UserParameterTexture_{name}");
            interfaces.iter().flat_map(|interface| &interface.textures).any(|known| known.name == texture)
        };
        let picture = method
            .parameters
            .iter()
            .find(|parameter| parameter.bitmap.as_ref().is_some_and(|bitmap| matches!(bitmap.bitmap, BitmapUse::Tag(_))) && bound(&parameter.name))
            .unwrap_or_else(|| panic!("{game:?}: a pass reads a bitmap of the shader"));
        let white = edited(&method, &picture.name, |parameter| {
            let bitmap = parameter.bitmap.as_mut().expect("it was one");
            bitmap.bitmap = BitmapUse::Empty(DefaultImage::White);
        });
        let (changed, change) = bench.again(&material, &white);
        assert_eq!(change, MaterialChange::Textures, "{game:?}, {}", picture.name);
        assert!(same_passes(&material, &changed));
    }
}

/// Halo 3 and ODST: a custom fog setting goes before `don't fog me`, and one
/// that is not there is the view's own fog. Reach knows only on and off, and an
/// opaque surface takes none itself.
#[test]
fn a_shader_picks_its_fog() {
    for (bench, method, entries) in method_games() {
        let fog = |flags: &[GlobalRenderMethodFlags], setting: i32| {
            let mut method = method.clone();
            for flag in [GlobalRenderMethodFlags::DontFogMe, GlobalRenderMethodFlags::UseCustomSetting] {
                method.method.flags.set(flag, flags.contains(&flag));
            }
            method.method.custom_fog_setting_index = setting;
            bench.made(&surface(&method), entries).facts(LIT).variant
        };
        let found = [
            fog(&[], 0),
            fog(&[GlobalRenderMethodFlags::DontFogMe], 0),
            fog(&[GlobalRenderMethodFlags::DontFogMe, GlobalRenderMethodFlags::UseCustomSetting], 3),
            fog(&[GlobalRenderMethodFlags::UseCustomSetting], -1),
        ];
        let expected = if bench.game == GameId::HaloReach { [1; 4] } else { [0, 1, 5, 0] };
        assert_eq!(found, expected.map(ViewVariant), "{:?}", bench.game);
    }
}

/// A decal shader on a model goes on the albedo, or over the light if it says
/// so, and has no albedo pass of its own.
#[test]
fn a_marking_draws_once() {
    for (game, entries) in [(GameId::Halo3, HALO3_OBJECT), (GameId::Halo3Odst, ODST_OBJECT)] {
        let Some(bench) = Bench::of(game) else { continue };
        let method = bench.method(*b"rmd ", r"objects\characters\marine\shaders\chest_death_decal");
        let material = bench.made(&surface(&method), entries);
        let late = method.option("render_pass") == Some("post_lighting");
        let decal = material.pass(DECAL, VertexKind::Skinned);
        assert_eq!(decal.is_none(), late);
        assert!(decal.is_none_or(|pass| !pass.state.depth_write));
        assert!(material.pass(ALBEDO, VertexKind::Skinned).is_none());
    }
}

#[test]
fn refreshing_a_placed_decal_keeps_its_own_atlas_page() {
    let Some(bench) = Bench::of(GameId::Halo3) else { return };
    let method = bench.method(*b"rmd ", r"objects\characters\marine\shaders\chest_death_decal");
    let (name, authored) = ["alpha_map", "base_map"].into_iter().find_map(|name| {
        let bitmap = method.parameter(name)?.bitmap.as_ref()?;
        let BitmapUse::Tag(key) = &bitmap.bitmap else { return None };
        bench.tags.runtime::<blam_tags::bitmap::BitmapHeader>(key, &()).ok()?;
        Some((name, bitmap.image))
    }).expect("the fixture has a readable decal map");
    let session = bench.stores.session(&bench.tags);
    let cx = bench.stores.build(bench.game, &bench.tags, &session);
    let shader = surface(&method);
    let refreshed = edited(&method, name, |parameter| parameter.bitmap.as_mut().unwrap().image = authored + 4);
    for image in [authored + 1, authored + 2] {
        let made = Gen3Material::placed_decal(&cx, &shader, HALO3_DECAL, Some(image)).expect("a placed decal pass");
        let (again, change) = bench.again(&made, &refreshed);
        let SurfaceShader::Method(rebuilt) = again.finished() else { panic!("a render method") };
        assert_eq!(rebuilt.parameter(name).and_then(|parameter| parameter.bitmap.as_ref()).map(|bitmap| bitmap.image), Some(image));
        assert_eq!(change, MaterialChange::None, "the authored page does not replace the baked page");
    }
}

/// Every texture that shares a sampler slot binds one state, or the last one
/// bound would decide for the rest.
#[test]
fn textures_of_one_slot_have_one_sampler() {
    for (bench, shader) in material_games() {
        let material = bench.made(&shader, H4_OBJECT);
        for (entry, vertex, pass) in passes(&material) {
            let interface = pass.interface.as_deref().expect("a translated pass");
            let samplers = material.entry(entry, vertex).expect("a listed pass").samplers();
            assert_eq!(samplers.len(), interface.textures.len());
            for (binding, sampler) in interface.textures.iter().zip(&samplers) {
                let first = interface.textures.iter().position(|known| known.sampler_slot == binding.sampler_slot);
                assert_eq!(first.map(|first| samplers[first]), Some(*sampler), "{:?}, {entry:?}: {}", bench.game, binding.name);
            }
        }
    }
}

/// The names of three games' sources for one picture, and names that are
/// nobody's.
#[test]
fn engine_pictures_are_known_by_name() {
    let flat = |name: &str| engine_role(name, TextureKind::D2);
    for (name, role) in [
        ("albedo_texture", ExternTexture::Albedo),
        ("ps_view_albedo_texture", ExternTexture::Albedo),
        ("normal_texture", ExternTexture::Normal),
        ("scene_ldr_texture", ExternTexture::SceneColor),
        ("tex_ldr_buffer", ExternTexture::SceneColor),
        ("sceneTexture_texture", ExternTexture::CamoSource),
        ("psDepthSampler_texture", ExternTexture::Depth),
        ("k_vs_sampler_atm_fog_table", ExternTexture::FogTable),
        ("vs_atmosphere_fog_table_texture", ExternTexture::FogTable),
        ("lightprobe_texture_array", ExternTexture::LightmapDirection),
        ("ps_bsp_lightprobe_hdr_color_texture", ExternTexture::LightmapIntensity),
        ("dynamic_environment_map_1", ExternTexture::DynamicCube1),
    ] {
        assert_eq!(flat(name), Some(role), "{name}");
    }
    assert_eq!(engine_role("k_vs_sampler_atm_fog_table", TextureKind::D3), None, "a table of another shape is no fog table");
    assert_eq!(flat("base_map"), None);
}

#[test]
fn reach_binds_the_vertex_wetness_extern_as_a_point_sampled_bitmap() {
    let (origin, name) = blam_shade::interface::texture_binding_name("GlobalTexture_k_vs_sampler_per_vertex_wetness");
    assert_eq!(origin, blam_shade::interface::TextureOrigin::Global);
    assert_eq!(engine_role(name, TextureKind::D2), Some(ExternTexture::VertexWetness));
    assert_eq!(engine_role(name, TextureKind::D3), None);
    assert_eq!(role_sampler(ExternTexture::VertexWetness), Some(SamplerState::point_clamp()));
}

#[test]
fn halo4_lightmap_externs_use_the_engine_samplers() {
    let point = SamplerState::point_clamp();
    let bilinear = SamplerState::bilinear_clamp();
    for (name, kind, role, sampler) in [
        ("ps_bsp_lightprobe_hdr_color_texture", TextureKind::D2Array, ExternTexture::LightmapIntensity, bilinear),
        ("ps_bsp_lightprobe_dir_and_bandwidth_texture", TextureKind::D2Array, ExternTexture::LightmapDirection, bilinear),
        ("ps_bsp_lightprobe_analytic_texture", TextureKind::D2, ExternTexture::LightmapAnalytic, bilinear),
        ("ps_bsp_lightprobe_hybrid_refinement_texture", TextureKind::D2, ExternTexture::LightmapRefinement, bilinear),
        ("ps_lightmap_sharpen_falloff_texture", TextureKind::D2, ExternTexture::SharpenFalloff, bilinear),
        ("ps_bsp_lightprobe_hybrid_overlay_micro_texture", TextureKind::D2, ExternTexture::LightmapOverlayMicro, point),
        ("ps_bsp_lightprobe_hybrid_overlay_macro_texture", TextureKind::D2, ExternTexture::LightmapOverlayMacro, point),
        ("vs_bsp_lightprobe_data_texture", TextureKind::D2Array, ExternTexture::VertexLight, point),
        ("vs_bsp_lightprobe_ao_data_texture", TextureKind::D2Array, ExternTexture::VertexOcclusion, point),
    ] {
        assert_eq!(engine_role(name, kind), Some(role), "{name}");
        assert_eq!(role_sampler(role), Some(sampler), "{name}");
    }
}

#[test]
fn a_pixel_stage_never_writes_a_missing_target() {
    let mut state = PassState { write_mask: [7, 7, 15, 0], ..PassState::opaque() };
    let source = StageSource::Glsl {
        source: Arc::from("layout(location = 0) out vec4 o_target0;\nlayout(location = 2) out vec4 o_target2;"),
        fragment: true,
    };
    mask_unwritten_targets(&mut state, Some(&source));
    assert_eq!(state.write_mask, [7, 0, 15, 0]);
    mask_unwritten_targets(&mut state, None);
    assert_eq!(state.write_mask, [0; 4]);
}

/// `GetEntrypointRenderPhaseMask`: albedo, light and single pass each run the
/// functions of their phase; a technique outside the three runs all.
#[test]
fn a_technique_runs_the_functions_of_its_phase() {
    for (technique, phases) in [
        ("albedo", 1),
        ("static_per_pixel", 2),
        ("midnight_spotlight", 2),
        ("single_pass_as_decal", 4),
        ("single_pass_single_probe", 4),
        ("shadow_generate", 0),
        ("active_camo", 0),
        ("1", 1),
        ("2", 2),
        ("0", 0),
    ] {
        assert_eq!(phase_mask(technique), phases, "{technique}");
    }
}

/// Halo 4's sources write a parameter's name with capitals and put `Texture`
/// behind it.
#[test]
fn a_texture_is_called_as_its_parameter() {
    assert!(names_texture("control_map_SpGlRfTexture", "control_map_spglrf"));
    assert!(!names_texture("control_map_SpGlRf", "control_map_spglrf"));
    assert!(!names_texture("color_mapTexture", "color"), "the longer name is another parameter");
    assert!(!names_texture("color", "color_map"));
}
