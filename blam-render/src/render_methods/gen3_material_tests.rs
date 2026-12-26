//! What a material of the later games makes of a shader: the passes of one a
//! game, what an edit costs, and the rules that go by a name.
//!
//! The tests of the first two kinds read an editing kit and skip without it.

use std::sync::Arc;

use blam_shade::interface::{BlockLifetime, TextureKind, ValueType};
use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_shade::stage::StageSource;
use blam_sim::render_methods::render_method_forms::{
    BitmapUse, DefaultImage, ExternTexture, FinishedMaterial, FinishedParameter, FinishedRenderMethod, MethodPlace,
};
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_sim::tag_files::test_kits::kit;
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags::{OpenTag, OpenTags, TagFieldData, TagFile, TagStore, TagVersion};
use blam_tags::render_method::{AlphaBlendMode, GlobalRenderMethodFlags};

use crate::cache::texture_table::TextureTable;
use crate::main::load_pool::RequestSink;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::PassState;
use crate::render::render_object_model::PrtKind;
use crate::render::render_structure::LightKind;
use crate::render::render_world::MaterialStores;
use crate::render_methods::dressed::{Dressed, EntryRest};
use crate::render_methods::gen3_entries::{ALBEDO, DECAL, EntrySpec, H4_OBJECT, HALO3_DECAL, HALO3_OBJECT, LIT, ODST_OBJECT, REACH_OBJECT};
use crate::render_methods::gen3_material::{Gen3Material, MaterialChange, baked_constant, engine_role, mask_unwritten_targets, names_texture, phase_mask, role_sampler, studio_turned_node};
use crate::render_methods::material_build::{PassStore, SurfaceInputs};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render_methods::render_method_submit::{EntryName, MaterialPasses, PassRef, VertexKind, ViewVariant};

/// A kit with the stores a load has.
struct Bench {
    game: GameId,
    tags: Tags,
    stores: MaterialStores,
}

impl Bench {
    fn of(game: GameId) -> Option<Self> {
        Some(Self::over(game, kit(game)?))
    }

    /// `game`'s kit with the unsaved tags `documents` makes open over its
    /// files, each in the place of the file of its name.
    fn with_documents(game: GameId, documents: impl FnOnce(&Tags) -> Vec<([u8; 4], &'static str, TagFile)>) -> Option<Self> {
        let kit = kit(game)?;
        let open = OpenTags::default();
        for (id, (group, name, tag)) in (1u64..).zip(documents(&kit.tags())) {
            let key = kit.tags().key((&group, name)).unwrap_or_else(|why| panic!("{name}: {why}"));
            open.set(key, OpenTag { tag: Arc::new(tag), version: TagVersion::Document { id, revision: 0 } });
        }
        let store = TagStore::new(Arc::clone(kit.store().backend()), kit.store().instances().clone(), open);
        Some(Self::over(game, TagKit::new(store, kit.definitions_root().into(), kit.forms().clone())))
    }

    fn over(game: GameId, kit: TagKit) -> Self {
        let tags = kit.tags();
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        Self { game, tags, stores }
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
        ("tex_ldr_buffer_texture", ExternTexture::SceneColor),
        ("tex_depth_buffer_texture", ExternTexture::Depth),
        ("sceneTexture_texture", ExternTexture::CamoSource),
        ("psDepthSampler_texture", ExternTexture::Depth),
        ("k_vs_sampler_atm_fog_table", ExternTexture::FogTable),
        ("vs_atmosphere_fog_table_texture", ExternTexture::FogTable),
        ("lightprobe_texture_array", ExternTexture::LightmapDirection),
        ("ps_bsp_lightprobe_hdr_color_texture", ExternTexture::LightmapIntensity),
        ("dynamic_environment_map_1", ExternTexture::DynamicCube1),
        ("tex_ripple_buffer_slope_height_vs_texture", ExternTexture::RippleSlope),
        ("tex_ripple_buffer_slope_height_ps_texture", ExternTexture::RippleSlope),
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

/// Light Follows Camera turns a Halo 4 hologram's rig about the vertical by the
/// eye's heading; the Default light and no light leave the node as it is.
#[test]
fn a_hologram_rig_turns_with_the_studio_light() {
    let rows = [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 6.0], [0.0, 0.0, 1.0, 7.0]];
    // Looking down -y, so the eye stands at +y: a quarter turn.
    let forward = [0.0, -1.0, 0.0];
    assert_eq!(studio_turned_node(rows, None, forward), rows);
    assert_eq!(studio_turned_node(rows, Some([0.0; 3]), forward), rows);
    let turned = studio_turned_node(rows, Some([-0.4, 0.7, 0.6]), forward);
    let want = [[0.0, -1.0, 0.0, 5.0], [1.0, 0.0, 0.0, 6.0], [0.0, 0.0, 1.0, 7.0]];
    for (got, want) in turned.as_flattened().iter().zip(want.as_flattened()) {
        assert!((got - want).abs() < 1e-6, "{turned:?}");
    }
}

/// Halo 4: a material with holes casts through its own `shadow_generate`, whose
/// pixel stage cuts the holes out; a solid one's technique writes its depth
/// alone. The kit's shaders say which: Valhalla's leaves and the cruise
/// missile's hull.
#[test]
fn halo4_foliage_casts_through_its_own_alpha_tested_shadow_generate() {
    use crate::render::render_shadow_pass::SHADOW_GENERATE;
    let Some(bench) = Bench::of(GameId::Halo4) else { return };
    let made = |name: &str| {
        let form = bench.tags.runtime::<FinishedMaterial>((b"mat ", name), &MethodPlace::Tag).unwrap_or_else(|error| panic!("{name}: {error}"));
        bench.made(&SurfaceShader::Material(form), H4_OBJECT)
    };
    let leaves = made(r"levels\multi\z11_valhalla\materials\tree_valhalla_leaves");
    let pass = leaves.pass(SHADOW_GENERATE, VertexKind::Skinned).expect("the leaves cast");
    let fragment = pass.fragment.as_ref().expect("the leaves' caster has a pixel stage");
    assert!(fragment.source().text().contains("discard"), "it cuts out the holes");

    let solid = made(r"objects\vehicles\remote_vehicles\rv_cruise_missile\shaders\rv_cruise_missile");
    let pass = solid.pass(SHADOW_GENERATE, VertexKind::Skinned).expect("a solid material casts too");
    assert!(pass.fragment.is_none(), "a solid caster writes its depth alone");
}

/// Halo 3 and ODST draw every opaque part into a shadow map with its shader's
/// own `shadow_generate`, one without holes too: that one by its depth alone.
/// The marine's equipment and the grounds have no alpha test.
#[test]
fn a_solid_part_of_halo3_and_odst_casts_with_its_own_shadow_generate() {
    use crate::render::render_lightmap_shadows::Halo3Casters;
    use crate::render::render_instance::DrawableTags;
    use crate::render::render_mesh::MeshPart;
    use crate::render::render_shadow_pass::{CasterRules, CasterShape, SHADOW_GENERATE};
    use crate::render_methods::gen3_entries::{HALO3_STRUCTURE, ODST_STRUCTURE};
    use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

    type Lists = (&'static [EntrySpec], &'static [EntrySpec]);
    let games: [(GameId, &str, Lists); 2] = [
        (GameId::Halo3, r"objects\levels\multi\isolation\shaders\cust_wall", (HALO3_OBJECT, HALO3_STRUCTURE)),
        (GameId::Halo3Odst, r"levels\atlas\sc110\shaders\park_bowl_1", (ODST_OBJECT, ODST_STRUCTURE)),
    ];
    for (game, ground, (object, structure)) in games {
        let Some(bench) = Bench::of(game) else { continue };
        let parts = [(*b"rmsh", EQUIPMENT, object, VertexKind::Skinned), (*b"rmtr", ground, structure, VertexKind::World)];
        for (group, name, entries, vertex) in parts {
            let material = bench.made(&surface(&bench.method(group, name)), entries);
            let pass = material.pass(SHADOW_GENERATE, vertex).unwrap_or_else(|| panic!("{game:?} {name}: no caster pass"));
            assert!(pass.fragment.is_none(), "{game:?} {name}: a solid caster writes its depth alone");
            assert!(pass.state.depth_write, "{game:?} {name}");
            let entry = MaterialEntry { passes: material, origin: None, wants_scope_camera: false };
            let shape = Halo3Casters.shape(&entry, &MeshPart::new(0, 3, MaterialId(0)), DrawableTags::OBJECT);
            assert_eq!(shape, Some(CasterShape::Cutout), "{game:?} {name}");
        }
    }
}

/// The levels' rain blockers are drawn into the shelter map with their own
/// material's `shadow_generate`. `invis` adds and has no holes: it casts all
/// the same, by its depth alone.
#[test]
fn a_rain_blocker_of_reach_casts_with_its_own_shadow_generate() {
    use crate::render::render_shadow_pass::SHADOW_GENERATE;
    use crate::render_methods::gen3_entries::REACH_RAIN_BLOCKER;

    let Some(bench) = Bench::of(GameId::HaloReach) else { return };
    let method = bench.method(*b"rmsh", r"levels\shared\shaders\simple\invis");
    assert_ne!(method.blend, AlphaBlendMode::Opaque, "it is a blended surface");
    let material = bench.made(&surface(&method), REACH_RAIN_BLOCKER);
    let pass = material.pass(SHADOW_GENERATE, VertexKind::Rigid).expect("the blocker casts");
    assert!(pass.fragment.is_none(), "a solid caster writes its depth alone");
    assert!(pass.state.depth_write);
}

/// Rescue's vertex-lit foliage is single-pass: it draws in the albedo pass
/// alone, writing its depth, and no light or shadow pass takes it
/// (`part_is_renderable_for_pass`, Halo 4 Sapien 0x140C28C40). On an instance
/// its albedo reads the vertex light. Valhalla's alpha-tested leaves, the
/// control, keep their two passes.
#[test]
fn rescue_vertex_lit_foliage_draws_in_the_albedo_pass_alone() {
    use crate::render::render_shadow_pass::SHADOW_GENERATE;
    use crate::render_methods::gen3_entries::{H4_STRUCTURE, SPOTLIGHT};
    let Some(bench) = Bench::of(GameId::Halo4) else { return };
    let form = |name: &str| bench.tags.runtime::<FinishedMaterial>((b"mat ", name), &MethodPlace::Tag).unwrap_or_else(|error| panic!("{name}: {error}"));
    let foliage = form(r"environments\shared\materials\jungle\jungle_plant_whispfern_wind");
    assert!(foliage.submit.draws_albedo_only(), "the material is single-pass");
    let leaves = form(r"levels\multi\z11_valhalla\materials\tree_valhalla_leaves");
    assert!(!leaves.submit.draws_albedo_only(), "control: alpha-tested foliage keeps two passes");

    let shader = SurfaceShader::Material(foliage);
    let session = bench.stores.session(&bench.tags);
    let cx = bench.stores.build(bench.game, &bench.tags, &session);
    let placed = Gen3Material::new(&cx, &shader, H4_STRUCTURE, LightKind::PerVertex, PrtKind::None, SurfaceInputs::default()).expect("the albedo translates");
    for vertex in [VertexKind::World, VertexKind::Rigid] {
        let albedo = placed.pass(ALBEDO, vertex).unwrap_or_else(|| panic!("{vertex:?}: an albedo pass"));
        assert!(albedo.state.depth_write, "{vertex:?}");
        for entry in [LIT, SPOTLIGHT] {
            assert!(placed.pass(entry, vertex).is_none(), "{vertex:?}: no {entry:?}");
        }
    }
    let interface = placed.pass(ALBEDO, VertexKind::Rigid).and_then(|pass| pass.interface.clone()).expect("a translated pass");
    assert!(interface.textures.iter().any(|binding| binding.name.contains("vs_bsp_lightprobe_data")), "an instance reads its vertex light");

    let object = bench.made(&shader, H4_OBJECT);
    assert!(object.pass(ALBEDO, VertexKind::Skinned).is_some_and(|pass| pass.state.depth_write));
    for entry in [LIT, SHADOW_GENERATE, SPOTLIGHT] {
        assert!(object.pass(entry, VertexKind::Skinned).is_none(), "an object's part: no {entry:?}");
    }
}

/// Reach's water binds each map its options declare to the bitmap the method
/// names: `forge_halo_ocean_water` (reflection `static`, foam `paint`) its
/// environment map and both foam maps. A map its options leave out shows no
/// bitmap of the tag's: the ocean names bump maps that its `default`
/// waveshape does not declare (only `waveshape_bump` does), and m70's molten
/// metal (waveshape `default`, reflection and foam `none`) names stale ones.
#[test]
fn reach_water_layer_binds_the_maps_its_options_declare() {
    use crate::render_methods::gen3_entries::REACH_WATER;
    const OCEAN: &str = r"levels\multi\forge_halo\shaders\water\forge_halo_ocean_water";
    const MOLTEN: &str = r"levels\solo\m70\shaders\water\m70_molten_metal";
    let Some(bench) = Bench::of(GameId::HaloReach) else { return };
    let bound = |path: &str| -> Vec<(String, Option<blam_tags::TagKey>)> {
        let material = bench.made(&surface(&bench.method(*b"rmw ", path)), REACH_WATER);
        let mut found = Vec::new();
        for (entry, vertex, _) in passes(&material) {
            let plan = material.entry(entry, vertex).expect("the pass's plan");
            let interface = plan.pass.interface.as_deref().expect("a translated pass");
            for (binding, picture) in interface.textures.iter().zip(plan.first_pictures()) {
                found.push((binding.name.clone(), picture.and_then(|picture| picture.key.tag().cloned())));
            }
        }
        assert!(!found.is_empty(), "{path}: a pass reads textures");
        found
    };
    let of = |bound: &[(String, Option<blam_tags::TagKey>)], name: &str| -> Vec<Option<blam_tags::TagKey>> {
        let name = format!("UserParameterTexture_{name}");
        bound.iter().filter(|(known, _)| *known == name).map(|(_, key)| key.clone()).collect()
    };
    let ocean = bound(OCEAN);
    for (name, bitmap) in [
        ("environment_map", r"levels\multi\forge_halo\bitmaps\forge_halo_cubemap_ocean"),
        ("foam_texture", r"levels\multi\forge_halo\bitmaps\water\big_foam"),
        ("foam_texture_detail", r"levels\multi\forge_halo\bitmaps\water\forge_halo_foam_alt_foam"),
    ] {
        let wanted = bench.tags.key((b"bitm", bitmap)).unwrap_or_else(|why| panic!("{bitmap}: {why}"));
        let keys = of(&ocean, name);
        assert!(!keys.is_empty(), "the ocean's passes read its declared {name}");
        assert!(keys.iter().all(|key| key.as_ref() == Some(&wanted)), "the ocean's {name}: {keys:?}");
    }
    for name in ["bump_map", "bump_detail_map"] {
        assert!(of(&ocean, name).iter().all(Option::is_none), "control: the ocean names its {name} but does not declare it");
    }
    let molten = bound(MOLTEN);
    for name in ["bump_map", "bump_detail_map", "foam_texture", "foam_texture_detail", "environment_map"] {
        assert!(of(&molten, name).iter().all(Option::is_none), "m70's undeclared {name}");
    }
}

/// With each game's kit: every pass of a material binds at most
/// [`MAX_SAMPLERS`] samplers. A sampled texture has one of its own, and a pass
/// that samples more shares them by state. The Halo 3, ODST and Reach
/// candidates read 13 textures at most
/// ([`lightmapped_surfaces_of_many_textures_draw`] has the larger ones). Halo 4
/// and Halo 2 Anniversary declare textures from 16 on without a sampler
/// (`next_texture_only.fxh`), so there at least one candidate must read past 16
/// textures, or the case is not covered: the layered terrains and the water
/// with the most bitmap parameters of their kits.
///
/// [`MAX_SAMPLERS`]: blam_shade::interface::MAX_SAMPLERS
#[test]
fn sampler_groups_fit_every_kit_material_pass() {
    use std::collections::BTreeSet;

    use blam_shade::interface::MAX_SAMPLERS;
    use crate::render_methods::gen3_entries::{H4_OBJECT, H4_WATER_WITH_RIPPLES, HALO3_STRUCTURE, ODST_STRUCTURE, REACH_WATER};

    type Sweep = (GameId, [u8; 4], &'static [&'static str], &'static [EntrySpec]);
    let methods: [Sweep; 3] = [
        (GameId::Halo3, *b"rmtr", &[
            r"levels\dlc\bunkerworld\shaders\nature\ground",
            r"objects\levels\multi\isolation\shaders\cust_wall",
            r"levels\multi\s3d_lockout\shaders\lct_lava_ground_blend_01a",
            r"levels\multi\s3d_lockout\shaders\main_wall_blend_01",
        ], HALO3_STRUCTURE),
        (GameId::Halo3Odst, *b"rmtr", &[r"levels\atlas\sc110\shaders\park_bowl_1"], ODST_STRUCTURE),
        (GameId::HaloReach, *b"rmw ", &[r"levels\solo\m70\shaders\water\m70_molten_metal"], REACH_WATER),
    ];
    let materials: [(GameId, &str, &'static [EntrySpec]); 9] = [
        (GameId::Halo4, r"environments\multi\covenant\cov_teleport_pod_001_mp\cov_teleport_pod_001_mp_metal", H4_OBJECT),
        // `srf_ca_layered_three_height_detailnormalx2`: 12 bitmaps.
        (GameId::Halo4, r"levels\multi\ca_forge_bonanza\shaders\ca_bonanza_terrain01", H4_OBJECT),
        // `water_complete`: 11 bitmaps, and the water's own targets.
        (GameId::Halo4, r"environments\shared\materials\desert\desert_river", H4_WATER_WITH_RIPPLES),
        (GameId::Halo2Amp, r"environments\shared\crates\unsc\unsc_fuel_canister\material\unsc_fuel_canister_dmg", H4_OBJECT),
        // `srf_pbr_ca_terrain_macrocolor_paintrough_on_alpha`: 12 bitmaps.
        (GameId::Halo2Amp, r"levels\sway\ca_relic\materials\natural\ca_relic_terrain_section_1", H4_OBJECT),
        // The same terrain blended (`..._vertalpha_clip_paintrough_on_alpha_blend`, 12).
        (GameId::Halo2Amp, r"levels\sway\ca_relic\materials\natural\ca_relic_terrain_section_1_skirt", H4_OBJECT),
        // `srf_pbr_rock_detail2_world_grime_water_sparkle`: 12, with world-space maps.
        (GameId::Halo2Amp, r"levels\sway\ca_sanctuary\materials\rocks\h2a_sanctuary_cliffwall", H4_OBJECT),
        // `srf_pbr_rock_world_grime_up_vrough_water`.
        (GameId::Halo2Amp, r"levels\sway\ca_sanctuary\materials\rocks\ca_sanctuary_rockflat_water", H4_OBJECT),
        // `srf_pbr_ice_up_detail_parallax`: 11, with parallax.
        (GameId::Halo2Amp, r"levels\sway\ca_lockout\materials\ca_lockout_icecliff", H4_OBJECT),
    ];
    let passes_sixteen = |game: GameId| matches!(game, GameId::Halo4 | GameId::Halo2Amp);
    let mut made = Vec::new();
    for (game, group, names, entries) in methods {
        let Some(bench) = Bench::of(game) else { continue };
        for &name in names {
            let shader = surface(&bench.method(group, name));
            made.push((game, name, bench.made(&shader, entries)));
        }
    }
    for (game, name, entries) in materials {
        let Some(bench) = Bench::of(game) else { continue };
        let form = bench.tags.runtime::<FinishedMaterial>((b"mat ", name), &MethodPlace::Tag).unwrap_or_else(|error| panic!("{name}: {error}"));
        made.push((game, name, bench.made(&SurfaceShader::Material(form), entries)));
    }
    // No material shader of the H2A kit declares more than 12 textures of its
    // own (its passes read 16 at most), so the case is the cliffwall's shader,
    // unsaved, with its up-facing layer on as well: 14 of its own.
    const CLIFF_SHADER: &str = r"shaders\material_shaders\materials\srf_pbr_rock_detail2_world_grime_water_sparkle";
    const CLIFFWALL: &str = r"levels\sway\ca_sanctuary\materials\rocks\h2a_sanctuary_cliffwall";
    let edited = Bench::with_documents(GameId::Halo2Amp, |tags| {
        let mut shader = TagFile::clone(&tags.raw((b"mats", CLIFF_SHADER)).unwrap_or_else(|why| panic!("{CLIFF_SHADER}: {why}")));
        let main = shader
            .root()
            .elements("source shader files")
            .into_iter()
            .position(|file| file.read_long_string("shader path").is_some_and(|path| path.ends_with("srf_pbr_rock_detail2_world_grime_water_sparkle.fx")))
            .expect("the effect's own file");
        let data = format!("source shader files[{main}]/shader data");
        let text = shader.root().field_path(&data).and_then(|field| field.as_data().map(<[u8]>::to_vec)).expect("the effect's text");
        let mut with_up = b"#define USE_UPFACING_LAYER\r\n".to_vec();
        with_up.extend_from_slice(&text);
        shader.root_mut().field_path_mut(&data).expect("the effect's text").set(TagFieldData::Data(with_up)).expect("text");
        vec![(*b"mats", CLIFF_SHADER, shader)]
    });
    if let Some(bench) = edited {
        let form = bench.tags.runtime::<FinishedMaterial>((b"mat ", CLIFFWALL), &MethodPlace::Tag).unwrap_or_else(|error| panic!("{CLIFFWALL}: {error}"));
        made.push((GameId::Halo2Amp, "h2a_sanctuary_cliffwall, its shader's up-facing layer on", bench.made(&SurfaceShader::Material(form), H4_OBJECT)));
    }
    let mut most: Vec<(GameId, &str, usize)> = Vec::new();
    for (game, name, material) in made {
        let mut textures = 0;
        for (entry, _, pass) in passes(&material) {
            let interface = pass.interface.as_deref().expect("a translated pass");
            textures = textures.max(interface.textures.len());
            let samplers = interface.samplers.len();
            assert!(samplers <= MAX_SAMPLERS as usize, "{game:?} {name}, {entry:?}: {samplers} samplers");
        }
        most.push((game, name, textures));
    }
    let games: BTreeSet<GameId> = most.iter().map(|(game, ..)| *game).filter(|game| passes_sixteen(*game)).collect();
    for game in games {
        let of_game: Vec<_> = most.iter().filter(|(of, ..)| *of == game).map(|(_, name, textures)| (*name, *textures)).collect();
        assert!(
            of_game.iter().any(|(_, textures)| *textures > MAX_SAMPLERS as usize),
            "{game:?}: no pass of {of_game:?} reads more than {MAX_SAMPLERS} textures"
        );
    }
}

/// With Halo 4's kit: only the entries of a rippled water read the ripples, its
/// color their slope and the vertices of both their height.
#[test]
fn halo4_water_reads_the_ripples_only_in_its_rippled_entries() {
    use crate::render_methods::gen3_entries::{H4_WATER_WITH_RIPPLES, WATER, WATER_DEPTH, WATER_DEPTH_RIPPLES, WATER_RIPPLES};

    let Some(bench) = Bench::of(GameId::Halo4) else { return };
    let name = r"environments\shared\materials\desert\desert_river";
    let form = bench.tags.runtime::<FinishedMaterial>((b"mat ", name), &MethodPlace::Tag).unwrap_or_else(|error| panic!("{name}: {error}"));
    let material = bench.made(&SurfaceShader::Material(form), H4_WATER_WITH_RIPPLES);
    // The calm entries' code still names the picture, behind a constant.
    for (entry, rippled) in [(WATER, false), (WATER_DEPTH, false), (WATER_RIPPLES, true), (WATER_DEPTH_RIPPLES, true)] {
        assert_eq!(material.entry_reads(entry, VertexKind::World, ExternTexture::RippleSlope), rippled, "{entry:?}");
    }
}

/// With each game's kit: the lightmapped surfaces that read the most textures
/// have their pass. They read 17, of which the game's own shaders sample 14
/// (Halo 3's template `_7_2_0_2_1_2_0_3_1_0`, whose albedo and normal are
/// loaded) and 15 (Reach's `_5_4_0_1_1_1_9`, whose per-vertex wetness is).
#[test]
fn lightmapped_surfaces_of_many_textures_draw() {
    use blam_shade::interface::MAX_SAMPLERS;
    use crate::render_methods::gen3_entries::{HALO3_STRUCTURE, ODST_STRUCTURE, REACH_STRUCTURE, SINGLE_PASS_FAR};

    const WATERFALLS: [&str; 4] = [
        r"levels\solo\100_citadel\shaders\water\waterfall_010_long",
        r"levels\solo\100_citadel\shaders\water\waterfall_040_long",
        r"levels\solo\100_citadel\shaders\water\waterfall_040_bottom",
        r"levels\solo\050_floodvoi\shaders\factory_drain_water",
    ];
    type Sweep = (GameId, &'static [&'static str], &'static [EntrySpec], EntryName, &'static str);
    let sweeps: [Sweep; 4] = [
        (GameId::Halo3, &[r"levels\multi\s3d_sky_bridgenew\shaders\sbr_window_02_ext"], HALO3_STRUCTURE, TRANSPARENT_ENTRY, "albedo_texture"),
        (GameId::Halo3, &WATERFALLS, HALO3_STRUCTURE, TRANSPARENT_ENTRY, "albedo_texture"),
        (GameId::Halo3Odst, &WATERFALLS, ODST_STRUCTURE, TRANSPARENT_ENTRY, "albedo_texture"),
        (
            GameId::HaloReach,
            &[r"levels\multi\dlc\dlc_invasion\shaders\terrain\dlc_ice_cliff_illum"],
            REACH_STRUCTURE,
            SINGLE_PASS_FAR,
            "GlobalTexture_k_vs_sampler_per_vertex_wetness",
        ),
    ];
    for (game, names, entries, wanted, loaded) in sweeps {
        let Some(bench) = Bench::of(game) else { continue };
        for &name in names {
            let shader = surface(&bench.method(*b"rmsh", name));
            let session = bench.stores.session(&bench.tags);
            let cx = bench.stores.build(game, &bench.tags, &session);
            let material = Gen3Material::new(&cx, &shader, entries, LightKind::PerPixel, PrtKind::None, SurfaceInputs::default()).expect("a pass is left");
            let pass = passes(&material).into_iter().find(|(entry, ..)| *entry == wanted).unwrap_or_else(|| panic!("{game:?} {name}: no {wanted:?}")).2;
            let interface = pass.interface.as_deref().expect("a translated pass");
            assert!(interface.textures.len() > MAX_SAMPLERS as usize, "{game:?} {name}: control, {} textures", interface.textures.len());
            assert!(interface.samplers.len() <= MAX_SAMPLERS as usize, "{game:?} {name}: {} samplers", interface.samplers.len());
            let slot = interface.textures.iter().find(|binding| binding.name == loaded).unwrap_or_else(|| panic!("{game:?} {name}: no {loaded}")).sampler_slot;
            assert!(interface.samplers.iter().all(|sampler| sampler.slot != slot), "{game:?} {name}: {loaded} is only loaded");
        }
    }
}

/// The declared type picks the list, and the list how a number is kept.
#[test]
fn a_parameter_is_baked_as_the_shader_declares_it() {
    let four = Gen3Value::Integer(4);
    assert_eq!(baked_constant(&four, ValueType::Float), Gen3Value::Floats([4.0; 4]));
    assert_eq!(baked_constant(&four, ValueType::Vec4), Gen3Value::Floats([4.0; 4]));
    assert_eq!(baked_constant(&four, ValueType::Int), four);
    assert_eq!(baked_constant(&Gen3Value::Integer(1), ValueType::UInt), Gen3Value::Integer(1), "a switch");
    let color = Gen3Value::Floats([0.1, 0.2, 0.3, 0.4]);
    assert_eq!(baked_constant(&color, ValueType::Float), color);
}

/// Multilayer halograms divide by `layers_of_4`, which none of these sets: the
/// option's default, an int, reaches the float the shader declares. With 0
/// they drew nothing.
#[test]
fn a_multilayer_halogram_has_its_layers() {
    let games: [(GameId, &str, &'static [EntrySpec]); 3] = [
        (GameId::Halo3, r"objects\halograms\130lb_earth\shaders\guardian_halogram", HALO3_OBJECT),
        (GameId::Halo3Odst, r"levels\atlas\sc130\shaders\oni_wall_of_names_halogram", ODST_OBJECT),
        (GameId::HaloReach, r"objects\multi\shaders\forge_blue_holo", REACH_OBJECT),
    ];
    for (game, name, entries) in games {
        let Some(bench) = Bench::of(game) else { continue };
        let method = bench.method(*b"rmhg", name);
        let material = bench.made(&surface(&method), entries);
        assert_eq!(kept(&material, TRANSPARENT_ENTRY, "UserParameter_layers_of_4"), Some(4.0), "{game}: {name}");
        let two = edited(&method, "layers_of_4", |parameter| parameter.value = Gen3Value::Integer(2));
        assert_eq!(kept(&bench.made(&two, entries), TRANSPARENT_ENTRY, "UserParameter_layers_of_4"), Some(2.0), "{game}: an edit");
    }
}
