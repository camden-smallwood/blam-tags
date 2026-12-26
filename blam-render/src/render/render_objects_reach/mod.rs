//! Reach's model surfaces, shared by placed objects, skies and the studio.

use std::sync::{Arc, LazyLock};

use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_tags::TagReferenceAt;
use blam_tags::game::GameId;
use blam_tags::render_geometry::MeshLighting;
use blam_tags::render_method::GlobalRenderMethodFlags;

use crate::rasterizer::rasterizer_states::{CompareKey, PassState};
use crate::render::render_mesh::PartKind;
use crate::render::render_object_model::{ModelRules, ModelSpec, PartMaterial, PartRequest, PartRole, PrtKind};
use crate::render::render_structure::LightKind;
use crate::render::render_surface_library::SurfaceKey;
use crate::render::render_world::WorldKind;
use crate::render_methods::dressed::Dressed;
use crate::render_methods::gen3_entries::{EntrySpec, FUR_LIT_WITHOUT_TRANSFER, REACH_OBJECT, REACH_OBJECT_PAGE, ShaderEntry, StateRule};
use crate::render_methods::gen3_material::{Gen3Material, unmade};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, Unmade, made_or_stand_in};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry};

pub mod shield_impact;

static SPEC: ModelSpec = ModelSpec { node_slots: 70, unweighted_slot: true };

const DECAL: u32 = u32::from_be_bytes(*b"rmd ");
const FUR: u32 = u32::from_be_bytes(*b"rmfu");
const FUR_STENCIL: u32 = u32::from_be_bytes(*b"rmfs");

pub(super) const FUR_ALBEDO: EntryName = EntryName("reach_fur_albedo");
pub(super) const FUR_MASK: EntryName = EntryName("reach_fur_mask");
pub(crate) const FUR_LIT: EntryName = EntryName("reach_fur_lit");

/// `c_object_renderer` uses the mesh's transfer data, or its painted color
/// stream on a sky, to select lighting (Sapien 0x140B9DE90).
#[derive(Debug, Clone, Copy)]
pub struct ReachModelRules {
    /// An object page builds the parts lit without transfer for its PRT
    /// switch; a level never draws them and builds none.
    pub world: WorldKind,
}

impl ModelRules for ReachModelRules {
    fn spec(&self) -> &ModelSpec {
        &SPEC
    }

    fn requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        let group = part.shader.and_then(|shader| shader.group);
        let place = ObjectLight::of(part.mesh.lighting, PrtKind::of(GameId::HaloReach, part.mesh)).number();
        let key = SurfaceKey { shader: None, at: MethodPlace::Tag, place };
        let marking = matches!(group, Some(DECAL));
        let role = if marking { PartRole::Decal } else { PartRole::Drawn };
        let kind = if matches!(group, Some(FUR | FUR_STENCIL)) { PartKind::Opaque } else { part.part_kind };
        vec![PartMaterial { key, kind, role }]
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey) -> Option<MaterialEntry> {
        let (light, prt) = ObjectLight::from_number(key.place).binding();
        let group = key.shader.as_ref().map(|shader| shader.group);
        let (entries, state): (&'static [EntrySpec], _) = match (group, self.world) {
            (Some(FUR), WorldKind::Level) => (&FUR_ENTRIES[..FUR_LEVEL_ROWS], Some(fur_depth as fn(EntryName, PassState) -> PassState)),
            (Some(FUR), WorldKind::Object) => (&*FUR_ENTRIES, Some(fur_depth as fn(EntryName, PassState) -> PassState)),
            (Some(FUR_STENCIL), _) => (&*MASK_ENTRIES, None),
            (_, WorldKind::Level) => (REACH_OBJECT, None),
            (_, WorldKind::Object) => (REACH_OBJECT_PAGE, None),
        };
        let mut material = surface_material(cx, key, entries, light, prt, &SurfaceInputs::default())?;
        if let Some(state) = state {
            let mut dressed = Dressed::new(Arc::clone(&material.passes));
            dressed.state = Some(state);
            material.passes = dressed.build();
        }
        Some(material)
    }
}

pub(crate) fn surface_material(
    cx: &MaterialBuild<'_>, key: &SurfaceKey, entries: &'static [EntrySpec], light: LightKind, prt: PrtKind, inputs: &SurfaceInputs,
) -> Option<MaterialEntry> {
    let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
    let shader = surface_shader(cx.tags, slot);
    if let SurfaceShader::Method(form) = &shader
        && form.method.flags.contains(GlobalRenderMethodFlags::OnlyRenderForShields)
    {
        return None;
    }
    // A shader we fail to make draws its group's stand-in, as the game draws
    // one it can't load.
    made_or_stand_in(cx, key.shader.as_ref(), &shader, |shader| {
        let wants_scope_camera = match shader {
            SurfaceShader::Method(form) => form.method.flags.contains(GlobalRenderMethodFlags::CalculateZCamera),
            SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) => false,
            SurfaceShader::Failed { .. } => return Err(Unmade::Nothing),
        };
        let passes = unmade(cx, Gen3Material::new(cx, shader, entries, light, prt, inputs.clone()))?;
        let origin = key.shader.clone().map(|shader| MaterialOrigin { shader, place: key.at.clone() });
        Ok(MaterialEntry { passes, origin, wants_scope_camera })
    })
}

/// Sapien 0x140BDEA90 submits the coat in stencil mode 0x1D and then its mask
/// in mode 0x1E. Later passes submit only the coat again, at equal depth.
///
/// With the PRT switch of an object page off, a coat with transfer is lit as one
/// without it ([`FUR_LIT_WITHOUT_TRANSFER`]). Those rows come last: a level
/// takes the first [`FUR_LEVEL_ROWS`] alone.
static FUR_ENTRIES: LazyLock<[EntrySpec; 6]> = LazyLock::new(|| [
    fur_entry(FUR_ALBEDO, "albedo", StateRule::Stencil(0x1D)),
    EntrySpec { when: |case| case.prt == PrtKind::Ambient, ..fur_entry(FUR_LIT, "static_prt_ambient", StateRule::Lit) },
    fur_entry(FUR_LIT, "static_sh", StateRule::Lit),
    fur_entry(FUR_LIT, "static_per_vertex", StateRule::Lit),
    EntrySpec { when: |case| case.prt == PrtKind::Ambient, ..fur_entry(FUR_LIT_WITHOUT_TRANSFER, "static_sh", StateRule::Lit) },
    EntrySpec { when: |case| case.prt == PrtKind::Ambient, ..fur_entry(FUR_LIT_WITHOUT_TRANSFER, "static_per_vertex", StateRule::Lit) },
]);
const FUR_LEVEL_ROWS: usize = 4;
static MASK_ENTRIES: LazyLock<[EntrySpec; 1]> = LazyLock::new(|| [fur_entry(FUR_MASK, "default", StateRule::Stencil(0x1E))]);

fn fur_entry(entry: EntryName, name: &'static str, state: StateRule) -> EntrySpec {
    EntrySpec { entry, shader: ShaderEntry::Method { entry: name, own_albedo: false }, state, when: |_| true, ..REACH_OBJECT[0] }
}

fn fur_depth(entry: EntryName, state: PassState) -> PassState {
    if entry == FUR_LIT || entry == FUR_LIT_WITHOUT_TRANSFER {
        PassState { depth_compare: CompareKey::new(wgpu::CompareFunction::Equal), ..state }
    } else {
        state
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjectLight {
    Probe,
    Ambient,
    Painted,
}

impl ObjectLight {
    fn of(lighting: MeshLighting, prt: PrtKind) -> Self {
        match (lighting, prt) {
            (MeshLighting::VertexColor, _) => Self::Painted,
            (MeshLighting::Probe | MeshLighting::Prt(_), PrtKind::Ambient) => Self::Ambient,
            (MeshLighting::Probe | MeshLighting::Prt(_), PrtKind::None | PrtKind::Halo2 | PrtKind::Linear | PrtKind::Quadratic) => Self::Probe,
        }
    }

    fn number(self) -> u32 {
        match self {
            Self::Probe => 0,
            Self::Ambient => 1,
            Self::Painted => 2,
        }
    }

    fn from_number(number: u32) -> Self {
        match number {
            1 => Self::Ambient,
            2 => Self::Painted,
            _ => Self::Probe,
        }
    }

    fn binding(self) -> (LightKind, PrtKind) {
        match self {
            Self::Probe => (LightKind::Probe, PrtKind::None),
            Self::Ambient => (LightKind::Probe, PrtKind::Ambient),
            Self::Painted => (LightKind::PerVertex, PrtKind::None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::render_geometry::Transfer;

    #[test]
    fn reach_models_distinguish_ambient_transfer_and_painted_colors() {
        let light = |lighting, prt| {
            let selected = ObjectLight::of(lighting, prt);
            ObjectLight::from_number(selected.number()).binding()
        };
        assert_eq!(light(MeshLighting::VertexColor, PrtKind::Ambient), (LightKind::PerVertex, PrtKind::None));
        assert_eq!(light(MeshLighting::Prt(Transfer::Ambient), PrtKind::Ambient), (LightKind::Probe, PrtKind::Ambient));
        assert_eq!(light(MeshLighting::Prt(Transfer::Quadratic), PrtKind::Quadratic), (LightKind::Probe, PrtKind::None));
    }

    /// The PRT switch is an object page's: a level's objects and fur coats
    /// build nothing lit without transfer, an object page's do.
    #[test]
    fn only_an_object_page_builds_the_parts_without_transfer() {
        use crate::render_methods::gen3_entries::{LIT_WITHOUT_TRANSFER, SINGLE_PASS_WITHOUT_TRANSFER, TRANSPARENT_WITHOUT_TRANSFER};
        let without = [LIT_WITHOUT_TRANSFER, SINGLE_PASS_WITHOUT_TRANSFER, TRANSPARENT_WITHOUT_TRANSFER, FUR_LIT_WITHOUT_TRANSFER];
        let has_any = |list: &[EntrySpec]| list.iter().any(|spec| without.contains(&spec.entry));
        assert!(!has_any(REACH_OBJECT), "a level's objects");
        assert!(has_any(REACH_OBJECT_PAGE), "an object page's");
        assert!(!has_any(&FUR_ENTRIES[..FUR_LEVEL_ROWS]), "a level's fur");
        assert!(FUR_ENTRIES[FUR_LEVEL_ROWS..].iter().all(|spec| spec.entry == FUR_LIT_WITHOUT_TRANSFER), "an object page's fur");
        let rest = REACH_OBJECT_PAGE.iter().filter(|spec| !without.contains(&spec.entry)).count();
        assert_eq!(rest, REACH_OBJECT.len(), "everything else is the same");
    }

    /// With `BLAM_TEST_HREK`: a part whose shader is `only render for shields`
    /// is the shield's alone (`render_model_postprocess` makes it a shield
    /// part), so the ordinary passes build no material for it, in a level and
    /// on an object page alike. The shader is the Spartan armor's, as an open
    /// document with the flag set; the control is the same shader without it.
    #[test]
    fn a_shields_parts_leave_the_ordinary_passes_once_materials_are_known() {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::tag_files::{TagKit, test_kits};
        use blam_tags::{OpenTag, OpenTags, TagFile, TagStore, TagVersion};

        use crate::cache::texture_table::TextureTable;
        use crate::main::load_pool::RequestSink;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        const SPARTAN: &str = r"objects\characters\spartans\shaders\spartan_armor";
        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let original = kit.tags().raw((b"rmsh", SPARTAN)).unwrap_or_else(|why| panic!("{SPARTAN}: {why}"));
        let key = kit.tags().key((b"rmsh", SPARTAN)).expect("a key");
        for (id, shield_only) in [(1u64, false), (2, true)] {
            let mut shader = TagFile::clone(&original);
            {
                let mut root = shader.root_mut();
                let mut method = root.field_mut("render_method").expect("the render method it inherits");
                let mut method = method.as_struct_mut().expect("a struct");
                assert_eq!(method.set_flags("shader flags", &["only render for shields"], shield_only), 1, "the flag is written");
            }
            let open = OpenTags::default();
            open.set(key.clone(), OpenTag { tag: Arc::new(shader), version: TagVersion::Document { id, revision: 0 } });
            let store = TagStore::new(Arc::clone(kit.store().backend()), kit.store().instances().clone(), open);
            let document = TagKit::new(store, kit.definitions_root().into(), kit.forms().clone());
            let tags = document.tags();
            let stores = MaterialStores {
                shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
                passes: PassStore::default(),
                textures: TextureTable::new(document),
                anisotropy_level: 1.0,
                sink: RequestSink::none(),
            };
            let session = stores.session(&tags);
            let cx = stores.build(GameId::HaloReach, &tags, &session);
            let surface = SurfaceKey { shader: Some(key.clone()), at: MethodPlace::Tag, place: ObjectLight::Probe.number() };
            for world in [WorldKind::Level, WorldKind::Object] {
                let made = ReachModelRules { world }.material(&cx, &surface);
                assert_eq!(made.is_none(), shield_only, "{world:?}: shield only {shield_only}");
            }
        }
    }
}
