//! What Halo 3's and ODST's objects draw with: which material a part of a
//! model asks for, and how it is made. The meshes are the common builder's
//! ([`render_object_model`](crate::render::render_object_model)), a level's
//! and an object preview's alike.
//!
//! The games pick an object part's lit entry by its **mesh**, not by its
//! shader (`c_object_renderer`'s lighting setup, Halo 3 `0x14085ECB0`, ODST
//! `0x1408D4040`): a mesh with painted vertex colors draws
//! `static_per_vertex_color` (Halo 3 `0x14082DCC0`, ODST `0x1408BA930`), one
//! with a baked transfer stream the `static_prt_*` entry of its order, any
//! other `static_sh`. So one shader on two kinds of mesh is two materials.
//!
//! ODST lists entries of its own (`stipple`, the VISR's, the holograms'), and
//! its empty and missing shaders have other stand-ins. A rule set told the
//! wrong game loses them without an error.

use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_tags::TagReferenceAt;
use blam_tags::game::GameId;
use blam_tags::render_geometry::MeshLighting;
use blam_tags::render_method::GlobalRenderMethodFlags;
use blam_tags_definitions::runtime::TagReference;

use crate::render::render_object_model::{ModelRules, ModelSpec, PartMaterial, PartRequest, PartRole, PrtKind};
use crate::render::render_structure::LightKind;
use crate::render::render_surface_library::SurfaceKey;
use crate::render::render_world::WorldKind;
use crate::render_methods::gen3_entries::{EntrySpec, HALO3_OBJECT, HALO3_OBJECT_PAGE, ODST_OBJECT, ODST_OBJECT_PAGE};
use crate::render_methods::gen3_material::{Gen3Material, unmade};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, Unmade, made_or_stand_in};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::MaterialEntry;

/// The vertex shaders hold 70 node matrices. No mesh of either kit has a
/// vertex without weights, so none needs a slot for them.
static SPEC: ModelSpec = ModelSpec { node_slots: 70, unweighted_slot: false };

/// `shader_decal`: a painted marking.
const DECAL_GROUP: u32 = u32::from_be_bytes(*b"rmd ");

/// The object rules of Halo 3 and, with `odst`, of ODST.
#[derive(Debug, Clone, Copy)]
pub struct Halo3ModelRules {
    pub odst: bool,
    /// An object page builds the parts lit without transfer for its PRT
    /// switch; a level never draws them and builds none.
    pub world: WorldKind,
}

impl Halo3ModelRules {
    fn game(self) -> GameId {
        if self.odst { GameId::Halo3Odst } else { GameId::Halo3 }
    }

    fn entries(self) -> &'static [EntrySpec] {
        match (self.odst, self.world) {
            (false, WorldKind::Level) => HALO3_OBJECT,
            (false, WorldKind::Object) => HALO3_OBJECT_PAGE,
            (true, WorldKind::Level) => ODST_OBJECT,
            (true, WorldKind::Object) => ODST_OBJECT_PAGE,
        }
    }
}

impl ModelRules for Halo3ModelRules {
    fn spec(&self) -> &ModelSpec {
        &SPEC
    }

    fn requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        let light = ObjectLight::of(part.mesh.lighting, PrtKind::of(self.game(), part.mesh));
        // The builder puts the shader's key in.
        let key = SurfaceKey { shader: None, at: MethodPlace::Tag, place: light.place() };
        vec![PartMaterial { key, kind: part.part_kind, role: role(part.shader) }]
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey) -> Option<MaterialEntry> {
        let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
        let shader = surface_shader(cx.tags, slot);
        let light = ObjectLight::from_place(key.place);
        // A shader we fail to make draws its group's stand-in, as the game
        // draws one it can't load.
        made_or_stand_in(cx, key.shader.as_ref(), &shader, |shader| {
            let wants_scope_camera = match shader {
                SurfaceShader::Method(form) => form.method.flags.contains(GlobalRenderMethodFlags::CalculateZCamera),
                SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) => false,
                // It has its note.
                SurfaceShader::Failed { .. } => return Err(Unmade::Nothing),
            };
            let passes = unmade(cx, Gen3Material::new(cx, shader, self.entries(), light.kind(), light.prt(), SurfaceInputs::default()))?;
            let origin = key.shader.clone().map(|shader| MaterialOrigin { shader, place: key.at.clone() });
            Ok(MaterialEntry { passes, origin, wants_scope_camera })
        })
    }
}

/// A decal shader on a model draws in the albedo pass alone, over the
/// object's own stencil, and casts nothing.
fn role(shader: Option<&TagReference>) -> PartRole {
    match shader {
        Some(shader) if shader.group == Some(DECAL_GROUP) => PartRole::Decal,
        Some(_) | None => PartRole::Drawn,
    }
}

/// What lights a mesh of an object: the kind of material it needs, and the
/// number that tells it apart in [`SurfaceKey::place`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum ObjectLight {
    /// The object's probe alone.
    Probe = 0,
    /// The probe over a baked transfer stream of 1, 4 or 9 terms a vertex.
    Ambient = 1,
    Linear = 2,
    Quadratic = 3,
    /// The colors painted on the vertices.
    Painted = 4,
}

impl ObjectLight {
    fn of(lighting: MeshLighting, prt: PrtKind) -> Self {
        match (lighting, prt) {
            (MeshLighting::VertexColor, _) => Self::Painted,
            (MeshLighting::Probe | MeshLighting::Prt(_), PrtKind::Ambient) => Self::Ambient,
            (MeshLighting::Probe | MeshLighting::Prt(_), PrtKind::Linear) => Self::Linear,
            (MeshLighting::Probe | MeshLighting::Prt(_), PrtKind::Quadratic) => Self::Quadratic,
            (MeshLighting::Probe | MeshLighting::Prt(_), PrtKind::None | PrtKind::Halo2) => Self::Probe,
        }
    }

    fn place(self) -> u32 {
        self as u32
    }

    /// Only [`Self::place`] makes the numbers.
    fn from_place(place: u32) -> Self {
        match place {
            1 => Self::Ambient,
            2 => Self::Linear,
            3 => Self::Quadratic,
            4 => Self::Painted,
            _ => Self::Probe,
        }
    }

    fn kind(self) -> LightKind {
        match self {
            Self::Painted => LightKind::PerVertex,
            Self::Probe | Self::Ambient | Self::Linear | Self::Quadratic => LightKind::Probe,
        }
    }

    fn prt(self) -> PrtKind {
        match self {
            Self::Probe | Self::Painted => PrtKind::None,
            Self::Ambient => PrtKind::Ambient,
            Self::Linear => PrtKind::Linear,
            Self::Quadratic => PrtKind::Quadratic,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::render_geometry::Transfer;

    const LIGHTS: [ObjectLight; 5] = [ObjectLight::Probe, ObjectLight::Ambient, ObjectLight::Linear, ObjectLight::Quadratic, ObjectLight::Painted];

    /// The material is made from the number in the key alone.
    #[test]
    fn a_place_names_its_light() {
        for (place, light) in (0..).zip(LIGHTS) {
            assert_eq!(light.place(), place);
            assert_eq!(ObjectLight::from_place(place), light);
        }
    }

    /// Painted colors win over a transfer stream; every order of transfer
    /// draws its own entry.
    #[test]
    fn the_mesh_decides_what_lights_it() {
        let prt = |transfer, kind| ObjectLight::of(MeshLighting::Prt(transfer), kind);
        assert_eq!(prt(Transfer::Ambient, PrtKind::Ambient), ObjectLight::Ambient);
        assert_eq!(prt(Transfer::Linear, PrtKind::Linear), ObjectLight::Linear);
        assert_eq!(prt(Transfer::Quadratic, PrtKind::Quadratic), ObjectLight::Quadratic);
        assert_eq!(ObjectLight::of(MeshLighting::Probe, PrtKind::None), ObjectLight::Probe);
        for kind in [PrtKind::None, PrtKind::Ambient, PrtKind::Quadratic] {
            assert_eq!(ObjectLight::of(MeshLighting::VertexColor, kind), ObjectLight::Painted);
        }
        for light in LIGHTS {
            let painted = light == ObjectLight::Painted;
            assert_eq!(light.kind() == LightKind::PerVertex, painted);
            assert_eq!(light.prt() == PrtKind::None, painted || light == ObjectLight::Probe);
        }
    }

    #[test]
    fn a_decal_shader_makes_a_marking() {
        let shader = |group: &[u8; 4]| TagReference { group: Some(u32::from_be_bytes(*group)), path: r"objects\crate\crate".to_owned() };
        assert_eq!(role(Some(&shader(b"rmd "))), PartRole::Decal);
        assert_eq!(role(Some(&shader(b"rmsh"))), PartRole::Drawn);
        assert_eq!(role(None), PartRole::Drawn);
    }

    #[test]
    fn each_game_draws_from_its_own_list() {
        let [halo3, odst] = [false, true].map(|odst| Halo3ModelRules { odst, world: WorldKind::Level });
        assert_eq!([halo3.game(), odst.game()], [GameId::Halo3, GameId::Halo3Odst]);
        let has = |rules: Halo3ModelRules, entry| rules.entries().iter().any(|spec| spec.entry == entry);
        let stipple = crate::rasterizer::rasterizer_stipple_odst::STIPPLE;
        assert!(has(odst, stipple) && !has(halo3, stipple));
    }

    /// The PRT switch is an object page's: only its list builds the parts lit
    /// without transfer, so a level's load makes none of them.
    #[test]
    fn only_an_object_page_builds_the_parts_without_transfer() {
        use crate::render_methods::gen3_entries::LIT_WITHOUT_TRANSFER;
        let has = |rules: Halo3ModelRules, entry| rules.entries().iter().any(|spec| spec.entry == entry);
        for odst in [false, true] {
            let [level, page] = [WorldKind::Level, WorldKind::Object].map(|world| Halo3ModelRules { odst, world });
            assert!(!has(level, LIT_WITHOUT_TRANSFER), "odst {odst}: a level");
            assert!(has(page, LIT_WITHOUT_TRANSFER), "odst {odst}: an object page");
            let rest = |rules: Halo3ModelRules| rules.entries().iter().filter(|spec| spec.entry != LIT_WITHOUT_TRANSFER).count();
            assert_eq!(rest(level), rest(page), "odst {odst}: everything else is the same");
        }
    }
}
