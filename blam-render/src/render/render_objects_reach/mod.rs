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
use crate::render_methods::dressed::Dressed;
use crate::render_methods::gen3_entries::{EntrySpec, REACH_OBJECT, ShaderEntry, StateRule};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry};

pub mod shield_impact;

static SPEC: ModelSpec = ModelSpec { node_slots: 70, unweighted_slot: true };

const DECAL: u32 = u32::from_be_bytes(*b"rmd ");
const FUR: u32 = u32::from_be_bytes(*b"rmfu");
const FUR_STENCIL: u32 = u32::from_be_bytes(*b"rmfs");

pub(super) const FUR_ALBEDO: EntryName = EntryName("reach_fur_albedo");
pub(super) const FUR_MASK: EntryName = EntryName("reach_fur_mask");
pub(super) const FUR_LIT: EntryName = EntryName("reach_fur_lit");

/// `c_object_renderer` uses the mesh's transfer data, or its painted color
/// stream on a sky, to select lighting (Sapien 0x140B9DE90).
#[derive(Debug, Clone, Copy)]
pub struct ReachModelRules;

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
        let (entries, state): (&'static [EntrySpec], _) = match group {
            Some(FUR) => (&*FUR_ENTRIES, Some(fur_depth as fn(EntryName, PassState) -> PassState)),
            Some(FUR_STENCIL) => (&*MASK_ENTRIES, None),
            _ => (REACH_OBJECT, None),
        };
        let mut material = surface_material(cx, key, entries, light, prt, SurfaceInputs::default())?;
        if let Some(state) = state {
            let mut dressed = Dressed::new(Arc::clone(&material.passes));
            dressed.state = Some(state);
            material.passes = dressed.build();
        }
        Some(material)
    }
}

pub(super) fn surface_material(
    cx: &MaterialBuild<'_>, key: &SurfaceKey, entries: &'static [EntrySpec], light: LightKind, prt: PrtKind, inputs: SurfaceInputs,
) -> Option<MaterialEntry> {
    let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
    let shader = surface_shader(cx.tags, slot);
    let wants_scope_camera = match &shader {
        SurfaceShader::Method(form) => {
            let flags = form.method.flags;
            if flags.contains(GlobalRenderMethodFlags::OnlyRenderForShields) {
                return None;
            }
            flags.contains(GlobalRenderMethodFlags::CalculateZCamera)
        }
        SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) => false,
        SurfaceShader::Failed { .. } => return None,
    };
    match Gen3Material::new(cx, &shader, entries, light, prt, inputs) {
        Ok(passes) => {
            let origin = key.shader.clone().map(|shader| MaterialOrigin { shader, place: key.at.clone() });
            Some(MaterialEntry { passes, origin, wants_scope_camera })
        }
        Err(why) => {
            cx.tags.note(why);
            None
        }
    }
}

/// Sapien 0x140BDEA90 submits the coat in stencil mode 0x1D and then its mask
/// in mode 0x1E. Later passes submit only the coat again, at equal depth.
static FUR_ENTRIES: LazyLock<[EntrySpec; 4]> = LazyLock::new(|| [
    fur_entry(FUR_ALBEDO, "albedo", StateRule::Stencil(0x1D)),
    EntrySpec { when: |case| case.prt == PrtKind::Ambient, ..fur_entry(FUR_LIT, "static_prt_ambient", StateRule::Lit) },
    fur_entry(FUR_LIT, "static_sh", StateRule::Lit),
    fur_entry(FUR_LIT, "static_per_vertex", StateRule::Lit),
]);
static MASK_ENTRIES: LazyLock<[EntrySpec; 1]> = LazyLock::new(|| [fur_entry(FUR_MASK, "default", StateRule::Stencil(0x1E))]);

fn fur_entry(entry: EntryName, name: &'static str, state: StateRule) -> EntrySpec {
    EntrySpec { entry, shader: ShaderEntry::Method { entry: name, own_albedo: false }, state, when: |_| true, ..REACH_OBJECT[0] }
}

fn fur_depth(entry: EntryName, state: PassState) -> PassState {
    if entry == FUR_LIT {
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
}
