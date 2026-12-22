//! Halo 2 material requests for the shared object model builder.

use blam_sim::render::render_globals_dx9::{
    DEFAULT_AMBIENT, DEFAULT_DIRECT_COLOR, DEFAULT_DIRECT_VECTOR, DEFAULT_INDIRECT_COLOR, DEFAULT_INDIRECT_VECTOR,
};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_objects_static_lighting_halo2::Halo2RenderLighting;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_tags::render_geometry::{GeometryMesh, VertexStream};
use blam_tags::TagReferenceAt;

use crate::rasterizer::VertexLayoutId;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_mesh::{PartKind, StreamDesc, layout_id_with};
use crate::render::render_object_model::{ModelRules, ModelSpec, PartMaterial, PartRequest, PartRole, PrtKind};
use crate::render::render_structure::LightKind;
use crate::render::render_surface_library::SurfaceKey;
use crate::render::views::render_player_view_halo2::entries::{self, TRANSPARENT};
use crate::render_methods::dressed::{Dressed, EntryRest};
use crate::render_methods::dx9_material::{Dx9Material, Dx9Part, Dx9Place};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::MaterialEntry;

/// The Halo 2 skinned vertex shader's bank holds 64 node matrices.
static SPEC: ModelSpec = ModelSpec { node_slots: 64, unweighted_slot: false };

/// The stock two-light record for an object opened without a level. The
/// colors match the kit's no-lightmap pass literals.
pub(crate) fn preview_light() -> Halo2RenderLighting {
    let rgb = |[x, y, z, _]: [f32; 4]| [x, y, z];
    Halo2RenderLighting {
        ambient: rgb(DEFAULT_AMBIENT),
        primary_color: rgb(DEFAULT_DIRECT_COLOR),
        primary_direction: rgb(DEFAULT_DIRECT_VECTOR),
        secondary_color: rgb(DEFAULT_INDIRECT_COLOR),
        secondary_direction: rgb(DEFAULT_INDIRECT_VECTOR),
        ..Halo2RenderLighting::null()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct H2ModelRules {
    place: Dx9Place,
}

impl H2ModelRules {
    pub fn new(sky: bool) -> Self {
        Self { place: if sky { Dx9Place::Sky } else { Dx9Place::Object } }
    }
}

impl ModelRules for H2ModelRules {
    fn spec(&self) -> &ModelSpec {
        &SPEC
    }

    fn requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        let Some(reference) = part.shader else { return Vec::new() };
        let slot = reference.group.map(|group| TagReferenceAt { group, name: reference.path.as_str() });
        let shader = surface_shader(part.tags, slot);
        let piece = ObjectMaterial::of(part.mesh);
        let SurfaceShader::Halo2(shader) = shader else { return Vec::new() };
        let request = |turn, transparent| PartMaterial {
            key: SurfaceKey { shader: None, at: MethodPlace::Tag, place: ObjectMaterial { turn, transparent, ..piece }.key() },
            kind: if transparent { PartKind::Transparent } else { PartKind::Opaque },
            role: PartRole::Drawn,
        };
        if self.place == Dx9Place::Sky {
            let count = shader.levels.first().map_or(0, |level| level.layers[Dx9Layer::Transparent as usize].len());
            let turns = u16::try_from(count).unwrap_or(u16::MAX);
            return (0..turns).map(|turn| request(turn, false)).collect();
        }
        // A turn gets its own material if any level of detail uses it.
        let turns = |transparent| {
            shader.levels.iter().flat_map(|level| {
                Dx9Layer::ALL.into_iter()
                    .filter(move |&layer| (layer == Dx9Layer::Transparent) == transparent)
                    .map(|layer| level.layers[layer as usize].len())
            }).max().map_or(0, |count| u16::try_from(count).unwrap_or(u16::MAX))
        };
        let transparent_turns = turns(true);
        let opaque_turns = turns(false);
        let mut requests = Vec::with_capacity(usize::from(opaque_turns) + usize::from(transparent_turns));
        if shader.opaque_layers() {
            requests.extend((0..opaque_turns).map(|turn| request(turn, false)));
        }
        requests.extend((0..transparent_turns).map(|turn| request(turn, true)));
        requests
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey) -> Option<MaterialEntry> {
        let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
        let shader = surface_shader(cx.tags, slot);
        let piece = ObjectMaterial::from_key(key.place);
        let material = h2_material(cx, key, &shader, self.place, piece.dx9(), SurfaceInputs::default())?;
        if self.place == Dx9Place::Sky {
            return Some(material);
        }
        queue_material(material, piece.transparent)
    }
}

/// A material's load-time key: the actual stream layout, pass ordinal, and
/// whether the part is on the transparent list.
#[derive(Clone, Copy)]
struct ObjectMaterial {
    layout: u8,
    turn: u16,
    transparent: bool,
}

impl ObjectMaterial {
    const PRT: u8 = 1;
    const VERTEX_LIGHT: u8 = 2;

    fn of(mesh: &GeometryMesh) -> Self {
        let has = |stream| mesh.pieces.iter().any(|piece| piece.stream(stream).is_some());
        let mut layout = 0;
        if has(VertexStream::Halo2Prt) {
            layout |= Self::PRT;
        }
        if has(VertexStream::Halo2Light) {
            layout |= Self::VERTEX_LIGHT;
        }
        Self { layout, turn: 0, transparent: false }
    }

    fn key(self) -> u32 {
        u32::from(self.turn) | (u32::from(self.layout) << 16) | (u32::from(self.transparent) << 24)
    }

    fn from_key(key: u32) -> Self {
        let [lo, hi, layout, transparent] = key.to_le_bytes();
        Self { layout, turn: u16::from_le_bytes([lo, hi]), transparent: transparent != 0 }
    }

    fn dx9(self) -> Dx9Part {
        let has_prt = self.layout & Self::PRT != 0;
        let has_vertex_light = self.layout & Self::VERTEX_LIGHT != 0;
        let streams = [(has_vertex_light, VertexStream::Halo2Light), (has_prt, VertexStream::Halo2Prt)];
        Dx9Part {
            turn: self.turn,
            light: if has_vertex_light { LightKind::PerVertex } else { LightKind::Probe },
            prt: if has_prt { PrtKind::Halo2 } else { PrtKind::None },
            layout: Some(skinned_layout(streams)),
            ..Dx9Part::default()
        }
    }
}

fn skinned_layout<const N: usize>(streams: [(bool, VertexStream); N]) -> VertexLayoutId {
    use blam_tags::render_geometry::LevelVertexLayout;

    let streams: Vec<_> = streams.into_iter()
        .filter(|(present, _)| *present)
        .map(|(_, kind)| StreamDesc::of(kind, None))
        .collect();
    layout_id_with(&VertexLayout::of(LevelVertexLayout::Skinned), &streams)
}

pub(super) fn h2_material(
    cx: &MaterialBuild<'_>,
    key: &SurfaceKey,
    shader: &SurfaceShader,
    place: Dx9Place,
    part: Dx9Part,
    inputs: SurfaceInputs,
) -> Option<MaterialEntry> {
    if !matches!(shader, SurfaceShader::Halo2(_)) {
        return None;
    }
    // The finished shader supplies both lightmap externs, including specular
    // brightness (Sapien 0xA7D860), to every pass that reads them.
    let passes = match Dx9Material::for_part(cx, shader, place, part, inputs) {
        Ok(material) => material,
        Err(why) => {
            cx.tags.note(why);
            return None;
        }
    };
    let origin = key.shader.clone().map(|shader| MaterialOrigin { shader, place: key.at.clone() });
    Some(MaterialEntry { passes, origin, wants_scope_camera: false })
}

/// Keep only the entries that draw this copy of the triangles. Some stages,
/// such as bloom, visit both queues and must not draw the part twice.
pub(super) fn queue_material(mut material: MaterialEntry, transparent: bool) -> Option<MaterialEntry> {
    let group = entries::hologram_group_entry(TRANSPARENT);
    let mut kept = Vec::new();
    let mut removed = false;
    material.passes.passes(&mut |entry, _, _| {
        if (entry == TRANSPARENT || Some(entry) == group) == transparent {
            if !kept.contains(&(entry, entry)) {
                kept.push((entry, entry));
            }
        } else {
            removed = true;
        }
    });
    if kept.is_empty() {
        return None;
    }
    if removed {
        let mut dressed = Dressed::new(material.passes);
        dressed.entries = kept.into_boxed_slice();
        dressed.rest = EntryRest::Nothing;
        material.passes = dressed.build();
    }
    Some(material)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_ordinals_and_vertex_streams_are_independent() {
        let material = ObjectMaterial { layout: ObjectMaterial::PRT, turn: 2, transparent: true };
        let decoded = ObjectMaterial::from_key(material.key());
        assert_eq!(decoded.turn, 2);
        assert!(decoded.transparent);
        assert_eq!(decoded.dx9().prt, PrtKind::Halo2);
        assert_eq!(decoded.dx9().light, LightKind::Probe);

        let lit = ObjectMaterial { layout: ObjectMaterial::VERTEX_LIGHT, ..material };
        assert_eq!(lit.dx9().prt, PrtKind::None);
        assert_eq!(lit.dx9().light, LightKind::PerVertex);
        assert_ne!(lit.dx9().layout, material.dx9().layout);
    }
}
