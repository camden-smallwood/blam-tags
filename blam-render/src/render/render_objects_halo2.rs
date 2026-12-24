//! Halo 2 material requests for the shared object model builder.

use blam_sim::render::render_globals_dx9::{
    DEFAULT_AMBIENT, DEFAULT_DIRECT_COLOR, DEFAULT_DIRECT_VECTOR, DEFAULT_INDIRECT_COLOR, DEFAULT_INDIRECT_VECTOR,
};
use blam_sim::objects::object_lighting_flags::ObjectLightmapMode;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectOrigin};
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::render::render_objects_static_lighting_halo2::Halo2RenderLighting;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_lightmap::PerVertexBlock;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_tags::render_geometry::{GeometryMesh, GeometryPiece, VertexRange, VertexStream};
use blam_tags::TagReferenceAt;
use blam_tags_definitions::runtime::TagReference;

use crate::rasterizer::VertexLayoutId;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_mesh::{PartKind, StreamDesc, layout_id_with};
use crate::render::render_object_model::{ModelRules, ModelSpec, PartMaterial, PartRequest, PartRole, PrtKind};
use crate::render::render_structure::LightKind;
use crate::render::render_surface_library::SurfaceKey;
use crate::render::views::render_player_view_halo2::entries::{self, TRANSPARENT};
use crate::render_methods::dressed::{Dressed, EntryRest};
use crate::render_methods::dx9_material::{Dx9Material, Dx9Part, Dx9Place, descriptions};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, Unmade, made_or_stand_in};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry};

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

    fn requests_with_lighting(self, part: &PartRequest<'_>, vertex_lit: bool) -> Vec<PartMaterial> {
        let Some(reference) = part.shader else { return Vec::new() };
        let slot = reference.group.map(|group| TagReferenceAt { group, name: reference.path.as_str() });
        let shader = surface_shader(part.tags, slot);
        let mut piece = ObjectMaterial::of(part.mesh);
        if vertex_lit {
            piece.layout = ObjectMaterial::VERTEX_LIGHT;
        }
        let SurfaceShader::Halo2(h2) = &shader else { return Vec::new() };
        let request = |turn, transparent| PartMaterial {
            key: SurfaceKey { shader: None, at: MethodPlace::Tag, place: ObjectMaterial { turn, transparent, ..piece }.key() },
            kind: if transparent { PartKind::Transparent } else { PartKind::Opaque },
            role: PartRole::Drawn,
        };
        let sky = self.place == Dx9Place::Sky;
        // Pass ordinals run across every shader LOD, including entries added
        // for the draw stages. Use the same ordinals as material construction.
        let mut turns: Vec<_> = descriptions(&shader, self.place, &piece.dx9()).into_iter()
            .filter_map(|(turn, pass)| {
                let transparent = !sky && is_transparent_entry(pass.entry);
                (sky || transparent || h2.opaque_layers()).then_some((transparent, turn))
            })
            .collect();
        turns.sort_unstable();
        turns.dedup();
        turns.into_iter().map(|(transparent, turn)| request(turn, transparent)).collect()
    }
}

impl ModelRules for H2ModelRules {
    fn spec(&self) -> &ModelSpec {
        &SPEC
    }

    fn requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        self.requests_with_lighting(part, false)
    }

    fn scenery_lit_requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        self.requests_with_lighting(part, true)
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey) -> Option<MaterialEntry> {
        let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
        let shader = surface_shader(cx.tags, slot);
        let piece = ObjectMaterial::from_key(key.place);
        let material = h2_geometry_material(cx, key, &shader, self.place, piece.dx9(), &SurfaceInputs::default())?;
        if self.place == Dx9Place::Sky {
            return Some(material);
        }
        queue_material(material, piece.transparent)
    }
}

/// An authored scenery lightmap is specific to a placed object. The bucket
/// holds several objects and sections, each at its own vertex offset.
#[derive(Clone, Copy)]
pub(super) struct SceneryBucket<'a> {
    pub bsp: BspIndex,
    pub entry: u16,
    block: &'a PerVertexBlock,
    offsets: &'a [u16],
}

impl<'a> SceneryBucket<'a> {
    pub(super) fn of(level: &'a LoadedLevel, states: &ObjectStates, object: ObjectIndex) -> Option<Self> {
        let ObjectLight::Halo2(light) = &states.row(object).light else { return None };
        let ObjectLightmapMode::PerVertex(entry) = light.mode else { return None };
        let object = states.objects().get(object)?;
        let ObjectOrigin::Placed { placement, .. } = object.origin else { return None };
        let placement = level.scenario.placements.get(placement as usize)?;
        level.bsps.iter().filter(|bsp| object.bsps.contains(bsp.index)).find_map(|bsp| {
            let lightmap = bsp.lightmap.as_deref()?;
            let record = lightmap.scenery_probes.get(usize::from(entry))?;
            if record.unique_id as u32 != placement.unique_id || record.origin_bsp != placement.origin_bsp.map(u16::from) {
                return None;
            }
            let (bucket, offsets) = record.bucket.as_ref()?;
            let block = lightmap.per_vertex.get(usize::from(*bucket))?;
            block.has_color.then_some(Self { bsp: bsp.index, entry, block, offsets })
        })
    }

    pub(super) fn stream(self, section: u32, piece: &GeometryPiece) -> Option<VertexRange> {
        let first = usize::from(*self.offsets.get(section as usize)?);
        let stride = VertexStream::Halo2Light.table().stride as usize;
        let mut bytes = Vec::with_capacity(piece.vertex_count as usize * stride);
        for vertex in 0..piece.vertex_count as usize {
            let original = match &piece.source_vertices {
                Some(source) => source.original(vertex)?,
                None => vertex,
            };
            let words = self.block.words::<12>(first + original)?;
            let float = |at: usize| f32::from_bits(u32::from(words[at]) | (u32::from(words[at + 1]) << 16));
            let mut incident = if self.block.has_incident_direction { [float(6), float(8), float(10)] } else { [0.0; 3] };
            if incident == [0.0; 3] {
                incident = [1e-5; 3];
            }
            let color = [float(0), float(2), float(4)].map(|color| (color * 255.0).floor().clamp(0.0, 255.0) / 255.0);
            for component in [0.0, 0.0].into_iter().chain(incident).chain(color) {
                bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        Some(bytes.into())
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

/// [`h2_material`] for a material of a render model or a structure BSP. A
/// shader whose turn we can't translate has no counterpart in the game, whose
/// programs ship compiled; the nearest is a reference left NONE, and the
/// game's `mode` and `sbsp` load steps put `shaders\invalid` there (MCC
/// Sapien `0x61A740`: `[material+1Ch] == NONE` at `0x61A771`, the name set at
/// `0x61A776`; called from the `sbsp` step at `0x5D2608` and the `mode` step
/// at `0x6BE268`). So that turn draws `shaders\invalid`'s, by the rule every
/// game shares ([`made_or_stand_in`]).
pub(super) fn h2_geometry_material(
    cx: &MaterialBuild<'_>,
    key: &SurfaceKey,
    shader: &SurfaceShader,
    place: Dx9Place,
    part: Dx9Part,
    inputs: &SurfaceInputs,
) -> Option<MaterialEntry> {
    // `h2_material` notes why it made nothing.
    made_or_stand_in(cx, key.shader.as_ref(), shader, |shader| {
        h2_material(cx, key, shader, place, part, inputs.clone()).ok_or(Unmade::Failed)
    })
}

/// A `.model`'s overlay shader as its cover draws it, one material for each
/// turn. A cover's vertices carry no baked light. Empty has its note.
pub(super) fn overlay_materials(cx: &MaterialBuild<'_>, shader: &TagReference) -> Vec<MaterialEntry> {
    let Some(key) = cx.tags.noted(cx.tags.key(shader)) else { return Vec::new() };
    let surface = surface_shader(cx.tags, Some(TagReferenceAt { group: key.group, name: key.name.as_str() }));
    let place = Dx9Place::Object;
    let part = ObjectMaterial { layout: 0, turn: 0, transparent: false };
    let mut turns: Vec<u16> = descriptions(&surface, place, &part.dx9()).into_iter().map(|(turn, _)| turn).collect();
    turns.sort_unstable();
    turns.dedup();
    let key = SurfaceKey { shader: Some(key), at: MethodPlace::Tag, place: part.key() };
    let made = |turn| h2_material(cx, &key, &surface, place, ObjectMaterial { turn, ..part }.dx9(), SurfaceInputs::default());
    turns.into_iter().filter_map(made).collect()
}

/// Keep only the entries that draw this copy of the triangles. Some stages,
/// such as bloom, visit both queues and must not draw the part twice.
pub(super) fn queue_material(mut material: MaterialEntry, transparent: bool) -> Option<MaterialEntry> {
    let mut kept = Vec::new();
    let mut removed = false;
    material.passes.passes(&mut |entry, _, _| {
        if is_transparent_entry(entry) == transparent {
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

fn is_transparent_entry(entry: EntryName) -> bool {
    entry == TRANSPARENT || Some(entry) == entries::hologram_group_entry(TRANSPARENT) || Some(entry) == entries::camouflage_group_entry(TRANSPARENT)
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
