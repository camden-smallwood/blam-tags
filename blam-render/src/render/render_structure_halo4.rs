//! Halo 4's and Halo 2 Anniversary's structure: what a part of a cluster or of
//! an instance is drawn with, and where its light lies (`render_cluster`,
//! `render_instance_part`, X360 0x82AA0290, H2AMP tag_test 0x14088D060).
//!
//! A cluster's part draws by its blend mode alone. An instance's is asked more:
//! an opaque one whose material turns the fog off goes to the transparents, a
//! blended one by its `Transparent Shadow Policy` to one of the two queues that
//! shadows fall on, and one of a volume fog shader to the fog's own passes, which
//! nobody asks for a cluster. The shader's decal and hologram flags count on
//! objects only.
//!
//! What has no light in the lightmap draws `static_probe` under the default
//! lighting. The load step gives it that entry in place of the one its mesh asks
//! for (S 0x140968745 to 0x140968762), so it is the game's rule, not a stand-in.

use std::sync::Arc;

use blam_shade::engine_constants::EngineConstant;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_lightmap::BakedLight;
use blam_sim::scenario::scenario_lightmap_halo4::{Halo4BspLighting, Halo4Entry};
use blam_tags::game::GameId;
use blam_tags::material::TransparentShadowPolicy;
use blam_tags::render_geometry::VertexStream;

use crate::render::render_instance::InstanceLighting;
use crate::render::render_mesh::{PartKind, StreamDesc};
use crate::render::render_object_model::PrtKind;
use crate::render::render_objects_halo4::{Blending, H4Surface, keyed_shader, material_entry, queued};
use crate::render::render_structure::{LightKind, StructureMaterialRequest, StructurePiece, StructureRules};
use crate::render::render_surface_library::SurfaceKey;
use crate::render_methods::gen3_entries::{H4_STRUCTURE, halo4::structure_entries};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialPasses};

/// The structure rules of Halo 4 and Halo 2 Anniversary.
#[derive(Debug, Clone, Copy)]
pub struct H4StructureRules {
    pub game: GameId,
}

/// `Lbsp` submissions (H4 0x140C282C0, H2A 0x140C274C0). Gate only the
/// six pixel references; neither the lighting entry nor the vertex maps depend
/// on the analytic tag. Sharpening falloff comes separately from `rasg`.
pub(super) fn surface_inputs(cx: &MaterialBuild<'_>, bsp: &Halo4BspLighting) -> SurfaceInputs {
    let mut inputs = SurfaceInputs::halo4(cx, bsp);
    // MCC sets this from its constant-on byte for an active Lbsp, even
    // when that tag supplies vertex lighting only.
    let sharpen = f32::from(u8::from(bsp.valid));
    inputs.constants.push((EngineConstant::EnableSharpenedFalloff, Box::from([[sharpen, 0.0, 0.0, 0.0]])));
    inputs
}

impl StructureRules for H4StructureRules {
    fn request(&self, request: &StructureMaterialRequest<'_>) -> Option<SurfaceKey> {
        if request.shader.is_none() {
            return None;
        }
        let place = StructurePlace { light: request.light, entry: request.halo4_entry, instanced: request.instanced, bsp: request.bsp };
        // The dresser resolves the shader's key.
        Some(SurfaceKey { shader: None, at: MethodPlace::Tag, place: place.number() })
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, inputs: SurfaceInputs) -> Option<MaterialEntry> {
        let shader = keyed_shader(cx, key);
        let surface = H4Surface::of(&shader)?;
        let place = StructurePlace::from_number(key.place);
        let entries = place.entry.map_or(H4_STRUCTURE, structure_entries);
        // The list is the one the part was put on; a stand-in is made for it.
        let Way::List(kind) = way(surface, place.instanced) else { return None };
        material_entry(cx, key, &shader, |shader| match kind {
            PartKind::TransparentAsDecal | PartKind::ShadowedTransparent => {
                queued(cx, shader, entries, place.light, PrtKind::None, inputs.clone())
            }
            PartKind::Opaque | PartKind::Transparent => Gen3Material::new(cx, shader, entries, place.light, PrtKind::None, inputs.clone())
                .map(|material| material as Arc<dyn MaterialPasses>),
        })
    }

    /// The lightmap's coordinates, an instance's own ones over the vertices it
    /// shares, where the light lies in a page. The light of the vertices comes
    /// from a texture, and no shader of the kits reads the transfer data that a
    /// few meshes have.
    fn streams(&self, piece: &StructurePiece<'_>) -> Vec<StreamDesc> {
        match piece.light {
            BakedLight::PerPixel { uvs, .. } => {
                let coordinates = uvs.or_else(|| piece.geometry.stream(VertexStream::LightmapUv));
                vec![StreamDesc::of(VertexStream::LightmapUv, coordinates.cloned())]
            }
            BakedLight::None | BakedLight::PerVertex { .. } | BakedLight::Probe { .. } => Vec::new(),
        }
    }

    fn lighting(&self, piece: &StructurePiece<'_>) -> InstanceLighting {
        lighting(piece.bsp, piece.light)
    }

    fn part_kind(&self, piece: &StructurePiece<'_>, material: &MaterialEntry) -> PartKind {
        match H4Surface::in_material(material).map(|surface| way(surface, piece.instance.is_some())) {
            Some(Way::List(kind)) => kind,
            Some(Way::Nothing) | None => PartKind::Opaque,
        }
    }
}

/// Where a part of the structure goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    /// No pass asks for it.
    Nothing,
    List(PartKind),
}

fn way(surface: H4Surface<'_>, instanced: bool) -> Way {
    if surface.is_volume_fog() { fog_way(instanced) } else { Way::List(list(surface.blending(), surface.shadow_policy(), instanced)) }
}

/// A part of a volume fog shader: only `render_instance_part` tests for the
/// shader (tag_test 0x14088D060) and hands it to the fog's passes.
fn fog_way(instanced: bool) -> Way {
    if instanced { Way::List(PartKind::Transparent) } else { Way::Nothing }
}

fn list(blending: Blending, policy: TransparentShadowPolicy, instanced: bool) -> PartKind {
    match (blending, instanced) {
        (Blending::AlbedoOnly | Blending::Opaque { .. }, _) | (Blending::OpaqueWithoutFog, false) => PartKind::Opaque,
        (Blending::OpaqueWithoutFog, true) | (Blending::Blended, false) => PartKind::Transparent,
        (Blending::Blended, true) => match policy {
            TransparentShadowPolicy::None => PartKind::Transparent,
            TransparentShadowPolicy::RenderAsDecal => PartKind::TransparentAsDecal,
            TransparentShadowPolicy::RenderWithMaterial => PartKind::ShadowedTransparent,
        },
    }
}

/// The light of the vertices lies in textures: `offset` is a texel, and the
/// values are what they say.
fn lighting(bsp: BspIndex, light: BakedLight<'_>) -> InstanceLighting {
    match light {
        BakedLight::None => InstanceLighting::None,
        BakedLight::PerPixel { page, .. } => InstanceLighting::PerPixel { bsp, page },
        BakedLight::PerVertex { offset, .. } => InstanceLighting::PerVertex { bsp, offset, scale: 1.0 },
        BakedLight::Probe { probe } => InstanceLighting::Probe(probe),
    }
}

/// [`SurfaceKey::place`] of a structure material. The lightmap is bound in the
/// material, so each BSP has its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StructurePlace {
    light: LightKind,
    entry: Option<Halo4Entry>,
    instanced: bool,
    bsp: BspIndex,
}

const LIGHT_ENTRIES: [Halo4Entry; 12] = [
    Halo4Entry::VertexColorLighting,
    Halo4Entry::StaticPerPixel,
    Halo4Entry::StaticPerPixelHybridRefinement,
    Halo4Entry::StaticPerPixelAnalytic,
    Halo4Entry::StaticPerPixelAnalyticHybridRefinement,
    Halo4Entry::StaticPerPixelFloatingShadow,
    Halo4Entry::StaticPerVertex,
    Halo4Entry::StaticProbe,
    Halo4Entry::StaticPerPixelFloatingShadowSimple,
    Halo4Entry::StaticPerPixelSimple,
    Halo4Entry::StaticPerPixelAo,
    Halo4Entry::StaticPerVertexAo,
];

impl StructurePlace {
    fn number(self) -> u32 {
        let light = match self.light {
            LightKind::None => 0,
            LightKind::PerPixel => 1,
            LightKind::PerVertex => 2,
            LightKind::Probe => 3,
        };
        let entry = self.entry.map_or(0, Halo4Entry::number);
        light | (u32::from(self.instanced) << 2) | (u32::from(entry) << 8) | (u32::from(self.bsp) << 16)
    }

    /// Only [`Self::number`] makes the numbers.
    fn from_number(place: u32) -> Self {
        let light = match place & 3 {
            1 => LightKind::PerPixel,
            2 => LightKind::PerVertex,
            3 => LightKind::Probe,
            _ => LightKind::None,
        };
        let entry_number = (place >> 8) as u8;
        let entry = LIGHT_ENTRIES.into_iter().find(|entry| entry.number() == entry_number);
        Self { light, entry, instanced: place & 4 != 0, bsp: (place >> 16) as BspIndex }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only an instance is asked for its fog and its shadow policy.
    #[test]
    fn a_cluster_goes_by_its_blend_mode_alone() {
        use TransparentShadowPolicy::{None as Sorted, RenderAsDecal, RenderWithMaterial};
        for policy in [Sorted, RenderAsDecal, RenderWithMaterial] {
            for soft_edge in [false, true] {
                for instanced in [false, true] {
                    assert_eq!(list(Blending::Opaque { soft_edge }, policy, instanced), PartKind::Opaque);
                }
            }
            assert_eq!(list(Blending::AlbedoOnly, policy, true), PartKind::Opaque);
            assert_eq!(list(Blending::OpaqueWithoutFog, policy, false), PartKind::Opaque);
            assert_eq!(list(Blending::OpaqueWithoutFog, policy, true), PartKind::Transparent);
            assert_eq!(list(Blending::Blended, policy, false), PartKind::Transparent);
        }
        let instance = |policy| list(Blending::Blended, policy, true);
        assert_eq!(
            [instance(Sorted), instance(RenderAsDecal), instance(RenderWithMaterial)],
            [PartKind::Transparent, PartKind::TransparentAsDecal, PartKind::ShadowedTransparent]
        );
        assert_eq!((fog_way(false), fog_way(true)), (Way::Nothing, Way::List(PartKind::Transparent)));
    }

    /// A material is made from the number in its key alone.
    #[test]
    fn a_place_names_its_light_and_its_bsp() {
        for light in [LightKind::None, LightKind::PerPixel, LightKind::PerVertex, LightKind::Probe] {
            for instanced in [false, true] {
                for bsp in [0, 1, 31, 255] {
                    for entry in std::iter::once(None).chain(LIGHT_ENTRIES.into_iter().map(Some)) {
                        let place = StructurePlace { light, entry, instanced, bsp };
                        assert_eq!(StructurePlace::from_number(place.number()), place);
                    }
                }
            }
        }
    }

    #[test]
    fn a_row_says_where_its_light_lies() {
        assert_eq!(lighting(2, BakedLight::None), InstanceLighting::None);
        assert_eq!(lighting(2, BakedLight::PerPixel { page: 7, uvs: None }), InstanceLighting::PerPixel { bsp: 2, page: 7 });
        assert_eq!(lighting(2, BakedLight::PerVertex { block: 1, offset: 640 }), InstanceLighting::PerVertex { bsp: 2, offset: 640, scale: 1.0 });
        assert_eq!(lighting(2, BakedLight::Probe { probe: 5 }), InstanceLighting::Probe(5));
    }
}
