//! What Halo CE's objects and skies draw with: which materials a part of a
//! gbxmodel asks for, and how they are made. The meshes are the common
//! builder's ([`render_object_model`](crate::render::render_object_model)), a
//! level's and an object preview's alike.
//!
//! **More passes than one.** A transparent shader draws the passes of its extra
//! layers and then its own, a counter one for each digit, and all of them answer
//! one entry. A part stands in its mesh once for each of them
//! ([`Dx9Material::turns`]), in that order.
//!
//! **Decals.** A transparent shader flagged `decal` is not sorted: it draws in
//! the object's own pass, in part order (Sapien `0x620890`, `0x601D30`).
//!
//! **Objects that hide their own inside.** For one flagged `transparent
//! self-occlusion` the game lays the depth of all its see-through parts before
//! it draws the first (`0x753E10`), and sorts all of them by the object's middle
//! instead of their own (`0x620890`). So each such part stands in the mesh a
//! second time, for its depth alone, and sorts a little farther away.
//!
//! **Skies.** A sky's parts draw in their own order with the depth test off,
//! whatever their shader (`0x673290`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::objects::object_definitions::object_struct;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::tag_files::Tags;
use blam_sim::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::{TagLoadError, TagReferenceAt};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::render::render_mesh::{PartKind, SortPoint};
use crate::render::render_object_layer::ObjectLayer;
use crate::render::render_object_model::{ModelRules, ModelSpec, PartMaterial, PartRequest, PartRole};
use crate::render::render_scene::Scene;
use crate::render::render_surface_library::SurfaceKey;
use crate::render_methods::dressed::{Dressed, EntryRest};
use crate::render_methods::dx9_material::{Dx9Material, Dx9Part, Dx9Place};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, shader_name};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialPasses, MaterialSort, SortLayer};
use crate::render_methods::render_method_submit_halo1::{SELF_OCCLUSION, TRANSPARENT};

/// The model vertex shaders hold 44 node matrices. Every vertex of a gbxmodel
/// has a weight.
static SPEC: ModelSpec = ModelSpec { node_slots: 44, unweighted_slot: false };

/// How much farther away the depth of a part sorts than the part, so that all of
/// an object's depth is there before its first color.
const DEPTH_FIRST: f32 = 0.001;

/// The object rules of Halo CE, for placed objects or for skies.
pub struct CeModelRules {
    place: Dx9Place,
    /// What a load found out about the shaders of its models. Only looked up,
    /// never walked.
    shaders: HashMap<(ShaderName, i16), ShaderUse>,
    /// The models of objects flagged `transparent self-occlusion`.
    self_occluding: Vec<TagReference>,
}

impl CeModelRules {
    /// The rules for everything that `cx` places. An edit can bring a shader
    /// absent from this table; in that case the part reads its tag.
    pub fn of(cx: &LoadCx<'_>, sky: bool) -> Result<Self, LoadError> {
        let place = if sky { Dx9Place::Sky } else { Dx9Place::Object };
        let objects = &**cx.states.objects();
        // A model that cannot be read has its note from the builder.
        let lists = cx.map(&objects.models, |model| Ok(cx.tags.runtime::<ModelShaders>(&model.render_model, &()).ok()))?;
        let mut seen = HashSet::new();
        let mut wanted: Vec<(TagReference, i16)> = Vec::new();
        for (shader, permutation) in lists.iter().flatten().flat_map(|list| &list.0) {
            if seen.insert((ShaderName::of(shader), *permutation)) {
                wanted.push((shader.clone(), *permutation));
            }
        }
        let uses = cx.map(&wanted, |(shader, permutation)| Ok(ShaderUse::read(cx.tags, shader, *permutation, place)))?;
        let shaders = wanted.iter().zip(uses).map(|((shader, permutation), found)| {
            ((ShaderName::of(shader), *permutation), found)
        }).collect();
        let mut self_occluding = Vec::new();
        for definition in &objects.definitions {
            if let Some(model) = &definition.model
                && !self_occluding.contains(&model.render_model)
                && occludes_itself(cx.tags, &definition.tag)
            {
                self_occluding.push(model.render_model.clone());
            }
        }
        Ok(Self { place, shaders, self_occluding })
    }

    /// The materials of one part, in drawing order.
    fn materials(&self, model: &TagReference, shader_use: ShaderUse, permutation: i16, kind: PartKind) -> Vec<PartMaterial> {
        let ShaderUse { turns, decal } = shader_use;
        let kind = if decal { PartKind::Opaque } else { kind };
        // The builder puts the shader's key in.
        let key = |turn, depth| SurfaceKey { shader: None, at: MethodPlace::Tag, place: Surface { permutation, turn, depth }.to_place() };
        let role = |turn| match (turn, decal) {
            (0, true) => PartRole::Decal,
            (0, false) => PartRole::Drawn,
            _ => PartRole::Twin,
        };
        let mut materials: Vec<PartMaterial> = (0..turns).map(|turn| PartMaterial { key: key(turn, false), kind, role: role(turn) }).collect();
        if kind != PartKind::Opaque && self.place == Dx9Place::Object && self.self_occluding.contains(model) {
            materials.extend((0..turns).map(|turn| PartMaterial { key: key(turn, true), kind, role: PartRole::Twin }));
        }
        materials
    }
}

impl ModelRules for CeModelRules {
    fn spec(&self) -> &ModelSpec {
        &SPEC
    }

    fn requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        // The game draws nothing for a material without a shader.
        let Some(shader) = part.shader else { return Vec::new() };
        let permutation = part.shader_permutation;
        let shader_use = self.shaders.get(&(ShaderName::of(shader), permutation)).copied()
            .unwrap_or_else(|| ShaderUse::read(part.tags, shader, permutation, self.place));
        self.materials(&part.model.render_model, shader_use, permutation, part.part_kind)
    }

    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey) -> Option<MaterialEntry> {
        let slot = key.shader.as_ref().map(|shader| TagReferenceAt { group: shader.group, name: shader.name.as_str() });
        let shader = surface_shader(cx.tags, slot);
        if matches!(shader, SurfaceShader::Failed { .. }) {
            // It has its note.
            return None;
        }
        let Surface { permutation, turn, depth } = Surface::from_place(key.place);
        let first = Dx9Part { permutation, ..Dx9Part::default() };
        // A live shader replacement can remove a turn of an existing part.
        let exists = turn < Dx9Material::turns(&shader, self.place, &first);
        let part = if exists { Dx9Part { turn, ..first } } else { first };
        let made = match Dx9Material::for_part(cx, &shader, self.place, part, SurfaceInputs::default()) {
            Ok(made) => made,
            Err(why) => {
                cx.tags.note(format!("{}: {why}", shader_name(cx.tags, key.shader.as_ref())));
                return None;
            }
        };
        let passes: Arc<dyn MaterialPasses> = if !exists {
            let mut nothing = Dressed::new(made);
            nothing.rest = EntryRest::Nothing;
            nothing.build()
        } else if depth {
            let mut alone = Dressed::new(made);
            alone.entries = Box::new([(TRANSPARENT, SELF_OCCLUSION)]);
            alone.rest = EntryRest::Nothing;
            alone.sort = Some(MaterialSort { layer: SortLayer::NORMAL, offset: DEPTH_FIRST });
            alone.build()
        } else {
            made
        };
        let origin = key.shader.clone().map(|shader| MaterialOrigin { shader, place: key.at.clone() });
        Some(MaterialEntry { passes, origin, wants_scope_camera: false })
    }
}

/// Gives all see-through parts of an object flagged `transparent self-occlusion`
/// one place in the sort: the middle of the object. `scene`: the one that
/// `layer` was built into.
pub(crate) fn share_sort_points(cx: &LoadCx<'_>, scene: &mut Scene, layer: &ObjectLayer<CeModelRules>) {
    let objects = &**cx.states.objects();
    let flagged: Vec<bool> = objects.definitions.iter().map(|definition| occludes_itself(cx.tags, &definition.tag)).collect();
    if !flagged.contains(&true) {
        return;
    }
    for (object, row) in objects.iter() {
        let Some(definition) = row.definition.map(|at| at as usize).filter(|at| flagged.get(*at) == Some(&true)) else { continue };
        let Some(model) = &layer.slots(object).model else { continue };
        let position = objects.definitions[definition].cull_bounds.center;
        for mesh in &model.meshes {
            let Some(entry) = scene.meshes.get_mut(mesh.mesh.0 as usize) else { continue };
            for part in entry.desc.parts.iter_mut().filter(|part| part.kind != PartKind::Opaque) {
                part.sort = Some(SortPoint { position, farther: 0.0, plane: None });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Which material

/// Which of a shader's materials a key asks for: [`SurfaceKey::place`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Surface {
    /// Of the model's material.
    permutation: i16,
    turn: u16,
    /// The depth of a see-through part alone.
    depth: bool,
}

impl Surface {
    const DEPTH: u32 = 1 << 31;

    fn to_place(self) -> u32 {
        let [low, high] = self.permutation.to_le_bytes();
        let depth = if self.depth { Self::DEPTH } else { 0 };
        u32::from(u16::from_le_bytes([low, high])) | (u32::from(self.turn) << 16) | depth
    }

    /// Only [`Self::to_place`] makes the numbers.
    fn from_place(place: u32) -> Self {
        let [low, high, turn, more] = place.to_le_bytes();
        Self {
            permutation: i16::from_le_bytes([low, high]),
            turn: u16::from_le_bytes([turn, more & 0x7F]),
            depth: place & Self::DEPTH != 0,
        }
    }
}

/// A shader tag as a table finds it: paths differ in letter case alone.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ShaderName(Option<u32>, String);

impl ShaderName {
    fn of(shader: &TagReference) -> Self {
        Self(shader.group, shader.path.to_ascii_lowercase())
    }
}

/// How often a part with this shader draws, and whether it is a decal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ShaderUse {
    turns: u16,
    decal: bool,
}

impl ShaderUse {
    fn read(tags: &Tags, shader: &TagReference, permutation: i16, place: Dx9Place) -> Self {
        let slot = shader.group.map(|group| TagReferenceAt { group, name: &shader.path });
        let shader = surface_shader(tags, slot);
        let decal = match &shader {
            SurfaceShader::Halo1(shader) => shader.decal(),
            SurfaceShader::Method(_) | SurfaceShader::Material(_) | SurfaceShader::Halo2(_) => false,
            // One request is enough to hear that it draws nothing.
            SurfaceShader::Failed { .. } => return Self { turns: 1, decal: false },
        };
        Self { turns: Dx9Material::turns(&shader, place, &Dx9Part { permutation, ..Dx9Part::default() }), decal }
    }

}

// ---------------------------------------------------------------------------
// What the tags say

/// The `shaders` of a gbxmodel, each with the permutation that its material
/// takes of the shader's bitmaps.
#[derive(Debug, PartialEq)]
struct ModelShaders(Vec<(TagReference, i16)>);

impl RuntimeTag for ModelShaders {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let shaders = tag.root().elements("shaders").into_iter().filter_map(|element| {
            let shader = element.reference("shader")?;
            let permutation = i16::try_from(element.int("permutation")).unwrap_or(0);
            Some((TagReference { group: Some(shader.group), path: shader.name.to_owned() }, permutation))
        });
        Ok(Self(shaders.collect()))
    }

    fn heap_bytes(&self) -> usize {
        size_of_val(&*self.0) + self.0.iter().map(|(shader, _)| shader.path.capacity()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// `transparent self-occlusion` in the flags of an object's tag.
#[derive(Debug, PartialEq)]
struct SelfOcclusion(bool);

impl RuntimeTag for SelfOcclusion {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        // A sky and a model opened alone have no object in them.
        Ok(Self(object_struct(tag.root(), 0).is_some_and(|object| object.has_flag("flags", "transparent self-occlusion"))))
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn occludes_itself(tags: &Tags, object: &TagReference) -> bool {
    tags.runtime::<SelfOcclusion>(object, &()).is_ok_and(|flag| flag.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(group: [u8; 4], path: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(group)), path: path.to_owned() }
    }

    fn rules(place: Dx9Place) -> CeModelRules {
        let known = [
            (tag(*b"schi", r"characters\cortana\shaders\glow"), ShaderUse { turns: 3, decal: false }),
            (tag(*b"schi", r"vehicles\banshee\shaders\marks"), ShaderUse { turns: 1, decal: true }),
        ];
        CeModelRules {
            place,
            shaders: known.iter().map(|(shader, found)| ((ShaderName::of(shader), 2), *found)).collect(),
            self_occluding: vec![tag(*b"mod2", r"characters\cortana\cortana")],
        }
    }

    fn asked(rules: &CeModelRules, model: &str, shader: &TagReference) -> Vec<(Surface, PartKind, PartRole)> {
        let shader_use = rules.shaders[&(ShaderName::of(shader), 2)];
        let materials = rules.materials(&tag(*b"mod2", model), shader_use, 2, PartKind::Transparent);
        materials.into_iter().map(|material| (Surface::from_place(material.key.place), material.kind, material.role)).collect()
    }

    /// The material is made from the number in the key alone.
    #[test]
    fn a_place_names_its_surface() {
        for permutation in [0, 7, -1, i16::MIN, i16::MAX] {
            for turn in [0, 1, 300] {
                for depth in [false, true] {
                    let surface = Surface { permutation, turn, depth };
                    assert_eq!(Surface::from_place(surface.to_place()), surface);
                }
            }
        }
    }

    /// Passes of one entry are parts that follow each other, and only the first
    /// of them counts as the part.
    #[test]
    fn a_part_draws_once_for_each_pass() {
        let glow = tag(*b"schi", r"Characters\Cortana\Shaders\Glow");
        let of = |turn, role| (Surface { permutation: 2, turn, depth: false }, PartKind::Transparent, role);
        let passes = [of(0, PartRole::Drawn), of(1, PartRole::Twin), of(2, PartRole::Twin)];
        assert_eq!(asked(&rules(Dx9Place::Object), r"characters\captain\captain", &glow), passes);
        assert_eq!(asked(&rules(Dx9Place::Sky), r"characters\cortana\cortana", &glow), passes, "a sky lays no depth");
    }

    /// Cortana's inner layers are hidden by her own depth.
    #[test]
    fn a_self_occluding_object_lays_its_depth_too() {
        let glow = tag(*b"schi", r"characters\cortana\shaders\glow");
        let found = asked(&rules(Dx9Place::Object), r"characters\cortana\cortana", &glow);
        let depth: Vec<bool> = found.iter().map(|(surface, ..)| surface.depth).collect();
        assert_eq!(depth, [false, false, false, true, true, true]);
        assert!(found[3..].iter().all(|(_, kind, role)| (*kind, *role) == (PartKind::Transparent, PartRole::Twin)));
    }

    /// It keeps its place among the object's own parts.
    #[test]
    fn a_decal_is_not_sorted() {
        let marks = tag(*b"schi", r"vehicles\banshee\shaders\marks");
        for model in [r"vehicles\banshee\banshee", r"characters\cortana\cortana"] {
            let surface = Surface { permutation: 2, turn: 0, depth: false };
            assert_eq!(asked(&rules(Dx9Place::Object), model, &marks), [(surface, PartKind::Opaque, PartRole::Decal)]);
        }
    }
}
