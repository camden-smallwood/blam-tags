//! Energy shields and the flash of a hit: a second look over the meshes of an
//! object, added to the picture after its own parts, for a level and for the
//! preview of one object.
//!
//! [`ShieldLayer`] does what is alike in the games: which objects have a
//! shield, which of their parts take it, when it shows and how far it has faded
//! with its object. A shield's mesh is the object's own with another list of
//! parts, so no vertex is copied, and its row names the object, whose pose it
//! takes. What differs is a rule set ([`ShieldDrawRules`]): the shader, the
//! parts and the place in the order.
//!
//! **What shows**
//! - **Halo CE:** the object's `modifier shader`, always there; a plasma whose
//!   own intensity says how much of it shows, nothing until the shield is hit.
//!   It draws after the object's last part and never reads its camouflage:
//!   0x5E72C0 puts the shader into the render parameters before it looks at the
//!   camouflage, 0x6204E0 queues it (0x620890) before the camouflage's branch,
//!   0x753E10 draws the queue after the last camouflaged part of the same
//!   object, and 0x7B3BB0, which draws the plasma, asks for no camouflage.
//! - **Halo 2:** the overlay shaders of the `.model`: the hologram's and the
//!   shield's two. They have no stage of their own. MCC Sapien submits the model
//!   once more with each (`0x672760`), so [`ShieldLayer::submit`] puts them into
//!   the view and the layers of their passes draw them. Those two submissions
//!   carry section flag 0x8000 (`0x672C11`, `0x672C83`): a layer then draws the
//!   parts with the submission's shader in place of their own (`0x82B639` hands
//!   the override to `0x81F630`, which looks it up at `0x81F782`), as our cover
//!   does with its one material. The shield's strength (+1DCh) is kept as a
//!   byte at +77h of the part's render state (`0x81E9D7`; the state is the
//!   datum of `0x13C4EC8` from +BCh, `0x81A930`). Nothing reads that byte:
//!   not the thirteen other functions that take a part's state from the
//!   section list (`0x81EDB0`; only `0xAA77C1` and `0xAA7841` read the
//!   camouflage byte beside it, +76h), nor those that reach the datum, so it
//!   changes nothing here. The hologram's submission takes the children of the
//!   object along (`0x672982`, `0x672DFD`), so what it carries wears its
//!   hologram shader too ([`handed_down`]); the shield's two leave them out
//!   (`0x672C38`, `0x672C9D`). While a hologram runs the object is a group: its
//!   own parts leave the world's layers with it (see
//!   `render_player_view_halo2`). A shield
//!   makes no group: the group of type 1 (`0x672B27`) comes with the
//!   submission of flag 2, the active camouflage ("active camo group",
//!   `0x81FE78`), and is drawn as a node of the sorted list there. A shield on
//!   an object that is in a group is drawn with that (`0x672BB6`, `0x672C71`
//!   copy the object's data, its group too).
//! - **Halo 3 and ODST:** a unit's damage and its overshield
//!   ([`ShieldImpactRule`]).
//! - **Reach, Halo 4 and Halo 2 Anniversary:** the `shield_impact` parts of
//!   effects that run on the object, then the object's own shield while it has
//!   taken damage, or always where its tag says so ([`shield_values`]).
//!
//! **How far it shows.** The game draws a shield from the submission of its
//! object, so it is there exactly as far as the object is: each piece takes the
//! fade and the parts that the view chose for the mesh it covers. It has no
//! distance of its own. In Halo 4 and Halo 2 Anniversary it goes over to the
//! object's imposter once that is all that shows
//! ([`shield_impact`](crate::render::render_objects_halo4::shield_impact)).
//!
//! **Where it draws.** Reach, Halo 4 and Halo 2 Anniversary sort each object's
//! shields among the see-through parts, one element at the object's bounding
//! sphere center 5 cm nearer (`ShieldLayer::sorted_groups`); the other games
//! draw them in a stage of their own after the sorted list.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::marker::PhantomData;
use std::sync::{Arc, PoisonError};

use blam_shade::interface::{BlockLifetime, TextureKind, WgpuInterface, texture_binding_name};
use blam_shade::shader_library::PassRequest;
use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, HALO3_SHIELD_IMPACT, HALO3_SHIELD_IMPACT_PROCEDURAL_UV,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::effects::definition::{EffectDefinition, EffectPart, EffectPartKind, PartRun};
use blam_sim::effects::effects::started::{EffectHost, StartedEffect};
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::objects::carried::CarriedThings;
use blam_sim::models::model_definitions_halo2::{OverlayKind, OverlayShader};
use blam_sim::objects::damage_reach::{OVERSHIELD, SHIELD_DAMAGE, ShieldImpactRule};
use blam_sim::objects::object_definitions::{ObjectDefinition, ObjectModel};
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_markers::MarkerAt;
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_shield_reach::{
    EffectShield, Halo3ShieldImpact, ShieldImpactDefinition, ShieldValues, effect_shield_values, shield_impact_of,
    shield_values,
};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::{DefaultImage, FinishedRenderMethod, MethodPlace};
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::tag_files::{LoadedTag, Tags};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::Aabb;
use blam_tags::render_geometry::{GeometryMeshes, GeometryParams, RenderGeometry};
use blam_tags::render_method::{AlphaBlendMode, GlobalRenderMethodFlags};
use blam_tags::render_model::RenderModel;
use blam_tags::{TagKey, TagReferenceAt};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo1Slot, Halo3Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart, PartKind, SortPoint};
use crate::render::render_object_imposters::{ImposterOver, ImposterPacking, ObjectImposters, stands_alone};
use crate::render::render_object_layer::{ObjectLayer, ObjectSlots};
use crate::render::render_object_model::{ModelMeshes, ModelPart, ModelRules, ModelSpec, PartRole};
use crate::render::render_objects_halo2::overlay_materials;
use crate::render::render_rules::RenderRules;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, SortedGroup, StageDesc, StageKind, StageParts,
    StageView, TargetRef, TargetSet,
};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::{LevelAssets, WorldRef};
use crate::render::views::game_views::{Halo1Game, Halo3Game, Halo4Game, ReachGame};
use crate::render::views::render_player_view_halo2::{entries, family_path};
use crate::render::views::render_player_view_halo4::queue_transparent;
use crate::render_methods::dx9_material::{Dx9Material, Dx9Place};
use crate::render_methods::gen3_entries::{ALBEDO, LIT, StateRule};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, baked_sampler, fault_text, guarded_material};
use crate::render_methods::material_pass_rules::MaterialPassRules;
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialSort, MaterialTexture, PassRef,
    Sharing, SortLayer, VertexKind, ViewVariant,
};
use crate::render_methods::render_method_submit_halo1::TRANSPARENT;
use crate::render_methods::shader_pass::{ShaderPass, named_texture};

/// A slot a shield is drawn over: its instance, distance and parts.
type ShownSlot = (u32, f32, Arc<[u16]>);

/// The one entry of a `shield_impact` material.
pub const SHIELD: EntryName = EntryName("shield");

/// What differs by game in how a shield is drawn. (How a shield loads and fails
/// is `ShieldRules` of blam-sim.)
pub trait ShieldDrawRules: Send + Sync + 'static {
    /// The game's shader over a part of the object's own meshes that draws with
    /// `of`. `None`: the part takes no shield, or the shader could not be made,
    /// which has its note.
    fn material(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition, of: &MaterialEntry) -> Option<MaterialEntry>;
    /// The game's shader over an object's imposter, where it draws one. `rigid`:
    /// the imposter follows one node.
    fn over_imposter(&self, _cx: &MaterialBuild<'_>, _impact: &ShieldImpactDefinition, _rigid: bool) -> Option<MaterialEntry> {
        None
    }
    /// Where a shield sorts from the object it covers.
    fn bias(&self) -> SortBias;
}

/// Halo CE: no `shield_impact` tag, the object's `modifier shader` alone.
#[derive(Debug, Clone, Copy)]
pub struct Halo1ShieldRules;

/// Halo 2: no `shield_impact` tag, the overlay shaders of the `.model`.
#[derive(Debug, Clone, Copy)]
pub struct Halo2ShieldRules;

/// Halo 3 and, with `odst`, ODST.
#[derive(Debug, Clone, Copy)]
pub struct Halo3ShieldRules {
    pub odst: bool,
}

/// Its rules stand beside Reach's objects:
/// [`shield_impact`](crate::render::render_objects_reach::shield_impact).
#[derive(Debug, Clone, Copy)]
pub struct ReachShieldRules;

/// Halo 4 and Halo 2 Anniversary; the rules stand beside Halo 4's objects:
/// [`shield_impact`](crate::render::render_objects_halo4::shield_impact).
#[derive(Debug, Clone, Copy)]
pub struct Halo4ShieldRules;

impl ShieldDrawRules for Halo1ShieldRules {
    fn material(&self, _cx: &MaterialBuild<'_>, _impact: &ShieldImpactDefinition, _of: &MaterialEntry) -> Option<MaterialEntry> {
        None
    }

    fn bias(&self) -> SortBias {
        SortBias::default()
    }
}

impl ShieldDrawRules for Halo2ShieldRules {
    fn material(&self, _cx: &MaterialBuild<'_>, _impact: &ShieldImpactDefinition, _of: &MaterialEntry) -> Option<MaterialEntry> {
        None
    }

    fn bias(&self) -> SortBias {
        SortBias::default()
    }
}

impl ShieldDrawRules for Halo3ShieldRules {
    /// Every lit part of the object, opaque or not, but no decal
    /// (`submit_object_mesh_parts`, Ares `render/render_objects.cpp` 540-562),
    /// after all other transparents (`_transparent_sort_layer_post`), culled as
    /// the part itself is.
    fn material(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition, of: &MaterialEntry) -> Option<MaterialEntry> {
        let fixed = impact.halo3.as_ref()?;
        if method_under(cx, of).is_some_and(|method| method.decal.is_some()) {
            return None;
        }
        let own = [ALBEDO, LIT].into_iter().find_map(|entry| {
            [VertexKind::Skinned, VertexKind::Rigid].into_iter().find_map(|vertex| of.passes.pass(entry, vertex))
        });
        let pass = ShieldPass {
            plain: HALO3_SHIELD_IMPACT,
            procedural: self.odst.then_some(HALO3_SHIELD_IMPACT_PROCEDURAL_UV),
            renamed: &[],
            fixed: Halo3ShieldImpact::NAMES.into_iter().zip(fixed.0).collect(),
            sort: MaterialSort { layer: SortLayer::POST, offset: self.bias().offset() },
            two_sided: own.is_some_and(|pass| pass.state.cull == CullKey::NONE),
        };
        pass.build(cx, impact)
    }

    fn bias(&self) -> SortBias {
        SortBias::default()
    }
}

// ----------------------------------------------------------------- the material

/// The finished render method under a part's material (Halo 3, ODST, Reach).
/// `None`: a stand-in, or no shader of these games.
pub(crate) fn method_under(cx: &MaterialBuild<'_>, of: &MaterialEntry) -> Option<Arc<FinishedRenderMethod>> {
    match shader_under(cx, of)? {
        SurfaceShader::Method(method) => Some(method),
        SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => None,
    }
}

/// The finished shader a part's material was made of.
pub(crate) fn shader_under(cx: &MaterialBuild<'_>, of: &MaterialEntry) -> Option<SurfaceShader> {
    let shader = &of.origin.as_ref()?.shader;
    Some(surface_shader(cx.tags, Some(TagReferenceAt { group: shader.group, name: shader.name.as_str() })))
}

/// The names under which a shield's shader reads the depth of what is behind
/// it.
const DEPTH_MAPS: [&str; 2] = ["depth_buffer", "psDepthSampler_texture"];

/// A game's shield shader as a material.
pub(crate) struct ShieldPass {
    pub plain: EngineShaderId,
    /// Drawn for a tag with `use procedural uv generation`.
    pub procedural: Option<EngineShaderId>,
    /// A map of the shader and the name the tag's form has for it, where the
    /// two differ.
    pub renamed: &'static [(&'static str, &'static str)],
    /// The tag's values that never change.
    pub fixed: Vec<(&'static str, [f32; 4])>,
    pub sort: MaterialSort,
    pub two_sided: bool,
}

impl ShieldPass {
    /// `None` has its note.
    pub fn build(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition) -> Option<MaterialEntry> {
        let asked = self.procedural.filter(|_| impact.procedural).into_iter().chain([self.plain]);
        for shader in asked {
            let made = self.tried(cx, impact, shader, None);
            // The plain shader stands in for the procedural one.
            if made.is_some() {
                return made;
            }
        }
        None
    }

    /// The plain shader over an object's imposter. `None` has its note.
    pub fn build_over_imposter(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition, rigid: bool) -> Option<MaterialEntry> {
        self.tried(cx, impact, self.plain, Some(rigid))
    }

    fn tried(&self, cx: &MaterialBuild<'_>, impact: &ShieldImpactDefinition, shader: EngineShaderId, imposter: Option<bool>) -> Option<MaterialEntry> {
        let made = match cx.shaders.pass(&PassRequest::Engine { shader, case: 0 }) {
            Ok(translated) => self.made(cx, impact, shader, &translated.interface, imposter),
            Err(fault) => Err(fault_text(&fault)),
        };
        match made {
            Ok(passes) => Some(MaterialEntry { passes, origin: None, wants_scope_camera: false }),
            Err(why) => {
                cx.tags.note(format!("{}: {why}", impact.tag.path));
                None
            }
        }
    }

    fn made(
        &self,
        cx: &MaterialBuild<'_>,
        impact: &ShieldImpactDefinition,
        shader: EngineShaderId,
        interface: &WgpuInterface,
        imposter: Option<bool>,
    ) -> Result<Arc<ShaderPass>, String> {
        let MaterialPassRules::Gen3(rules) = RenderRules::of(Some(cx.game)).materials else {
            return Err(format!("{:?} has no shield shader", cx.game));
        };
        let layout = if imposter.is_some() { ImposterPacking::of(cx.game).layout().id() } else { rules.skinned_layout };
        let mut pass = ShaderPass::engine(cx, shader, 0)?
            .entry(SHIELD)
            .layout(layout)
            .state(shield_state(rules.states, self.two_sided))
            .sort(self.sort);
        if let Some(rigid) = imposter {
            pass = pass.value("vs_render_rigid_imposter", UniformValue::Bool(rigid));
        }
        for name in DEPTH_MAPS {
            if named_texture(interface, name).is_some() {
                pass = pass.texture(name, MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()));
            }
        }
        for (own, image, sampler) in &impact.textures {
            let name = self.map_name(own);
            // The procedural shader has fewer maps than the tag.
            if let Some(binding) = named_texture(interface, name) {
                let sampler = baked_sampler(*sampler, None, 1.0);
                pass = pass.texture(name, cx.textures.bitmap(cx.tags, Some(&image.bitmap), DefaultImage::White, binding.kind, sampler));
            }
        }
        for &(name, value) in &self.fixed {
            if writes(interface, name) {
                pass = pass.value(name, UniformValue::Vec4(value));
            }
        }
        pass.build()
    }

    /// What the shader calls the map that the tag's form calls `own`.
    fn map_name(&self, own: &'static str) -> &'static str {
        match self.renamed.iter().find(|(_, tag)| *tag == own) {
            Some((shader, _)) => shader,
            None => texture_binding_name(own).1,
        }
    }
}

/// Whether the pass has a value of that name that a material may write: a game's
/// variants of the shader do not all read the same.
fn writes(interface: &WgpuInterface, name: &str) -> bool {
    interface.members().any(|(lifetime, member)| {
        member.name == name
            && match lifetime {
                BlockLifetime::Material | BlockLifetime::Draw => true,
                BlockLifetime::View | BlockLifetime::Object => false,
            }
    })
}

/// Added to the picture, tested against the depth and not written to it.
fn shield_state(states: fn(StateRule, AlphaBlendMode) -> PassState, two_sided: bool) -> PassState {
    let state = states(StateRule::Shield, AlphaBlendMode::Additive);
    if two_sided { PassState { cull: CullKey::NONE, ..state } } else { state }
}

/// Halo CE's `modifier shader` as an object draws it. `None` has its note.
fn modifier_material(cx: &MaterialBuild<'_>, shader: &TagReference) -> Option<MaterialEntry> {
    let slot = TagReferenceAt { group: shader.group?, name: &shader.path };
    let surface = surface_shader(cx.tags, Some(slot));
    if matches!(surface, SurfaceShader::Failed { .. }) {
        // It has its note.
        return None;
    }
    let passes = match Dx9Material::new(cx, &surface, Dx9Place::Object, SurfaceInputs::default()) {
        Ok(passes) => passes,
        Err(why) => {
            cx.tags.note(why);
            return None;
        }
    };
    let origin = cx.tags.noted(cx.tags.key(shader)).map(|shader| MaterialOrigin { shader, place: MethodPlace::Tag });
    Some(MaterialEntry { passes, origin, wants_scope_camera: false })
}

/// Stands for the material of a part that only a shield draws, when the rules
/// are asked about its shader. It is never put into a scene.
struct Undrawn;

impl MaterialPasses for Undrawn {
    fn revision(&self) -> u64 {
        0
    }

    fn pass(&self, _entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        None
    }

    fn facts(&self, _entry: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Draw, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false }
    }

    fn bind(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}

    fn images(&self, _visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {}

    fn passes(&self, _visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {}
}

// ---------------------------------------------------------------- which shields

/// Why an object has a shield, and what it is drawn with.
#[derive(Debug, Clone)]
enum Source {
    /// Halo CE.
    Modifier(TagReference),
    /// Halo 2.
    Overlay(OverlayShader),
    /// Halo 3 and ODST.
    Flash(ShieldImpactRule, Arc<ShieldImpactDefinition>),
    /// Reach and later: that of the object's damage sections.
    Own(Arc<ShieldImpactDefinition>),
    /// Reach and later: a part of an effect that can run on the object.
    Effect(Arc<ShieldImpactDefinition>),
}

impl Source {
    fn tag(&self) -> &TagReference {
        match self {
            Self::Modifier(shader) => shader,
            Self::Overlay(overlay) => &overlay.shader,
            Self::Flash(_, impact) | Self::Own(impact) | Self::Effect(impact) => &impact.tag,
        }
    }
}

/// Finds the shields of objects, once for each definition.
struct Sources<'a> {
    game: GameId,
    tags: &'a Tags,
    /// By the definition's address.
    own: HashMap<usize, Vec<Source>>,
    /// What each object carries by attachment. Empty while nothing that can run
    /// in this world has a shield: then no effect is opened for one.
    carried: HashMap<ObjectIndex, Vec<&'a Arc<EffectDefinition>>>,
    /// Whether any effect of the world has one.
    effects: bool,
}

impl<'a> Sources<'a> {
    fn new(tags: &'a Tags, game: GameId, things: &'a CarriedThings, effects: bool) -> Self {
        let mut carried: HashMap<ObjectIndex, Vec<&Arc<EffectDefinition>>> = HashMap::new();
        if effects {
            for effect in &things.effects {
                carried.entry(effect.at.object).or_default().push(&effect.definition);
            }
        }
        Self { game, tags, own: HashMap::new(), carried, effects }
    }

    /// The shields `object` can show, in the order they are drawn: those of
    /// effects first (`effects_submit_cheap_attachments` runs before the
    /// objects are submitted), then its own.
    fn of(&mut self, object: ObjectIndex, definition: &Arc<ObjectDefinition>) -> Vec<Source> {
        let mut found: Vec<Arc<ShieldImpactDefinition>> = Vec::new();
        if self.effects {
            let mut opened = HashSet::new();
            for effect in self.carried.get(&object).into_iter().flatten() {
                effect_shields(self.tags, effect, &mut opened, &mut found);
            }
            for event in self.started_by_name(definition) {
                effect_shields(self.tags, &event, &mut opened, &mut found);
            }
        }
        let own = match self.own.get(&(Arc::as_ptr(definition) as usize)) {
            Some(own) => own.clone(),
            None => {
                let own = own_shields(self.tags, self.game, definition);
                self.own.insert(Arc::as_ptr(definition) as usize, own.clone());
                own
            }
        };
        found.into_iter().map(Source::Effect).chain(own).collect()
    }

    /// The effects an object starts at an event: firing, melee, a device's
    /// edge, a shield that breaks or comes back.
    fn started_by_name(&self, definition: &ObjectDefinition) -> Vec<Arc<EffectDefinition>> {
        let events = definition.effects.events(self.tags);
        let mut tags: Vec<&TagReference> = Vec::new();
        for event in events.iter() {
            if !tags.contains(&&event.effect) {
                tags.push(&event.effect);
            }
        }
        tags.into_iter().filter_map(|effect| self.tags.noted(self.tags.runtime::<EffectDefinition>(effect, &()))).collect()
    }
}

/// The `shield_impact` tags in the parts of `effect` and of the effects its
/// parts start, each once. One that refuses third person never shows here.
fn effect_shields(
    tags: &Tags,
    effect: &EffectDefinition,
    opened: &mut HashSet<TagReference>,
    found: &mut Vec<Arc<ShieldImpactDefinition>>,
) {
    if !opened.insert(effect.tag.clone()) {
        return;
    }
    for part in effect.events.iter().flat_map(|event| &event.parts) {
        if let EffectPartKind::Shield(impact) = &part.kind {
            if impact.third_person && !found.iter().any(|known| known.tag == impact.tag) {
                found.push(Arc::clone(impact));
            }
        } else if let EffectPartKind::Effect(inner) = &part.kind
            && let Some(inner) = tags.noted(tags.runtime::<EffectDefinition>(inner, &()))
        {
            effect_shields(tags, &inner, opened, found);
        }
    }
}

/// The shields an object has without any effect.
fn own_shields(tags: &Tags, game: GameId, definition: &ObjectDefinition) -> Vec<Source> {
    match game {
        GameId::Halo2 => definition.overlays.iter().cloned().map(Source::Overlay).collect(),
        _ => own_shield(tags, game, definition).into_iter().collect(),
    }
}

fn own_shield(tags: &Tags, game: GameId, definition: &ObjectDefinition) -> Option<Source> {
    match game {
        GameId::HaloCe => {
            let tag = tags.noted(tags.tag(&definition.tag))?;
            let shader = tag.root().holder_of("modifier shader")?.reference("modifier shader")?;
            (!shader.name.is_empty()).then(|| Source::Modifier(TagReference { group: Some(shader.group), path: shader.name.to_owned() }))
        }
        GameId::Halo3 | GameId::Halo3Odst => {
            let model = model_tag(tags, definition)?;
            let rule = ShieldImpactRule::read(definition.kind, Some(&model.root()));
            if !rule.unit {
                return None;
            }
            let impact = impact_of(tags, game, &model)?;
            impact.halo3.is_some().then_some(Source::Flash(rule, impact))
        }
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => impact_of(tags, game, &model_tag(tags, definition)?).map(Source::Own),
        // Halo 2 can have several ([`own_shields`]).
        GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    }
}

/// The object's `model` tag, or the tag itself where a model was opened alone.
fn model_tag(tags: &Tags, definition: &ObjectDefinition) -> Option<LoadedTag> {
    let tag = tags.noted(tags.tag(&definition.tag))?;
    if tag.key().group == u32::from_be_bytes(*b"hlmt") {
        return Some(tag);
    }
    let model = tag.root().holder_of("model")?.reference("model")?;
    tags.noted(tags.tag(model))
}

fn impact_of(tags: &Tags, game: GameId, model: &LoadedTag) -> Option<Arc<ShieldImpactDefinition>> {
    let impact = shield_impact_of(&model.root(), game)?;
    tags.noted(tags.runtime::<ShieldImpactDefinition>(&impact, &()))
}

// ------------------------------------------------------------------ their meshes

/// What a part of a shield's mesh shows with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Follows {
    /// The part of that number of the mesh it covers.
    Part(u16),
    /// A region's permutation: the part is in no mesh of the object.
    Permutation { region: u8, permutation: u16 },
}

/// A mesh with a shield's materials, for all objects that have it.
#[derive(Debug, Clone)]
struct Cover {
    mesh: MeshId,
    /// By part of the mesh.
    follows: Arc<[Follows]>,
}

/// A piece of a render model's mesh with those of its parts that only a shield
/// draws.
struct HiddenPiece {
    /// Its parts have no material yet.
    desc: MeshDesc,
    /// By part: its shader, and what it shows with.
    parts: Vec<(TagKey, Follows)>,
}

/// What a shield's material depends on beside the shield.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Under {
    /// Nothing: Halo CE's covers whatever part there is.
    Any,
    /// A material of the object, by its revision.
    Material(u64),
    /// The shader of a part that has no material.
    Shader(TagKey),
    /// An object's imposter, whose material says nothing to a shield.
    Imposter { rigid: bool },
}

/// Makes the covers of a world, each once.
struct Covers<'a, R: ?Sized> {
    cx: &'a MaterialBuild<'a>,
    rules: &'a R,
    spec: ModelSpec,
    existing: Option<&'a LevelAssets>,
    /// By the covered mesh and the shield's tag.
    meshes: HashMap<(MeshId, TagReference), Option<Cover>>,
    /// By the shield's tag and what it covers.
    materials: HashMap<(TagReference, Under), Arc<[MaterialId]>>,
    /// The shields' passes so far. Covered materials that differ in nothing a
    /// shield reads share one.
    passes: Vec<(TagReference, PassRef, MaterialId)>,
    /// By render model.
    hidden: HashMap<TagReference, Arc<[HiddenPiece]>>,
    /// By render model and the shield's tag.
    hidden_covers: HashMap<(TagReference, TagReference), Vec<Cover>>,
}

impl<'a, R: ShieldDrawRules + ?Sized> Covers<'a, R> {
    fn new(cx: &'a MaterialBuild<'a>, rules: &'a R, spec: ModelSpec, existing: Option<&'a LevelAssets>) -> Self {
        Self {
            cx, rules, spec, existing, meshes: HashMap::new(), materials: HashMap::new(),
            passes: Vec::new(), hidden: HashMap::new(), hidden_covers: HashMap::new(),
        }
    }

    /// The shield of `source` over one mesh of `model`. `None`: no part of it
    /// takes a shield.
    fn over(&mut self, sink: &mut SceneSink, model: &ModelMeshes, at: u16, source: &Source) -> Option<Cover> {
        let covered = model.meshes.get(usize::from(at))?;
        let key = (covered.mesh, source.tag().clone());
        if let Some(known) = self.meshes.get(&key) {
            return known.clone();
        }
        let desc = sink.mesh_desc(covered.mesh, self.existing.map(|assets| assets.meshes.as_slice()))?.clone();
        let mut parts = Vec::new();
        let mut follows = Vec::new();
        let mut taken = HashSet::new();
        let triangles = |part: &MeshPart, of: &ModelPart| (part.index_start, part.index_count, of.region, of.permutation, of.levels, of.instance);
        for (number, (part, of)) in (0..=u16::MAX).zip(desc.parts.iter().zip(&covered.parts)) {
            match of.role {
                // Whether a decal takes the shield is the game's rule.
                PartRole::Drawn | PartRole::Decal | PartRole::Detail { .. } => {}
                // The part before it once more, for the depth.
                PartRole::Twin => continue,
            }
            // A shader with several passes of its own has as many parts over
            // the same triangles. The same triangles in two permutations are
            // two parts, for they show at different times.
            if !taken.insert(triangles(part, of)) {
                continue;
            }
            let Some(under) = sink.material_entry(part.material, self.existing.map(|assets| assets.materials.as_slice())).cloned() else { continue };
            let revision = Under::Material(under.passes.revision());
            let materials = self.material(sink, source, revision, &under);
            if matches!(source, Source::Overlay(_)) {
                let drawn = |material: MaterialId| {
                    let mut drawn = Vec::new();
                    if let Some(material) = sink.material_entry(material, self.existing.map(|assets| assets.materials.as_slice())) {
                        material.passes.passes(&mut |entry, _, _| drawn.push(entry));
                    }
                    drawn
                };
                let same = desc.parts.iter().zip(&covered.parts).filter(|(other, its)| triangles(other, its) == triangles(part, of));
                let own: Vec<EntryName> = same.flat_map(|(other, _)| drawn(other.material)).collect();
                let cover: Vec<EntryName> = materials.iter().flat_map(|material| drawn(*material)).collect();
                if hologram_leaves_out(&own, &cover) {
                    continue;
                }
            }
            for &material in materials.iter() {
                parts.push(MeshPart { material, kind: PartKind::Transparent, ce_link: None, ..part.clone() });
                follows.push(Follows::Part(number));
            }
        }
        let made = self.mesh(sink, desc, parts, follows);
        self.meshes.insert(key, made.clone());
        made
    }

    /// What `source` draws over the parts of a render model that no other pass
    /// draws, one cover for each piece that has such parts.
    fn over_hidden(&mut self, sink: &mut SceneSink, model: &ObjectModel, drawn: Option<&ModelMeshes>, source: &Source) -> Vec<Cover> {
        let key = (model.render_model.clone(), source.tag().clone());
        if let Some(known) = self.hidden_covers.get(&key) {
            return known.clone();
        }
        let pieces = match self.hidden.get(&key.0) {
            Some(known) => Arc::clone(known),
            None => {
                let read: Arc<[HiddenPiece]> = hidden_pieces(self.cx.tags, &self.spec, &key.0, &shaders_of(sink, self.existing, drawn)).into();
                self.hidden.insert(key.0.clone(), Arc::clone(&read));
                read
            }
        };
        let mut covers = Vec::new();
        for piece in pieces.iter() {
            let mut parts = Vec::new();
            let mut follows = Vec::new();
            for (part, (shader, shows_with)) in piece.desc.parts.iter().zip(&piece.parts) {
                let origin = MaterialOrigin { shader: shader.clone(), place: MethodPlace::Tag };
                let under = MaterialEntry { passes: Arc::new(Undrawn), origin: Some(origin), wants_scope_camera: false };
                for &material in self.material(sink, source, Under::Shader(shader.clone()), &under).iter() {
                    parts.push(MeshPart { material, ..part.clone() });
                    follows.push(*shows_with);
                }
            }
            covers.extend(self.mesh(sink, piece.desc.clone(), parts, follows));
        }
        self.hidden_covers.insert(key, covers.clone());
        covers
    }

    /// The shield of `source` over an object's imposter, a part for each
    /// permutation of each region. `None`: the game draws none there.
    fn over_imposter(&mut self, sink: &mut SceneSink, imposter: ImposterOver<'_>, source: &Source) -> Option<Cover> {
        let key = (imposter.mesh, source.tag().clone());
        if let Some(known) = self.meshes.get(&key) {
            return known.clone();
        }
        let desc = sink.mesh_desc(imposter.mesh, self.existing.map(|assets| assets.meshes.as_slice()))?.clone();
        let under = MaterialEntry { passes: Arc::new(Undrawn), origin: None, wants_scope_camera: false };
        let mut parts = Vec::new();
        let mut follows = Vec::new();
        for &material in self.material(sink, source, Under::Imposter { rigid: imposter.rigid }, &under).iter() {
            for (region, permutation, part) in imposter.parts() {
                let Some(part) = desc.parts.get(usize::from(part)) else { continue };
                parts.push(MeshPart { material, kind: PartKind::Transparent, ce_link: None, ..part.clone() });
                follows.push(Follows::Permutation { region, permutation });
            }
        }
        let made = self.mesh(sink, desc, parts, follows);
        self.meshes.insert(key, made.clone());
        made
    }

    /// `desc` with other parts, uploaded and in the scene.
    fn mesh(&self, sink: &mut SceneSink, desc: MeshDesc, parts: Vec<MeshPart>, follows: Vec<Follows>) -> Option<Cover> {
        if parts.is_empty() {
            return None;
        }
        // The shield's stages read the vertex alone, no baked light.
        let mesh = MeshDesc { parts, ..desc }.with_streams(Vec::new());
        // The layers' meshes were sent before the merge.
        self.cx.sink.mesh(&mesh);
        Some(Cover { mesh: sink.mesh(mesh), follows: follows.into() })
    }

    fn material(&mut self, sink: &mut SceneSink, source: &Source, key: Under, under: &MaterialEntry) -> Arc<[MaterialId]> {
        let tag = source.tag();
        let (key, entry) = match source {
            Source::Modifier(_) | Source::Overlay(_) => (Under::Any, TRANSPARENT),
            Source::Flash(..) | Source::Own(_) | Source::Effect(_) => (key, SHIELD),
        };
        let imposter = if let Under::Imposter { rigid } = key { Some(rigid) } else { None };
        let key = (tag.clone(), key);
        if let Some(known) = self.materials.get(&key) {
            return Arc::clone(known);
        }
        let shader = self.cx.tags.key(tag).ok();
        let made: Vec<MaterialEntry> = guarded_material(self.cx.tags, shader.as_ref(), || match source {
            Source::Modifier(shader) => modifier_material(self.cx, shader).into_iter().collect(),
            Source::Overlay(overlay) => overlay_materials(self.cx, &overlay.shader),
            Source::Flash(_, impact) | Source::Own(impact) | Source::Effect(impact) => match imposter {
                Some(rigid) => self.rules.over_imposter(self.cx, impact, rigid),
                None => self.rules.material(self.cx, impact, under),
            }
            .into_iter()
            .collect(),
        });
        let ids: Arc<[MaterialId]> = made.into_iter().map(|made| {
            let pass = [VertexKind::Skinned, VertexKind::Rigid].into_iter().find_map(|vertex| made.passes.pass(entry, vertex));
            // Those over an imposter share a pass and differ in a value.
            let same = pass.as_ref().filter(|_| imposter.is_none()).and_then(|pass| self.passes.iter().find(|(of, known, _)| of == tag && Arc::ptr_eq(known, pass)));
            match same {
                Some((_, _, known)) => *known,
                None => {
                    let id = sink.material(made);
                    self.passes.extend(pass.map(|pass| (tag.clone(), pass, id)));
                    id
                }
            }
        }).collect();
        self.materials.insert(key, Arc::clone(&ids));
        ids
    }
}

/// The shaders that the object's own meshes draw with.
fn shaders_of(sink: &SceneSink, existing: Option<&LevelAssets>, drawn: Option<&ModelMeshes>) -> HashSet<TagKey> {
    let meshes = drawn.into_iter().flat_map(|model| &model.meshes);
    let parts = meshes.filter_map(|mesh| sink.mesh_desc(mesh.mesh, existing.map(|assets| assets.meshes.as_slice()))).flat_map(|mesh| &mesh.parts);
    let materials = parts.filter_map(|part| sink.material_entry(part.material, existing.map(|assets| assets.materials.as_slice())));
    materials.filter_map(|material| Some(material.origin.as_ref()?.shader.clone())).collect()
}

/// The parts of a Reach render model whose shader is flagged `only render for
/// shields`: `render_model_postprocess` makes them a shield's, whatever their
/// `part type` says, and no pass of the object draws them. A shader in `drawn`
/// is in the object's meshes and is covered there.
fn hidden_pieces(tags: &Tags, spec: &ModelSpec, render_model: &TagReference, drawn: &HashSet<TagKey>) -> Vec<HiddenPiece> {
    // The object's own meshes note what is wrong with the model.
    let Some(tag) = tags.tag(render_model).ok() else { return Vec::new() };
    let Ok(model) = RenderModel::from_tag(&tag) else { return Vec::new() };
    let hidden: Vec<Option<TagKey>> = model
        .materials
        .iter()
        .map(|material| {
            let shader = (material.render_method_group, material.render_method.as_str());
            if shader.1.trim().is_empty() {
                return None;
            }
            let method = tags.runtime::<FinishedRenderMethod>(shader, &MethodPlace::Tag).ok()?;
            if !method.method.flags.contains(GlobalRenderMethodFlags::OnlyRenderForShields) {
                return None;
            }
            tags.key(shader).ok().filter(|key| !drawn.contains(key))
        })
        .collect();
    if hidden.iter().all(Option::is_none) {
        return Vec::new();
    }

    let has_hidden = |mesh: u16| {
        let is_hidden = |material: i16| {
            let material = usize::try_from(material).ok();
            material.and_then(|material| hidden.get(material)).is_some_and(Option::is_some)
        };
        let mesh = model.render_geometry.meshes.get(usize::from(mesh));
        mesh.is_some_and(|mesh| mesh.parts.iter().any(|part| is_hidden(part.render_method_index)))
    };
    let mut uses: BTreeMap<u16, Vec<Follows>> = BTreeMap::new();
    for (region, of_region) in (0..=u8::MAX).zip(&model.regions) {
        for (permutation, of) in (0..=u16::MAX).zip(&of_region.permutations) {
            let Ok(first) = u16::try_from(of.mesh_index) else { continue };
            let count = u16::try_from(of.mesh_count).unwrap_or(0);
            for mesh in (first..first.saturating_add(count)).filter(|mesh| has_hidden(*mesh)) {
                uses.entry(mesh).or_default().push(Follows::Permutation { region, permutation });
            }
        }
    }
    if uses.is_empty() {
        return Vec::new();
    }
    let meshes = GeometryMeshes::Of(uses.keys().copied().collect());
    let params = GeometryParams { meshes, ..GeometryParams::model(spec.node_slots, spec.unweighted_slot) };
    let Some(geometry) = tags.noted(tags.runtime::<RenderGeometry>(render_model, &params)) else { return Vec::new() };

    let mut pieces = Vec::new();
    for (number, places) in &uses {
        let Some(mesh) = geometry.mesh(usize::from(*number)) else { continue };
        let bounds = Aabb { min: mesh.bounds[0], max: mesh.bounds[1] };
        for piece in &mesh.pieces {
            let mut drawn = Vec::new();
            let mut parts = Vec::new();
            for part in piece.parts.iter().filter(|part| part.index_count > 0) {
                let Some(Some(shader)) = hidden.get(usize::from(part.material_index)) else { continue };
                let sort = part.sort_position.map(|sort| SortPoint {
                    position: [sort.position.x, sort.position.y, sort.position.z],
                    farther: 0.0,
                    plane: None,
                });
                for place in places {
                    // The material comes with the shield that covers it.
                    let own = MeshPart::new(part.index_start, part.index_count, MaterialId(0));
                    drawn.push(MeshPart { kind: PartKind::Transparent, sort, ..own });
                    parts.push((shader.clone(), *place));
                }
            }
            if !drawn.is_empty() {
                pieces.push(HiddenPiece { desc: MeshDesc::of_piece(piece, bounds, drawn), parts });
            }
        }
    }
    pieces
}

// ------------------------------------------------------------------- the feature

/// The shields of all objects of a world, a level's or one object's.
pub struct ShieldLayer<R: ShieldDrawRules> {
    game: GameId,
    /// In object order; of one object in the order of [`Sources::of`].
    draws: Vec<ShieldDraw>,
    /// Objects that an effect can shield, ascending.
    worn: Vec<ObjectIndex>,
    rules: PhantomData<R>,
}

/// One shield of one object. Its values are worked out once, whatever the
/// number of its pieces.
#[derive(Debug, Clone)]
pub(crate) struct ShieldDraw {
    object: ObjectIndex,
    /// The object whose functions turn an overlay shader on: `object`, or in
    /// Halo 2 one that it hangs on ([`handed_down`]).
    driver: ObjectIndex,
    source: Source,
    /// The slots of the object's own instances.
    near: Vec<u32>,
    pieces: Vec<ShieldPiece>,
}

#[derive(Debug, Clone)]
struct ShieldPiece {
    slot: u32,
    /// The slot of the instance it covers. `None`: a mesh the object itself
    /// does not draw.
    over: Option<u32>,
    /// It covers the object's imposter ([`stands_alone`]).
    on_imposter: bool,
    follows: Arc<[Follows]>,
}

impl ShieldDraw {
    pub(crate) fn rebase(&mut self, from: SceneBase, to: SceneBase) {
        let shift = |slot: &mut u32| {
            if let Some(at) = slot.checked_sub(from.instance) {
                *slot = to.instance + at;
            }
        };
        for slot in &mut self.near {
            shift(slot);
        }
        for piece in &mut self.pieces {
            shift(&mut piece.slot);
            if let Some(over) = &mut piece.over {
                shift(over);
            }
        }
    }
}

/// Halo 2: whether an overlay shader with the layers `cover` does not draw over
/// a part whose own shader has the layers `own`. MCC Sapien asks it for each
/// part (0x81F87A to 0x81F88C, on the layer masks of the two templates): the
/// overlay has the hologram layer (21), and the part's shader has
/// self-illumination (7) or the transparent layer (15) but neither the texaccum
/// (1) nor a lightmap (3), as a glow or a pane of glass.
fn hologram_leaves_out(own: &[EntryName], cover: &[EntryName]) -> bool {
    let has = |wanted: &[EntryName]| own.iter().any(|entry| wanted.contains(entry));
    cover.contains(&entries::HOLOGRAM)
        && has(&[entries::SELF_ILLUMINATION, entries::TRANSPARENT])
        && !has(&[entries::TEXACCUM, entries::LIGHTMAP, entries::OBJECT_LIGHTMAP])
}

/// Halo 2: the hologram shaders that `object` wears of what it hangs on, the
/// root's first, each with the object whose it is. The hologram's submission
/// takes the children along with its shader (MCC Sapien 0x672982 to 0x67299C,
/// 0x672D03 to 0x672DFD), a multiplayer objective too: that loses only a
/// camouflage group's (0x672D12).
fn handed_down(objects: &LevelObjects, object: ObjectIndex) -> Vec<(ObjectIndex, Source)> {
    if objects.game != GameId::Halo2 {
        return Vec::new();
    }
    let above = family_path(objects, object).into_iter().filter(|&above| above != object);
    above
        .flat_map(|above| {
            let overlays = objects.definition_of(above).map(|definition| definition.overlays.as_slice()).unwrap_or_default();
            overlays.iter().filter(|overlay| overlay.kind == OverlayKind::Hologram).map(move |overlay| (above, Source::Overlay(overlay.clone())))
        })
        .collect()
}

/// What a shield covers of an object.
pub(crate) struct Covered<'a> {
    pub slots: &'a ObjectSlots,
    /// The rows of `slots.near`.
    pub near: &'a [Instance],
    pub imposter: Option<ImposterOver<'a>>,
}

pub(crate) struct ShieldBuilder<'a> {
    sources: Sources<'a>,
    covers: Covers<'a, dyn ShieldDrawRules>,
}

impl<'a> ShieldBuilder<'a> {
    pub(crate) fn for_edit(cx: &'a MaterialBuild<'a>, spec: ModelSpec, assets: &'a LevelAssets, carried: &'a CarriedThings) -> Option<Self> {
        let rules: &dyn ShieldDrawRules = match cx.game {
            GameId::HaloCe => &Halo1ShieldRules,
            GameId::Halo3 => &Halo3ShieldRules { odst: false },
            GameId::Halo3Odst => &Halo3ShieldRules { odst: true },
            GameId::HaloReach => &ReachShieldRules,
            GameId::Halo4 | GameId::Halo2Amp => &Halo4ShieldRules,
            GameId::Halo2 => &Halo2ShieldRules,
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return None,
        };
        let effects = matches!(cx.game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp);
        Some(Self {
            sources: Sources::new(cx.tags, cx.game, carried, effects),
            covers: Covers::new(cx, rules, spec, Some(assets)),
        })
    }

    /// Whether a shield of `object` also covers its imposter: Halo 4's and Halo
    /// 2 Anniversary's do.
    pub(crate) fn covers_imposter(&mut self, object: ObjectIndex, definition: &Arc<ObjectDefinition>) -> bool {
        matches!(self.sources.game, GameId::Halo4 | GameId::Halo2Amp) && !self.sources.of(object, definition).is_empty()
    }

    pub(crate) fn object(
        &mut self,
        sink: &mut SceneSink,
        objects: &LevelObjects,
        states: &ObjectStates,
        object: ObjectIndex,
        covered: &Covered<'_>,
    ) -> Vec<ShieldDraw> {
        let (slots, near_rows) = (covered.slots, covered.near);
        let Some(definition) = objects.definition_of(object) else { return Vec::new() };
        let mut draws = Vec::new();
        let own = self.sources.of(object, definition).into_iter().map(|source| (object, source));
        for (driver, source) in handed_down(objects, object).into_iter().chain(own) {
            let mut pieces = Vec::new();
            if let Some(model) = &slots.model {
                for (&(over, at), row) in slots.near.iter().zip(near_rows) {
                    let Some(cover) = self.covers.over(sink, model, at, &source) else { continue };
                    let row = shield_row(row, cover.mesh, object);
                    // The first frame draws every one, by its row.
                    let parts = if self.sources.game == GameId::Halo2 { PartChoice::All } else { row.parts.clone() };
                    let slot = sink.instance(Instance { parts, ..row });
                    pieces.push(ShieldPiece { slot, over: Some(over), on_imposter: false, follows: cover.follows });
                }
            }
            if let Some(imposter) = covered.imposter
                && let Some(row) = imposter.slot.checked_sub(sink.base.instance).and_then(|at| sink.scene.instances.get(at as usize)).cloned()
                && let Some(cover) = self.covers.over_imposter(sink, imposter, &source)
            {
                let slot = sink.instance(shield_row(&row, cover.mesh, object));
                pieces.push(ShieldPiece { slot, over: Some(imposter.slot), on_imposter: true, follows: cover.follows });
            }
            if self.sources.game == GameId::HaloReach
                && let Some(model) = &definition.model
            {
                for cover in self.covers.over_hidden(sink, model, slots.model.as_deref(), &source) {
                    let row = near_rows.first().map_or_else(
                        || lone_row(cover.mesh, object, &states.row(object).transform),
                        |row| shield_row(row, cover.mesh, object),
                    );
                    let slot = sink.instance(row);
                    pieces.push(ShieldPiece { slot, over: None, on_imposter: false, follows: cover.follows });
                }
            }
            if !pieces.is_empty() {
                draws.push(ShieldDraw { object, driver, source, near: slots.near.iter().map(|(slot, _)| *slot).collect(), pieces });
            }
        }
        draws
    }
}

/// What a shield draws with at the moment.
enum Look {
    /// All of it is in the material and in the object's row.
    Kept,
    Moving(Box<ShieldValues>),
}

/// A `shield_impact` part that runs on an object.
struct RunningShield<'a> {
    object: ObjectIndex,
    tag: &'a TagReference,
    shield: EffectShield,
}

/// `depth_constants` in [`ShieldValues::NAMES`]: `y` and `z` are the view's.
const DEPTH_CONSTANTS: usize = 8;

impl<R: ShieldDrawRules> ShieldLayer<R> {
    /// The shields of the objects in `objects`, one instance for each mesh that
    /// takes one. In `finish`, through [`SceneSink::over`]: its rows name the
    /// objects' meshes.
    pub fn build<M: ModelRules>(cx: &LoadCx<'_>, sink: &mut SceneSink, rules: &R, objects: &ObjectLayer<M>) -> Result<Self, LoadError> {
        Self::build_with_imposters(cx, sink, rules, objects, None)
    }

    /// [`Self::build`], over the objects' imposters too.
    pub fn build_with_imposters<M: ModelRules>(
        cx: &LoadCx<'_>,
        sink: &mut SceneSink,
        rules: &R,
        objects: &ObjectLayer<M>,
        imposters: Option<&ObjectImposters>,
    ) -> Result<Self, LoadError> {
        let game = cx.known_game()?;
        let level = &**cx.states.objects();
        let spec = objects.models.lock().unwrap_or_else(PoisonError::into_inner).rules.spec().clone();
        let mut builder = ShieldBuilder {
            sources: Sources::new(cx.tags, game, cx.carried, !cx.effects.runnable().shields.is_empty()),
            covers: Covers::new(cx.materials()?, rules as &dyn ShieldDrawRules, spec, None),
        };
        let mut draws = Vec::new();
        for (object, _) in level.iter() {
            cx.cancel.check()?;
            let slots = objects.slots(object);
            let near: Vec<_> = slots.near.iter().map(|(slot, _)| sink.scene.instances[*slot as usize].clone()).collect();
            let imposter = imposters.and_then(|imposters| imposters.over(object));
            draws.extend(builder.object(sink, level, cx.states, object, &Covered { slots, near: &near, imposter }));
        }
        let mut worn: Vec<ObjectIndex> =
            draws.iter().filter(|draw| matches!(draw.source, Source::Effect(_))).map(|draw| draw.object).collect();
        worn.dedup();
        Ok(Self { game, draws, worn, rules: PhantomData })
    }

    /// The shields that show in this view. `None`: none does.
    fn stage(&self, cx: &FrameContext<'_>) -> Option<StageDesc> {
        let (shown, overrides) = self.shown(cx)?;
        Some(shown_stage(self.game, cx.input.view, shown, overrides))
    }

    /// The pieces that show in this view (slot, fade, parts) and the values
    /// they draw with. `None`: none does.
    fn shown(&self, cx: &FrameContext<'_>) -> Option<(Vec<ShownSlot>, DrawOverrides)> {
        if cx.input.studio.as_ref().is_some_and(|studio| !studio.switches.shield) {
            return None;
        }
        let states = cx.world.objects;
        let running = self.running(cx);
        let depth = depth_constants(&cx.input.view);
        let mut overrides = DrawOverrides::default();
        let choice = cx.game.halo4().map(|view| &view.objects.choice);
        let alone = |object: ObjectIndex| choice.and_then(|choice| choice.get(object.at())).is_some_and(stands_alone);
        let shown = self.showing(cx.world, &cx.visible.set, alone, |draw| draw.look(states, &running), |slot, values| {
            for (at, (name, mut value)) in ShieldValues::NAMES.into_iter().zip(values.0).enumerate() {
                if at == DEPTH_CONSTANTS {
                    [value[1], value[2]] = depth;
                }
                overrides.values.push((Some(slot), name, OverrideValue::Vec4(value)));
            }
        });
        (!shown.is_empty()).then_some((shown, overrides))
    }

    /// Reach: each object's shields as one element of the sorted transparents
    /// (`render_transparents`, Sapien 0x140B74C80). Sapien adds a visibility
    /// object that has a shield (0x140BADF9C, 0x140BAF72D, 0x140BB012E call
    /// 0x140B9B3C0) to that list (`add_element` 0x140BB51C0) at layer 2 with no
    /// plane and offset -0.05 (`dword_14196D67C`, so 5 cm nearer, 0x140BB5871),
    /// sorted from the visibility object's +0x5C. That point is the object's
    /// bounding sphere center: 0x140AE7450 copies the object's +0x20 center
    /// and +0x2C radius into the visibility object's +0x5C and +0x68
    /// (0x140AE757A to 0x140AE758C) and measures its level of detail from them
    /// (0x140AE75AA); 0x140A53C30 copies the visibility object into the list.
    ///
    /// Halo 4 and Halo 2 Anniversary queue an object's own shield (Halo 4 Sapien
    /// 0x140C6E4F8, Halo 2 Anniversary 0x140C6CBD8) and those of its effects
    /// (0x140C6E1FE and 0x140C6E3C9; 0x140C6C8DE and 0x140C6CAA9) with the same
    /// layer, offset and missing plane, from the visibility object's +0xEC:
    /// 0x140ADF796 copies the object's sphere there.
    fn sorted_groups(&self, cx: &FrameContext<'_>) -> Vec<SortedGroup> {
        let Some((shown, overrides)) = self.shown(cx) else { return Vec::new() };
        let mut objects: Vec<(ObjectIndex, Vec<ShownSlot>)> = Vec::new();
        for piece in shown {
            let Some(object) = cx.world.instance(piece.0).object else { continue };
            match objects.iter_mut().find(|(owner, _)| *owner == object) {
                Some((_, pieces)) => pieces.push(piece),
                None => objects.push((object, vec![piece])),
            }
        }
        let states = cx.world.objects;
        objects
            .into_iter()
            .map(|(object, pieces)| {
                let values = overrides.values.iter().filter(|(slot, ..)| slot.is_some_and(|slot| pieces.iter().any(|piece| piece.0 == slot))).cloned().collect();
                let own = DrawOverrides { values, ..DrawOverrides::default() };
                SortedGroup {
                    center: states.row(object).sphere.center,
                    offset: SHIELD_SORT_OFFSET,
                    stages: vec![shown_stage(self.game, cx.input.view, pieces, own)],
                }
            })
            .collect()
    }

    /// Halo 2: puts the overlay shaders that show into the view, over the parts
    /// that it chose of their objects. `shields`: whether the shield's two may.
    pub(crate) fn submit(&self, world: WorldRef<'_>, shields: bool, set: &mut VisibleSet) {
        let is_cover = |slot: u32| world.instance(slot).tags.intersects(DrawableTags::SHIELD);
        let states = world.objects;
        let shows = |draw: &ShieldDraw| {
            let shown = matches!(&draw.source, Source::Overlay(overlay) if shields || overlay.kind == OverlayKind::Hologram);
            if shown { draw.look(states, &[]) } else { None }
        };
        let shown = self.showing(world, set, |_| false, shows, |_, _| {});
        // Made anew: what the set has worked out was of the old list.
        let before = std::mem::take(set);
        set.occluder_filter = before.occluder_filter;
        set.instances = before.instances;
        set.instances.retain(|&(slot, _)| !is_cover(slot));
        set.parts = before.parts;
        set.parts.retain(|&(slot, _)| !is_cover(slot));
        for (slot, fade, parts) in shown {
            set.instances.push((slot, fade));
            set.parts.push((slot, parts));
        }
        set.parts.sort_unstable_by_key(|(slot, _)| *slot);
    }

    /// The pieces of the hologram shaders that `object` wears, each with the
    /// object whose shader it is.
    pub(crate) fn holograms(&self, object: ObjectIndex) -> impl Iterator<Item = (u32, ObjectIndex)> {
        self.draws
            .iter()
            .filter(move |draw| draw.object == object && matches!(&draw.source, Source::Overlay(overlay) if overlay.kind == OverlayKind::Hologram))
            .flat_map(|draw| draw.pieces.iter().map(|piece| (piece.slot, draw.driver)))
    }

    /// The pieces that show with what is `seen` of their objects: slot, fade and
    /// parts. `alone`: whether an object's imposter [`stands_alone`]. `moving`
    /// hears of the values of each.
    fn showing(
        &self,
        world: WorldRef<'_>,
        seen: &VisibleSet,
        alone: impl Fn(ObjectIndex) -> bool,
        look: impl Fn(&ShieldDraw) -> Option<Look>,
        mut moving: impl FnMut(u32, &ShieldValues),
    ) -> Vec<(u32, f32, Arc<[u16]>)> {
        let states = world.objects;
        // Slot, the instance whose fade it takes, and its parts.
        let mut shown: Vec<(u32, u32, Arc<[u16]>)> = Vec::new();
        for draw in &self.draws {
            if draw.object.at().max(draw.driver.at()) >= states.len() {
                continue;
            }
            let near = draw.near.iter().copied().find(|slot| seen.contains(*slot));
            // An object that has nothing but its shield is seen as the shield.
            let gate = |piece: &ShieldPiece| match piece.over {
                Some(_) if piece.on_imposter && !alone(draw.object) => None,
                Some(over) => Some(over),
                None if draw.near.is_empty() => Some(piece.slot),
                None => near,
            };
            let mut pieces = draw.pieces.iter().filter_map(|piece| Some((piece, gate(piece).filter(|slot| seen.contains(*slot))?))).peekable();
            if pieces.peek().is_none() {
                continue;
            }
            let Some(look) = look(draw) else { continue };
            let permutations = &states.row(draw.object).permutations;
            for (piece, over) in pieces {
                let chosen: Option<&[u16]> = match (seen.parts_of(over), &world.instance(over).parts) {
                    (Some(parts), _) => Some(parts),
                    (None, PartChoice::Some(parts)) => Some(parts),
                    (None, PartChoice::All) => None,
                    (None, PartChoice::None) => Some(&[]),
                };
                let parts = shown_parts(&piece.follows, chosen, permutations);
                if parts.is_empty() {
                    continue;
                }
                if let Look::Moving(values) = &look {
                    moving(piece.slot, values);
                }
                shown.push((piece.slot, over, parts));
            }
        }
        if shown.is_empty() {
            return Vec::new();
        }

        // The walk's order is not the slots', and it lists all of a level.
        let mut wanted: Vec<(u32, usize)> = shown.iter().enumerate().map(|(at, (_, over, _))| (*over, at)).collect();
        wanted.sort_unstable();
        let mut fades = vec![0.0; shown.len()];
        for &(slot, fade) in &seen.instances {
            let first = wanted.partition_point(|(over, _)| *over < slot);
            for (_, at) in wanted[first..].iter().take_while(|(over, _)| *over == slot) {
                fades[*at] = fade;
            }
        }
        shown.into_iter().zip(fades).filter(|(_, fade)| *fade > 0.0).map(|((slot, _, parts), fade)| (slot, fade, parts)).collect()
    }

    /// Every shield at once, to load what they draw with.
    pub(crate) fn warm_stage(&self, cx: &FrameContext<'_>) -> Option<StageDesc> {
        let mut set = VisibleSet::default();
        let mut parts = Vec::new();
        for piece in self.draws.iter().flat_map(|draw| &draw.pieces) {
            set.instances.push((piece.slot, 1.0));
            parts.push((piece.slot, (0..piece.follows.len() as u16).collect()));
        }
        (!parts.is_empty()).then(|| shield_stage(self.game, cx.input.view, set, parts, DrawOverrides::default()))
    }

    /// The shields that effects show on objects now, in the order the effects
    /// were started. What the game walks: each running event's parts
    /// (`effects_submit_cheap_attachments`, Reach 0x82EA9570; Halo 4 MCC
    /// 0x14036BFF0), in third person, of the effects that a view's PVS has
    /// ([`StartedEffects::hides`](blam_sim::effects::effects::started::StartedEffects::hides)).
    fn running<'a>(&self, cx: &FrameContext<'a>) -> Vec<RunningShield<'a>> {
        if self.worn.is_empty() {
            return Vec::new();
        }
        let states = cx.world.objects;
        let mut running = Vec::new();
        let started = &cx.sim.effects.started;
        for run in started.iter().filter(|run| run.ended.is_none() && !started.hides(run, states)) {
            let EffectHost::Object(host) = &run.host else { continue };
            if self.worn.binary_search(&host.object).is_err() || host.object.at() >= states.len() {
                continue;
            }
            for (number, event) in run.definition.events.iter().enumerate() {
                let Some(age) = run.times.age(number, states.time() - run.began) else { continue };
                for part in &event.parts {
                    let EffectPartKind::Shield(impact) = &part.kind else { continue };
                    if !part.conditions.runs(&PartRun::OUTSIDE) {
                        continue;
                    }
                    let shield = EffectShield { age, vitality: vitality(self.game, run, host.object, states), point: part_point(run, part, host, states) };
                    running.push(RunningShield { object: host.object, tag: &impact.tag, shield });
                }
            }
        }
        running
    }

    /// Installs shield rows prepared on the worker alongside their objects.
    pub(crate) fn follow(&mut self, edit: &EditReport) {
        if edit.moved_only || (edit.placed.is_empty() && edit.retired.is_empty()) {
            return;
        }
        for (object, slots) in &edit.placed {
            if let Some(draws) = &slots.shields {
                self.draws.retain(|draw| draw.object != *object);
                self.draws.extend(draws.iter().cloned());
                continue;
            }
            for draw in self.draws.iter_mut().filter(|draw| draw.object == *object) {
                draw.near = slots.near.iter().map(|(slot, _)| *slot).collect();
            }
        }
        let gone: HashSet<u32> = edit.retired.iter().copied().collect();
        for draw in &mut self.draws {
            draw.pieces.retain(|piece| !gone.contains(&piece.slot) && piece.over.is_none_or(|over| !gone.contains(&over)));
        }
        self.draws.retain(|draw| !draw.pieces.is_empty());
        self.draws.sort_by_key(|draw| draw.object);
        self.worn = self.draws.iter().filter(|draw| matches!(draw.source, Source::Effect(_))).map(|draw| draw.object).collect();
        self.worn.dedup();
    }
}

impl ShieldDraw {
    /// `None`: it does not show.
    fn look(&self, states: &ObjectStates, running: &[RunningShield<'_>]) -> Option<Look> {
        let (row, functions, time) = (states.row(self.object), states.functions(self.object), states.time());
        match &self.source {
            // Its intensity is the material's.
            Source::Modifier(_) => Some(Look::Kept),
            Source::Overlay(overlay) => overlay_shows(overlay, self.driver, states).then_some(Look::Kept),
            // `shield_dynamic_quantities` is in the object's row.
            Source::Flash(rule, _) => rule.quantities(functions, time).map(|_| Look::Kept),
            Source::Own(impact) => shield_values(impact, row, functions, time).map(|values| Look::Moving(Box::new(values))),
            Source::Effect(impact) => {
                // Of two runs with one tag the later one.
                let run = running.iter().rev().find(|run| run.object == self.object && *run.tag == impact.tag)?;
                effect_shield_values(impact, &run.shield, functions, time).map(|values| Look::Moving(Box::new(values)))
            }
        }
    }
}

/// Whether an overlay shader is on (MCC Sapien `0x81D50F`, `0x81D573` and
/// `0x81D600`): all three ask for more than 0.
fn overlay_shows(overlay: &OverlayShader, object: ObjectIndex, states: &ObjectStates) -> bool {
    let raised = |name| {
        let now = states.function(object, name);
        now.on && now.value > 0.0
    };
    match overlay.kind {
        OverlayKind::Hologram => overlay.control.as_deref().is_some_and(|control| raised(FunctionName::of(control))),
        OverlayKind::ShieldDamaged => raised(FunctionName::of(SHIELD_DAMAGE)),
        OverlayKind::Overshield => raised(FunctionName::of(OVERSHIELD)),
    }
}

/// What the shader gets as the shield's vitality: Reach's callback passes 1
/// (0x82790CC8), Halo 4's the effect's scale A (MCC 0x1408EE610).
fn vitality(game: GameId, run: &StartedEffect, object: ObjectIndex, states: &ObjectStates) -> f32 {
    match game {
        GameId::Halo4 | GameId::Halo2Amp => states.function(object, run.scales.primary).or_zero(),
        GameId::HaloCe
        | GameId::Halo2
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => 1.0,
    }
}

/// Where the part is in the world: at the first place of its location
/// (`effect_get_part_to_world`, Halo 4 MCC 0x140370A30).
fn part_point(run: &StartedEffect, part: &EffectPart, host: &MarkerAt, states: &ObjectStates) -> [f32; 3] {
    let objects: &LevelObjects = states.objects();
    let at = run.definition.locations.get(usize::from(part.location)).and_then(|location| {
        // These three stand where the effect hangs.
        if ["replace", "gravity", "up"].iter().any(|own| location.marker.eq_ignore_ascii_case(own)) {
            return None;
        }
        let permutations = &states.row(host.object).permutations;
        let found = objects.model_of(host.object)?.find(host.object, &location.marker, permutations, &location.rule);
        found.into_iter().next().map(|at| MarkerAt { follow: location.follow, ..at })
    });
    transform_point(&states.marker(at.as_ref().unwrap_or(host)), part.place.offset)
}

/// `row` with a shield's mesh. It draws nothing outside the shields' stage,
/// which lists its parts.
fn shield_row(row: &Instance, mesh: MeshId, object: ObjectIndex) -> Instance {
    Instance { mesh, tags: DrawableTags::SHIELD, pick: PickId::NONE, object: Some(object), parts: PartChoice::None, ..*row }
}

/// The row of an object that draws nothing but its shield.
fn lone_row(mesh: MeshId, object: ObjectIndex, transform: &[f32; 12]) -> Instance {
    Instance {
        mesh,
        transform: *transform,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: DrawableTags::SHIELD,
        pick: PickId::NONE,
        object: Some(object),
        parts: PartChoice::None,
        layer: Layer::Objects,
    }
}

/// The parts of a cover that show while the covered instance shows `chosen`
/// (`None`: all) of an object with `permutations`.
fn shown_parts(follows: &[Follows], chosen: Option<&[u16]>, permutations: &[Option<u16>]) -> Arc<[u16]> {
    let shows = |follows: Follows| match follows {
        Follows::Part(part) => chosen.is_none_or(|chosen| chosen.contains(&part)),
        Follows::Permutation { region, permutation } => permutations.get(usize::from(region)) == Some(&Some(permutation)),
    };
    (0..=u16::MAX).zip(follows).filter(|(_, follows)| shows(**follows)).map(|(at, _)| at).collect()
}

/// `depth_constants.yz` of Reach's `compute_depth_fade2`, which reads the
/// distance of what is behind as `1 / (z - depth * y)`. An orthographic view has
/// no such pair and gets one that puts everything far behind the shield.
fn depth_constants(view: &View) -> [f32; 2] {
    // near / (one + over_depth * depth); without a perspective over_depth is 0.
    let [near, _, one, over_depth] = view.depth_to_distance();
    if over_depth != 0.0 && near != 0.0 { [-over_depth / near, one / near] } else { [0.0, 1.0e-6] }
}

/// The offset of a shield in the sorted transparents: 5 cm nearer (Reach
/// Sapien `dword_14196D67C`, 0x140B9B3C4; Halo 4 `dword_141BF4BB0` and
/// `dword_14277E664`).
const SHIELD_SORT_OFFSET: f32 = -0.05;

/// [`shield_stage`] of the pieces `shown` (slot, fade, parts).
fn shown_stage(game: GameId, view: View, shown: Vec<(u32, f32, Arc<[u16]>)>, overrides: DrawOverrides) -> StageDesc {
    let mut set = VisibleSet::default();
    let mut parts = Vec::with_capacity(shown.len());
    for (slot, fade, chosen) in shown {
        set.instances.push((slot, fade));
        parts.push((slot, chosen));
    }
    shield_stage(game, view, set, parts, overrides)
}

/// Puts `groups` into the sorted transparents of Reach's view, the stage that
/// takes the shields' rows. Without that stage they draw right after it.
fn into_transparents(groups: Vec<SortedGroup>, out: &mut StageList<ReachGame>) {
    if groups.is_empty() {
        return;
    }
    let sorted = out.find_mut(|stage| {
        stage.id == StageId::Transparents && matches!(&stage.kind, StageKind::Draw(draw) if draw.select.tags.intersects(DrawableTags::SHIELD))
    });
    if let Some(StageDesc { kind: StageKind::Draw(draw), .. }) = sorted {
        let mut all = draw.sorted_groups.to_vec();
        all.extend(groups);
        draw.sorted_groups = all.into();
        return;
    }
    for stage in groups.into_iter().flat_map(|group| group.stages) {
        out.push(ReachSlot::Shields, stage);
    }
}

impl<R: ShieldDrawRules> FrameFeature<ReachGame> for ShieldLayer<R> {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        into_transparents(self.sorted_groups(cx), out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        if let Some(stage) = self.warm_stage(cx) {
            let center = cx.input.view.position;
            into_transparents(vec![SortedGroup { center, offset: SHIELD_SORT_OFFSET, stages: vec![stage] }], out);
        }
    }

    fn edited(&mut self, _cx: &StepContext<'_>, edit: &EditReport) {
        self.follow(edit);
    }
}

impl<R: ShieldDrawRules> FrameFeature<Halo4Game> for ShieldLayer<R> {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        for group in self.sorted_groups(cx) {
            queue_transparent(group, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(stage) = self.warm_stage(cx) {
            queue_transparent(SortedGroup { center: cx.input.view.position, offset: SHIELD_SORT_OFFSET, stages: vec![stage] }, out);
        }
    }

    fn edited(&mut self, _cx: &StepContext<'_>, edit: &EditReport) {
        self.follow(edit);
    }
}

/// Adds the shields to the picture. They test the depth and sample it, so it is
/// attached read only.
fn shield_stage(game: GameId, view: View, visible: VisibleSet, mut parts: Vec<(u32, Arc<[u16]>)>, overrides: DrawOverrides) -> StageDesc {
    let (id, entry, color, reads) = match game {
        GameId::HaloCe => (StageId::Hologram, TRANSPARENT, vec![TargetRef::Ldr], Vec::new()),
        // `accum_pixel` splits the light between the two.
        GameId::Halo3 | GameId::Halo3Odst => (
            StageId::Shield,
            SHIELD,
            vec![TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)],
            vec![(TargetRef::Depth, Read::Material)],
        ),
        // The last three have no shield and never come here.
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            (StageId::Shield, SHIELD, vec![TargetRef::Hdr], vec![(TargetRef::Depth, Read::Material)])
        }
    };
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    let draw = DrawStage {
        select: Select { tags: DrawableTags::SHIELD, pass: PassFilter::All },
        entry,
        order: DrawOrder::BackToFront,
        parts: Some(Arc::new(StageParts(parts))),
        overrides: (!overrides.values.is_empty()).then(|| Arc::new(overrides)),
        ..DrawStage::default()
    };
    StageDesc {
        targets: TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() },
        reads,
        view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: None })),
        depth_read_only: true,
        ..StageDesc::draw(id, draw)
    }
}

macro_rules! shield_feature {
    ($($game:ty => $slot:expr),+ $(,)?) => {$(
        impl<R: ShieldDrawRules> FrameFeature<$game> for ShieldLayer<R> {
            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                if let Some(stage) = self.stage(cx) {
                    out.push($slot, stage);
                }
            }

            fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                if let Some(stage) = self.warm_stage(cx) {
                    out.push($slot, stage);
                }
            }

            fn edited(&mut self, _cx: &StepContext<'_>, edit: &EditReport) {
                self.follow(edit);
            }
        }
    )+};
}

shield_feature!(
    // Right behind the sorted parts: the plasma comes after the last of them,
    // the camouflaged ones too.
    Halo1Game => Halo1Slot::EffectScenery,
    Halo3Game => Halo3Slot::Shields,
);

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::game::game_rules::GameRules;
    use blam_tags::math::RealPoint3d;

    use crate::render::render_stages::StageKind;

    const SHIELDED: [GameId; 5] = [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    /// The hologram shader leaves out the parts that only glow or are seen
    /// through (MCC Halo 2 Sapien 0x81F87A to 0x81F88C); the shield's shaders,
    /// without the hologram layer, take them.
    #[test]
    fn a_hologram_leaves_out_parts_that_only_glow_or_are_seen_through() {
        let (hologram, shield) = ([entries::HOLOGRAM], [entries::TRANSPARENT]);
        assert!(hologram_leaves_out(&[entries::TRANSPARENT], &hologram));
        assert!(hologram_leaves_out(&[entries::SELF_ILLUMINATION, entries::OVERLAY], &hologram));
        assert!(!hologram_leaves_out(&[entries::TEXACCUM, entries::SELF_ILLUMINATION], &hologram));
        assert!(!hologram_leaves_out(&[entries::OBJECT_LIGHTMAP, entries::TRANSPARENT], &hologram));
        assert!(!hologram_leaves_out(&[entries::ENVIRONMENT], &hologram), "neither glows nor is seen through");
        assert!(!hologram_leaves_out(&[entries::TRANSPARENT], &shield));
    }

    #[test]
    fn a_shield_adds_over_the_depth_without_writing_it() {
        for game in SHIELDED {
            let MaterialPassRules::Gen3(rules) = RenderRules::of(Some(game)).materials else { panic!("{game:?}") };
            let state = shield_state(rules.states, true);
            let blend = state.blend[0].state().expect("a blend");
            assert_eq!((blend.color.src_factor, blend.color.dst_factor), (wgpu::BlendFactor::One, wgpu::BlendFactor::One), "{game:?}");
            assert!(!state.depth_write, "{game:?}");
            assert_eq!(state.cull, CullKey::NONE, "{game:?}");
        }
    }

    #[test]
    fn the_stage_samples_the_depth_it_tests() {
        let view = FlyingCamera::default().view(GameRules::of(Some(GameId::HaloReach)).camera, [64, 64]);
        for game in SHIELDED {
            let parts: Vec<(u32, Arc<[u16]>)> = vec![(9, vec![0].into()), (4, vec![1].into())];
            let stage = shield_stage(game, view, VisibleSet::default(), parts, DrawOverrides::default());
            assert!(stage.depth_read_only);
            assert_eq!(stage.targets.depth, Some(TargetRef::Depth));
            assert_eq!(stage.reads, [(TargetRef::Depth, Read::Material)]);
            let StageKind::Draw(draw) = &stage.kind else { panic!("a draw stage") };
            assert_eq!((draw.select.tags, draw.entry), (DrawableTags::SHIELD, SHIELD));
            let slots: Vec<u32> = draw.parts.iter().flat_map(|parts| parts.0.iter().map(|(slot, _)| *slot)).collect();
            assert_eq!(slots, [4, 9], "the planner searches them");
        }
    }

    /// The shader's own arithmetic gives back the distance along the view.
    #[test]
    fn the_depth_fade_reads_the_frames_depth_back() {
        let camera = FlyingCamera { position: RealPoint3d { x: 10.0, y: -4.0, z: 2.0 }, yaw: 0.7, pitch: -0.2, field_of_view: 70.0, speed: 1.0 };
        let view = camera.view(GameRules::of(Some(GameId::HaloReach)).camera, [640, 360]);
        let [y, z] = depth_constants(&view);
        for distance in [0.5f32, 6.0, 90.0] {
            let point: [f32; 3] = std::array::from_fn(|k| view.position[k] + view.forward[k] * distance + [0.3, -0.2, 0.1][k]);
            let clip = view.clip(point);
            let decoded = 1.0 / (z - clip[2] / clip[3] * y);
            let along = view.depth_of(point);
            assert!((decoded - along).abs() < along * 1e-3, "{distance}: {decoded} against {along}");
        }
    }

    #[test]
    fn a_shield_shows_with_the_parts_it_covers() {
        let follows = [Follows::Part(3), Follows::Part(5), Follows::Permutation { region: 1, permutation: 2 }];
        let shown = |chosen: Option<&[u16]>, permutations: &[Option<u16>]| shown_parts(&follows, chosen, permutations).to_vec();
        assert_eq!(shown(None, &[]), [0, 1]);
        assert_eq!(shown(Some(&[5, 6]), &[None, Some(2)]), [1, 2]);
        assert_eq!(shown(Some(&[]), &[Some(2), Some(0)]), [0u16; 0]);
    }

    #[test]
    fn a_rebuilt_shield_follows_the_rebased_instances_and_replaces_the_old_draw() {
        let object = ObjectIndex(4);
        let draw = |first, last, shield| ShieldDraw {
            object,
            driver: object,
            source: Source::Modifier(TagReference { group: None, path: "plasma".into() }),
            near: vec![first, last],
            pieces: vec![ShieldPiece { slot: shield, over: Some(last), on_imposter: false, follows: Arc::from([Follows::Part(0)]) }],
        };
        let mut layer = ShieldLayer::<Halo1ShieldRules> {
            game: GameId::HaloCe,
            draws: vec![draw(1, 2, 3)],
            worn: Vec::new(),
            rules: PhantomData,
        };
        let mut rebuilt = draw(1, 10, 11);
        rebuilt.rebase(SceneBase { instance: 10, ..SceneBase::default() }, SceneBase { instance: 20, ..SceneBase::default() });
        let slots = ObjectSlots { shields: Some(vec![rebuilt]), ..ObjectSlots::default() };
        layer.follow(&EditReport { retired: vec![2, 3], placed: vec![(object, slots)], ..EditReport::default() });
        assert_eq!(layer.draws.len(), 1);
        let shown = &layer.draws[0];
        assert_eq!(shown.near, [1, 20]);
        assert_eq!((shown.pieces[0].slot, shown.pieces[0].over), (21, Some(20)));
    }

    #[test]
    fn depth_constants_are_where_the_shield_expects_them() {
        assert_eq!(ShieldValues::NAMES[DEPTH_CONSTANTS], "depth_constants");
    }

    type ReachShields = (Vec<(u32, usize)>, usize, Option<Vec<u32>>);
    /// A Reach kit object on its page: its shield rows (slot, parts of the
    /// shield's mesh), the parts of its model's meshes together, and the
    /// slots of the shield stage of the opening view (`None`: no stage).
    fn reach_object_shields(group: [u8; 4], path: &str) -> Option<ReachShields> {
        let group = &group;
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_layer_filter::Layer;
        use crate::render::render_frame_ids::StageId;
        let mut shot = WorldShot::object(GameId::HaloReach, (group, path))?;
        let world = &shot.preview.world;
        let parts_of = |mesh: MeshId| world.assets.meshes[mesh.0 as usize].desc.parts.len();
        let shields: Vec<(u32, usize)> = world
            .instances
            .iter()
            .filter(|(_, row)| row.object.is_some() && row.tags.intersects(DrawableTags::SHIELD))
            .map(|(slot, row)| (slot, parts_of(row.mesh)))
            .collect();
        let model_parts: usize = world
            .instances
            .iter()
            .filter(|(_, row)| row.object.is_some() && row.layer == Layer::Objects && !row.tags.intersects(DrawableTags::SHIELD))
            .map(|(_, row)| parts_of(row.mesh))
            .sum();
        let input = shot.input(shot.opening_camera().view(GameRules::of(Some(GameId::HaloReach)).camera, [640, 360]));
        let frame = shot.frame(&input);
        // Reach's shields are groups of the sorted transparents.
        let groups = reach_shield_groups(&frame.stages.stages);
        let drawn = (!groups.is_empty()).then(|| {
            groups
                .iter()
                .flat_map(|group| &group.stages)
                .filter(|stage| stage.id == StageId::Shield)
                .filter_map(|stage| stage.view.as_ref().and_then(|view| view.visible.as_ref()))
                .flat_map(|visible| visible.instances.iter().map(|&(slot, _)| slot))
                .collect()
        });
        Some((shields, model_parts, drawn))
    }

    /// The groups of shields in Reach's sorted transparents of `stages`.
    fn reach_shield_groups(stages: &[StageDesc]) -> Vec<SortedGroup> {
        let sorted = stages.iter().find(|stage| stage.id == StageId::Transparents && matches!(&stage.kind, StageKind::Draw(draw) if !draw.sorted_groups.is_empty()));
        let Some(StageDesc { kind: StageKind::Draw(draw), .. }) = sorted else { return Vec::new() };
        draw.sorted_groups.iter().filter(|group| group.stages.iter().any(|stage| stage.id == StageId::Shield)).cloned().collect()
    }

    /// With `BLAM_TEST_HREK`: Reach sorts a drop shield bubble's shield among
    /// the transparents, one group for the object, from its bounding sphere's
    /// center, 0.05 nearer, at the normal layer (Sapien 0x140B9B3C0 adds it to
    /// `add_element` 0x140BB51C0 with layer 2 and offset -0.05; its point is the
    /// visibility object's +0x5C, the object's +0x20 center copied at
    /// 0x140AE758C). No shield stage is left outside the sorted list.
    #[test]
    fn a_reach_shield_sorts_among_the_transparents_from_its_object() {
        use crate::harness::world_shot::WorldShot;
        let bubble = r"objects\equipment\drop_shield\drop_shield_shield\drop_shield_shield";
        let Some(mut shot) = WorldShot::object(GameId::HaloReach, (b"eqip", bubble)) else { return };
        let input = shot.input(shot.opening_camera().view(GameRules::of(Some(GameId::HaloReach)).camera, [640, 360]));
        let frame = shot.frame(&input);
        assert!(!frame.stages.stages.iter().any(|stage| stage.id == StageId::Shield), "no shield stage outside the sorted list");
        let groups = reach_shield_groups(&frame.stages.stages);
        assert_eq!(groups.len(), 1, "one group for the one object");
        let group = &groups[0];
        assert_eq!(group.offset, -0.05);
        let world = &shot.preview.world;
        let slot = group.stages.iter().filter_map(|stage| stage.view.as_ref()?.visible.as_ref()).flat_map(|visible| &visible.instances).next().expect("a shown piece").0;
        let object = world.instances.get(slot).object.expect("the shield's object");
        assert_eq!(group.center, world.objects.row(object).sphere.center, "from the object's bounding sphere");
    }

    /// With `BLAM_TEST_HREK`: a drop shield bubble (`drop_shield_shield`, its
    /// own shield `render always`) draws its shield at rest, on a mesh of
    /// the parts that take one, in the shield stage of the view. The page
    /// and a level build their shields with the same `ShieldLayer::build`.
    #[test]
    fn a_placed_drop_shield_draws_its_shield() {
        let bubble = r"objects\equipment\drop_shield\drop_shield_shield\drop_shield_shield";
        let Some((shields, _, drawn)) = reach_object_shields(*b"eqip", bubble) else { return };
        assert!(!shields.is_empty(), "the bubble has its shield rows");
        assert!(shields.iter().all(|&(_, parts)| parts > 0), "{shields:?}");
        let drawn = drawn.expect("the bubble's shield shows at rest");
        assert!(shields.iter().any(|(slot, _)| drawn.contains(slot)), "{drawn:?} draws none of {shields:?}");
    }

    /// With `BLAM_TEST_HREK`: m52's club hologram starts its effect's shield
    /// (`m52_club_holo_shield1`) and the shield draws on the hologram's parts
    /// that take a shield, in the shield stage. Control: the hologram's other
    /// materials are `never render for shields`, so the shield's parts are
    /// fewer than the parts the object draws.
    #[test]
    fn kit_m52_club_hologram_starts_its_effect_shield() {
        let hologram = r"objects\levels\solo\m52\m52_club_hologram\m52_club_hologram";
        let Some((shields, model_parts, drawn)) = reach_object_shields(*b"scen", hologram) else { return };
        assert!(!shields.is_empty(), "the hologram's effect starts a shield");
        let shield_parts: usize = shields.iter().map(|&(_, parts)| parts).sum();
        assert!(shield_parts > 0 && shield_parts < model_parts, "control: {shield_parts} shield parts of {model_parts}");
        let drawn = drawn.expect("the effect's shield shows");
        assert!(shields.iter().any(|(slot, _)| drawn.contains(slot)), "{drawn:?} draws none of {shields:?}");
    }
}
