//! Active camouflage of Halo 4's and Halo 2 Anniversary's objects
//! (`c_render_active_camo::render_object_callback`, X360 0x83B65270, MCC
//! 0x140914160).
//!
//! The lit picture is copied before the see-through things draw. Then each part
//! whose shader has an `active_camo` technique draws once more over the picture:
//! the copy, bent by the surface and by the distortion texture of `globals`, as
//! strong as the object's camouflage makes it ([`H4Camo::draw`]).
//!
//! Where the object is fully transparent it has no lit base: nothing of it draws
//! with the scene ([`H4ActiveCamo::hide_bases`]), and a depth draw goes before
//! the camouflage, so that only its nearest surface shows. What the scene has
//! drawn before it still hides it. Holograms draw in their own passes,
//! camouflaged or not.
//!
//! An object is as camouflaged as its row says ([`ObjectState::camo`]), at full
//! while the switch of an object preview is on. In Halo 2 Anniversary two flags
//! of the model win over both ([`CamoPolicy`], 0x140ADC370).
//!
//! [`ObjectState::camo`]: blam_sim::objects::object_states::ObjectState::camo

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::render::render_active_camo_halo4::{CamoPolicy, H4Camo, H4CamoDraw};
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::tag_files::Tags;
use blam_sim::tag_files::tag_fields::object_struct;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use super::{H4ModelRules, H4Surface};
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::{Filter, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, PartChoice};
use crate::render::render_object_layer::{ObjectLayer, ObjectSlots};
use crate::render::render_object_model::{ModelPart, PartRole};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_stages::{
    DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageParts, TargetDesc, TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_world::WorldRef;
use crate::render::views::game_views::Halo4Game;
use crate::render::views::render_view_frame::ViewInput;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::{CAMO, CAMO_DEPTH};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture, VertexKind};

/// The lit picture as it was before the see-through things.
const PICTURE: TargetRef = TargetRef::Frame(TargetId::SecondCopy);

const PICTURE_SAMPLER: SamplerState = SamplerState::LINEAR_CLAMP;

/// The callback binds the distortion texture at sampler 13 with address 0 (wrap)
/// and filter 2 (bilinear).
const DISTORTION_SAMPLER: SamplerState = SamplerState {
    address: [wgpu::AddressMode::Repeat; 3],
    filter: Filter::Bilinear,
    anisotropy: 1,
    border: None,
    lod: [None; 2],
};

const BITMAP: u32 = u32::from_be_bytes(*b"bitm");

/// The camouflage of a world's objects.
pub struct H4ActiveCamo {
    camo: Arc<H4Camo>,
    /// `camo distortion texture` of `globals`.
    distortion: Option<MaterialTexture>,
    /// By the object tag. One that is not here goes by its object's amount.
    policies: HashMap<TagReference, CamoPolicy>,
    /// By object index.
    objects: Vec<CamoObject>,
}

#[derive(Default)]
struct CamoObject {
    policy: CamoPolicy,
    slots: ObjectSlots,
}

/// One instance that draws as camouflage in a frame.
struct Camouflaged {
    slot: u32,
    draw: H4CamoDraw,
    parts: Arc<[u16]>,
}

impl H4ActiveCamo {
    /// `None`: the kit's `globals` have no camouflage, which is noted. After the
    /// layers are merged: `objects` names final slots.
    pub fn load(cx: &LoadCx<'_>, objects: &ObjectLayer<H4ModelRules>) -> Result<Option<Self>, LoadError> {
        let read = cx.tags.runtime::<H4Camo>((b"matg", r"globals\globals"), &());
        let Some(camo) = cx.tags.noted(read) else { return Ok(None) };
        let textures = cx.materials()?.textures;
        let distortion = camo.texture.as_ref().map(|path| {
            let bitmap = TagReference { group: Some(BITMAP), path: path.clone() };
            textures.bitmap(cx.tags, Some(&bitmap), DefaultImage::Black, TextureKind::D2, DISTORTION_SAMPLER)
        });
        let list = cx.states.objects();
        let mut made = Self { camo, distortion, policies: read_policies(cx, list)?, objects: Vec::new() };
        made.objects = (0u32..)
            .map(ObjectIndex)
            .take(list.objects.len())
            .map(|object| CamoObject { policy: made.policy_of(list, object), slots: objects.slots(object).clone() })
            .collect();
        Ok(Some(made))
    }

    /// Leaves the scene's draws of every object that has no lit base under its
    /// camouflage out of `visible`, all but its holograms. The slots stay, since
    /// the camouflage draws them. Call it once the view's levels of detail are
    /// chosen, before layers are hidden.
    pub fn hide_bases(&self, cx: &ViewContext<'_>, visible: &mut VisibleLevel) {
        let world = cx.world;
        let mut left: Vec<(u32, Arc<[u16]>)> = Vec::new();
        for &(slot, _) in &visible.set.instances {
            let row = world.instance(slot);
            let Some(object) = row.object else { continue };
            let Some(known) = self.objects.get(object.at()) else { continue };
            let Some(amount) = known.amount(world, cx.input, object) else { continue };
            if self.camo.draw(amount, 0.0).has_base || known.parts(slot).is_none() {
                continue;
            }
            let chosen = visible.set.parts_of(slot);
            let holograms = (0..=u16::MAX)
                .zip(&world.mesh(row.mesh).desc.parts)
                .filter(|(at, _)| chosen.map_or_else(|| shows(&row.parts, *at), |chosen| chosen.contains(at)))
                .filter(|(_, part)| is_hologram(world.material(part.material)))
                .map(|(at, _)| at)
                .collect();
            left.push((slot, holograms));
        }
        if left.is_empty() {
            return;
        }
        left.sort_unstable_by_key(|(slot, _)| *slot);
        let parts = &mut visible.set.parts;
        parts.retain(|(slot, _)| left.binary_search_by_key(slot, |(hidden, _)| *hidden).is_err());
        parts.append(&mut left);
        parts.sort_unstable_by_key(|(slot, _)| *slot);
    }

    fn policy_of(&self, objects: &LevelObjects, object: ObjectIndex) -> CamoPolicy {
        let definition = objects.definition_of(object);
        definition.and_then(|definition| self.policies.get(&definition.tag)).copied().unwrap_or_default()
    }

    /// What draws as camouflage, by slot. `warm`: as from near, and with the
    /// switch of an object preview on.
    fn camouflaged(&self, cx: &FrameContext<'_>, warm: bool) -> Vec<Camouflaged> {
        let world = cx.world;
        let switched_on = warm && cx.input.studio.is_some();
        let mut found: Vec<Camouflaged> = Vec::new();
        for &(slot, _) in &cx.visible.set.instances {
            let row = world.instance(slot);
            let Some(object) = row.object else { continue };
            let Some(known) = self.objects.get(object.at()) else { continue };
            let amount = if switched_on { above_zero(known.policy.amount(1.0)) } else { known.amount(world, cx.input, object) };
            let (Some(amount), Some(own)) = (amount, known.parts(slot)) else { continue };
            let choice = cx.game.halo4().filter(|_| !warm).and_then(|view| view.objects.choice.get(object.at()));
            let detail = choice.map_or([1.0; 2], |lod| lod.detail);
            let parts: Arc<[u16]> = (0..=u16::MAX)
                .zip(own.iter().zip(&world.mesh(row.mesh).desc.parts))
                .filter(|(at, (part, _))| shows(&row.parts, *at) && stays(part.role, detail))
                .filter(|(_, (_, part))| takes_camouflage(world.material(part.material)))
                .map(|(at, _)| at)
                .collect();
            if !parts.is_empty() {
                found.push(Camouflaged { slot, draw: self.camo.draw(amount, cx.time), parts });
            }
        }
        found.sort_unstable_by_key(|one| one.slot);
        found
    }

    fn draw(&self, cx: &FrameContext<'_>, warm: bool, out: &mut StageList<Halo4Game>) {
        let camouflaged = self.camouflaged(cx, warm);
        if camouflaged.is_empty() {
            return;
        }
        let instances = cx.visible.set.instances.iter().map(|(slot, _)| *slot);
        let mut objects: Vec<u32> = instances.filter(|slot| cx.world.instance(*slot).tags.intersects(DrawableTags::OBJECT)).collect();
        objects.sort_unstable();
        let overrides = Arc::new(overrides(&camouflaged, self.distortion.as_ref(), cx.caps.size));
        for (slot, stage) in stages(&camouflaged, &objects, &overrides) {
            out.push(slot, stage);
        }
    }
}

impl CamoObject {
    /// `None`: not camouflaged.
    fn amount(&self, world: WorldRef<'_>, input: &ViewInput, object: ObjectIndex) -> Option<f32> {
        let switched_on = input.studio.as_ref().is_some_and(|studio| studio.switches.camo);
        above_zero(self.policy.amount(if switched_on { 1.0 } else { world.objects.row(object).camo }))
    }

    /// What the parts of the object's mesh in `slot` are. `None`: not one of its
    /// own (its shield's).
    fn parts(&self, slot: u32) -> Option<&[ModelPart]> {
        let (_, mesh) = self.slots.near.iter().find(|(near, _)| *near == slot)?;
        Some(&self.slots.model.as_ref()?.meshes.get(usize::from(*mesh))?.parts)
    }
}

impl FrameFeature<Halo4Game> for H4ActiveCamo {
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::SecondCopy, cx.caps.hdr));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.draw(cx, false, out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.draw(cx, true, out);
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        if let Some(texture) = &self.distortion {
            visit(texture.clone(), TextureKind::D2);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        for (object, slots) in &edit.placed {
            let policy = self.policy_of(cx.world.objects.objects(), *object);
            if self.objects.len() <= object.at() {
                self.objects.resize_with(object.at() + 1, CamoObject::default);
            }
            self.objects[object.at()] = CamoObject { policy, slots: slots.clone() };
        }
    }
}

/// The objects whose model has one of the two flags. Halo 2 Anniversary's
/// Sapien reads them (0x140ADC370, 0x140ADC5DA).
fn read_policies(cx: &LoadCx<'_>, objects: &LevelObjects) -> Result<HashMap<TagReference, CamoPolicy>, LoadError> {
    match cx.known_game()? {
        GameId::Halo2Amp => {}
        GameId::HaloCe
        | GameId::Halo2
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5 => return Ok(HashMap::new()),
    }
    let tags = cx.tags;
    let read = cx.map(&objects.definitions, |definition| Ok(model_policy(tags, &definition.tag)))?;
    let named = objects.definitions.iter().map(|definition| definition.tag.clone()).zip(read);
    Ok(named.filter(|(_, policy)| *policy != CamoPolicy::ByAmount).collect())
}

fn model_policy(tags: &Tags, object: &TagReference) -> CamoPolicy {
    let Some(tag) = tags.noted(tags.tag(object)) else { return CamoPolicy::ByAmount };
    let Some(model) = object_struct(&tag).and_then(|object| object.reference("model")) else { return CamoPolicy::ByAmount };
    tags.noted(tags.tag(model)).map_or(CamoPolicy::ByAmount, |model| CamoPolicy::of_model(&model.root()))
}

/// The game keeps the amount in a byte: less than one step is none.
fn above_zero(amount: f32) -> Option<f32> {
    (amount * 255.0 >= 1.0).then_some(amount)
}

fn shows(parts: &PartChoice, part: u16) -> bool {
    match parts {
        PartChoice::All => true,
        PartChoice::Some(parts) => parts.contains(&part),
        PartChoice::None => false,
    }
}

/// Whether a part has not left with distance. `detail`: `ObjectLod::detail`.
fn stays(role: PartRole, detail: [f32; 2]) -> bool {
    match role {
        PartRole::Drawn | PartRole::Decal => true,
        PartRole::Detail { size } => detail[usize::from(size > 0.0)] > 0.0,
        // Its part draws the camouflage of both.
        PartRole::Twin => false,
    }
}

fn is_hologram(material: &MaterialEntry) -> bool {
    H4Surface::in_material(material).is_some_and(H4Surface::is_hologram)
}

fn takes_camouflage(material: &MaterialEntry) -> bool {
    let mut kinds = [VertexKind::World, VertexKind::Rigid, VertexKind::Skinned].into_iter();
    kinds.any(|vertex| material.passes.pass(CAMO, vertex).is_some()) && !is_hologram(material)
}

/// What the callback hands every camouflage pass: the constants of the object,
/// the size of the picture, the picture and the distortion texture.
fn overrides(camouflaged: &[Camouflaged], distortion: Option<&MaterialTexture>, size: [u32; 2]) -> DrawOverrides {
    let [width, height] = size.map(|side| side.max(1) as f32);
    let mut values = vec![(None, "ps_textureSize", OverrideValue::Vec4([width, height, 1.0 / width, 1.0 / height]))];
    for Camouflaged { slot, draw, .. } in camouflaged {
        let textured = if draw.textured { 1.0 } else { 0.0 };
        values.extend([
            (Some(*slot), "ps_activeCamoFactor", OverrideValue::Vec4(draw.factor)),
            (Some(*slot), "ps_distortionTextureTransform", OverrideValue::Vec4(draw.transform)),
            (Some(*slot), "distortionTextureEnabled", OverrideValue::Vec4([textured; 4])),
        ]);
    }
    let mut textures = vec![(None, TextureSlot::Role(ExternTexture::CamoSource), MaterialTexture::frame(PICTURE, PICTURE_SAMPLER))];
    textures.extend(distortion.map(|texture| (None, TextureSlot::Name("distortionTexture_texture"), texture.clone())));
    DrawOverrides { values, textures, indices: Vec::new() }
}

/// The copy, the depth of what has no lit base, the camouflage. `objects`: the
/// slots of all visible objects, ascending; those that are not `camouflaged`
/// draw nothing here.
fn stages(camouflaged: &[Camouflaged], objects: &[u32], overrides: &Arc<DrawOverrides>) -> Vec<(Halo4Slot, StageDesc)> {
    let draw = |id: StageId, entry: EntryName, takes: &dyn Fn(&Camouflaged) -> bool| {
        let parts = objects.iter().map(|slot| {
            let own = camouflaged.binary_search_by_key(slot, |one| one.slot).ok().map(|at| &camouflaged[at]);
            (*slot, own.filter(|one| takes(one)).map_or_else(Arc::default, |one| Arc::clone(&one.parts)))
        });
        let draw = DrawStage {
            select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
            entry,
            parts: Some(Arc::new(StageParts(parts.collect()))),
            // Only the color pass samples the background. The depth pass
            // still needs the same per-object constants.
            overrides: Some(if entry == CAMO_DEPTH {
                Arc::new(DrawOverrides { values: overrides.values.clone(), ..DrawOverrides::default() })
            } else {
                Arc::clone(overrides)
            }),
            ..DrawStage::default()
        };
        let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        StageDesc { targets, ..StageDesc::draw(id, draw) }
    };
    let mut stages = vec![(Halo4Slot::CamoCopy, StageDesc::copy(StageId::BehindCopy, TargetRef::Hdr, PICTURE))];
    if camouflaged.iter().any(|one| !one.draw.has_base) {
        stages.push((Halo4Slot::Camo, draw(StageId::CamoDepth, CAMO_DEPTH, &|one: &Camouflaged| !one.draw.has_base)));
    }
    let camo = draw(StageId::Camo, CAMO, &|_: &Camouflaged| true);
    stages.push((Halo4Slot::Camo, StageDesc { reads: vec![(PICTURE, Read::Material)], ..camo }));
    stages
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::StageKind;

    fn camouflaged(slot: u32, has_base: bool) -> Camouflaged {
        let draw = H4CamoDraw { factor: [1.0, 0.8, -0.8, 0.3], transform: [1.0, 1.0, 0.5, 0.25], textured: true, has_base };
        Camouflaged { slot, draw, parts: Arc::from([0, 2]) }
    }

    fn parts_of(stage: &StageDesc) -> Vec<(u32, usize)> {
        let StageKind::Draw(draw) = &stage.kind else { panic!("a draw stage") };
        let parts = draw.parts.as_ref().expect("a list of parts");
        parts.0.iter().map(|(slot, parts)| (*slot, parts.len())).collect()
    }

    /// The picture is copied before the transparents, and the depth draw is only
    /// for what has no lit base. Objects that are not camouflaged have an empty
    /// list, or all of their parts would draw.
    #[test]
    fn the_copy_comes_first_and_a_hidden_base_gets_its_depth() {
        let overrides = Arc::new(DrawOverrides::default());
        let made = stages(&[camouflaged(4, false), camouflaged(9, true)], &[2, 4, 9], &overrides);
        let ids: Vec<_> = made.iter().map(|(slot, stage)| (*slot, stage.id)).collect();
        assert_eq!(ids, [(Halo4Slot::CamoCopy, StageId::BehindCopy), (Halo4Slot::Camo, StageId::CamoDepth), (Halo4Slot::Camo, StageId::Camo)]);
        assert!(Halo4Slot::CamoCopy < Halo4Slot::Transparents && Halo4Slot::Transparents < Halo4Slot::Camo && Halo4Slot::Camo < Halo4Slot::Composite);
        assert_eq!(parts_of(&made[1].1), [(2, 0), (4, 2), (9, 0)]);
        assert_eq!(parts_of(&made[2].1), [(2, 0), (4, 2), (9, 2)]);
        assert_eq!(made[2].1.reads, [(PICTURE, Read::Material)]);
        assert!(made.iter().all(|(_, stage)| stage.clear.is_none()), "what stands before the object hides it");

        let over_base = stages(&[camouflaged(4, true)], &[4], &overrides);
        assert_eq!(over_base.iter().map(|(_, stage)| stage.id).collect::<Vec<_>>(), [StageId::BehindCopy, StageId::Camo]);
    }

    #[test]
    fn each_object_has_its_own_constants() {
        let mut plain = camouflaged(9, true);
        plain.draw.textured = false;
        let made = overrides(&[camouflaged(4, false), plain], None, [1000, 500]);
        let value = |slot: Option<u32>, name: &str| made.values.iter().find(|(of, known, _)| *of == slot && *known == name).map(|(_, _, value)| value.clone());
        assert_eq!(value(None, "ps_textureSize"), Some(OverrideValue::Vec4([1000.0, 500.0, 0.001, 0.002])));
        assert_eq!(value(Some(4), "ps_activeCamoFactor"), Some(OverrideValue::Vec4([1.0, 0.8, -0.8, 0.3])));
        assert_eq!(value(Some(4), "ps_distortionTextureTransform"), Some(OverrideValue::Vec4([1.0, 1.0, 0.5, 0.25])));
        assert_eq!(value(Some(4), "distortionTextureEnabled"), Some(OverrideValue::Vec4([1.0; 4])));
        assert_eq!(value(Some(9), "distortionTextureEnabled"), Some(OverrideValue::Vec4([0.0; 4])));
        assert_eq!(made.textures.len(), 1, "the picture, and no distortion texture");
    }

    #[test]
    fn a_part_that_left_with_distance_takes_its_camouflage_along() {
        let (medium, close) = (PartRole::Detail { size: 0.0 }, PartRole::Detail { size: 1.0 });
        assert!(stays(PartRole::Drawn, [0.0; 2]) && stays(medium, [0.5, 0.0]) && stays(close, [1.0; 2]));
        assert!(!stays(close, [0.5, 0.0]) && !stays(medium, [0.0; 2]) && !stays(PartRole::Twin, [1.0; 2]));
    }

    #[test]
    fn less_than_one_step_of_a_byte_is_no_camouflage() {
        assert_eq!((above_zero(0.0), above_zero(0.003)), (None, None));
        assert_eq!((above_zero(0.004), above_zero(1.0)), (Some(0.004), Some(1.0)));
    }
}
