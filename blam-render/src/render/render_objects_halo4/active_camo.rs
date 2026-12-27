//! Active camouflage of Halo 4's and Halo 2 Anniversary's objects
//! (`c_render_active_camo::render_object_callback`, X360 0x83B65270, MCC
//! 0x140914160).
//!
//! Each camouflaged object is one element of the sorted see-through things
//! (Halo 4 Sapien `0x140C9BFA0`, Halo 2 Anniversary `0x140C9F220`): layer 2, no
//! offset, at the middle of the object's sphere (+0xEC of the visible object).
//! At its place the picture as it is then is copied. Then each part whose shader
//! has an `active_camo` technique draws once more over the picture: the copy,
//! bent by the surface and by the distortion texture of `globals`, as strong as
//! the object's camouflage makes it ([`H4Camo::draw`]).
//!
//! Where the object is fully transparent it has no lit base: nothing of it draws
//! with the scene ([`H4ActiveCamo::hide_bases`]), and a depth draw goes before
//! the camouflage, so that only its nearest surface shows. What the scene has
//! drawn before it still hides it. Holograms draw in their own passes,
//! camouflaged or not.
//!
//! Over a lit base the camouflage is pulled toward the eye by `camo depth bias
//! function` of `globals`, read at the object's distance ([`H4Camo::depth_bias`]):
//! each such object draws in the state of its own pull.
//!
//! An object is as camouflaged as its row says ([`ObjectState::camo`]), at full
//! while the switch of an object preview is on. In Halo 2 Anniversary two flags
//! of the model win over both ([`CamoPolicy`], 0x140ADC370).
//!
//! [`ObjectState::camo`]: blam_sim::objects::object_states::ObjectState::camo

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::render::render_active_camo_halo4::{CamoPolicy, H4Camo, H4CamoDraw};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::tag_files::Tags;
use blam_sim::tag_files::tag_fields::object_struct;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use super::{H4ModelRules, H4Surface};
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_states::{DepthBiasKey, PassState};
use crate::rasterizer::{Filter, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, PartChoice};
use crate::render::render_object_layer::{ObjectLayer, ObjectSlots, object_lod_distance_in};
use crate::render::render_object_model::{ModelPart, PartRole};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_stages::{
    DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, SortedGroup, StageDesc, StageParts, StageView, TargetDesc, TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::render_world::WorldRef;
use crate::render::views::game_views::Halo4Game;
use crate::render::views::render_player_view_halo4::queue_transparent;
use crate::render::views::render_view_frame::ViewInput;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::{CAMO, CAMO_DEPTH, camouflage};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture, VertexKind};

/// The picture as it was before the object's turn (`0x140C9C93C`).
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
    /// The pull toward the eye at the object's distance, in the steps the
    /// device takes ([`depth_bias_steps`]). Only over a lit base.
    bias: i32,
}

impl Camouflaged {
    /// The constant bias of its camouflage pass: the callback sets it after the
    /// lit base (Halo 4 Sapien 0x140C9C916, H2A 0x140C9FB96) and clears it after
    /// the camouflage (0x140C9CA8F). Without a base, none.
    fn bias(&self) -> i32 {
        if self.draw.has_base { self.bias } else { 0 }
    }
}

/// The callback's bias as the device takes it (`0x140BFECB0`, H2A
/// `0x140BFD180`): turned over for the reversed depth, times 2^24, cut toward
/// zero; one that does not fit (or is not a number) becomes `i32::MIN`, as
/// `cvttss2si` makes it. No slope. The game turns it over only while its depth
/// stencil is `DXGI_FORMAT_D32_FLOAT_S8X24_UINT` (0x14: the reversed flag is
/// set from the bound surface's format, 0x140C26351 and 0x140C26429; H2A
/// 0x140C24FA1 and 0x140C25079), so the
/// integer is applied by the float rule, a step 2^(exponent - 23) of the
/// primitive's largest depth. Our depth is 32-bit float as well
/// ([`depth_format`](crate::rasterizer::rasterizer_render_targets::depth_format)),
/// where wgpu applies the same rule: the integer needs no conversion.
fn depth_bias_steps(bias: f32) -> i32 {
    let steps = -bias * 16_777_216.0;
    if steps.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&steps) { i32::MIN } else { steps as i32 }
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
            let Some(amount) = known.amount(world, &cx.sim.effects, cx.input, object) else { continue };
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
            let amount = if switched_on { above_zero(known.policy.amount(1.0)) } else { known.amount(world, &cx.sim.effects, cx.input, object) };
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
                let distance = object_lod_distance_in(world.objects, object, &cx.input.view).unwrap_or(0.0);
                let bias = depth_bias_steps(self.camo.depth_bias(distance));
                found.push(Camouflaged { slot, draw: self.camo.draw(amount, cx.time), parts, bias });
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
        let overrides = CamoOverrides::of(&camouflaged, self.distortion.as_ref(), cx.caps.size);
        let mut objects: BTreeMap<Option<ObjectIndex>, Vec<Camouflaged>> = BTreeMap::new();
        for one in camouflaged {
            objects.entry(cx.world.instance(one.slot).object).or_default().push(one);
        }
        for (object, pieces) in objects {
            let center = object.map_or(cx.input.view.position, |object| cx.world.objects.row(object).sphere.center);
            queue_transparent(SortedGroup { center, offset: 0.0, stages: stages(&pieces, cx.input.view, &overrides, warm) }, out);
        }
    }
}

impl CamoObject {
    /// `None`: not camouflaged. With what the object's effects' camo parts
    /// add to its byte (`EffectsSubmitCamoAttachment`, Halo 4 Sapien
    /// 0x1406483C0 into the render info's +0xE7, which the callback reads at
    /// 0x140C9C70C; Halo 2 Anniversary 0x1406462B0), unless the page's switch
    /// camouflages it in full.
    fn amount(&self, world: WorldRef<'_>, effects: &EffectWorld, input: &ViewInput, object: ObjectIndex) -> Option<f32> {
        let row = world.objects.row(object);
        let own = if input.camouflaged() { input.camouflage(row) } else { effects.effect_camo_amount(object, input.camouflage(row)) };
        above_zero(self.policy.amount(own))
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
        | GameId::Halo5
        | GameId::HaloCeSpeartest => return Ok(HashMap::new()),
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

/// What the callback hands the camouflage passes.
struct CamoOverrides {
    color: Arc<DrawOverrides>,
    /// Only the color pass samples the background. The depth pass still needs
    /// the same constants of each object.
    depth: Arc<DrawOverrides>,
}

impl CamoOverrides {
    /// The constants of each object, the size of the picture, the picture and
    /// the distortion texture.
    fn of(camouflaged: &[Camouflaged], distortion: Option<&MaterialTexture>, size: [u32; 2]) -> Self {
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
        Self {
            depth: Arc::new(DrawOverrides { values: values.clone(), ..DrawOverrides::default() }),
            color: Arc::new(DrawOverrides { values, textures, ..DrawOverrides::default() }),
        }
    }
}

/// One object's stages: the copy, the depth where it has no lit base, the
/// camouflage in the state of its pull toward the eye. `warm`: it also draws in
/// the state of its pull, so that the state is ready when its base shows.
fn stages(pieces: &[Camouflaged], view: View, overrides: &CamoOverrides, warm: bool) -> Vec<StageDesc> {
    let visible = VisibleSet::new(pieces.iter().map(|one| (one.slot, 1.0)).collect(), Vec::new());
    let view = Arc::new(StageView { view, visible: Some(visible), viewport: None });
    let draw = |id: StageId, entry: EntryName, state: Option<PassState>, takes: &dyn Fn(&Camouflaged) -> bool| {
        let parts = pieces.iter().map(|one| (one.slot, if takes(one) { Arc::clone(&one.parts) } else { Arc::default() }));
        let draw = DrawStage {
            select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
            entry,
            parts: Some(Arc::new(StageParts(parts.collect()))),
            overrides: Some(Arc::clone(if entry == CAMO_DEPTH { &overrides.depth } else { &overrides.color })),
            state_override: state,
            ..DrawStage::default()
        };
        let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        StageDesc { targets, view: Some(Arc::clone(&view)), ..StageDesc::draw(id, draw) }
    };
    let mut stages = vec![StageDesc::copy(StageId::BehindCopy, TargetRef::Hdr, PICTURE)];
    if pieces.iter().any(|one| !one.draw.has_base) {
        stages.push(draw(StageId::CamoDepth, CAMO_DEPTH, None, &|one: &Camouflaged| !one.draw.has_base));
    }
    let pull = |one: &Camouflaged| if warm { one.bias } else { one.bias() };
    if warm || pieces.iter().any(|one| one.bias() == 0) {
        let camo = draw(StageId::Camo, CAMO, None, &|one: &Camouflaged| warm || one.bias() == 0);
        stages.push(StageDesc { reads: vec![(PICTURE, Read::Material)], ..camo });
    }
    let mut pulls: Vec<i32> = pieces.iter().map(pull).filter(|steps| *steps != 0).collect();
    pulls.sort_unstable();
    pulls.dedup();
    for steps in pulls {
        let state = PassState { bias: DepthBiasKey::new(steps, 0.0), ..camouflage() };
        let camo = draw(StageId::Camo, CAMO, Some(state), &|one: &Camouflaged| pull(one) == steps);
        stages.push(StageDesc { reads: vec![(PICTURE, Read::Material)], ..camo });
    }
    stages
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::StageKind;

    fn camouflaged(slot: u32, has_base: bool) -> Camouflaged {
        let draw = H4CamoDraw { factor: [1.0, 0.8, -0.8, 0.3], transform: [1.0, 1.0, 0.5, 0.25], textured: true, has_base };
        Camouflaged { slot, draw, parts: Arc::from([0, 2]), bias: 0 }
    }

    fn pulled(slot: u32, has_base: bool, bias: i32) -> Camouflaged {
        Camouflaged { bias, ..camouflaged(slot, has_base) }
    }

    fn state_of(stage: &StageDesc) -> Option<&PassState> {
        let StageKind::Draw(draw) = &stage.kind else { panic!("a draw stage") };
        draw.state_override.as_ref()
    }

    fn parts_of(stage: &StageDesc) -> Vec<(u32, usize)> {
        let StageKind::Draw(draw) = &stage.kind else { panic!("a draw stage") };
        let parts = draw.parts.as_ref().expect("a list of parts");
        parts.0.iter().map(|(slot, parts)| (*slot, parts.len())).collect()
    }

    fn staged(pieces: &[Camouflaged], warm: bool) -> Vec<StageDesc> {
        stages(pieces, View::default(), &CamoOverrides::of(pieces, None, [64, 64]), warm)
    }

    /// The picture is copied at the object's own place in the sort, and the
    /// depth draw is only for what has no lit base. The stages see the object
    /// alone.
    #[test]
    fn the_copy_comes_first_and_a_hidden_base_gets_its_depth() {
        let made = staged(&[camouflaged(4, false), camouflaged(9, true)], false);
        assert_eq!(made.iter().map(|stage| stage.id).collect::<Vec<_>>(), [StageId::BehindCopy, StageId::CamoDepth, StageId::Camo]);
        assert_eq!(parts_of(&made[1]), [(4, 2), (9, 0)]);
        assert_eq!(parts_of(&made[2]), [(4, 2), (9, 2)]);
        assert_eq!(made[2].reads, [(PICTURE, Read::Material)]);
        for stage in &made[1..] {
            let seen = stage.view.as_ref().and_then(|view| view.visible.as_ref()).expect("the object's own list");
            assert_eq!(seen.instances.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(), [4, 9]);
        }
        assert!(made.iter().all(|stage| stage.clear.is_none()), "what stands before the object hides it");

        let over_base = staged(&[camouflaged(4, true)], false);
        assert_eq!(over_base.iter().map(|stage| stage.id).collect::<Vec<_>>(), [StageId::BehindCopy, StageId::Camo]);
    }

    /// The kit's -0.00002 of the whole depth is 335 steps toward the eye, which
    /// is up under the reversed depth. What does not fit is `cvttss2si`'s
    /// `i32::MIN`.
    #[test]
    fn the_camo_depth_bias_is_turned_over_and_cut_toward_zero() {
        assert_eq!(depth_bias_steps(-2.0e-5), 335);
        assert_eq!(depth_bias_steps(2.0e-5), -335);
        assert_eq!(depth_bias_steps(0.0), 0);
        assert_eq!(depth_bias_steps(f32::NAN), i32::MIN);
        assert_eq!(depth_bias_steps(-1000.0), i32::MIN);
    }

    /// Over a lit base the camouflage draws in the state of its own pull: the
    /// material's camouflage state with that constant bias and no slope. Without
    /// a base it draws in the material's own state; two objects of one pull share
    /// one draw. A warm frame draws every object in both.
    #[test]
    fn camouflage_over_a_lit_base_is_pulled_toward_the_eye() {
        let made = staged(&[pulled(4, false, 335), pulled(6, true, 335), pulled(9, true, 335), pulled(11, true, 20)], false);
        let camo: Vec<&StageDesc> = made.iter().filter(|stage| stage.id == StageId::Camo).collect();
        assert_eq!(camo.len(), 3);
        assert_eq!(state_of(camo[0]), None);
        assert_eq!(parts_of(camo[0]), [(4, 2), (6, 0), (9, 0), (11, 0)]);
        let twenty = PassState { bias: DepthBiasKey::new(20, 0.0), ..camouflage() };
        assert_eq!(state_of(camo[1]), Some(&twenty));
        assert_eq!(parts_of(camo[1]), [(4, 0), (6, 0), (9, 0), (11, 2)]);
        let kit = state_of(camo[2]).expect("a pulled state");
        assert_eq!((kit.bias.state().constant, kit.bias.state().slope_scale), (335, 0.0));
        assert_eq!(PassState { bias: DepthBiasKey::NONE, ..kit.clone() }, camouflage());
        assert_eq!(parts_of(camo[2]), [(4, 0), (6, 2), (9, 2), (11, 0)]);
        assert!(camo.iter().all(|stage| stage.reads == [(PICTURE, Read::Material)]));

        let only_pulled = staged(&[pulled(6, true, 335)], false);
        assert_eq!(only_pulled.iter().filter(|stage| stage.id == StageId::Camo).count(), 1, "no empty draw");

        let warm = staged(&[pulled(4, false, 335)], true);
        let camo: Vec<&StageDesc> = warm.iter().filter(|stage| stage.id == StageId::Camo).collect();
        assert_eq!(camo.len(), 2);
        assert_eq!((state_of(camo[0]), parts_of(camo[0])), (None, vec![(4, 2)]));
        assert_eq!(parts_of(camo[1]), [(4, 2)]);
        assert_eq!(state_of(camo[1]).map(|state| state.bias), Some(DepthBiasKey::new(335, 0.0)));
    }

    #[test]
    fn each_object_has_its_own_constants() {
        let mut plain = camouflaged(9, true);
        plain.draw.textured = false;
        let CamoOverrides { color: made, depth } = CamoOverrides::of(&[camouflaged(4, false), plain], None, [1000, 500]);
        let value = |slot: Option<u32>, name: &str| made.values.iter().find(|(of, known, _)| *of == slot && *known == name).map(|(_, _, value)| value.clone());
        assert_eq!(value(None, "ps_textureSize"), Some(OverrideValue::Vec4([1000.0, 500.0, 0.001, 0.002])));
        assert_eq!(value(Some(4), "ps_activeCamoFactor"), Some(OverrideValue::Vec4([1.0, 0.8, -0.8, 0.3])));
        assert_eq!(value(Some(4), "ps_distortionTextureTransform"), Some(OverrideValue::Vec4([1.0, 1.0, 0.5, 0.25])));
        assert_eq!(value(Some(4), "distortionTextureEnabled"), Some(OverrideValue::Vec4([1.0; 4])));
        assert_eq!(value(Some(9), "distortionTextureEnabled"), Some(OverrideValue::Vec4([0.0; 4])));
        assert_eq!(made.textures.len(), 1, "the picture, and no distortion texture");
        assert!(depth.values == made.values && depth.textures.is_empty());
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
