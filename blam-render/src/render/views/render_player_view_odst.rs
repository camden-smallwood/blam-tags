//! What Halo 3: ODST puts into Halo 3's frame, and [`ODST_LOAD`].
//!
//! `c_player_view::render` (ODST Sapien `0x140936930`) keeps Halo 3's order
//! (`0x1407EA350`), so both games are one [`Halo3Frame`]. What is here:
//!
//! - A fading part is a pair of draws, not a test against a pattern over the
//!   screen ([`rasterizer_stipple_odst`]), and the static lighting has to make
//!   its pairs in a stage that may write the depth ([`lit_faded_stages`]).
//! - A shader can show the last finished picture ([`LastPicture`]).
//!
//! The rest of the difference is `odst: bool` in the rules of the features:
//! no ambient occlusion, no light shafts, the VISR behind everything.
//!
//! [`Halo3Frame`]: crate::render::views::render_player_view::Halo3Frame
//! [`rasterizer_stipple_odst`]: crate::rasterizer::rasterizer_stipple_odst

use std::collections::HashSet;
use std::sync::Arc;

use blam_sim::render_methods::surface_shader::{SurfaceShader, embedded_shader};
use blam_sim::render_methods::render_method_forms::{BitmapUse, ExternTexture};
use blam_sim::tag_files::Tags;

use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{DrawStage, Read, StageDesc, StageParts, StageView, StippleDraw, StippleMode, TargetDesc, TargetRef};
use crate::render::views::game_views::Halo3Game;
use crate::render::views::render_player_view::{SURFACES, lit_stage, only};
use crate::render::views::render_player_view_load::Halo3Load;
use crate::render_methods::render_method_submit::MaterialEntry;

/// The loader of Halo 3: ODST.
pub static ODST_LOAD: Halo3Load = Halo3Load;

/// The finished picture of the frame before.
pub(super) const LAST_PICTURE: TargetRef = TargetRef::Frame(TargetId::PreviousPicture);

/// The bytes of a stage over the depth of the albedo: of a part that fades it
/// draws nothing.
///
/// Its own draw used up the mark of its pair, so a fading object shows none of
/// its decals (`0x1408D26C0`), and the light needs a pair of its own.
pub(super) fn without_faded(fades: &[(u32, u8)]) -> Option<StippleDraw> {
    (!fades.is_empty()).then(|| StippleDraw { mode: StippleMode::OdstPairs, bytes: fades.iter().map(|(slot, _)| (*slot, 0)).collect() })
}

/// The light on what fades (`render_instance_mesh_part`, `0x1409403D0`; an
/// object `0x1408D2880`), behind the light on everything else.
///
/// The first draw of a pair marks its pixels in the stencil, so these stages
/// attach the depth to write, and hold nothing but the parts that need it.
pub(super) fn lit_faded_stages(cx: &FrameContext<'_>, fades: &Arc<[(u32, u8)]>, hidden: Option<&Arc<StageParts>>) -> Vec<StageDesc> {
    let faded: Vec<(u32, f32)> =
        cx.visible.set.instances.iter().copied().filter(|(slot, _)| fades.binary_search_by_key(slot, |(slot, _)| *slot).is_ok()).collect();
    let kinds = faded.iter().fold(DrawableTags::default(), |tags, (slot, _)| tags.union(cx.world.instance(*slot).tags));
    let view = only(cx, faded);
    let stages = SURFACES.into_iter().filter(|(tags, _)| tags.intersects(kinds));
    stages.map(|surface| faded_stage(surface, fades.clone(), hidden.cloned(), Some(view.clone()))).collect()
}

/// [`lit_faded_stages`] of a warm frame: everything, as if it faded.
pub(super) fn lit_faded_warm_stages() -> Vec<StageDesc> {
    SURFACES.into_iter().map(|surface| faded_stage(surface, Arc::from([]), None, None)).collect()
}

fn faded_stage(surface: (DrawableTags, u32), bytes: Arc<[(u32, u8)]>, parts: Option<Arc<StageParts>>, view: Option<Arc<StageView>>) -> StageDesc {
    let stipple = Some(StippleDraw { mode: StippleMode::OdstPairs, bytes });
    let (tags, stencil_reference) = surface;
    StageDesc { depth_read_only: false, stencil_reference, view, ..lit_stage(StageId::StaticLightingFaded, tags, |draw| DrawStage { stipple, parts, ..draw }) }
}

/// The last finished picture, for the materials that show it: a bitmap whose
/// `bitmap extern RTT mode` is `Screen` (bound by `0x1408A6C50` from the
/// display's surface, `0x1408CD4B0`, `0x14089B6D0`). The concrete of the Data
/// Hive with `data_conc_ao_ext` is one.
///
/// The picture is copied when all of the frame has been drawn. The first frame
/// of a view finds it black.
pub(super) struct LastPicture;

impl LastPicture {
    /// `None`: none of `materials` shows it. A copy of every frame would be
    /// kept for nothing.
    pub fn of(tags: &Tags, materials: &[MaterialEntry]) -> Option<Self> {
        let mut seen = HashSet::new();
        let mut shaders = materials.iter().filter_map(|material| material.origin.as_ref()).filter(|origin| seen.insert(*origin));
        shaders.any(|origin| shows_last_picture(&embedded_shader(tags, &origin.shader, &origin.place))).then_some(Self)
    }
}

fn shows_last_picture(shader: &SurfaceShader) -> bool {
    match shader {
        SurfaceShader::Method(form) => {
            form.parameters.iter().filter_map(|parameter| parameter.bitmap.as_ref()).any(|bitmap| {
                matches!(bitmap.bitmap, BitmapUse::Extern(ExternTexture::SceneCopy))
            })
        }
        SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => false,
    }
}

impl FrameFeature<Halo3Game> for LastPicture {
    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::PreviousPicture, LDR_FORMAT));
    }

    /// After VISR, blur and the helpers, which are part of the picture.
    fn stages(&self, _cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        out.push(Halo3Slot::HelpersOver, StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, LAST_PICTURE));
    }
}

/// What a material may sample beside the targets of its stage, where the frame
/// has it.
pub(super) const LAST_PICTURE_READ: (TargetRef, Read) = (LAST_PICTURE, Read::Material);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whole_pass_skips_every_slot_that_needs_a_pair() {
        assert!(without_faded(&[]).is_none());
        let stipple = without_faded(&[(1, 0), (13, 127), (59, 254)]).expect("faded slots");
        assert_eq!(stipple.mode, StippleMode::OdstPairs);
        assert_eq!(&*stipple.bytes, &[(1, 0), (13, 0), (59, 0)]);
    }
}
