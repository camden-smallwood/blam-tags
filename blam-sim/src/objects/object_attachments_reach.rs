//! What hangs on a Reach object attached to another, and the attachment reads
//! Halo 4 makes with Reach (cheap emitters, antennas). What Halo 3, ODST and
//! Reach share is [`object_attachments`](crate::objects::object_attachments)'.

use crate::models::models::LoadedRenderModel;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::cloth::ClothGame;
use crate::objects::object_attachments::{
    cloth_alone, read_gen3_light_volumes, read_gen3_particles_and_strips, read_gen3_screen_effects,
};
use crate::objects::object_markers::MarkerFrame;
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::tag_loader::TagLoader;
use std::borrow::Borrow;

/// An object's cheap particle emitters, by Reach's definitions, which
/// Halo 4 shares.
pub fn read_reach_cheap_emitters<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, owner, markers, frame, .. } = *cx;
    let cheap = crate::effects::cheap_particles_reach::read_reach_cheap_emitters(
        reader.borrow(),
        object,
        owner,
        markers,
        frame,
    );
    preview.gen3.cheap_emitters.extend(cx.named(cheap));
}

/// An object's antennas, by Reach's definitions, which Halo 4 shares
/// (`docs/h4-preview-research/objects.md` §3.10).
pub fn read_reach_antennas<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, markers, frame, name, .. } = *cx;
    preview.antennas.extend(crate::objects::antennas::antenna_reach::read_reach_antennas(
        reader.borrow(),
        object,
        markers,
        frame,
        name,
    ));
}

/// What hangs on a Reach object brought into the preview, or on the one
/// opened (`name` none): its flares, lights and cheap lights, and the
/// `light_apply` passes they are drawn with, its effects' volumes,
/// particles, cheap particles, strips and screen effects, and its antennas
/// and cloth. `center` is the middle of its bounding sphere, in its own
/// space.
pub fn read_reach_attached_features<F, R>(cx: &LoadCx<'_, F, R>, center: [f32; 3], preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, owner, markers, frame, .. } = *cx;
    let reader: &TagLoader = reader.borrow();
    if cloth_alone(cx, preview, ClothGame::Reach, center) {
        return;
    }
    let flares = crate::effects::lens_flares_gen3::read_h3_flares(reader, object, owner, markers, frame);
    preview.gen3.flares.extend(cx.named(flares));
    let (lights, cheap) =
        crate::objects::object_lights_reach::read_reach_lights(reader, object, owner, markers, frame);
    preview.reach.lights.extend(cx.named(lights));
    preview.reach.cheap_lights.extend(cx.named(cheap));
    read_gen3_light_volumes(cx, preview);
    // Its effects' water ripple parts (`rwrd`: Reach's `event_generate_part`
    // 360 `0x82EB4FB8` makes them as Halo 3's does), which the level view
    // turns into ripples.
    preview.gen3.ripples.extend(crate::effects::ripples::read_h3_ripples(reader, object, markers, frame));
    read_reach_cheap_emitters(cx, preview);
    read_gen3_particles_and_strips(cx, preview);
    read_gen3_screen_effects(cx, preview);
    // The final composite's noise map, which only an area screen effect
    // that adds bright or dark noise reads. Every object's screen effects
    // come through here, held weapons' and variant children's too, so it is
    // read once whichever of them first adds noise.
    if preview.reach.screen_noise.is_none() && preview.gen3.screen_effects.iter().any(|effect| effect.adds_noise()) {
        preview.reach.screen_noise = crate::render::screen_postprocess_reach::read_reach_screen_noise(reader);
    }
    read_reach_antennas(cx, preview);
    crate::objects::cloth::read_cloth(cx, preview, ClothGame::Reach, center);
}
