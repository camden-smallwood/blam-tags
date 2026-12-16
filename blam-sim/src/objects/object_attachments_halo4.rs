//! What hangs on a Halo 4 object attached to another, or on the one opened.
//! Its cheap emitters and antennas are read by Reach's definitions
//! ([`object_attachments_reach`](crate::objects::object_attachments_reach)),
//! its light volumes and cloth as the gen3 games read them.

use crate::effects::tracers_halo4::TracerMaterialResolve;
use crate::models::models::LoadedRenderModel;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::cloth::ClothGame;
use crate::objects::object_attachments::{cloth_alone, read_gen3_light_volumes};
use crate::objects::object_attachments_reach::{read_reach_antennas, read_reach_cheap_emitters};
use crate::objects::object_markers::MarkerFrame;
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::tag_loader::TagLoader;
use std::borrow::Borrow;
use std::sync::Arc;

/// What a Halo 4 object brings of its own: its lights, cheap lights and lens
/// flares (`docs/h4-preview-research/lights.md`), its particles, light
/// volumes and tracers, which draw through their materials (`particles.md`,
/// `tracers.md`), its cheap particles, and antennas and cloth, whose
/// definitions are Reach's (`objects.md` §3.10). `center` is the middle of
/// its bounding sphere, in its own space; `tracer_material` is the host's
/// resolve of a tracer's `actual material`.
pub fn read_h4_attached_features<F, R>(
    cx: &LoadCx<'_, F, R>,
    center: [f32; 3],
    preview: &mut LoadedRenderModel,
    tracer_material: &TracerMaterialResolve<'_>,
) where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, owner, markers, frame, name } = *cx;
    let reader: &TagLoader = reader.borrow();
    if cloth_alone(cx, preview, ClothGame::Reach, center) {
        return;
    }
    // A weapon opened on its own has no parent to hold it.
    let lone_weapon = name.is_none() && object.group().tag == u32::from_be_bytes(*b"weap");
    let (lights, cheap) =
        crate::objects::object_lights_halo4::read_h4_lights(reader, object, owner, markers, frame, lone_weapon);
    preview.h4.lights.extend(cx.named(lights));
    preview.h4.cheap_lights.extend(cx.named(cheap));
    let particles = crate::effects::particles::read_particles(reader, object, owner, markers, frame);
    preview.particles.extend(cx.named(particles).map(Arc::new));
    read_gen3_light_volumes(cx, preview);
    let tracers =
        crate::effects::tracers_halo4::read_h4_tracers(reader, object, owner, markers, frame, tracer_material);
    preview.h4.tracers.extend(cx.named(tracers));
    read_reach_cheap_emitters(cx, preview);
    let flares = crate::effects::lens_flares_halo4::read_h4_flares(reader, object, owner, markers, frame);
    preview.h4.flares.extend(cx.named(flares));
    read_reach_antennas(cx, preview);
    crate::objects::cloth::read_cloth(cx, preview, ClothGame::Reach, center);
}
