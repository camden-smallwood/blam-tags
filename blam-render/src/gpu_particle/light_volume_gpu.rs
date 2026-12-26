//! Light volumes, and Halo 2's liquids, for levels and object previews.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::CarriedNow;
use blam_sim::effects::light_volumes::{H4ProfileState, LightVolumeDefinition, VolumeFrame, VolumeQuad};
use blam_sim::effects::liquid_halo2::LiquidDefinition;
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::effects::tag_image::TagImage;
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_tags::render_method::AlphaBlendMode;

use super::light_volume_gpu_halo4::pack_profile_state;
use super::particle_emitter_gpu_halo4::{NativeConstants, billboard_indices, sort_key};
use super::quads_halo2::{Halo2Quads, every_look};
use super::trail_material::{PROFILES, TrailGather, TrailSource, corner, draw_corners, scalar, state_constants, state_rows, xyz};
use crate::cache::texture_table::TextureTable;
use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectFeed, EffectMaterial, EffectRecords, EffectView, FeedPart};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_visibility::VisibleLevel;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::SortLayer;

pub use super::contrail_gpu::sort_layer_of;

pub(super) fn volume_constants() -> NativeConstants {
    state_constants(&[
        "m_appearance_flags", "m_brightness_ratio", "m_offset", "m_num_profiles", "m_profile_distance", "m_profile_length", "m_origin", "m_direction",
    ])
}

/// `c_light_volume_gpu::render` (Halo 3 Sapien 0x14084ECC0): four vertices a
/// profile, with the state of 0x14084F1F0 and the rows of 0x14084F470.
pub(super) fn gather_volumes(gather: &mut TrailGather<'_, '_>) {
    let view = &gather.cx.input.view;
    let volumes = &gather.cx.sim.effects.volumes;
    for part in volumes.parts() {
        let LightVolumeDefinition::Later(volume) = &**part.definition else { continue };
        let Some(instance) = gather.instance(&volume.shader, TrailSource::Volume) else { continue };
        if !gather.seen(&part, part.bounds.radius > 0.0) {
            continue;
        }
        let Some(frame) = volumes.frame(part.key, view) else { continue };
        let count = frame.states.len().min(PROFILES);
        let baked = volume.precompiled.is_some();
        let base = gather.arena.append(frame.states.iter().take(count).map(|state| {
            pack_profile_state(&if baked { of_baked(*state) } else { *state })
        }));
        let rows = state_rows(base, volume_state(&frame), gather.depth);
        let center = part.bounds.center;
        let sort = sort_key(view, volume.shader.sort_layer, volume.sort.offset(), center);
        gather.batch.add(instance, sort, part.now.object, rows, billboard_indices(count as u32));
        if count > 0 {
            gather.batch.center_last(center);
            #[cfg(test)]
            crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Volume, part.key);
        }
    }
}

fn volume_state(frame: &VolumeFrame) -> [[f32; 4]; 8] {
    [
        scalar(frame.appearance), scalar(frame.brightness_ratio), scalar(frame.offset), scalar(frame.profiles),
        scalar(frame.distance), scalar(frame.side_length), xyz(frame.origin), xyz(frame.direction),
    ]
}

/// Reach's precompiled profiles (`s_light_volume_pre_vertex`) hold a color of
/// any brightness in a stream of their own. Ours go through the packed records
/// of the others, whose color ends at 1: the brightness goes to the intensity,
/// and the alpha, which that would raise too, comes down by it.
fn of_baked(state: H4ProfileState) -> H4ProfileState {
    let [red, green, blue, alpha] = state.color;
    let most = red.max(green).max(blue);
    if most <= 1.0 {
        return state;
    }
    H4ProfileState { color: [red / most, green / most, blue / most, alpha / most], intensity: state.intensity * most, ..state }
}

/// Halo 2's glow volumes and liquid arcs, with one material for each authored
/// volume or arc ([`Halo2Quads::volume`]).
pub(crate) struct ClassicVolumeFeed;

/// Halo 2 queues an object's light volumes and liquids if the view collected
/// what the object hangs on (0x8210B0, 0x8208A0), an effect's always (0x6FCDD0).
pub(crate) fn is_queued(visible: &VisibleLevel, objects: &ObjectStates, now: &CarriedNow<'_>) -> bool {
    now.made_by_effect || visible.collected_carrier(objects, now.object)
}

impl EffectFeed for ClassicVolumeFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let volumes = &view.sim.effects.volumes;
        let liquids = &view.sim.effects.liquids;
        let mut quads = Vec::new();
        for run in volumes.parts() {
            let LightVolumeDefinition::Halo2(_) = &**run.definition else { continue };
            let part = classic_part(&run);
            if is_queued(view.visible, view.objects, &run.now) && seen(&part) {
                quads.clear();
                volumes.quads(run.key, view.view, 0.0, &mut quads);
                #[cfg(test)]
                if !quads.is_empty() {
                    crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Volume, run.key);
                }
                draw_classic(part, view, out, &quads);
            }
        }
        for run in liquids.parts() {
            let part = classic_part(&run);
            if is_queued(view.visible, view.objects, &run.now) && seen(&part) {
                quads.clear();
                liquids.quads(run.key, view.view, &mut quads);
                #[cfg(test)]
                if !quads.is_empty() {
                    crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Liquid, run.key);
                }
                draw_classic(part, view, out, &quads);
            }
        }
    }
}

fn classic_part<D: Send + Sync + 'static>(run: &blam_sim::effects::effect_world::RunningPart<'_, D>) -> FeedPart {
    FeedPart {
        key: run.key,
        location: run.pvs_location(),
        object: run.now.object,
        look: DefinitionId::of(run.definition),
        element: 0,
        bounds: None,
        layer: SortLayer::NORMAL,
        center: run.bounds.center,
        offset: 0.0,
        bias: SortBias::default(),
    }
}

fn draw_classic(mut part: FeedPart, view: &EffectView<'_>, out: &mut EffectRecords, quads: &[VolumeQuad]) {
    for group in quads.chunk_by(|previous, next| previous.image == next.image) {
        part.element = group[0].image;
        draw_corners(&part, view, out, group.iter().flat_map(quad_corners));
    }
}

/// The simulation has multiplied the color by its alpha already, which is what
/// the shader does first.
fn quad_corners(quad: &VolumeQuad) -> [CornerRecord; 4] {
    let [red, green, blue, _] = quad.color;
    quad.corners.map(|(position, uv)| corner(position, uv, [red, green, blue, 1.0]))
}

pub(crate) fn classic_volume_looks(build: &MaterialBuild<'_>, shaders: &Halo2Quads, definition: &Arc<LightVolumeDefinition>) -> Vec<(DefinitionId, EffectMaterial)> {
    let LightVolumeDefinition::Halo2(volume) = &**definition else { return Vec::new() };
    let looks = volume.volumes.iter().map(|volume| {
        let blend = if volume.fuzzy { AlphaBlendMode::Additive } else { AlphaBlendMode::PreMultipliedAlpha };
        classic_look(build, shaders, volume.image.as_ref(), blend)
    });
    every_look(build, &DefinitionId::of(definition), looks)
}

pub(crate) fn liquid_looks(build: &MaterialBuild<'_>, shaders: &Halo2Quads, definition: &Arc<LiquidDefinition>) -> Vec<(DefinitionId, EffectMaterial)> {
    let looks = definition.arcs.iter().map(|arc| classic_look(build, shaders, arc.image.as_ref(), AlphaBlendMode::PreMultipliedAlpha));
    every_look(build, &DefinitionId::of(definition), looks)
}

fn classic_look(build: &MaterialBuild<'_>, shaders: &Halo2Quads, image: Option<&TagImage>, blend: AlphaBlendMode) -> Result<EffectMaterial, String> {
    let sampler = SamplerState::wrap();
    let image = image.and_then(|image| {
        let key = build.tags.key(&image.bitmap).ok()?;
        build.textures.get(build.tags, &BitmapUse::Tag(key), image.image, TextureKind::D2, sampler)
    }).unwrap_or_else(|| TextureTable::constant(TextureKind::D2, [0; 4], sampler));
    shaders.volume(build, &image, blend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_volume_keeps_four_corners_and_the_sims_uv_order() {
        let corners = [([0.0; 3], [0.0, 0.0]), ([1.0; 3], [1.0, 0.0]), ([2.0; 3], [0.0, 1.0]), ([3.0; 3], [1.0, 1.0])];
        let color = [1.0, 0.8, 0.4, 0.5];
        let quad = VolumeQuad { corners, color, image: 5 };
        assert_eq!(quad_corners(&quad).map(|corner| (corner.position, corner.uv)), corners);
        assert_eq!(quad_corners(&quad).map(|corner| corner.color), [[1.0, 0.8, 0.4, 1.0]; 4]);
    }

    /// A baked profile brighter than 1 keeps its color, and its alpha stays 1.
    #[test]
    fn a_bright_baked_profile_survives_the_packing() {
        let state = H4ProfileState { position: [0.0; 3], percentile: 0.0, color: [4.0, 2.0, 0.0, 1.0], thickness: 1.0, intensity: 1.0 };
        let baked = of_baked(state);
        assert!(baked.color.iter().all(|channel| (0.0..=1.0).contains(channel)));
        assert_eq!(baked.color.map(|channel| channel * baked.intensity), [4.0, 2.0, 0.0, 1.0]);
        let dim = H4ProfileState { color: [0.5, 0.25, 0.0, 1.0], ..state };
        assert_eq!(of_baked(dim).color, dim.color, "control");
    }
}
