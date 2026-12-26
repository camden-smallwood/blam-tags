//! Contrails, beams and leaves of the shared simulation worlds.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::shader_library::engine_shaders::HALO3_ALPHA_TEST_EXPLICIT;
use blam_sim::effects::contrails_common::ContrailBlend;
use blam_sim::effects::effect_world::RunningPart;
use blam_sim::effects::particles::shader::SpriteShader;
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::effects::strips::load::{StripKind, StripLook, StripShape};
use blam_sim::effects::strips::{StripFrame, StripProfile};
use blam_sim::effects::trail_world::{TrailDefinition, TrailQuad};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::render_objects_static_lighting::{DEFAULT_PROBE, lighting_constants};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::game::GameId;
use blam_tags::render_method::GlobalSortLayer;
use blam_tags::math::real_math::{clamped_unit, minus};

use super::common_gpu::{pack_argb8, pack_half2, pack_ushort2n};
use super::particle_emitter_gpu_halo4::{EffectBatch, NativeConstants, NativeMaterial, instance_of, sort_key, strip_indices};
use super::quads_halo2::{Halo2Quads, WORLD_ROWS, every_look};
use super::stage_inputs::with_corners;
use super::trail_material::{PROFILES, TrailGather, TrailSource, corner, draw_corners, scalar, state_constants, state_rows, xyz};
use crate::cache::texture_table::TextureTable;
use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectFeed, EffectMaterial, EffectRecords, EffectStage, EffectView, FeedPart, ParticleFog, stage_with_effects};
use crate::effects::particle_system::particle_fog_rows;
use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawStage, StageDesc, TargetRef, TargetSet};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::views::game_views::Halo2Game;
use crate::render_methods::dx9_material::{Dx9Material, Dx9Part, Dx9Place, layer_entry};
use crate::render_methods::material_build::{MaterialBuild, baked_sampler, guarded_result, request_ahead};
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialTexture, PassRef, Sharing, SortLayer, VertexKind, next_revision};
use crate::render_methods::shader_pass::ShaderPass;

/// `s_overall_state` of beams and contrails. Each game's shaders read some of
/// them: Reach's beams keep eight of the numbers in two rows.
const STRIP_STATE: [&str; 18] = [
    "m_profile_type",
    "m_ngon_sides",
    "m_appearance_flags",
    "m_offset",
    "m_num_profiles",
    "m_percentile_step",
    "m_capped_length",
    "m_cap_percentage",
    "m_uv_tiling_rate",
    "m_uv_scroll_rate",
    "m_uv_offset",
    "m_game_time",
    "m_origin",
    "m_direction",
    "m_fade.m__origin_range__origin_cutoff__edge_range__edge_cutoff",
    "m_floats.m__profile_type__ngon_sides__appearance_flags__offset",
    "m_floats.m__num_profiles__percentile_step__capped_length__cap_percentage",
    "m_fade.m__angle_range__angle_cutoff__pad_0__pad_1",
];

pub(super) fn strip_constants() -> NativeConstants {
    state_constants(&STRIP_STATE)
}

fn strip_state(look: &StripLook, frame: &StripFrame, profiles: usize, flags: u32) -> [[f32; 4]; STRIP_STATE.len()] {
    let (shape, sides) = match look.shape {
        StripShape::Ribbon => (0.0, 0.0),
        StripShape::Cross => (1.0, 0.0),
        StripShape::Ngon(sides) => (2.0, sides as f32),
    };
    let flags = flags as f32;
    let count = profiles as f32;
    let pair = |[x, y]: [f32; 2]| [x, y, 0.0, 0.0];
    let [origin_range, origin_cutoff] = look.origin_fade.unwrap_or_default();
    let [edge_range, edge_cutoff] = look.edge_fade.unwrap_or_default();
    [
        scalar(shape),
        scalar(sides),
        scalar(flags),
        scalar(frame.offset),
        scalar(count),
        scalar(frame.percentile_step),
        scalar(frame.capped_length),
        scalar(frame.cap_percentage),
        pair(look.tiling),
        pair(look.scroll),
        pair(frame.uv_offset),
        scalar(frame.game_time),
        xyz(frame.origin),
        xyz(frame.direction),
        [origin_range, origin_cutoff, edge_range, edge_cutoff],
        [shape, sides, flags, frame.offset],
        [count, frame.percentile_step, frame.capped_length, frame.cap_percentage],
        pair(look.angle_fade.unwrap_or_default()),
    ]
}

/// `m_appearance_flags`, whose bits a beam and a contrail number apart.
fn strip_flags(look: &StripLook, source: TrailSource) -> u32 {
    let fogged = look.shader.fog || look.shader.reach_fog;
    let [double_sided, origin, edge, fog, angle] =
        if source == TrailSource::PointToPoint { [0, 1, 2, 3, 4] } else { [1, 5, 6, 7, 8] };
    [
        (double_sided, look.double_sided),
        (origin, look.origin_fade.is_some()),
        (edge, look.edge_fade.is_some()),
        (fog, fogged),
        (angle, look.angle_fade.is_some() && source == TrailSource::PointToPoint),
    ]
    .into_iter()
    .fold(0, |flags, (bit, on)| flags | u32::from(on) << bit)
}

/// `pack_beam_profile_state`.
fn pack_beam(profile: &StripProfile) -> [u32; 12] {
    let [x, y, z] = profile.place.map(f32::to_bits);
    [
        x,
        y,
        z,
        profile.along.to_bits(),
        pack_ushort2n(profile.rotation, profile.black_point),
        pack_ushort2n(profile.palette, 0.0),
        pack_half2(profile.size, profile.intensity),
        pack_half2(profile.offset[0], profile.offset[1]),
        pack_argb8(profile.color),
        0,
        0,
        0,
    ]
}

/// `pack_contrail_profile`. The velocity, the random numbers and the lifespan
/// are the update shader's alone, whose work the simulation has done.
fn pack_contrail(profile: &StripProfile) -> [u32; 16] {
    let [x, y, z] = profile.place.map(f32::to_bits);
    [
        x,
        y,
        z,
        profile.along.to_bits(),
        0,
        pack_half2(0.0, profile.initial_alpha),
        0,
        0,
        pack_half2(profile.size, profile.intensity),
        pack_half2(profile.offset[0], profile.offset[1]),
        pack_ushort2n(profile.rotation, profile.black_point),
        pack_ushort2n(profile.palette, 0.0),
        pack_half2(profile.length, 0.0),
        pack_argb8(profile.color),
        pack_initial_color(profile.initial_color),
        0,
    ]
}

/// `effect_lightprobe_get_lightmap_tint_rgbe` (Reach Sapien 0x14092B0B0): a
/// color of up to 2, its exponent of 0 to 1 in the alpha in whole 255ths.
pub(crate) fn pack_initial_color(color: [f32; 3]) -> u32 {
    let most = color.into_iter().fold(0.0001_f32, f32::max);
    let exponent = (most.log2().clamp(0.0, 1.0) * 255.0) as u32;
    let scale = 2f32.powf(-(exponent as f32) / 255.0);
    let [red, green, blue] = color.map(|channel| channel * scale);
    // The packing cuts the alpha down to its 255ths.
    pack_argb8([red, green, blue, (exponent as f32 + 0.5) / 255.0])
}

/// The games' beams and contrails (`c_beam_gpu::render`, Halo 3 Sapien
/// 0x140850A10): one strip, two, or one a side, of two vertices a profile. The
/// tag's elements run and keep their own clock in the `TrailWorld`.
pub(super) fn gather_strips(gather: &mut TrailGather<'_, '_>) {
    let cx = gather.cx;
    let view = &cx.input.view;
    let objects = cx.world.objects;
    let trails = &cx.sim.effects.trails;
    let default_light = gather.terms.studio_lighting.unwrap_or_else(|| lighting_constants(&DEFAULT_PROBE));
    for run in trails.parts() {
        let TrailDefinition::Strip(strip) = &**run.definition else { continue };
        let source = TrailSource::of(strip);
        let Some(instance) = gather.instance(&strip.look.shader, source) else { continue };
        // H3 0x1406E3970 and ODST 0x140773170: contrails are queued without a
        // sphere; a segment may be in view while its head isn't.
        if !gather.seen(&run, source == TrailSource::PointToPoint) {
            continue;
        }
        let center = [run.now.frame[9], run.now.frame[10], run.now.frame[11]];
        // Reach: a contrail tinted from the lightmap takes the light of its
        // effect's lightprobe (Sapien 0x14092FFA3 and 0x140931390, through
        // `effect_lightprobe_get_lightmap_tint_rgbe` 0x14092B0B0); a beam
        // reads none (`blam_sim::effects::effect_lightprobe`).
        let probe = match &strip.kind {
            StripKind::Contrail(contrail) if contrail.tint_from_lightmap => cx.sim.effects.effect_light(objects, run.key, center),
            StripKind::Contrail(_) | StripKind::Beam(_) => None,
        };
        let lighting = match &probe {
            Some(light) => &light.lighting,
            None => run
                .now
                .object
                .filter(|object| object.at() < objects.len())
                .and_then(|object| match &objects.row(object).light {
                    ObjectLight::Halo3(light) => Some(&light.constants),
                    ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => None,
                })
                .unwrap_or(&default_light),
        };
        let Some(frame) = trails.frame(run.key, lighting) else { continue };
        let count = frame.profiles.len().min(PROFILES);
        let strips = strip.look.shape.strips();
        if count < 2 || strips == 0 {
            continue;
        }
        #[cfg(test)]
        crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Trail, run.key);
        let profiles = frame.profiles.iter().take(count);
        let base = if source == TrailSource::PointToPoint {
            gather.arena.append(profiles.map(pack_beam))
        } else {
            gather.arena.append(profiles.map(pack_contrail))
        };
        let state = strip_state(&strip.look, &frame, count, strip_flags(&strip.look, source));
        let rows = state_rows(base, state, gather.depth);
        let sort = sort_key(view, strip.look.shader.sort_layer, strip.look.sort.offset(), center);
        gather.batch.add(instance, sort, run.now.object, rows, strip_indices(strips as u32, count as u32));
        gather.batch.center_last(center);
    }
}

/// The entry leaves are drawn with.
pub(super) const LEAVES: EntryName = EntryName("fx_leaves");

pub(super) fn leaf_instance(cx: &LoadCx<'_>, sink: &mut SceneSink, game: GameId, shader: &SpriteShader) -> Result<u32, String> {
    instance_of(cx, sink, |build| leaf_material(build, game, shader))
}

/// `leaf_system_render_opaque` (Halo 3 Sapien 0x1409DEFA0) draws with explicit
/// shader 55, the kit's `alpha_test_explicit`, and the leaf type's own image.
fn leaf_material(build: &MaterialBuild<'_>, game: GameId, shader: &SpriteShader) -> Result<NativeMaterial, String> {
    let map = shader.map.as_ref().ok_or("a leaf without an image")?;
    let sampler = baked_sampler(map.sampler, Some(game), build.anisotropy_level);
    let image = build.textures.get(build.tags, &map.bitmap, map.image, TextureKind::D2, sampler).ok_or("a leaf's image is missing")?;
    let inner = ShaderPass::engine(build, HALO3_ALPHA_TEST_EXPLICIT, 0)?
        .entry(LEAVES)
        .layout(placeholder_layout().id())
        .state(PassState { cull: CullKey::NONE, ..PassState::opaque() })
        .texture("basemap_sampler", image)
        .build()?;
    let base = inner.pass(LEAVES, VertexKind::World).ok_or("the leaves' shader has no pass")?;
    let (own, binding) = with_corners("leaves", &base, |semantic| match semantic {
        "POSITION0" => Some("vec4(corner_words[at], corner_words[at+1u], corner_words[at+2u], 1.0)"),
        "TEXCOORD0" => Some("vec4(corner_words[at+3u], corner_words[at+4u], 0.0, 1.0)"),
        // The shader reads no basis.
        "NORMAL0" | "TANGENT0" | "BINORMAL0" => Some("vec4(0.0)"),
        _ => None,
    })?;
    let mut constants = NativeConstants::empty();
    constants.row("lighting", 0);
    Ok(NativeMaterial::over(build, inner, own, binding, constants))
}

/// Every leaf of a system that shows one image, as the triangles of
/// `leaf_system_render_opaque`.
pub(super) fn gather_leaves(gather: &TrailGather<'_, '_>, instances: &HashMap<DefinitionId, u32>, corners: &mut Vec<CornerRecord>) -> EffectBatch {
    let mut batch = EffectBatch::default();
    let leaves = &gather.cx.sim.effects.leaves;
    let mut found = Vec::new();
    for run in leaves.parts() {
        if !gather.seen(&run, true) {
            continue;
        }
        for (image, shader) in run.definition.looks.iter().enumerate() {
            let Some(&instance) = shader.as_ref().and_then(|shader| instances.get(&DefinitionId::of(shader))) else { continue };
            found.clear();
            leaves.vertices(run.key, image, &mut found);
            // `lighting`, one color for the whole system.
            let Some(lighting) = found.first().map(|leaf| leaf.color) else { continue };
            #[cfg(test)]
            crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Leaves, run.key);
            let first = corners.len() as u32;
            corners.extend(found.iter().map(|leaf| corner(leaf.place, leaf.sprite, leaf.color)));
            let center = run.bounds.center;
            let sort = sort_key(&gather.cx.input.view, GlobalSortLayer::Normal, 0.0, center);
            batch.add(instance, sort, run.now.object, vec![lighting], first..corners.len() as u32);
        }
    }
    batch
}

/// Halo 2's ribbons sample the selected image for the whole ribbon.
pub(crate) struct ClassicTrailFeed;

/// What a view is asked about a contrail or a Halo 2 beam: neither game tests
/// its place or its reach against the view (0x82F7F0, 0x7D0FA0), so it has no
/// bounds. `None`: another feed's.
fn classic_trail_part(run: &RunningPart<'_, TrailDefinition>) -> Option<FeedPart> {
    let (center, bias) = match &**run.definition {
        TrailDefinition::Classic(trail) => (run.bounds.center, trail.sort),
        // 0x7D0FA0 queues the depth of the beam's marker, with no offset.
        TrailDefinition::Halo2Beam(_) => ([run.now.frame[9], run.now.frame[10], run.now.frame[11]], SortBias::default()),
        TrailDefinition::Strip(_) => return None,
    };
    Some(FeedPart {
        key: run.key,
        location: run.pvs_location(),
        object: run.now.object,
        look: DefinitionId::of(run.definition),
        element: 0,
        bounds: None,
        layer: SortLayer::NORMAL,
        center,
        offset: 0.0,
        bias,
    })
}

impl EffectFeed for ClassicTrailFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let trails = &view.sim.effects.trails;
        let mut quads = Vec::new();
        for run in trails.parts() {
            let Some(mut part) = classic_trail_part(&run) else { continue };
            if !seen(&part) {
                continue;
            }
            quads.clear();
            trails.quads(run.key, view.view, &mut quads);
            let Some(first) = quads.first() else { continue };
            #[cfg(test)]
            crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Trail, run.key);
            part.element = first.image[0];
            let beam = matches!(&**run.definition, TrailDefinition::Halo2Beam(_));
            for line in TrailQuad::lines(&quads) {
                if !beam {
                    part.center = newest_point(line);
                }
                draw_corners(&part, view, out, line.iter().flat_map(|quad| classic_corners(quad, beam)));
            }
        }
    }
}

/// `shaders`: `None` leaves the contrails out; a beam draws with its own shader.
pub(crate) fn classic_trail_looks(build: &MaterialBuild<'_>, shaders: Option<&Halo2Quads>, definition: &Arc<TrailDefinition>) -> Vec<(DefinitionId, EffectMaterial)> {
    let trail = match &**definition {
        TrailDefinition::Classic(trail) => trail,
        TrailDefinition::Halo2Beam(beam) => {
            return stream_looks(build, &DefinitionId::of(definition), &beam.shader, H2Stream::Beam);
        }
        TrailDefinition::Strip(_) => return Vec::new(),
    };
    let ContrailBlend::Halo2 { blend, nonlinear_tint, .. } = trail.blend else { return Vec::new() };
    let (Some(shaders), Some(bitmap)) = (shaders, &trail.bitmap) else { return Vec::new() };
    let Ok(key) = build.tags.key(bitmap) else { return Vec::new() };
    let image_count = trail.sequences.iter().map(|&[start, count]| start.saturating_add(count)).max().unwrap_or(1);
    let bitmap = BitmapUse::Tag(key);
    let sampler = SamplerState::wrap();
    let looks = (0..image_count.min(usize::from(u16::MAX) + 1) as u32).map(|image| {
        let image = build.textures.get(build.tags, &bitmap, image, TextureKind::D2, sampler)
            .unwrap_or_else(|| TextureTable::constant(TextureKind::D2, [0; 4], sampler));
        shaders.contrail(build, &image, blend, nonlinear_tint)
    });
    every_look(build, &DefinitionId::of(definition), looks)
}

/// Where Halo 2 sorts a marker's line from (`0x6D2220` hands it to `0x933850`
/// as the centroid): its newest point, midway between the first two corners.
fn newest_point(line: &[TrailQuad]) -> [f32; 3] {
    let Some(TrailQuad { corners: [one, _, other, _], .. }) = line.first() else { return [0.0; 3] };
    std::array::from_fn(|axis| (one[axis] + other[axis]) * 0.5)
}

fn classic_corners(quad: &TrailQuad, beam: bool) -> [CornerRecord; 4] {
    let position = |at: usize| {
        let [x, y, z, ..] = quad.corners[at];
        [x, y, z]
    };
    let direction = if beam { clamped_unit(minus(position(2), position(0))) } else { [0.0; 3] };
    std::array::from_fn(|at| {
        let [x, y, z, u, v] = quad.corners[at];
        let mut corner = corner([x, y, z], [u, v], quad.colors[at]);
        if beam {
            [corner.black_point, corner.fade, corner.palette] = direction;
        }
        corner
    })
}

/// What an effect draws with a Halo 2 shader of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum H2Stream {
    /// `0xA974A0` with vertex classification 7 + 1; `0xA971A0` writes the corners.
    Beam,
    /// A sprite particle (`0xA974A0`, `0x6C70E0`), classification 7.
    Sprite,
    /// A particle's model (`0x646090`), classification 1.
    Model,
}

impl H2Stream {
    /// The vertex shader's place among its `geometry classifications dx11`.
    fn classification(self) -> u8 {
        match self {
            Self::Beam => 8,
            Self::Sprite => 7,
            Self::Model => 1,
        }
    }

    /// A vertex input out of a [`CornerRecord`]. The dimensions of beams and
    /// sprites are zero, as the simulation has already spread the billboard.
    fn input(self, semantic: &str) -> Option<&'static str> {
        if self == Self::Model {
            return match semantic {
                "POSITION0" => Some("vec4(corner_words[at], corner_words[at+1u], corner_words[at+2u], 1.0)"),
                "TEXCOORD0" => Some("vec4(corner_words[at+3u], corner_words[at+4u], 0.0, 1.0)"),
                _ => None,
            };
        }
        let beam = self == Self::Beam;
        match semantic {
            "POSITION0" => Some("vec4(corner_words[at+3u], corner_words[at+4u], 0.0, 1.0)"),
            "NORMAL0" => Some("vec4(corner_words[at], corner_words[at+1u], corner_words[at+2u], 1.0)"),
            "TEXCOORD0" => Some("vec4(0.0, 0.0, 1.0, 1.0)"),
            "TEXCOORD1" => Some("vec4(corner_words[at+5u], corner_words[at+6u], corner_words[at+7u], corner_words[at+8u])"),
            "BINORMAL0" => Some("vec4(1.0, 0.0, 0.0, 0.0)"),
            "TANGENT0" => Some("vec4(0.0)"),
            // A beam's direction.
            "BLENDINDICES0" if beam => Some("vec4(corner_words[at+9u], corner_words[at+10u], corner_words[at+11u], 0.0)"),
            "BLENDINDICES0" => Some("vec4(1.0, 0.0, 0.0, 0.0)"),
            // A sprite's second frame, and how far it shows.
            "BINORMAL1" if beam => Some("vec4(0.0, 0.0, 1.0, 1.0)"),
            "BINORMAL1" => Some("vec4(corner_words[at+9u], corner_words[at+10u], 0.0, 0.0)"),
            "BLENDWEIGHT0" if beam => Some("vec4(0.0)"),
            "BLENDWEIGHT0" => Some("vec4(corner_words[at+11u])"),
            _ => None,
        }
    }
}

/// A material for each turn of `shader`, all of which draw the same corners.
pub(crate) fn stream_looks(build: &MaterialBuild<'_>, id: &DefinitionId, shader: &SurfaceShader, stream: H2Stream) -> Vec<(DefinitionId, EffectMaterial)> {
    let part = Dx9Part { classification: Some(stream.classification()), layout: Some(placeholder_layout().id()), ..Dx9Part::default() };
    (0..Dx9Material::turns(shader, Dx9Place::Effect, &part)).filter_map(|turn| {
        let built = guarded_result(build.tags, None, || {
            Dx9Material::for_stream(build, shader, Dx9Part { turn, ..part }).and_then(|material| H2StreamMaterial::new(material, build, stream))
        });
        match built {
            Ok(material) => {
                request_ahead(build.sink, material.as_ref());
                Some((id.clone(), EffectMaterial::Halo2Stream(material)))
            }
            Err(why) => {
                build.tags.note(format!("Halo 2 effect shader: {why}"));
                None
            }
        }
    }).collect()
}

struct H2StreamPass {
    entry: EntryName,
    inner: EntryName,
    pass: PassRef,
    register_base: Option<(usize, usize, usize)>,
    storage: u32,
}

/// A shader's own passes over the view's indexed buffer of corners.
/// The original parallel vertex stage still provides the pixel varyings.
pub struct H2StreamMaterial {
    inner: Arc<Dx9Material>,
    passes: Vec<H2StreamPass>,
    revision: u64,
}

impl H2StreamMaterial {
    fn new(inner: Arc<Dx9Material>, build: &MaterialBuild<'_>, stream: H2Stream) -> Result<Arc<Self>, String> {
        let mut passes = Vec::new();
        let mut failures = Vec::new();
        inner.passes(&mut |entry, _, pass| {
            if entry != layer_entry(Dx9Layer::Transparent)
                && !H2_STATIC.iter().any(|(layer, ..)| layer_entry(*layer) == entry)
            {
                return;
            }
            match stream_pass(entry, pass, stream) {
                Ok(pass) => passes.push(pass),
                Err(why) => failures.push(format!("{}: {why}", entry.0)),
            }
        });
        if passes.is_empty() {
            return Err(if failures.is_empty() { "the shader has no pass an effect draws".to_owned() } else { failures.join("; ") });
        }
        for why in failures {
            build.tags.note(format!("Halo 2 effect shader: {why}"));
        }
        Ok(Arc::new(Self { inner, passes, revision: next_revision() }))
    }

    fn entry(&self, entry: EntryName) -> Option<&H2StreamPass> {
        self.passes.iter().find(|pass| pass.entry == entry)
    }
}

impl MaterialPasses for H2StreamMaterial {
    fn revision(&self) -> u64 { self.revision }

    fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
        Some(self.entry(entry)?.pass.clone())
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        let inner = self.entry(entry).map_or(entry, |pass| pass.inner);
        EntryFacts { sharing: Sharing::Draw, instanced: false, ..self.inner.facts(inner) }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if let Some(pass) = self.entry(entry) {
            self.inner.bind(pass.inner, draw, out);
            if let Some(effect) = draw.effect {
                out.storage(pass.storage, &effect.storage);
            }
        }
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(pass) = self.entry(entry) else { return };
        self.inner.bind_draw(pass.inner, draw, out);
        let Some((offset, stride, count)) = pass.register_base else { return };
        let [x, y, z] = draw.view.position;
        out.patch_draw(&mut |bytes| {
            let mut write = |register: usize, row: [f32; 4]| {
                let start = offset + register * stride;
                if register < count && let Some(dst) = bytes.get_mut(start..start + 16) {
                    dst.copy_from_slice(bytemuck::bytes_of(&row));
                }
            };
            // The particle vertex bank receives the live eye and fog in
            // addition to the shader pass's own texture and constant rows.
            write(7, [-x, -y, -z, 1.0]);
            if let Some(ParticleFog::Halo2(fog)) = draw.effect.map(|effect| &effect.terms.fog) {
                let outside = draw.effect_draw.is_some_and(|draw| draw.particle.outside_planar_fog);
                for (register, row) in (12..16).zip(particle_fog_rows(fog.atmosphere, outside)) {
                    write(register, row);
                }
                write(207, [0.0, 0.0, 0.0, 1.0]);
            }
            // `0x645A00`: a model's matrix, already in its corners, and its color.
            if let Some(tint) = draw.effect_draw.and_then(|draw| draw.particle.tint) {
                for (register, row) in (204..207).zip(WORLD_ROWS) {
                    write(register, row);
                }
                write(207, tint);
            }
        });
    }

    fn live_indices(&self, _: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        Some(draw.effect_draw.map_or(0..0, |draw| draw.indices.clone()))
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.inner.images(visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for pass in &self.passes {
            visit(pass.entry, VertexKind::World, &pass.pass);
        }
    }
}

fn stream_pass(entry: EntryName, base: &PassRef, stream: H2Stream) -> Result<H2StreamPass, String> {
    let (pass, storage) = with_corners("Halo 2 effect", base, |semantic| stream.input(semantic))?;
    let register_base = pass.interface.as_deref().and_then(|interface| interface.block(BlockLifetime::Draw)).and_then(|block| {
        let bank = block.members.iter().find(|member| member.name == VERTEX_BANK)?;
        Some((bank.offset as usize, bank.stride as usize, bank.count as usize))
    });
    let asked = if entry == layer_entry(Dx9Layer::Transparent) { TRANSPARENT_ENTRY } else { entry };
    Ok(H2StreamPass { entry: asked, inner: entry, pass, register_base, storage })
}

const H2_STATIC: [(Dx9Layer, Halo2Slot, StageId); 9] = {
    use Dx9Layer as Layer;
    use Halo2Slot as Slot;
    use StageId as Id;
    [
        (Layer::Texaccum, Slot::TexAccum, Id::TexAccum),
        (Layer::LightAlbedo, Slot::TexAccum, Id::LightAlbedo),
        (Layer::Lightmap, Slot::Lightmap, Id::Lightmap),
        (Layer::ObjectLightmap, Slot::ObjectLightmap, Id::ObjectLightmap),
        (Layer::Prt, Slot::ObjectLightmap, Id::ObjectLightmap),
        (Layer::Environment, Slot::Environment, Id::Environment),
        (Layer::SelfIllumination, Slot::SelfIllumination, Id::SelfIllumination),
        (Layer::Overlay, Slot::Overlay, Id::Overlay),
        (Layer::Bloom, Slot::Resolve, Id::BloomSource),
    ]
};

/// The nontransparent layers of an effect's shader are dispatched by the game's
/// static geometry callbacks (a beam's 0x7D0FA0, a particle model's 0x6459E0);
/// the transparent turn joins the queue.
pub(crate) fn halo2_static_stages(cx: &FrameContext<'_>, batch: &EffectStage, out: &mut StageList<Halo2Game>) {
    let beams: Vec<_> = batch.draws.iter().filter_map(|draw| {
        let mesh = cx.world.mesh(cx.world.instance(draw.instance).mesh);
        let passes = &cx.world.material(mesh.desc.parts.first()?.material).passes;
        let beam = (&**passes as &dyn std::any::Any).downcast_ref::<H2StreamMaterial>()?;
        Some((draw, beam))
    }).collect();
    if beams.is_empty() {
        return;
    }
    for (layer, slot, id) in H2_STATIC {
        let entry = layer_entry(layer);
        let mut indices = Vec::new();
        let mut draws = Vec::new();
        for &(draw, beam) in &beams {
            if beam.entry(entry).is_none() {
                continue;
            }
            let Some(range) = batch.indices.get(draw.indices.start as usize..draw.indices.end as usize) else { continue };
            let start = indices.len() as u32;
            indices.extend_from_slice(range);
            let mut draw = draw.clone();
            draw.indices = start..indices.len() as u32;
            draws.push(draw);
        }
        if draws.is_empty() {
            continue;
        }
        let color = if matches!(layer, Dx9Layer::Texaccum | Dx9Layer::LightAlbedo) { TargetRef::Frame(TargetId::TexAccum) } else { TargetRef::Ldr };
        let stage = StageDesc {
            targets: TargetSet { color: vec![color], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            ..StageDesc::draw(id, DrawStage { entry, order: DrawOrder::AsListed, ..DrawStage::default() })
        };
        let lit = matches!(layer, Dx9Layer::Lightmap | Dx9Layer::ObjectLightmap | Dx9Layer::Prt);
        let stage = if lit { crate::render::screen_postprocess_halo2::with_depth_digits(stage) } else { stage };
        let phase = EffectStage::new(draws, indices, batch.storage.clone(), batch.terms.clone());
        out.push(slot, stage_with_effects(stage, Arc::new(phase)));
    }
}

pub fn sort_layer_of(layer: GlobalSortLayer) -> SortLayer {
    match layer {
        GlobalSortLayer::PrePass => SortLayer::PRE,
        GlobalSortLayer::Invalid | GlobalSortLayer::Normal => SortLayer::NORMAL,
        GlobalSortLayer::PostPass => SortLayer::POST,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::engine_constants::ConstantFamily;
    use blam_shade::interface::{Attribute, ValueType, WgpuInterface};
    use blam_shade::stage::{ShaderStage, StageSource};
    use crate::render_methods::render_method_submit::{ObjectRows, Pass, PassRows};

    /// 0x7D0FA0 queues a beam without a test of its reach: a view that sees only
    /// its far end, or whose cone the marker is outside of, draws it too.
    #[test]
    fn no_bounds_are_asked_of_a_halo2_beam() {
        use blam_sim::effects::effect_world::{CarriedNow, PartKey, PartLocation};
        use blam_sim::effects::strips::load::H2BeamDefinition;
        use blam_sim::objects::object_functions::names::{FunctionValue, FunctionsAt};
        use blam_sim::structures::structure_bsp_constants::ClusterReference;
        use blam_tags::math::{matrix_math::translation, real_math::BoundingSphere};

        let definition = Arc::new(TrailDefinition::Halo2Beam(H2BeamDefinition::for_test()));
        let location = PartLocation::Cluster(ClusterReference { bsp: 0, cluster: 4 });
        let part = classic_trail_part(&RunningPart {
            key: PartKey { run: 0, slot: 0 },
            definition: &definition,
            now: CarriedNow {
                object: None, frame: translation([2.0, 3.0, 4.0]), functions: FunctionsAt::EMPTY, change_color: None,
                scales: [FunctionValue::ON; 2], time: 0.0, age: 0.0, made_by_effect: true,
            },
            location,
            bounds: BoundingSphere { center: [2.0, 3.0, 4.0], radius: 4.0 },
            through_walls: false,
        }).expect("a beam is this feed's");
        assert!(part.bounds.is_none());
        assert_eq!((part.center, part.location), ([2.0, 3.0, 4.0], location));
    }

    /// Two markers' lines are two draws, each sorted from its newest point.
    #[test]
    fn a_halo2_contrail_sorts_line_by_line_from_its_newest_point() {
        let quad = |from: f32, to: f32| TrailQuad {
            corners: [[from, 0.0, 3.0, 0.0, 0.0], [to, 0.0, 3.0, 0.0, 0.0], [from, 0.0, 1.0, 0.0, 1.0], [to, 0.0, 1.0, 0.0, 1.0]],
            colors: [[1.0; 4]; 4],
            image: [0; 2],
        };
        let quads = [quad(0.0, 1.0), quad(1.0, 5.0), quad(9.0, 11.0)];
        let lines: Vec<_> = TrailQuad::lines(&quads).map(|line| (line.len(), newest_point(line))).collect();
        assert_eq!(lines, [(2, [0.0, 0.0, 2.0]), (1, [9.0, 0.0, 2.0])]);
    }

    #[test]
    fn the_live_quad_supplies_position_uv_tint_and_axis() {
        let tint = [0.25, 0.5, 0.75, 0.125];
        let quad = TrailQuad {
            corners: [[3.0, 1.0, 0.0, 0.0, 0.0], [3.0, 2.0, 0.0, 0.0, 1.0], [8.0, 1.0, 0.0, 1.0, 0.0], [8.0, 2.0, 0.0, 1.0, 1.0]],
            colors: [tint; 4],
            image: [0; 2],
        };
        let corners = classic_corners(&quad, true);
        assert_eq!(corners[3].position, [8.0, 2.0, 0.0]);
        assert_eq!(corners[3].uv, [1.0, 1.0]);
        assert_eq!(corners[3].color, tint);
        assert_eq!([corners[3].black_point, corners[3].fade, corners[3].palette], [1.0, 0.0, 0.0]);
    }

    #[test]
    fn the_beam_keeps_the_pixel_stage_while_replacing_vertex_attributes() {
        let vertex = ShaderStage::new("test beam", StageSource::Glsl {
            source: Arc::from("#version 450 core\nlayout(location = 1) in vec4 a_NORMAL0;\nvoid main() {\n    gl_Position = a_NORMAL0;\n}\n"),
            fragment: false,
        }, "main");
        let fragment = ShaderStage::wgsl("test pixel", "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }", "main");
        let interface = WgpuInterface {
            attributes: vec![Attribute { semantic: "NORMAL0".to_owned(), location: 1, ty: ValueType::Vec4 }],
            ..WgpuInterface::default()
        };
        let base = Arc::new(Pass {
            vertex, fragment: Some(fragment.clone()), layout: placeholder_layout().id(), interface: Some(Arc::new(interface)),
            state: PassState::opaque(), rows: PassRows { family: ConstantFamily::Dx9, object: ObjectRows::None },
        });
        let beam = stream_pass(layer_entry(Dx9Layer::Transparent), &base, H2Stream::Beam).expect("a declared particle input");
        assert_eq!(beam.entry, TRANSPARENT_ENTRY);
        assert!(Arc::ptr_eq(beam.pass.fragment.as_ref().expect("pixel stage"), &fragment));
        let interface = beam.pass.interface.as_ref().expect("linked interface");
        assert!(interface.attributes.is_empty());
        assert_eq!(interface.buffers[0].binding, beam.storage);
        let vertex = beam.pass.vertex.source().text();
        assert!(vertex.contains("uint(gl_VertexIndex) * 12u"));
        assert!(vertex.contains("a_NORMAL0 = vec4((vec4(corner_words[at]"));
    }

    /// With `BLAM_TEST_H3EK`: the leaves' shader builds over a buffer of corners
    /// and takes the system's light.
    #[test]
    fn kit_leaves_draw_through_the_kits_alpha_test() {
        use blam_sim::effects::leaves_halo3::LeavesDefinition;
        let Some(bench) = crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench::of(GameId::Halo3) else { return };
        let path = r"levels\shared\widgets\deadlock_leaf";
        let leaves = bench.tags.runtime::<LeavesDefinition>((b"lswd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let shader = leaves.looks.iter().flatten().next().expect("a leaf with an image");
        let material = bench.with(|build| leaf_material(build, GameId::Halo3, shader)).unwrap_or_else(|why| panic!("{why}"));
        let pass = material.pass(LEAVES, VertexKind::World).expect("the leaves' pass");
        assert!(pass.interface.as_deref().expect("an interface").attributes.is_empty());
        assert!(pass.state.depth_write);
        assert_eq!(material.row_names(), ["lighting"]);
    }

    /// The fields stand where `unpack_beam_profile_state` and
    /// `unpack_contrail_profile` take them from.
    #[test]
    fn the_profiles_pack_as_the_shaders_unpack_them() {
        let profile = StripProfile {
            place: [1.0, 2.0, 3.0], along: 0.5, length: 2.0, offset: [0.5, -2.0], size: 1.0, rotation: 1.0,
            color: [1.0, 0.0, 0.0, 1.0], intensity: 0.5, palette: 0.0, black_point: 0.0, initial_alpha: 1.0, initial_color: [1.0, 0.5, 0.0],
        };
        let beam = pack_beam(&profile);
        assert_eq!(beam[..4], [1.0f32, 2.0, 3.0, 0.5].map(f32::to_bits));
        assert_eq!(beam[4..9], [0xFFFF, 0, 0x3C00 | 0x3800 << 16, 0x3800 | 0xC000 << 16, 0xFFFF_0000]);
        let contrail = pack_contrail(&profile);
        assert_eq!(contrail[..4], beam[..4]);
        assert_eq!(contrail[5], 0x3C00 << 16, "the initial alpha");
        assert_eq!(contrail[8..14], [beam[6], beam[7], beam[4], beam[5], 0x4000, beam[8]]);
        assert_eq!(contrail[14], 0x00FF_7F00, "a color of up to 1 has no exponent");
        assert_eq!(pack_initial_color([2.0, 0.0, 0.0]), 0xFFFF_0000, "2 is a red of 1 and an exponent of 1");
    }
}
