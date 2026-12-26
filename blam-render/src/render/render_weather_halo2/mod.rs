//! Halo 2 weather: palette entries in visibility order, each with its plates
//! before the particles. Weather lives in the view.
//!
//! Particles of every kind are drawn with global vertex shader 22,
//! `weather_particle` (`rasterizer_draw_weather_particles`, `0x6AACA0`). The game
//! writes four vertices for each on the CPU; here a record for each becomes the
//! same four in front of that shader ([`PARTICLE_FEED`]).

mod plates;

use std::sync::{Arc, LazyLock};

use blam_shade::dxbc::{Library, Role};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::ShaderSources;
use blam_shade::translate::blob_vertex_halo2::BlobFeed;
use blam_sim::effects::surroundings::WindUse;
use blam_sim::render::render_weather_halo2::{
    PlateCamera, PlateFrame, PlateLive, TagWind, WeatherBackgroundPlate, WeatherCamera, WeatherLive,
    WeatherParticleSystem, WeatherQuad, WeatherSystem, halo2_weather_system_load, weather_cluster_weights, weather_fade,
};
use blam_sim::render::render_view::view_frame_of;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::sky_atm::weather_shelter::WeatherShelter;
use blam_sim::structures::structure_cluster_palettes::{cluster_palettes, weather_polyhedra_near};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;

use crate::effects::weather::WeatherDraw;
use crate::effects::weather_particle_systems_halo1::weather_cluster;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_quad_batches::{QuadList, QuadRecord, quad_indices};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, DrawStage, PassFilter, Select, StageDesc, StageView, TargetRef};
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess_halo2::{BlobQuad, BlobRecipe, BlobVertex, H2BlobMaterial, into_picture, kit_vertex, screen_state, view_planes};
use crate::render::views::game_views::{Halo2Game, Halo2View, Halo2ViewState};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, StorageData};

const WEATHER: EntryName = EntryName("h2 weather");
const EMPTY_RECORD: [u8; size_of::<QuadRecord>()] = [0; size_of::<QuadRecord>()];
static EMPTY_WEATHER: LazyLock<StorageData> = LazyLock::new(|| StorageData::new(Arc::from(EMPTY_RECORD.as_slice())));

#[derive(Default)]
pub struct Halo2WeatherState {
    wind: Vec<Option<TagWind>>,
    plates: Vec<Option<PlateLive>>,
    particles: Vec<Option<WeatherLive>>,
}

#[derive(Default)]
pub struct Halo2WeatherFrame {
    /// Pairs with `H2WeatherView::feeds`, which keeps palette traversal order.
    draws: Vec<WeatherPart>,
    plates: Vec<Option<PlateFrame>>,
    particles: Vec<Option<StorageData>>,
}

impl Halo2WeatherFrame {
    fn plate(&self, id: usize) -> Option<&PlateFrame> {
        self.plates.get(id)?.as_ref()
    }
}

#[derive(Clone, Copy)]
enum WeatherPart {
    Plate(usize),
    Particles(usize),
}

struct Plate {
    definition: WeatherBackgroundPlate,
    quad: BlobQuad,
}

struct Particles {
    definition: WeatherParticleSystem,
    slot: u32,
}

struct Palette {
    fade_radius: f32,
    plate_ids: std::ops::Range<usize>,
    particle_ids: std::ops::Range<usize>,
}

pub struct Halo2Weather {
    level: Level,
    clusters: Vec<(BspIndex, Vec<Option<usize>>)>,
    palette: Vec<Option<Palette>>,
    plates: Vec<Plate>,
    particles: Vec<Particles>,
    shelter: WeatherShelter,
}

impl Halo2Weather {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(loaded) = cx.level else { return Ok(None) };
        let level = &loaded.level;
        let palette_rows = &level.scenario.cluster_palettes.weather;
        if palette_rows.is_empty() {
            return Ok(None);
        }
        let Some(library) = H2BlobMaterial::library(cx) else { return Ok(None) };
        let clusters: Vec<_> = level.bsps.iter().map(|bsp| {
            let rows = cluster_palettes(&level.scenario, bsp.index, &bsp.structure.parts.palettes);
            (bsp.index, rows.clusters.into_iter().map(|row| row.source.and(row.weather).map(|entry| entry as usize)).collect::<Vec<_>>())
        }).collect();
        let sources = TagShaderFiles::new(cx.tags);
        let mut plates = Vec::new();
        let mut particles = Vec::new();
        let mut palette = Vec::new();
        for (i, row) in palette_rows.iter().enumerate() {
            let used = clusters.iter().any(|(_, rows)| rows.contains(&Some(i)));
            let system = row.particle_system.as_ref().filter(|_| used).and_then(|tag| cx.tags.noted(halo2_weather_system_load(cx.tags, tag)));
            let Some(WeatherSystem { systems, background_plates, fade_radius, .. }) = system else { palette.push(None); continue };
            let first_plate = plates.len();
            for definition in background_plates {
                match plates::material(cx, &library, &*sources, &definition, plates.len())? {
                    Ok(material) => plates.push(Plate { definition, quad: BlobQuad::new(sink, Layer::Weather, vec![material]) }),
                    Err(why) => cx.note(why),
                }
            }
            let first_particles = particles.len();
            for definition in systems.into_iter().filter(|system| system.max_particles > 0) {
                match particle_slot(cx, sink, &library, &*sources, &definition, particles.len())? {
                    Ok(slot) => particles.push(Particles { definition, slot }),
                    Err(why) => cx.note(why),
                }
            }
            palette.push(Some(Palette { fade_radius, plate_ids: first_plate..plates.len(), particle_ids: first_particles..particles.len() }));
        }
        if plates.is_empty() && particles.is_empty() {
            return Ok(None);
        }
        let mut bounds = Aabb::EMPTY;
        for bsp in &level.bsps {
            let [min, max] = bsp.structure.world_bounds;
            for axis in 0..3 {
                bounds.min[axis] = bounds.min[axis].min(min[axis]);
                bounds.max[axis] = bounds.max[axis].max(max[axis]);
            }
        }
        let shelter = WeatherShelter::build(&level.collision, bounds, 512);
        Ok(Some(Self { level: level.clone(), clusters, palette, plates, particles, shelter }))
    }

    fn stage(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>, part: WeatherPart, count: u32) {
        let view = &cx.input.view;
        let stage = match part {
            WeatherPart::Plate(id) => self.plates[id].quad.stage(
                StageId::WeatherPlates, plates::ENTRY, view, crate::render::screen_postprocess_halo2::into_color(TargetRef::Ldr),
                &[TargetRef::Frame(TargetId::DepthAsColor)],
            ),
            WeatherPart::Particles(id) => {
                let slot = self.particles[id].slot;
                let visible = VisibleSet::new(vec![(slot, 1.0)], Vec::new());
                let overrides = DrawOverrides { indices: vec![(slot, 0, 0..count * 6)], ..DrawOverrides::default() };
                let draw = DrawStage {
                    select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
                    entry: WEATHER,
                    overrides: Some(Arc::new(overrides)),
                    ..DrawStage::default()
                };
                StageDesc {
                    targets: into_picture(),
                    depth_read_only: true,
                    view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
                    ..StageDesc::draw(StageId::Weather, draw)
                }
            }
        };
        out.push(Halo2Slot::Weather, stage);
    }
}

impl LayerOutput for Halo2Weather {
    fn rebase(&mut self, at: SceneBase) {
        for plate in &mut self.plates {
            plate.quad.rebase(at);
        }
        for particles in &mut self.particles {
            particles.slot += at.instance;
        }
    }
}

impl FrameFeature<Halo2Game> for Halo2Weather {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo2ViewState, out: &mut Halo2View) {
        let Some(visible) = cx.visible else { return };
        // The camera's last cluster when it left the map (0x801A80, 0x80E650).
        let Some(at) = weather_cluster(cx.visible) else { return };
        let weather_of = |cluster: blam_sim::structures::structure_bsp_constants::ClusterReference| {
            self.clusters.iter().find(|(bsp, _)| *bsp == cluster.bsp)?.1.get(usize::from(cluster.cluster)).copied().flatten()
        };
        let camera = WeatherCamera::of(&cx.input.view);
        let plate_camera = PlateCamera::of(&camera, view_planes(&cx.input.view)[1]);
        let weights = weather_cluster_weights(&self.level.portals, at, camera.position, &visible.clusters, &weather_of);
        let state = &mut state.light.weather.halo2;
        state.wind.resize_with(self.palette.len(), || None);
        state.plates.resize_with(self.plates.len(), || None);
        state.particles.resize_with(self.particles.len(), || None);
        let frame = &mut out.weather.halo2;
        frame.plates.resize_with(self.plates.len(), || None);
        frame.particles.resize_with(self.particles.len(), || None);
        let all = self.level.bsp(at.bsp).map_or(&[][..], |bsp| &bsp.structure.parts.palettes.weather_polyhedra);
        out.weather.wind = self.level.wind.at(Some(at), camera.position, cx.time, WindUse::default());
        for (palette_id, distance) in weights {
            let Some(palette) = self.palette.get(palette_id).and_then(Option::as_ref) else { continue };
            let weight = weather_fade(distance, palette.fade_radius);
            if weight <= 0.0 {
                continue;
            }
            let model = palette.plate_ids.clone().next().map(|id| &self.plates[id].definition.wind.model)
                .or_else(|| palette.particle_ids.clone().next().map(|id| &self.particles[id].definition.wind.model));
            let Some(model) = model else { continue };
            let seed = 0x5717_0000 ^ palette_id as u32;
            let tag_wind = state.wind[palette_id].get_or_insert_with(|| TagWind::new(model, seed)).at(cx.time);
            let cluster = visible.clusters.iter().copied().find(|&cluster| weather_of(cluster) == Some(palette_id));
            let level_wind = self.level.wind.at(cluster, camera.position, cx.time, WindUse::default());
            let wind = std::array::from_fn(|axis| tag_wind[axis] + level_wind[axis]);
            for id in palette.plate_ids.clone() {
                let definition = &self.plates[id].definition;
                let live = state.plates[id].get_or_insert_with(|| PlateLive::new(definition, 0x91A7_E000 ^ id as u32));
                frame.plates[id] = Some(live.frame(definition, &plate_camera, cx.time, wind));
                frame.draws.push(WeatherPart::Plate(id));
                out.weather.feeds.push(WeatherDraw::System { set: id as u32, weight });
            }
            for id in palette.particle_ids.clone() {
                let definition = &self.particles[id].definition;
                let side = definition.view_box.into_iter().fold(0.0f32, f32::max);
                let dry: Vec<_> = weather_polyhedra_near(all, GameId::Halo2, camera.position, side).into_iter().map(|id| &all[id as usize]).collect();
                let live = state.particles[id].get_or_insert_with(|| WeatherLive::new(definition, &camera, 0x11FE_0000 ^ ((palette_id as u32) << 8) ^ definition.max_particles));
                live.advance_with_shelter(definition, cx.time, &camera, wind, &dry, &self.shelter);
                let records: Vec<_> = live.quads(definition, &camera, distance, palette.fade_radius).map(quad_record).collect();
                if records.is_empty() {
                    continue;
                }
                frame.particles[id] = Some(StorageData::new(Arc::from(bytemuck::cast_slice::<QuadRecord, u8>(&records))));
                let mut list = QuadList::default();
                list.records = records;
                frame.draws.push(WeatherPart::Particles(id));
                out.weather.feeds.push(WeatherDraw::Quads { feed: Arc::new(list) });
            }
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        let Some(view) = cx.game.halo2() else { return };
        for (&part, feed) in view.weather.halo2.draws.iter().zip(&view.weather.feeds) {
            let count = match feed {
                WeatherDraw::Quads { feed } => feed.records.len() as u32,
                WeatherDraw::System { .. } => 1,
                WeatherDraw::Rain { .. } => continue,
            };
            self.stage(cx, out, part, count);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        for palette in self.palette.iter().flatten() {
            for id in palette.plate_ids.clone() {
                self.stage(cx, out, WeatherPart::Plate(id), 1);
            }
            for id in palette.particle_ids.clone() {
                self.stage(cx, out, WeatherPart::Particles(id), 1);
            }
        }
    }
}

fn particle_slot(cx: &LoadCx<'_>, sink: &mut SceneSink, library: &Library, sources: &dyn ShaderSources, system: &WeatherParticleSystem, id: usize) -> Result<Result<u32, String>, LoadError> {
    let role = if system.kind.streaks() { Role::VertexColor } else { Role::WeatherTinted };
    if !system.kind.streaks() && system.sprites.is_none() {
        return Ok(Err("Halo 2 weather: a sprite system has no sprites bitmap".to_owned()));
    }
    let vertex = match kit_vertex(sources, "weather_particle", &PARTICLE_FEED) {
        Ok(vertex) => vertex,
        Err(why) => return Ok(Err(format!("Halo 2 weather: {why}"))),
    };
    let image = cx.materials()?.textures.bitmap(cx.tags, system.sprites.as_ref(), DefaultImage::White, TextureKind::D2, SamplerState::wrap());
    let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    let material = H2BlobMaterial::with_storage(library, role, BlobRecipe {
        entry: WEATHER,
        vertex: BlobVertex::Kit { shader: &vertex, layout: placeholder_layout().id() },
        state: screen_state(crate::rasterizer::rasterizer_states::BlendKey::new(Some(wgpu::BlendState {
            color: over,
            alpha: over,
        })), wgpu::CompareFunction::GreaterEqual),
        blend_constant: None,
        texture: &|_| image.clone(),
        constants: &[],
        values: Arc::new(|draw, rows| {
            let camera = view_frame_of(draw.view);
            let vector = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
            rows.view(draw.view);
            rows.vertex(0, &[vector(camera.right), vector(camera.up), vector(camera.forward)]);
        }),
    }, Arc::new(move |draw| {
        draw.frame.game.halo2().and_then(|view| view.weather.halo2.particles.get(id)?.clone()).unwrap_or_else(|| EMPTY_WEATHER.clone())
    }));
    let material = match material { Ok(material) => material, Err(why) => return Ok(Err(why)) };
    let material = sink.material(MaterialEntry { passes: material, origin: None, wants_scope_camera: false });
    let indices: Vec<_> = quad_indices(0..system.max_particles).collect();
    let part = MeshPart::new(0, indices.len() as u32, material);
    let mesh = sink.mesh(MeshDesc::new(placeholder_layout(), vec![0u8; 16], indices, vec![part], Aabb::default()));
    Ok(Ok(sink.instance(Instance {
        mesh,
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: Default::default(),
        cluster: None,
        tags: DrawableTags::SCREEN,
        pick: PickId::NONE,
        object: None,
        parts: PartChoice::All,
        layer: Layer::Weather,
    })))
}

fn quad_record(quad: WeatherQuad) -> QuadRecord {
    let white = |alpha| [1.0, 1.0, 1.0, alpha];
    let (center, half, alpha, axis, kind) = match quad {
        WeatherQuad::Sprite { center, half, alpha } => (center, [half; 2], [alpha; 2], [0.0; 3], QuadRecord::FACING),
        WeatherQuad::Streak { head, tail, half, alpha } => {
            let center = std::array::from_fn(|k| (head[k] + tail[k]) * 0.5);
            let axis = std::array::from_fn(|k| head[k] - tail[k]);
            let length = blam_tags::math::real_math::length(axis);
            (center, [half, length * 0.5], [alpha[1], alpha[0]], axis, QuadRecord::STREAK | QuadRecord::TWO_ENDS)
        }
    };
    QuadRecord {
        center, half, axis, kind, rotation: 0.0, registration: [0.0; 2], uv: [0.0, 0.0, 1.0, 1.0],
        color: white(alpha[0]), tint: white(alpha[1]),
    }
}

/// The four vertices of a [`QuadRecord`], which is six rows of the buffer. A
/// sprite stands across the view, a streak along its own axis.
const PARTICLE_FEED: BlobFeed<'static> = BlobFeed {
    attributes: &[],
    rows: 3,
    buffer: true,
    functions: "\
vec3 unit_or_zero(vec3 v) {
    return v / max(length(v), 0.0001);
}
",
    code: "\
    int quad = int(gl_VertexIndex) / 4 * 6;
    vec2 corner = vec2(float(int(gl_VertexIndex) & 1), float((int(gl_VertexIndex) >> 1) & 1));
    uvec4 shape = feed_buffer[quad + 5];
    vec4 size = uintBitsToFloat(feed_buffer[quad + 1]);
    vec4 edges = uintBitsToFloat(feed_buffer[quad + 2]);
    vec3 across = feed_rows[0].xyz;
    vec3 up = feed_rows[1].xyz;
    if ((shape.w & 15u) == 4u) {
        up = unit_or_zero(uintBitsToFloat(shape.xyz));
        across = unit_or_zero(cross(up, feed_rows[2].xyz));
    }
    vec2 offset = (corner * 2.0 - 1.0) * size.xy;
    vec3 place = uintBitsToFloat(feed_buffer[quad].xyz) + across * offset.x + up * offset.y;
    bool far_end = (shape.w & 256u) != 0u && corner.y > 0.0;
    vec4 tint = uintBitsToFloat(feed_buffer[quad + (far_end ? 4 : 3)]);
",
    inputs: &[
        ("POSITION0", "vec4(place, 1.0)"),
        ("TEXCOORD0", "vec4(mix(edges.xw, edges.zy, corner), 0.0, 1.0)"),
        ("COLOR0", "tint"),
    ],
    registers: &[],
};

// The numbers that `PARTICLE_FEED` spells out.
const _: () = assert!(QuadRecord::STREAK == 4 && QuadRecord::TWO_ENDS == 256 && size_of::<QuadRecord>() == 96);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_streak_keeps_its_endpoints_and_alphas_in_one_quad() {
        let record = quad_record(WeatherQuad::Streak { head: [1.0, 2.0, 4.0], tail: [1.0, 2.0, 0.0], half: 0.25, alpha: [1.0, 0.25] });
        assert_eq!(record.center, [1.0, 2.0, 2.0]);
        assert_eq!(record.half, [0.25, 2.0]);
        assert_eq!(record.axis, [0.0, 0.0, 4.0]);
        assert_eq!((record.tint[3], record.color[3]), (1.0, 0.25));
    }

    /// The kit's vertex shader stands behind our corners and hands the sprite's
    /// place on in TEXCOORD3, where the tinted pixel shader reads it.
    #[test]
    fn the_kits_particle_shader_takes_our_corners() {
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;

        let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let sources = TagShaderFiles::new(&kit.tags());
        let shader = kit_vertex(&*sources, "weather_particle", &PARTICLE_FEED).unwrap_or_else(|why| panic!("{why}"));
        for rows in [0, 3] {
            let stage = shader.stage(rows);
            let text = stage.source().text();
            naga_check(text, Stage::Vertex).unwrap_or_else(|why| panic!("{why}\n{text}"));
            assert!(text.contains("layout(location = 6) out vec4 v_TEXCOORD3;"), "{text}");
        }
        let mut registers = shader.registers().to_vec();
        registers.sort_unstable();
        assert_eq!(registers, [0, 1, 2, 3, 10], "the view's rows and the depth's");
    }
}
