//! Contrail, beam and leaf geometry from the shared simulation worlds.

use std::sync::Arc;
use std::{fmt::Write as _, ops::Range};

use blam_shade::interface::{BlockLifetime, StorageBinding, TextureKind, STORAGE_GROUP};
use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::stage::{ShaderStage, StageSource};
use blam_sim::effects::contrails_common::ContrailBlend;
use blam_sim::effects::leaves_halo3::LeavesDefinition;
use blam_sim::effects::particles::shader::{ParticleDraw, SpriteShader};
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::effects::strips::load::StripKind;
use blam_sim::effects::trail_world::{TrailDefinition, TrailQuad};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::render_objects_static_lighting::{DEFAULT_PROBE, lighting_constants};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_tags::render_method::GlobalSortLayer;
use blam_tags::math::real_math::{clamped_unit, minus};

use super::trail_material::{TrailSource, corner, draw_corners, particle_corner};
use crate::cache::texture_table::TextureTable;
use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectFeed, EffectMaterial, EffectRecords, EffectStage, EffectView, FeedPart, ParticleFog, stage_with_effects};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, StageList};
use crate::render::render_quad_batches::{QuadLook, QuadSource};
use crate::render::render_stages::{DrawOrder, DrawStage, StageDesc, TargetRef, TargetSet};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::views::game_views::Halo2Game;
use crate::render_methods::dx9_material::{Dx9Material, Dx9Part, Dx9Place, layer_entry};
use crate::render_methods::material_build::{MaterialBuild, request_ahead};
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialTexture, Pass, PassRef, Sharing, SortLayer, VertexKind, next_revision};

/// The strip's tag elements run and keep their own clock in TrailWorld.
pub(crate) struct StripFeed;

impl EffectFeed for StripFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let trails = &view.sim.effects.trails;
        let default_light = view.terms.studio_lighting.unwrap_or_else(|| lighting_constants(&DEFAULT_PROBE));
        let mut corners = Vec::new();
        for run in trails.parts() {
            let TrailDefinition::Strip(strip) = &**run.definition else { continue };
            let source = match &strip.kind {
                StripKind::Beam(_) => TrailSource::PointToPoint,
                StripKind::Contrail(_) => TrailSource::Trail,
            };
            let part = FeedPart {
                key: run.key,
                location: run.pvs_location(),
                object: run.now.object,
                look: DefinitionId::of(&strip.look.shader),
                element: source.element(),
                // H3 0x1406E3970 and ODST 0x140773170: contrails are queued
                // without a sphere; a segment may be in view while its head isn't.
                bounds: (source == TrailSource::PointToPoint).then_some(run.bounds),
                layer: sort_layer_of(strip.look.shader.sort_layer),
                center: [run.now.frame[9], run.now.frame[10], run.now.frame[11]],
                offset: 0.0,
                bias: strip.look.sort,
            };
            if !seen(&part) {
                continue;
            }
            // Reach: a contrail tinted from the lightmap takes the light of its
            // effect's lightprobe (Sapien 0x14092FFA3 and 0x140931390, through
            // `effect_lightprobe_get_lightmap_tint_rgbe` 0x14092B0B0); a beam
            // reads none (`blam_sim::effects::effect_lightprobe`).
            let probe = match &strip.kind {
                StripKind::Contrail(contrail) if contrail.tint_from_lightmap => view.sim.effects.effect_light(view.objects, run.key, part.center),
                StripKind::Contrail(_) | StripKind::Beam(_) => None,
            };
            let lighting = match &probe {
                Some(light) => &light.lighting,
                None => run
                    .now
                    .object
                    .filter(|object| object.at() < view.objects.len())
                    .and_then(|object| match &view.objects.row(object).light {
                        ObjectLight::Halo3(light) => Some(&light.constants),
                        ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => None,
                    })
                    .unwrap_or(&default_light),
            };
            let draw = ParticleDraw { view: view.view, lighting, exposure: view.terms.exposure, fade: 1.0 };
            corners.clear();
            trails.vertices(part.key, &draw, &mut corners);
            draw_corners(&part, view, out, corners.iter().copied().map(particle_corner));
        }
    }
}

pub(crate) fn strip_looks(definition: &Arc<TrailDefinition>) -> impl Iterator<Item = (TrailSource, Arc<SpriteShader>)> + '_ {
    TrailDefinition::elements(definition).filter_map(|definition| {
        let TrailDefinition::Strip(strip) = &**definition else { return None };
        let source = match &strip.kind {
            StripKind::Beam(_) => TrailSource::PointToPoint,
            StripKind::Contrail(_) => TrailSource::Trail,
        };
        Some((source, strip.look.shader.clone()))
    })
}

pub(crate) struct LeavesFeed;

impl EffectFeed for LeavesFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let leaves = &view.sim.effects.leaves;
        let mut corners = Vec::new();
        for run in leaves.parts() {
            for (image, shader) in run.definition.looks.iter().enumerate() {
                let Some(shader) = shader else { continue };
                let part = FeedPart {
                    key: run.key,
                    location: run.pvs_location(),
                    object: run.now.object,
                    look: DefinitionId::of(shader),
                    element: TrailSource::Trail.element(),
                    bounds: Some(run.bounds),
                    layer: SortLayer::NORMAL,
                    center: run.bounds.center,
                    offset: 0.0,
                    bias: SortBias::default(),
                };
                if seen(&part) {
                    corners.clear();
                    leaves.vertices(run.key, image, &mut corners);
                    draw_corners(&part, view, out, corners.iter().copied().map(particle_corner));
                }
            }
        }
    }
}

pub(crate) fn leaves_looks(definition: &LeavesDefinition) -> impl Iterator<Item = (TrailSource, Arc<SpriteShader>)> + '_ {
    definition.looks.iter().flatten().map(|shader| (TrailSource::Trail, shader.clone()))
}

/// Halo CE and Halo 2 ribbons sample the selected image for the whole ribbon.
pub(crate) struct ClassicTrailFeed;

impl EffectFeed for ClassicTrailFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let trails = &view.sim.effects.trails;
        let mut quads = Vec::new();
        for run in trails.parts() {
            let (bounds, center, bias) = match &**run.definition {
                TrailDefinition::Classic(trail) => (None, run.bounds.center, trail.sort),
                // 0x7D0FA0 queues the depth of the beam's marker, with no offset.
                TrailDefinition::Halo2Beam(_) => (Some(run.bounds), [run.now.frame[9], run.now.frame[10], run.now.frame[11]], SortBias::default()),
                TrailDefinition::Strip(_) => continue,
            };
            let mut part = FeedPart {
                key: run.key,
                location: run.pvs_location(),
                object: run.now.object,
                look: DefinitionId::of(run.definition),
                element: 0,
                bounds,
                layer: SortLayer::NORMAL,
                center,
                offset: 0.0,
                bias,
            };
            if !seen(&part) {
                continue;
            }
            quads.clear();
            trails.quads(run.key, view.view, &mut quads);
            let Some(first) = quads.first() else { continue };
            part.element = first.image[0];
            let beam = matches!(&**run.definition, TrailDefinition::Halo2Beam(_));
            draw_corners(&part, view, out, quads.iter().flat_map(|quad| classic_corners(quad, beam)));
        }
    }
}

pub(crate) fn classic_trail_looks(build: &MaterialBuild<'_>, definition: &Arc<TrailDefinition>) -> Vec<(DefinitionId, EffectMaterial)> {
    let trail = match &**definition {
        TrailDefinition::Classic(trail) => trail,
        TrailDefinition::Halo2Beam(beam) => {
            let id = DefinitionId::of(definition);
            let part = Dx9Part { classification: Some(8), layout: Some(placeholder_layout().id()), ..Dx9Part::default() };
            return (0..Dx9Material::turns(&beam.shader, Dx9Place::Effect, &part)).filter_map(|turn| {
                let built = Dx9Material::for_stream(build, &beam.shader, Dx9Part { turn, ..part })
                    .and_then(|material| H2BeamMaterial::new(material, build));
                match built {
                    Ok(material) => {
                        request_ahead(build.sink, material.as_ref());
                        Some((id.clone(), EffectMaterial::Halo2Beam(material)))
                    }
                    Err(why) => {
                        build.tags.note(format!("Halo 2 beam shader: {why}"));
                        None
                    }
                }
            }).collect();
        }
        TrailDefinition::Strip(_) => return Vec::new(),
    };
    let Some(bitmap) = &trail.bitmap else { return Vec::new() };
    let Ok(key) = build.tags.key(bitmap) else { return Vec::new() };
    let image_count = trail.sequences.iter().map(|&[start, count]| start.saturating_add(count)).max().unwrap_or(1);
    let look = match trail.blend {
        ContrailBlend::Halo1 { blend, nonlinear_tint } => QuadLook::Halo1 { blend, nonlinear_tint, second: None, fades: trail.fade_mode, writes_depth: false },
        ContrailBlend::Halo2 { blend, .. } => QuadLook::Widget(blend),
    };
    let id = DefinitionId::of(definition);
    let bitmap = BitmapUse::Tag(key);
    let sampler = SamplerState::wrap();
    (0..image_count.min(usize::from(u16::MAX) + 1) as u32).map(|image| {
        let image = build.textures.get(build.tags, &bitmap, image, TextureKind::D2, sampler)
            .unwrap_or_else(|| TextureTable::constant(TextureKind::D2, [0; 4], sampler));
        (id.clone(), EffectMaterial::Quads(Arc::new(QuadSource { look, image, second: None })))
    }).collect()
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

struct BeamPass {
    entry: EntryName,
    inner: EntryName,
    pass: PassRef,
    register_base: Option<(usize, usize, usize)>,
    storage: u32,
}

/// The beam uses the translated shader and the view's indexed quad buffer.
/// The original parallel vertex stage still provides the pixel varyings.
pub struct H2BeamMaterial {
    inner: Arc<Dx9Material>,
    passes: Vec<BeamPass>,
    revision: u64,
}

impl H2BeamMaterial {
    fn new(inner: Arc<Dx9Material>, build: &MaterialBuild<'_>) -> Result<Arc<Self>, String> {
        let mut passes = Vec::new();
        let mut failures = Vec::new();
        inner.passes(&mut |entry, _, pass| {
            if entry != layer_entry(Dx9Layer::Transparent)
                && !H2_BEAM_STATIC.iter().any(|(layer, ..)| layer_entry(*layer) == entry)
            {
                return;
            }
            match beam_pass(entry, pass) {
                Ok(pass) => passes.push(pass),
                Err(why) => failures.push(format!("{}: {why}", entry.0)),
            }
        });
        if passes.is_empty() {
            return Err(if failures.is_empty() { "the shader has no drawable beam passes".to_owned() } else { failures.join("; ") });
        }
        for why in failures {
            build.tags.note(format!("Halo 2 beam shader: {why}"));
        }
        Ok(Arc::new(Self { inner, passes, revision: next_revision() }))
    }

    fn entry(&self, entry: EntryName) -> Option<&BeamPass> {
        self.passes.iter().find(|pass| pass.entry == entry)
    }
}

impl MaterialPasses for H2BeamMaterial {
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
                for (register, row) in (12..16).zip(*fog) {
                    write(register, row);
                }
                write(207, [0.0, 0.0, 0.0, 1.0]);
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

fn beam_pass(entry: EntryName, base: &PassRef) -> Result<BeamPass, String> {
    let mut interface = base.interface.as_deref().cloned().ok_or("no translated shader interface")?;
    let StageSource::Glsl { source, fragment: false } = base.vertex.source() else {
        return Err("the beam shader's vertex stage is not a linked DX9 stage".to_owned());
    };
    let storage = interface.buffers.iter().map(|binding| binding.binding + 1).max().unwrap_or(0);
    let mut text = String::new();
    let mut reads = String::new();
    let mut found_main = false;
    let mut bound = 0;
    for line in source.lines() {
        if line == "void main() {" {
            found_main = true;
            let _ = writeln!(text, "layout(std430, set = {STORAGE_GROUP}, binding = {storage}) readonly buffer BeamCorners {{ float beam_corners[]; }};");
            let _ = writeln!(text, "{line}\n    uint at = uint(gl_VertexIndex) * 12u;\n{reads}");
            continue;
        }
        let input = interface.attributes.iter().find_map(|attribute| {
            let prefix = format!("layout(location = {}) in ", attribute.location);
            line.strip_prefix(&prefix).map(|decl| (attribute, decl))
        });
        if let Some((attribute, decl)) = input {
            let (ty, name) = decl.trim_end_matches(';').split_once(' ').ok_or("invalid particle vertex attribute")?;
            let swizzle = match ty {
                "float" | "int" | "uint" => ".x",
                "vec2" | "ivec2" | "uvec2" => ".xy",
                "vec3" | "ivec3" | "uvec3" => ".xyz",
                "vec4" | "ivec4" | "uvec4" => "",
                _ => return Err(format!("unsupported particle vertex attribute type {ty}")),
            };
            let value = match attribute.semantic.as_str() {
                // Parallel particle declaration (0xA974A0 uses 7 + 1,
                // 0xA971A0 writes the inputs). Dimensions are zero because
                // TrailWorld has already expanded the billboard.
                "POSITION0" => "vec4(beam_corners[at+3u], beam_corners[at+4u], 0.0, 1.0)",
                "BLENDINDICES0" => "vec4(beam_corners[at+9u], beam_corners[at+10u], beam_corners[at+11u], 0.0)",
                "NORMAL0" => "vec4(beam_corners[at], beam_corners[at+1u], beam_corners[at+2u], 1.0)",
                "TEXCOORD0" | "BINORMAL1" => "vec4(0.0, 0.0, 1.0, 1.0)",
                "TEXCOORD1" => "vec4(beam_corners[at+5u], beam_corners[at+6u], beam_corners[at+7u], beam_corners[at+8u])",
                "BINORMAL0" => "vec4(1.0, 0.0, 0.0, 0.0)",
                "BLENDWEIGHT0" | "TANGENT0" => "vec4(0.0)",
                semantic => return Err(format!("unsupported parallel particle vertex attribute {semantic}")),
            };
            let _ = writeln!(text, "{decl}");
            let _ = writeln!(reads, "    {name} = {ty}(({value}){swizzle});");
            bound += 1;
        } else {
            let _ = writeln!(text, "{line}");
        }
    }
    if !found_main {
        return Err("the linked particle vertex stage has no main".to_owned());
    }
    if bound != interface.attributes.len() {
        return Err("the linked particle vertex stage has unmatched inputs".to_owned());
    }
    interface.attributes.clear();
    interface.buffers.push(StorageBinding { name: "beam_corners".to_owned(), binding: storage });
    let register_base = interface.block(BlockLifetime::Draw).and_then(|block| {
        let bank = block.members.iter().find(|member| member.name == VERTEX_BANK)?;
        Some((bank.offset as usize, bank.stride as usize, bank.count as usize))
    });
    let vertex = ShaderStage::new("Halo 2 beam", StageSource::Glsl { source: text.into(), fragment: false }, base.vertex.entry());
    let pass = Arc::new(Pass {
        vertex,
        fragment: base.fragment.clone(),
        interface: Some(Arc::new(interface)),
        layout: base.layout,
        state: base.state.clone(),
        rows: base.rows,
    });
    let asked = if entry == layer_entry(Dx9Layer::Transparent) { TRANSPARENT_ENTRY } else { entry };
    Ok(BeamPass { entry: asked, inner: entry, pass, register_base, storage })
}

const H2_BEAM_STATIC: [(Dx9Layer, Halo2Slot, StageId); 9] = {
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

/// The beam's nontransparent shader layers are dispatched by the game's
/// static geometry callback (0x7D0FA0); the transparent turn joins the queue.
pub(crate) fn halo2_beam_static_stages(cx: &FrameContext<'_>, batch: &EffectStage, out: &mut StageList<Halo2Game>) {
    let beams: Vec<_> = batch.draws.iter().filter_map(|draw| {
        let mesh = cx.world.mesh(cx.world.instance(draw.instance).mesh);
        let passes = &cx.world.material(mesh.desc.parts.first()?.material).passes;
        let beam = (&**passes as &dyn std::any::Any).downcast_ref::<H2BeamMaterial>()?;
        Some((draw, beam))
    }).collect();
    if beams.is_empty() {
        return;
    }
    for (layer, slot, id) in H2_BEAM_STATIC {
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
        let phase = EffectStage::new(draws, indices, batch.storage.clone(), batch.terms.clone(), &cx.input.view);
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
    use crate::rasterizer::PassState;
    use crate::render_methods::render_method_submit::{ObjectRows, PassRows};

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
        let beam = beam_pass(layer_entry(Dx9Layer::Transparent), &base).expect("a declared particle input");
        assert_eq!(beam.entry, TRANSPARENT_ENTRY);
        assert!(Arc::ptr_eq(beam.pass.fragment.as_ref().expect("pixel stage"), &fragment));
        let interface = beam.pass.interface.as_ref().expect("linked interface");
        assert!(interface.attributes.is_empty());
        assert_eq!(interface.buffers[0].binding, beam.storage);
        let vertex = beam.pass.vertex.source().text();
        assert!(vertex.contains("uint(gl_VertexIndex) * 12u"));
        assert!(vertex.contains("a_NORMAL0 = vec4((vec4(beam_corners[at]"));
    }
}
