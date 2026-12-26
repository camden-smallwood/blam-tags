//! The live ripple rows into the height target, then their slope. Halo 3,
//! Reach and Halo 4 use the same layout of stages and their own explicit
//! shaders. Halo 2 Anniversary has the shaders in none of its tags: its effects
//! only count their ripples (Sapien 0x140C40280, reset at 0x140C403B0) and its
//! water always draws without them (0x140C41440).

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, HALO3_WATER_RIPPLE_ALBEDO, HALO3_WATER_RIPPLE_DYNAMIC_LIGHT, HALO4_RIPPLE_RENDER, REACH_WATER_RIPPLE_ALBEDO, REACH_WATER_RIPPLE_DYNAMIC_LIGHT,
};
use blam_sim::effects::ripples::{MAXIMUM_RIPPLE_PARTICLES, REACH_RIPPLE_PARTICLE_BYTES, RIPPLE_PARTICLE_BYTES, RippleWorld};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::BitmapUse;

use crate::main::preview_load::LoadCx;
use crate::rasterizer::{PassState, SamplerState};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_mesh::MeshPart;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, DrawOverrides, OverrideValue, Read, StageDesc, StageKind, StageParts, TargetDesc, TargetRef, TargetSet};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialTexture, PassRef, Sharing, StorageData, VertexKind};
use crate::render_methods::shader_pass::ShaderPass;

use super::super::render_water::{WaterView, quad, quad_mesh, quad_stage};

pub(in crate::render) const HEIGHT: TargetRef = TargetRef::Frame(TargetId::RippleHeight);
pub(in crate::render) const SLOPE: TargetRef = TargetRef::Frame(TargetId::RippleSlope);
const APPLY: EntryName = EntryName("water ripple apply");
const GRADIENT: EntryName = EntryName("water ripple slope");
const FLAT: [f64; 4] = [0.5, 0.5, 0.5, 0.0];

/// Whose explicit shaders draw the rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::render) enum RippleShaders { Halo3, Reach, Halo4 }

impl RippleShaders {
    /// The rings into the height target, then its slope: the shader and its case.
    fn passes(self) -> [(EngineShaderId, u16); 2] {
        match self {
            Self::Halo3 => [(HALO3_WATER_RIPPLE_ALBEDO, 0), (HALO3_WATER_RIPPLE_DYNAMIC_LIGHT, 0)],
            Self::Reach => [(REACH_WATER_RIPPLE_ALBEDO, 0), (REACH_WATER_RIPPLE_DYNAMIC_LIGHT, 0)],
            // Sapien 0x140C43230.
            Self::Halo4 => [(HALO4_RIPPLE_RENDER, 0), (HALO4_RIPPLE_RENDER, 1)],
        }
    }

    /// The names of the rings' pattern and of the height target.
    fn textures(self) -> [&'static str; 2] {
        match self {
            Self::Halo3 | Self::Reach => ["tex_ripple_pattern", "tex_ripple_buffer_height"],
            Self::Halo4 => ["tex_ripple_pattern_texture", "tex_ripple_buffer_height_texture"],
        }
    }

    /// The bytes of a row of the ring.
    fn stride(self) -> usize {
        match self {
            Self::Halo3 | Self::Halo4 => RIPPLE_PARTICLE_BYTES,
            Self::Reach => REACH_RIPPLE_PARTICLE_BYTES,
        }
    }

    /// Of both targets. Halo 4's are the surfaces 52 and 53 of its table
    /// (Sapien 0x1427831B0).
    fn side(self) -> u32 {
        match self {
            Self::Halo3 | Self::Reach => 800,
            Self::Halo4 => 512,
        }
    }
}

pub(in crate::render) struct Ripples {
    apply: u32,
    slope: u32,
    shaders: RippleShaders,
    pattern_count: f32,
    revision: Option<u64>,
    rows: Option<StorageData>,
}

impl Ripples {
    pub(in crate::render) fn load(cx: &LoadCx<'_>, build: &MaterialBuild<'_>, sink: &mut SceneSink, shaders: RippleShaders) -> Option<Self> {
        match Self::build(cx, build, sink, shaders) {
            Ok(ripples) => Some(ripples),
            Err(error) => { cx.note(format!("water ripples: {error}")); None }
        }
    }

    fn build(cx: &LoadCx<'_>, build: &MaterialBuild<'_>, sink: &mut SceneSink, shaders: RippleShaders) -> Result<Self, String> {
        let [(apply, apply_case), (slope, slope_case)] = shaders.passes();
        let [pattern_name, height_name] = shaders.textures();
        let layout = placeholder_layout().id();
        let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let blend = BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add }));
        let (pattern, pattern_count) = pattern(cx, build);
        let mut apply = ShaderPass::engine(build, apply, apply_case)?.entry(APPLY).layout(layout)
            .state(PassState::blended(blend))
            .storage("vs_ripple_buffer", StorageData::new(vec![0; shaders.stride()].into()));
        if let Some(pattern) = pattern { apply = apply.texture(pattern_name, pattern); }
        let apply = apply.build()?;
        let buffer = apply.interface().and_then(|interface| interface.buffers.first()).map(|buffer| buffer.binding).ok_or("ripple shader has no ring buffer")?;
        let slope = ShaderPass::engine(build, slope, slope_case)?.entry(GRADIENT).layout(layout)
            .state(PassState { cull: CullKey::NONE, depth_write: false, ..PassState::opaque() })
            .texture(height_name, MaterialTexture::frame(HEIGHT, SamplerState::LINEAR_CLAMP)).build()?;
        let apply = quad(sink, Arc::new(RippleApply { pass: apply, buffer }), |id| {
            let mut mesh = quad_mesh(id);
            mesh.parts = (1..=MAXIMUM_RIPPLE_PARTICLES as u32).map(|count| {
                // The DX11 shader indexes the ring as SV_InstanceID / 4.
                MeshPart { instances: Some(0..4 * count), ..MeshPart::new(0, 6, id) }
            }).collect();
            mesh
        });
        let slope = quad(sink, slope, quad_mesh);
        Ok(Self { apply, slope, shaders, pattern_count, revision: None, rows: None })
    }

    pub(in crate::render) fn step(&mut self, world: &RippleWorld) {
        let revision = world.revision();
        if !world.is_active() {
            self.rows = None;
            self.revision = None;
        } else if self.revision != Some(revision) {
            let rows = world.rows();
            self.rows = (!rows.is_empty()).then(|| StorageData::new(rows));
            self.revision = Some(revision);
        }
    }

    pub(in crate::render) fn rows(&self) -> Option<StorageData> { self.rows.clone() }

    pub(in crate::render) fn rebase(&mut self, base: u32) { self.apply += base; self.slope += base; }

    pub(in crate::render) fn targets(&self) -> [TargetDesc; 2] {
        let size = [self.shaders.side(); 2];
        [TargetDesc::sized(TargetId::RippleHeight, wgpu::TextureFormat::Rg16Float, size), TargetDesc::sized(TargetId::RippleSlope, wgpu::TextureFormat::Rgba8Unorm, size)]
    }

    pub(in crate::render) fn stages(&self, view: &View, water: &WaterView, warm: bool) -> Vec<StageDesc> {
        if !water.visible && !warm { return Vec::new(); }
        let count = water.ripple_rows.as_ref().map_or(0, |rows| rows.bytes.len() / self.shaders.stride()).min(MAXIMUM_RIPPLE_PARTICLES);
        let part = match count.checked_sub(1) {
            _ if warm => 0,
            Some(part) => part as u16,
            // Halo 4's calm water draws with a technique that asks for no slope.
            None if self.shaders == RippleShaders::Halo4 => return Vec::new(),
            None => return vec![flat_slope()],
        };
        let mut apply = quad_stage(view, self.apply, StageId::RippleApply, APPLY, HEIGHT);
        apply.clear = Some(ClearValues { color: Some([0.0; 4]), ..ClearValues::default() });
        let [x, y, z] = view.position;
        let [u, v] = water.ripple_center;
        let values = DrawOverrides {
            values: vec![
                (None, "k_vs_camera_position", OverrideValue::Vec4([x, y, z, 0.0])),
                (None, "k_vs_ripple_pattern_count", OverrideValue::Vec4([self.pattern_count, 0.0, 0.0, 0.0])),
                (None, "k_ripple_buffer_radius", OverrideValue::Vec4([10.0, 0.0, 0.0, 0.0])),
                (None, "k_ripple_buffer_center", OverrideValue::Vec4([u, v, 0.0, 0.0])),
                (None, "k_view_dependent_buffer_center_shifting", OverrideValue::Vec4([u, v, 0.0, 0.0])),
            ],
            ..DrawOverrides::default()
        };
        if let StageKind::Draw(draw) = &mut apply.kind {
            draw.overrides = Some(Arc::new(values));
            draw.parts = Some(Arc::new(StageParts(vec![(self.apply, Arc::from([part]))])));
        }
        let mut slope = quad_stage(view, self.slope, StageId::RippleSlope, GRADIENT, SLOPE);
        slope.reads.push((HEIGHT, Read::Material));
        vec![apply, slope]
    }
}

fn flat_slope() -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![SLOPE], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some(FLAT), ..ClearValues::default() }),
        // The target pool remembers the flat content until a live slope writes
        // it or the allocation is reused. The first draw after either clears it.
        keep: Some(1),
        ..StageDesc::clear(StageId::RippleSlope)
    }
}

fn pattern(cx: &LoadCx<'_>, build: &MaterialBuild<'_>) -> (Option<MaterialTexture>, f32) {
    let texture = || {
        let globals = cx.tags.raw((b"rasg", "globals\\rasterizer_globals")).ok()?;
        let pattern = globals.root().field_path("default bitmaps")?.as_block()?.element(11)?;
        let bitmap = pattern.reference("default bitmaps")?;
        let key = cx.tags.key(bitmap).ok()?;
        let info = cx.tags.raw(&key).ok()?;
        let root = info.root();
        let count = root.field_path("images").or_else(|| root.field_path("bitmaps"))
            .and_then(|field| field.as_block()).and_then(|block| block.element(0))
            .and_then(|row| row.read_int_any("depth")).map_or(1.0, |depth| depth.max(1) as f32);
        let image = build.textures.get(cx.tags, &BitmapUse::Tag(key), 0, TextureKind::D2Array, SamplerState::LINEAR_CLAMP);
        Some((image, count))
    };
    texture().unwrap_or((None, 1.0))
}

/// The ring's storage snapshot follows the view, rather than the mutable
/// effect world. Other bindings and both stages belong to ShaderPass.
struct RippleApply { pass: Arc<ShaderPass>, buffer: u32 }

impl MaterialPasses for RippleApply {
    fn revision(&self) -> u64 { self.pass.revision() }
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> { self.pass.pass(entry, vertex) }
    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts { animates: true, sharing: Sharing::Draw, ..self.pass.facts(entry) }
    }
    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.pass.bind(entry, draw, out);
        let game = &draw.frame.game;
        let water = game.reach().map(|view| &view.water)
            .or_else(|| game.halo3().map(|view| &view.water))
            .or_else(|| game.halo4().map(|view| &view.water));
        if let Some(rows) = water.and_then(|water| water.ripple_rows.as_ref()) {
            out.storage(self.buffer, rows);
        }
    }
    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.pass.bind_draw(entry, draw, out); }
    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) { self.pass.images(visit); }
    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) { self.pass.passes(visit); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_offscreen_and_only_a_kept_clear_when_idle() {
        let ripple = Ripples { apply: 7, slope: 8, shaders: RippleShaders::Halo3, pattern_count: 1.0, revision: None, rows: None };
        let view = View::default();
        assert!(ripple.stages(&view, &WaterView::default(), false).is_empty());
        let water = WaterView { visible: true, ..WaterView::default() };
        let stages = ripple.stages(&view, &water, false);
        assert_eq!(stages.len(), 1);
        assert!(matches!(&stages[0].kind, StageKind::Clear));
        assert!(stages[0].keep.is_some());
        assert_eq!(stages[0].clear.and_then(|clear| clear.color), Some(FLAT));
    }

    #[test]
    fn visible_ripple_stages_count_only_the_live_rows() {
        let ripple = Ripples { apply: 7, slope: 8, shaders: RippleShaders::Reach, pattern_count: 1.0, revision: None, rows: None };
        let water = WaterView {
            visible: true,
            ripple_rows: Some(StorageData::new(vec![0; 3 * REACH_RIPPLE_PARTICLE_BYTES].into())),
            ..WaterView::default()
        };
        let stages = ripple.stages(&View::default(), &water, false);
        assert_eq!(stages.iter().map(|stage| stage.id).collect::<Vec<_>>(), [StageId::RippleApply, StageId::RippleSlope]);
        let StageKind::Draw(draw) = &stages[0].kind else { panic!("the height stage draws live rings") };
        assert_eq!(draw.parts.as_ref().map(|parts| &*parts.0[0].1), Some(&[2][..]));
        assert_eq!(stages[1].reads, [(HEIGHT, Read::Material)]);
    }

    /// Its calm water has nothing to read, so there is not even a clear.
    #[test]
    fn halo4_draws_nothing_while_the_water_is_calm() {
        let ripple = Ripples { apply: 7, slope: 8, shaders: RippleShaders::Halo4, pattern_count: 3.0, revision: None, rows: None };
        let calm = WaterView { visible: true, ..WaterView::default() };
        assert!(ripple.stages(&View::default(), &calm, false).is_empty());
        let water = WaterView { ripple_rows: Some(StorageData::new(vec![0; 2 * RIPPLE_PARTICLE_BYTES].into())), ..calm };
        let stages = ripple.stages(&View::default(), &water, false);
        assert_eq!(stages.iter().map(|stage| stage.id).collect::<Vec<_>>(), [StageId::RippleApply, StageId::RippleSlope]);
        let StageKind::Draw(draw) = &stages[0].kind else { panic!("the height stage draws live rings") };
        assert_eq!(draw.parts.as_ref().map(|parts| &*parts.0[0].1), Some(&[1][..]));
    }

    /// With each game's kit: both passes have the names they are given.
    #[test]
    fn the_kits_shaders_have_the_names() {
        use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::render_methods::shader_files::TagShaderFiles;
        use blam_tags::game::GameId;

        use crate::render_methods::shader_pass::named_texture;

        let games = [(GameId::Halo3, RippleShaders::Halo3), (GameId::HaloReach, RippleShaders::Reach), (GameId::Halo4, RippleShaders::Halo4)];
        for (game, shaders) in games {
            let Some(kit) = blam_sim::tag_files::test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
            let [apply, slope] = shaders.passes().map(|(shader, case)| {
                session.pass(&PassRequest::Engine { shader, case }).unwrap_or_else(|fault| panic!("{game:?} case {case}: {fault:?}"))
            });
            let [pattern, height] = shaders.textures();
            assert!(named_texture(&apply.interface, pattern).is_some(), "{game:?}: no {pattern}");
            assert!(named_texture(&slope.interface, height).is_some(), "{game:?}: no {height}");
            assert!(apply.interface.buffers.iter().any(|buffer| buffer.name == "vs_ripple_buffer"), "{game:?}: no ring");
            for name in ["k_vs_camera_position", "k_ripple_buffer_radius"] {
                assert!(apply.interface.members().any(|(_, member)| member.name == name), "{game:?}: no {name}");
            }
        }
    }
}
