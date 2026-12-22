//! Halo 2 Anniversary multiplayer's water on the Halo 4 paths.
//!
//! H2AMP's water shaders (`materials\water\water_io`, `water_io_relic`) do
//! not set `is_water` (flags 0), so `GetMaterialIsWater` (A 0x1408A7CE0)
//! leaves them off the water part list. They draw as ordinary `alpha_blend`
//! transparents (pass 7) on scenery (`ca_relic_oceanwater_close`) and the
//! sky. ca_relic's near-shore sea is `ca_relic_closewater_01` on
//! `water_io_relic`.
//!
//! What their pixel stage reads beyond a Halo 4 transparent:
//!
//! - `ps_view_albedo` (t16) with the effect's own `SamplerState
//!   MeshTextureSampler { .. }` block. `material_submit` (A 0x1408C8DE0)
//!   binds engine texture 1, the albedo surface 13, on slot 16 for every pass
//!   but 3, 9, 10, 11 and 20 (mask 0x100E08). So pass 7 reads the albedo
//!   G-buffer. That is `material_texture`'s `ALBEDO_TARGET`.
//! - `psDepthSampler` / `psDepthConstants`: `render_transparents`' depth
//!   (`c_transparency_renderer::render` A 0x1408EEFF0 binds surface 7 on
//!   slot 14, constants `(1/n, −(f−n)/(f·n), 1, 1)` in 0x730000). That is
//!   `bind_depth_sampler` and `h4_depth_constants`.
//! - `ps_textureSize` (`EngineMaterialPS` c8, constant 0x240008): the shader
//!   divides the pixel position by it. No material submit sets it. Its only
//!   writers store a full-screen surface's width and height: A 0x140892840
//!   (the albedo surface 13, `(w, h, 0, 0)`) and A 0x1408929D0 cases 1, 2
//!   and 53 (surfaces 13, 14, 12). A Halo 4 level draw answers nothing for
//!   it, so the division ran to infinity. [`H2aLevelGlobals`] answers
//!   `(w, h, 0, 0)` for the view, for H2AMP only.

use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::render::views::render_player_view_halo4::H4Exposure;
use crate::render::views::render_player_view_halo4::h4_level_frame_value;
use crate::render_methods::render_method_submit_halo4::H4LevelGlobals;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::physics::water_physics_h2a::{H2aWaterVolume, camera_volume};
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::{MemberValue, write_member};
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::{PassState, SamplerState, ShaderId};
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render::render_instance::Instance;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::{FrameDesc, PassFilter, Select, StageDesc, StageKind, StageView, TargetDesc, TargetSet};
use blam_tags::game::GameId;
use blam_shade::interface::WgpuInterface;
use blam_tags::tag_file_backends::TagSource;

/// `EngineMaterialPS`' `ps_textureSize` (`k_ps_texture_size`).
pub const TEXTURE_SIZE: &str = "ps_textureSize";

/// A level's globals with the constants H2AMP's level draws read and Halo
/// 4's answer none for (module doc).
pub struct H2aLevelGlobals {
    pub inner: Arc<dyn H4LevelGlobals>,
}

impl H2aLevelGlobals {
    /// `inner` wrapped for an H2AMP level, else `inner` unchanged. Halo 4
    /// does not change.
    pub fn wrap(game: GameId, inner: Arc<dyn H4LevelGlobals>) -> Arc<dyn H4LevelGlobals> {
        if game == GameId::Halo2Amp { Arc::new(Self { inner }) } else { inner }
    }
}

/// `ps_textureSize` for a picture of `size` pixels: the full-screen
/// surface's width and height (A 0x140892840 stores `(w, h, 0, 0)`).
pub fn texture_size(size: [u32; 2]) -> [f32; 4] {
    let [width, height] = size.map(|side| side.max(1) as f32);
    [width, height, 0.0, 0.0]
}

impl H4LevelGlobals for H2aLevelGlobals {
    fn global(&self, name: &str, view: &View, instance: Option<&Instance>) -> Option<Gen3Value> {
        self.inner.global(name, view, instance).or_else(|| (name == TEXTURE_SIZE).then(|| Gen3Value::Floats(texture_size(view.size))))
    }

    fn texture(&self, name: &str, instance: Option<&Instance>) -> Option<MaterialTexture> {
        self.inner.texture(name, instance)
    }

    fn object_change_colors(&self, instance: Option<&Instance>) -> Option<([[f32; 3]; 4], u8)> {
        self.inner.object_change_colors(instance)
    }
}

// ---------------------------------------------------------------------------
// The underwater screen pass.
// ---------------------------------------------------------------------------

/// (`setup_for_frame` scales it by 1.442695), then the fog colour.
pub fn underwater_constants(volume: &H2aWaterVolume) -> [f32; 4] {
    [volume.murkiness * std::f32::consts::LOG2_E, volume.fog_colour[0], volume.fog_colour[1], volume.fog_colour[2]]
}

/// Explicit shader 58 (`water_ripple` by name in both games' lists; H2AMP's
/// `rasterizer_globals` points it at `explicit_shaders\water\ca_under_water`).
pub const UNDERWATER_EXPLICIT: usize = 58;
/// The underwater pass's entry.
pub const UNDERWATER: EntryName = EntryName("h2a_underwater");
/// The stages' names.
pub const UNDERWATER_COPY_STAGE: &str = "h2a underwater copy";
pub const UNDERWATER_STAGE: &str = "h2a underwater";

/// The copy of the accumulation the pass reads (`tex_ldr_buffer`, slot 12:
/// A 0x14089DD90 copies surface 12 into its resolve): the HDR target's
/// format and size.
pub fn underwater_copy_target() -> TargetDesc {
    TargetDesc { name: "h2a_underwater_copy", format: wgpu::TextureFormat::Rgba16Float, size: None }
}

/// `k_ps_water_player_view_constant` for the renderer: the game's window
/// rectangle `(0, 0, 1, 1)` with its v turned. The source sets `v = 1 −
/// (y/2 + 0.5)` from the quad's clip y (the D3D picture, row 0 at the top);
/// every stage here turns its clip y, so row 0 holds clip y −1 and the
/// picture's rows run the other way (`fog::view_inverse`'s note). `(0, 1,
/// 1, −1)` gives `v = y/2 + 0.5`, the row the pixel itself sits on.
pub const UNDERWATER_VIEW_CONSTANT: [f32; 4] = [0.0, 1.0, 1.0, -1.0];

/// `ca_under_water`'s `_default` / `tiny_position` pass as a material on
/// a six-vertex quad (its vertex stage builds the corners from the vertex
/// index).
pub struct H2aUnderwaterPass {
    stages: Vec<ShaderStage>,
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    exposure: Arc<H4Exposure>,
    /// This view's constant 0x900001 ([`underwater_constants`]).
    constants: Mutex<[f32; 4]>,
    /// The copy's frame target.
    copy: AtomicU32,
}

impl H2aUnderwaterPass {
    pub fn new(shaders: &mut H4Shaders, source: &TagSource, exposure: Arc<H4Exposure>) -> Result<Self, String> {
        use blam_shade::shader_compiler::material_shader_halo4::ExplicitStage;
        use crate::rasterizer::rasterizer_shader_definitions_halo4::h4_explicit_path;
        let reader = crate::host::loader(shaders.host(), source);
        let vertex_path = h4_explicit_path(&reader, UNDERWATER_EXPLICIT, ExplicitStage::Vertex)?;
        let pixel_path = h4_explicit_path(&reader, UNDERWATER_EXPLICIT, ExplicitStage::Pixel)?;
        let group = |name: &str| -> u32 {
            if name.starts_with("tex_depth_buffer") {
                0
            } else if name.starts_with("tex_ldr_buffer") {
                1
            } else {
                2
            }
        };
        let (stages, vertex, fragment, interface) = crate::decorators::decorators_halo4::translated_pass_by(
            shaders,
            &vertex_path,
            &pixel_path,
            crate::decorators::decorators_halo4::TechniqueRef::Named("_default"),
            ("tiny_position", "tiny_position"),
            &[],
            &group,
            "h2a underwater",
        )?;
        // Target 12 alone, no depth, RGB written, no blend (A 0x14089DD90:
        // blend mode 0, colour write 7).
        let state = PassState { depth_write: false, cull: CullKey::NONE, write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4], ..PassState::default() };
        let pass = PassRef { vertex, fragment: Some(fragment), layout: placeholder_layout().id(), interface: Some(interface.clone()), state };
        Ok(Self { stages, pass, interface, exposure, constants: Mutex::new([0.0; 4]), copy: AtomicU32::new(0) })
    }

    pub fn set_copy(&self, index: u32) {
        self.copy.store(index, Ordering::Relaxed);
    }

    pub fn copy(&self) -> TargetRef {
        TargetRef::Frame(self.copy.load(Ordering::Relaxed))
    }

    pub fn set_constants(&self, constants: [f32; 4]) {
        *self.constants.lock().unwrap_or_else(PoisonError::into_inner) = constants;
    }

    fn block(&self, view: &View) -> Vec<u8> {
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        let [murkiness, r, g, b] = *self.constants.lock().unwrap_or_else(PoisonError::into_inner);
        let value = |v: Gen3Value| MemberValue::Value(v);
        for member in &block.members {
            let written = match member.name.as_str() {
                "k_ps_water_view_xform_inverse" => crate::render::render_water_halo4::water_view_xform_inverse(view).map(MemberValue::Matrix),
                "k_ps_water_player_view_constant" => Some(value(Gen3Value::Floats(UNDERWATER_VIEW_CONSTANT))),
                // 0x900000: the camera's position (w 0).
                "k_ps_camera_position" => Some(value(Gen3Value::Floats([view.position[0], view.position[1], view.position[2], 0.0]))),
                "k_ps_underwater_murkiness" => Some(value(Gen3Value::Floats([murkiness, 0.0, 0.0, 0.0]))),
                "k_ps_underwater_fog_color" => Some(value(Gen3Value::Floats([r, g, b, 0.0]))),
                name => h4_level_frame_value(&self.exposure, name).map(value),
            };
            if let Some(written) = written {
                write_member(&mut bytes, member, &written);
            }
        }
        bytes
    }
}

/// The pass's six vertices, one part.
pub fn underwater_quad(material: MaterialId) -> MeshDesc {
    MeshDesc {
        layout: placeholder_layout(),
        vertices: Arc::from(vec![0u8; 6 * 4]),
        indices: Arc::from((0..6u32).collect::<Vec<u32>>()),
        parts: vec![MeshPart { index_start: 0, index_count: 6, material, kind: PartKind::Opaque, sort: None }],
        streams: Vec::new(),
        bounds: Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] },
    }
}

impl MaterialPasses for H2aUnderwaterPass {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == UNDERWATER).then(|| self.pass.clone())
    }

    /// The depth (slot 13) and the copy (slot 12), point sampled at their
    /// own texels; white for anything else.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = draw;
        if entry != UNDERWATER {
            return Vec::new();
        }
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings
            .iter()
            .map(|binding| match binding.name.as_str() {
                name if name.starts_with("tex_depth_buffer") => MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()),
                name if name.starts_with("tex_ldr_buffer") => MaterialTexture::frame(self.copy(), SamplerState::point_clamp()),
                _ => constant_texture(binding.kind, [255; 4]),
            })
            .collect();
        crate::decorators::decorators_halo4::share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry == UNDERWATER { self.block(draw.view) } else { Vec::new() }
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// A level's water volumes and its underwater pass, placed.
pub struct H2aUnderwater {
    pub volumes: Arc<[H2aWaterVolume]>,
    pub pass: Arc<H2aUnderwaterPass>,
    /// The pass quad's scene instance.
    pub quad: u32,
}

/// H2AMP Sapien 0x140C6F543 calls 0x140C408C0 (`dword_1440F3B1C != 0`).
/// The jump at 0x140C6F54A to 0x140C6F59D skips both the fog table and
/// the screen fog apply (0x140C6F585 calls 0x140C2F2D0). 0x140C41F20
/// sets the flag from the camera-in-water query (0x140465200, `sddt` +100);
/// `render_water` (0x140C417A0 → 0x140C41560) uses it for explicit shader 58.
///
/// What `render_transparents` draws, which it skips with the camera under
/// water (A 0x1408B5BF0: `if (!sub_14089D0F0())`): the sky's pass 2, the
/// misc transparents (patchy fog), the effects, the sorted list (its
/// volume fog apply). The water surfaces are skipped too (`render_water`
/// A 0x14089DFD0 runs the underwater pass instead).
fn skipped_underwater(name: &str) -> bool {
    matches!(name, "fog table" | "screen fog" | "transparents" | "volume fog apply")
        || name == crate::render::views::render_player_view_halo4::REACH_SKY_TRANSPARENTS_STAGE
        || name.starts_with("patchy fog")
        || name.starts_with("halo4 water")
}

impl H2aUnderwater {
    /// `frame` for `view`: unchanged above water; under it, the copy and the
    /// pass where `render_water` draws (stage 14), with the water surfaces,
    /// screen atmosphere fog and transparents omitted. Returns whether the
    /// camera is under water.
    pub fn apply(&self, frame: &mut FrameDesc, view: &View) -> bool {
        let Some(volume) = camera_volume(&self.volumes, view.position) else { return false };
        self.pass.set_constants(underwater_constants(volume));
        let at = frame
            .stages
            .iter()
            .position(|s| skipped_underwater(s.name))
            .or_else(|| frame.stages.iter().position(|s| s.name == "composite"))
            .unwrap_or(frame.stages.len());
        frame.stages.retain(|s| !skipped_underwater(s.name));
        let [copy, draw] = self.pass_stages(view);
        frame.stages.insert(at, draw);
        frame.stages.insert(at, copy);
        true
    }

    /// The copy of the accumulation and the pass over it.
    fn pass_stages(&self, view: &View) -> [StageDesc; 2] {
        let copy = StageDesc { name: UNDERWATER_COPY_STAGE, kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: self.pass.copy().index() }, ..StageDesc::default() };
        let visible = VisibleSet { instances: vec![(self.quad, 1.0)], objects: Vec::new() };
        let draw = StageDesc {
            name: UNDERWATER_STAGE,
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
            select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
            entry: UNDERWATER,
            view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
            ..StageDesc::default()
        };
        [copy, draw]
    }

    /// What `frame` draws from the other side of the surface, for the
    /// loading pass: above water the underwater pass, under it the stages
    /// of `level` (the frame before any view's) that [`Self::apply`] left
    /// out.
    pub(crate) fn preload_stages(&self, frame: &FrameDesc, level: &FrameDesc, view: &View) -> Vec<StageDesc> {
        if frame.stages.iter().any(|s| s.name == UNDERWATER_STAGE) {
            level.stages.iter().filter(|s| skipped_underwater(s.name)).cloned().collect()
        } else if self.volumes.is_empty() {
            Vec::new()
        } else {
            self.pass_stages(view).into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::views::render_player_view_halo4::REACH_SKY_TRANSPARENTS_STAGE;

    struct Nothing;
    impl H4LevelGlobals for Nothing {
        fn global(&self, _: &str, _: &View, _: Option<&Instance>) -> Option<Gen3Value> {
            None
        }
    }

    fn view(size: [u32; 2]) -> View {
        let identity = std::array::from_fn(|r| std::array::from_fn(|c| if r == c { 1.0 } else { 0.0 }));
        View {
            position: [0.0; 3],
            view: identity,
            projection: identity,
            size,
            forward: [1.0, 0.0, 0.0],
            depth: blam_sim::render::render_view::DepthConvention::Direct,
        }
    }

    /// An H2AMP level answers `ps_textureSize` with the view's size and
    /// passes every other name through. The control: a Halo 4 level is
    /// left unwrapped and still answers nothing.
    #[test]
    fn h2amp_answers_the_texture_size_and_halo4_does_not() {
        let view = view([1476, 946]);
        let h2a = H2aLevelGlobals::wrap(GameId::Halo2Amp, Arc::new(Nothing));
        assert_eq!(h2a.global(TEXTURE_SIZE, &view, None), Some(Gen3Value::Floats([1476.0, 946.0, 0.0, 0.0])));
        assert_eq!(h2a.global("ps_time", &view, None), None);
        let h4 = H2aLevelGlobals::wrap(GameId::Halo4, Arc::new(Nothing));
        assert_eq!(h4.global(TEXTURE_SIZE, &view, None), None, "control: Halo 4 is unchanged");
    }

    /// Constant 0x900001: the murkiness × log2(e), then the fog colour.
    #[test]
    fn the_underwater_constants_take_the_volumes_fog() {
        let water = H2aWaterVolume { planes: Vec::new(), fog_colour: [0.1, 0.2, 0.3], murkiness: 0.8 };
        let [m, r, g, b] = underwater_constants(&water);
        #[allow(clippy::approx_constant, reason = "the shader's own literal for log2(e)")]
        let shader_log2_e = 1.442695;
        assert!((m - 0.8 * shader_log2_e).abs() < 1e-5 && [r, g, b] == [0.1, 0.2, 0.3]);
    }

    const LEVEL_STAGES: &[&str] = &[
        "volume fog depth", "static lighting", "halo4 water scene copy", "halo4 water",
        "halo4 water depth", "fog table", "screen fog", REACH_SKY_TRANSPARENTS_STAGE,
        "patchy fog sheets", "patchy fog", "volume fog apply", "transparents", "composite",
    ];

    fn level_frame() -> (H2aUnderwater, FrameDesc) {
        // Exercise apply's real volume query and frame edits without shader
        // translation or GPU resources.
        let interface = Arc::new(WgpuInterface::default());
        let pass = H2aUnderwaterPass {
            stages: Vec::new(),
            pass: PassRef {
                vertex: ShaderId(0),
                fragment: None,
                layout: placeholder_layout().id(),
                interface: Some(interface.clone()),
                state: PassState::default(),
            },
            interface,
            exposure: Arc::new(H4Exposure::new(0.0, 1.0)),
            constants: Mutex::new([0.0; 4]),
            copy: AtomicU32::new(0),
        };
        let water = H2aWaterVolume { planes: vec![[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -1.0, 2.0]], fog_colour: [0.1, 0.2, 0.3], murkiness: 0.8 };
        let frame = FrameDesc {
            targets: vec![underwater_copy_target()],
            stages: LEVEL_STAGES.iter().map(|&name| StageDesc { name, kind: StageKind::Draw, ..StageDesc::default() }).collect(),
            ..FrameDesc::default()
        };
        (H2aUnderwater { volumes: Arc::from([water]), pass: Arc::new(pass), quad: 7 }, frame)
    }

    #[test]
    fn above_water_keeps_the_fog_table_and_screen_fog() {
        let (underwater, mut frame) = level_frame();
        let mut camera = view([640, 480]);
        camera.position[2] = 1.0;
        assert!(!underwater.apply(&mut frame, &camera));
        assert_eq!(frame.stages.iter().map(|s| s.name).collect::<Vec<_>>().as_slice(), LEVEL_STAGES);
        assert_eq!(*underwater.pass.constants.lock().unwrap(), [0.0; 4]);
    }

    /// The Sapien branch at 0x140C6F54A skips both atmosphere fog stages.
    /// The sky's pass 2 still goes with the sorted transparents.
    #[test]
    fn under_water_replaces_water_and_omits_atmosphere_fog_and_transparents() {
        let (underwater, mut frame) = level_frame();
        let mut camera = view([640, 480]);
        camera.position[2] = -1.0;
        assert!(underwater.apply(&mut frame, &camera));
        assert_eq!(
            frame.stages.iter().map(|s| s.name).collect::<Vec<_>>(),
            ["volume fog depth", "static lighting", UNDERWATER_COPY_STAGE, UNDERWATER_STAGE, "composite"],
        );
        let copy = &frame.stages[2];
        let target = frame.target_named("h2a_underwater_copy").unwrap();
        assert!(matches!(&copy.kind, StageKind::Copy { from, to } if *from == TargetRef::Hdr.index() && *to == target.index()));
        let draw = &frame.stages[3];
        assert!(matches!(draw.kind, StageKind::Draw));
        assert_eq!(draw.entry, UNDERWATER);
        assert_eq!(draw.targets.color, [TargetRef::Hdr]);
        let stage_view = draw.view.as_ref().unwrap();
        assert_eq!(stage_view.view.position, camera.position);
        assert_eq!(stage_view.visible.as_ref().unwrap().instances, [(underwater.quad, 1.0)]);
    }

    /// From either side of the surface the loading pass adds what the other
    /// side draws, so the two together hold every stage.
    #[test]
    fn the_loading_pass_asks_for_the_other_side_of_the_surface() {
        let under_only = [UNDERWATER_COPY_STAGE, UNDERWATER_STAGE];
        for height in [1.0, -1.0] {
            let (underwater, level) = level_frame();
            let mut camera = view([640, 480]);
            camera.position[2] = height;
            let mut frame = level.clone();
            let under = underwater.apply(&mut frame, &camera);
            assert_eq!(under, height < 0.0);
            let added = underwater.preload_stages(&frame, &level, &camera);
            let names: Vec<_> = added.iter().map(|s| s.name).collect();
            assert_eq!(names.contains(&UNDERWATER_STAGE), !under);
            assert_eq!(names.contains(&"transparents"), under);
            for name in LEVEL_STAGES.iter().chain(&under_only) {
                assert!(names.contains(name) || frame.stages.iter().any(|s| s.name == *name), "{name} from {height}");
            }
        }
        let (mut dry, level) = level_frame();
        dry.volumes = Arc::from([]);
        assert!(dry.preload_stages(&level, &level, &view([640, 480])).is_empty(), "a level without water");
    }
}
