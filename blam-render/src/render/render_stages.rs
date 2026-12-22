//! A frame's description: its targets and stages. Owned by B-2.
//!
//! A frame is data: an ordered list of stages, each naming the targets it
//! renders to, what it clears, which drawables it selects (by tag and part
//! kind), the material entry point their passes come from, and the order
//! it draws them in. Reordering the list reorders the frame.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use crate::rasterizer::PassState;
use crate::rasterizer::ShaderId;
use crate::rasterizer::TargetSetId;
#[cfg(any(test, feature = "test-support"))]
use crate::rasterizer::DEPTH_FORMAT;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialPasses, MaterialTexture, MemberValue, write_member};
use crate::render::render_mesh::PartKind;
use crate::render::render_visibility::VisibleSet;

/// A target a stage reads or writes: one of [`SceneTargets`](crate::rasterizer::SceneTargets)'
/// three, or one of the frame's own ([`FrameDesc::targets`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetRef {
    Hdr,
    Ldr,
    Depth,
    Frame(u32),
}

impl TargetRef {
    /// The target's number in [`StageKind::Copy`]: 0 HDR, 1 LDR, 2 depth,
    /// then the frame's own from 3.
    pub fn index(self) -> u32 {
        match self {
            Self::Hdr => 0,
            Self::Ldr => 1,
            Self::Depth => 2,
            Self::Frame(i) => 3 + i,
        }
    }

    pub fn from_index(index: u32) -> Self {
        match index {
            0 => Self::Hdr,
            1 => Self::Ldr,
            2 => Self::Depth,
            i => Self::Frame(i - 3),
        }
    }
}

/// A target the frame makes for itself. Each is its own texture, however
/// many share its format (the executor keys them by their place in
/// [`FrameDesc::targets`]).
#[derive(Debug, Clone)]
pub struct TargetDesc {
    pub name: &'static str,
    /// The declared format. Halo 4's two shaft temps can resolve to UNORM8
    /// on a device that cannot render to UNORM16.
    pub format: wgpu::TextureFormat,
    /// Its size in pixels; `None` is the scene targets' size, and
    /// `Some([0, d])` ([`TargetDesc::divided`]) the scene's divided by `d`.
    /// Read it through `FrameDesc::target_size`. A stage's attachments must
    /// all be one size (a shadow map of its own size takes a depth target of
    /// that size too).
    pub size: Option<[u32; 2]>,
}

impl TargetDesc {
    /// A target `1/divisor` of the scene each way: `floor(side / divisor +
    /// 0.5)`, at least 1 (the GL preview's `divided`, Halo 4's bloom
    /// surfaces). A divisor of 0 or 1 is the scene's size.
    pub const fn divided(name: &'static str, format: wgpu::TextureFormat, divisor: u32) -> Self {
        Self { name, format, size: Some([0, divisor]) }
    }

    /// A target `1/divisor` of the scene each way rounded up: `ceil(side /
    /// divisor)`, the texels a level `divisor` pixels a texel needs to
    /// cover the scene (Halo 3's bloom levels, `camera_fx`: the sizes its
    /// block-constant full-size levels held, so a level four times coarser
    /// is exactly a quarter of the finer one each way). A divisor of 0 or 1
    /// is the scene's size.
    pub const fn divided_up(name: &'static str, format: wgpu::TextureFormat, divisor: u32) -> Self {
        Self { name, format, size: Some([u32::MAX, divisor]) }
    }

    /// Its size at scene size `scene`.
    pub fn size_at(&self, scene: [u32; 2]) -> [u32; 2] {
        match self.size {
            None => scene,
            Some([u32::MAX, divisor]) if divisor > 1 => scene.map(|side| side.div_ceil(divisor).max(1)),
            Some([u32::MAX, _]) => scene,
            Some([0, divisor]) if divisor > 1 => scene.map(|side| ((side as f32 / divisor as f32 + 0.5).floor() as u32).max(1)),
            Some([0, _]) => scene,
            Some(size) => size,
        }
    }
}

impl Default for TargetDesc {
    fn default() -> Self {
        Self { name: "frame target", format: wgpu::TextureFormat::Rgba16Float, size: None }
    }
}

/// The formats every [`TargetRef`] has in one frame.
#[derive(Debug, Clone)]
pub struct TargetFormats {
    pub hdr: wgpu::TextureFormat,
    pub ldr: wgpu::TextureFormat,
    pub depth: wgpu::TextureFormat,
    pub frame: Vec<wgpu::TextureFormat>,
}

impl TargetFormats {
    /// Attachment formats used by submission to `out`, including direct
    /// copies of the accumulation surface and device-specific shaft temps.
    pub fn for_output(gpu: &crate::rasterizer::Gpu, frame: &FrameDesc, out: &crate::rasterizer::SceneTargets) -> Self {
        Self {
            hdr: out.hdr.format, ldr: out.ldr.format, depth: out.depth.format,
            frame: frame.targets_for_output(gpu, out).into_iter().map(|(format, _, _)| format).collect(),
        }
    }

    /// The scene targets' formats (`SceneTargets`: `Rgba16Float`,
    /// `Rgba8Unorm`, [`DEPTH_FORMAT`]) and `frame`'s own.
    #[cfg(any(test, feature = "test-support"))]
    pub fn scene(frame: &FrameDesc) -> Self {
        Self {
            hdr: wgpu::TextureFormat::Rgba16Float,
            ldr: wgpu::TextureFormat::Rgba8Unorm,
            depth: DEPTH_FORMAT,
            frame: frame.targets.iter().map(|t| t.format).collect(),
        }
    }

    pub fn of(&self, target: TargetRef) -> Option<wgpu::TextureFormat> {
        match target {
            TargetRef::Hdr => Some(self.hdr),
            TargetRef::Ldr => Some(self.ldr),
            TargetRef::Depth => Some(self.depth),
            TargetRef::Frame(i) => self.frame.get(i as usize).copied(),
        }
    }
}

/// The targets one stage renders to, and those it reads (a full-screen
/// stage's inputs, bound as textures 0, 1, ... in its group 0).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TargetSet {
    pub color: Vec<TargetRef>,
    pub depth: Option<TargetRef>,
    pub inputs: Vec<TargetRef>,
}

impl TargetSet {
    /// The colour and depth formats, as a pipeline sees them.
    pub fn formats(&self, formats: &TargetFormats) -> (Vec<Option<wgpu::TextureFormat>>, Option<wgpu::TextureFormat>) {
        (self.color.iter().map(|t| formats.of(*t)).collect(), self.depth.and_then(|t| formats.of(t)))
    }

    /// The id of the set's formats: sets with the same formats share
    /// pipelines.
    pub fn id(&self, formats: &TargetFormats) -> TargetSetId {
        let mut hasher = std::hash::DefaultHasher::new();
        self.formats(formats).hash(&mut hasher);
        TargetSetId(hasher.finish() as u32)
    }
}

/// What a stage clears its targets to; `None` keeps what is there.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClearValues {
    pub color: Option<[f64; 4]>,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
}

/// Which parts a stage draws.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PassFilter {
    #[default]
    All,
    Opaque,
    Transparent,
    Only(PartKind),
}

impl PassFilter {
    pub fn admits(self, kind: PartKind) -> bool {
        match self {
            Self::All => true,
            Self::Opaque => kind == PartKind::Opaque,
            Self::Transparent => kind == PartKind::Transparent,
            Self::Only(part) => kind == part,
        }
    }

    /// Whether the level's Transparents toggle hides this stage.
    pub fn is_transparent(self) -> bool {
        matches!(self, Self::Transparent | Self::Only(PartKind::Transparent | PartKind::TransparentAsDecal | PartKind::ShadowedTransparent))
    }
}

/// What a stage draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Select {
    pub tags: DrawableTags,
    pub pass: PassFilter,
}

/// How a full-screen stage binds the data after its input textures.
/// A device with a smaller uniform limit can draw the same block through
/// a pair of pre-registered read-only storage shaders.
#[derive(Debug, Clone, Copy, Default)]
pub enum FullScreenBinding {
    #[default]
    Uniform,
    Storage,
    UniformOrStorage { rgba: ShaderId, packed: ShaderId },
}

/// What a stage does.
#[derive(Debug, Clone)]
pub enum StageKind {
    /// Draw the selected parts with their materials' passes for the entry.
    Draw,
    /// Halo 4-family BSP transitions. Both draws use the captured mesh byte;
    /// only the imposter inverts the stencil comparison. An object needs no
    /// entry: it draws under its own fade in any stage.
    H4InstanceStipple { bytes: Arc<std::collections::HashMap<u32, u8>>, inverted: bool },
    /// Main-view Halo 3 / ODST cluster parts, indexed by scene instance.
    /// A missing instance key uses its ordinary complete part list.
    Halo3ClusterParts(Arc<std::collections::HashMap<u32, Box<[usize]>>>),
    /// Logical prepass descriptor. Draws record in `OdstStipplePairs`.
    OdstStipplePrepass,
    /// Each faded part's stencil draw followed by its colour draw.
    OdstStipplePairs,
    /// Far Reach instances with both two-pass and single-pass opaque parts.
    ReachMixed { two_pass: Arc<std::collections::HashMap<u32, Arc<[usize]>>>, far: bool },
    /// CE environment passes share the view's visible triangle list.
    CeStructure(Arc<crate::render::render_structure_halo1::surfaces::SurfaceView>),
    CeReceivers(Arc<crate::render::render_structure_halo1::surfaces::ReceiverView>),
    /// Draw with shader constants and texture slots captured when the stage was built.
    /// A material can be shared by multiple views; preparing another view
    /// must not change the bindings in an already queued frame.
    DrawWith {
        constants: Arc<[(&'static str, MemberValue)]>,
        textures: Arc<[(usize, MaterialTexture)]>,
    },
    /// Halo 4-family level composite with LUTs shared by the bloom curve.
    LevelComposite(Arc<crate::render::color_grading_halo4::LevelCompositeBindings>),
    /// The view's shared emitter queries and per-reflection constants.
    H4LevelFlares(Arc<crate::render::render_lens_flares_halo4::H4LevelFlareFrame>),
    /// One full-screen triangle with this fragment shader, reading the
    /// target set's inputs.
    FullScreen(ShaderId),
    /// [`Self::FullScreen`], its fragment shader also reading `constants`
    /// (rows of four floats) as a uniform block at group 0, the binding
    /// after its inputs' (`@binding(<input count>)`): the values a pass
    /// takes anew each frame (an exposure, a place on screen), as the
    /// game's shader constants are, without a new shader each time they
    /// move.
    FullScreenWith { fragment: ShaderId, constants: Arc<[[f32; 4]]> },
    /// Two compiled variants using the same bindings. MCC selects the
    /// bloom curve from the actual scene surface format, even when the
    /// curve samples an intermediate RGBA texture. A pending variant
    /// cannot fall back to a pipeline drawn for the other HDR format.
    FullScreenByHdr {
        rgba: ShaderId,
        packed: ShaderId,
        binding: FullScreenBinding,
        constants: Option<Arc<[[f32; 4]]>>,
    },
    /// Copy target `from` to `to` ([`TargetRef::index`] numbers), one size.
    /// Colour targets copy texel for texel (`copy_texture_to_texture`, one
    /// format). Two targets that both have a depth aspect, of one format or
    /// not (`Depth32FloatStencil8` into `Depth32Float`, or into another
    /// `Depth32FloatStencil8`), are copied by render passes: the depth
    /// aspect always (written as fragment depth, exact between 32-bit float
    /// formats), the stencil aspect too where both have one (else the
    /// destination's stencil is kept). wgpu copies a depth-stencil texture
    /// only whole, between one format, and into a `COPY_DST` texture (the
    /// scene depth is not); the render copy needs the source sampleable and
    /// the destination an attachment, which every target is.
    Copy { from: u32, to: u32 },
    /// Only clear.
    Clear,
}

impl StageKind {
    pub fn is_draw(&self) -> bool {
        matches!(self, Self::Draw | Self::H4InstanceStipple { .. } | Self::Halo3ClusterParts(_) | Self::OdstStipplePairs | Self::ReachMixed { .. } | Self::CeStructure(_) | Self::CeReceivers(_) | Self::DrawWith { .. } | Self::LevelComposite(_) | Self::H4LevelFlares(_))
    }

    pub(crate) fn draw_constants(&self) -> &[(&'static str, MemberValue)] {
        match self {
            Self::DrawWith { constants, .. } => constants,
            Self::LevelComposite(bindings) => &bindings.constants,
            _ => &[],
        }
    }

    pub(crate) fn draw_textures(&self) -> &[(usize, MaterialTexture)] {
        match self {
            Self::DrawWith { textures, .. } => textures,
            Self::LevelComposite(bindings) => &bindings.textures,
            _ => &[],
        }
    }

    /// The ordinary RGBA variant of a full-screen stage.
    pub fn full_screen_shader(&self) -> Option<ShaderId> {
        self.full_screen_shader_for(wgpu::TextureFormat::Rgba16Float)
    }

    pub fn full_screen_shader_for(&self, hdr: wgpu::TextureFormat) -> Option<ShaderId> {
        match self {
            Self::FullScreen(fragment) | Self::FullScreenWith { fragment, .. } => Some(*fragment),
            Self::FullScreenByHdr { rgba, packed, .. } => Some(if hdr == wgpu::TextureFormat::Rg11b10Ufloat { *packed } else { *rgba }),
            _ => None,
        }
    }

    /// Resolve the shader and buffer layout together on the device that
    /// records the draw. The frame may predate a change of adapter.
    pub(crate) fn full_screen_program(
        &self,
        hdr: wgpu::TextureFormat,
        uniform_limit: u64,
    ) -> Option<(ShaderId, Option<wgpu::BufferBindingType>)> {
        let fragment = self.full_screen_shader_for(hdr)?;
        let Some(rows) = self.full_screen_constants() else { return Some((fragment, None)) };
        let storage = Some(wgpu::BufferBindingType::Storage { read_only: true });
        match self {
            Self::FullScreenByHdr { binding: FullScreenBinding::Storage, .. } => Some((fragment, storage)),
            Self::FullScreenByHdr { binding: FullScreenBinding::UniformOrStorage { rgba, packed }, .. }
                if std::mem::size_of_val(rows) as u64 > uniform_limit =>
            {
                let fallback = if hdr == wgpu::TextureFormat::Rg11b10Ufloat { *packed } else { *rgba };
                Some((fallback, storage))
            }
            _ => Some((fragment, Some(wgpu::BufferBindingType::Uniform))),
        }
    }

    /// The constant rows of a full-screen stage, when it takes any.
    pub fn full_screen_constants(&self) -> Option<&[[f32; 4]]> {
        match self {
            Self::FullScreenWith { constants, .. } => Some(constants),
            Self::FullScreenByHdr { constants, .. } => constants.as_deref(),
            _ => None,
        }
    }
}

/// The order a stage draws in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawOrder {
    /// Grouped by pipeline, material and mesh: fewest state changes.
    StateSorted,
    /// Sort layer, then far to near (`stages/sort.rs`).
    BackToFront,
    /// Halo 2's transparent list
    /// ([`transparent_order`](blam_sim::render::render_primitive_halo2::transparent_order)):
    /// a part's passes stay together, and a cluster or instance part with
    /// a plane sorts by the side of it things lie on.
    Halo2Transparents,
    /// Near to far, for a depth prepass.
    FrontToBack,
    /// Halo 4-family shadowed transparency: collect structure instances,
    /// then objects, then sky, keeping each group's submission order.
    /// Stop queuing at `capacity`, before testing whether a shader can draw.
    ShadowedTransparents { capacity: usize },
    /// Reach's static lighting order (`c_player_view::render_static_lighting`,
    /// M `0x140837360`): objects first (`sub_1408845A0`); then
    /// `c_structure_renderer::render_static_lighting` (M `0x14080BE40`)
    /// cluster by cluster, in the order the visible set first reaches each,
    /// the cluster's instanced geometry and then its own structure parts
    /// (`s_visible_structure_part_iterator_two_pass::iterate_all_parts`,
    /// M `0x140809250`); everything else (the sky, `submit_and_render_sky(2)`)
    /// last. Within a group, state sorted.
    ///
    /// The order is what keeps an alpha-tested card's quad off what lies
    /// behind it: the lit pass clips on the albedo target's alpha, and
    /// where the card's albedo pass clipped that holds the surface behind
    /// it, so the card's lit pass shades its whole quad; the surface behind,
    /// drawn later at its own (equal) depth, writes over it again.
    ClusterTwoPass,
}

/// Another camera a stage draws from (a shadow map from the light's
/// camera, a reflection).
#[derive(Debug, Clone)]
pub struct StageView {
    /// The view: the per-draw header, the draw order and every material's
    /// [`DrawContext`](crate::render_methods::render_method_submit::DrawContext)
    /// take it instead of the frame's. Its `size` should be the viewport's.
    pub view: View,
    /// The instances drawn (index and fade), the stage's selection still
    /// applied; `None` draws the frame's visible set.
    pub visible: Option<VisibleSet>,
    /// The pixel rectangle drawn into, `[x, y, width, height]`, inside the
    /// stage's targets; `None` is the whole target. A clear still clears the
    /// whole target.
    pub viewport: Option<[u32; 4]>,
}

/// One stage.
#[derive(Debug, Clone)]
pub struct StageDesc {
    pub name: &'static str,
    pub kind: StageKind,
    pub targets: TargetSet,
    pub clear: Option<ClearValues>,
    pub select: Select,
    pub entry: EntryName,
    pub order: DrawOrder,
    /// State that replaces every pass's own (a wireframe, a prepass).
    pub state_override: Option<PassState>,
    /// The stencil reference set after the pass begins (wgpu's default is
    /// 0); a pass state's stencil compare and replace use it.
    pub stencil_reference: u32,
    /// Attach the depth target read-only (depth and stencil), so the
    /// stage's passes can sample it ([`MaterialTexture::frame`](crate::render_methods::render_method_submit::MaterialTexture::frame)
    /// of the depth target) while still testing against it. Every pass then
    /// draws with depth writes and stencil writes off; a depth or stencil
    /// clear is refused.
    pub depth_read_only: bool,
    /// Draw from another camera; `None` is the frame's view.
    pub view: Option<Arc<StageView>>,
    /// The blend constant (`BlendFactor::Constant`) set after the pass
    /// begins; `None` leaves wgpu's 0. A material's own
    /// (`MaterialPasses::blend_constant`) replaces it for its draws.
    pub blend_constant: Option<[f64; 4]>,
    /// The pixels the stage draws into, `[x, y, width, height]`, top-left
    /// origin (wgpu's; GL's scissor `y` is `height - (y + h)` here), in the
    /// stage's targets; `None` draws anywhere. Set with `set_scissor_rect`
    /// after the pass begins, so every draw of a [`StageKind::Draw`] stage
    /// and a [`StageKind::FullScreen`] stage's triangle are cut to it.
    /// Clamped to the targets (as GL's scissor box past the framebuffer just
    /// clips) and intersected with [`StageView::viewport`] where both are
    /// set; empty after that, the stage clears but draws nothing. A clear is
    /// never scissored (wgpu's load-op clears the whole target), and a
    /// [`StageKind::Copy`] ignores it.
    pub scissor: Option<[u32; 4]>,
}

impl StageDesc {
    pub(crate) fn h4_stipple_byte(&self, instance: u32) -> Option<(u8, bool)> {
        let StageKind::H4InstanceStipple { bytes, inverted } = &self.kind else { return None };
        bytes.get(&instance).map(|&byte| (byte, *inverted))
    }

    pub(crate) fn h4_stipple_reference(&self, instance: u32, material_reference: Option<u32>) -> Option<u32> {
        let (byte, inverted) = self.h4_stipple_byte(instance)?;
        let bits = if inverted { 0xA0 } else { material_reference.unwrap_or(self.stencil_reference) };
        Some(crate::decorators::decorators_halo4::h4_fade_value(byte, bits))
    }

    /// The exact bytes submitted for a draw. Interface offsets are relative
    /// to the material block, whether or not the pass uses the common header.
    #[cfg(test)]
    pub(crate) fn draw_block(&self, material: &dyn MaterialPasses, draw: &DrawContext<'_>, header: &[u8]) -> Vec<u8> {
        let (prefix, bytes) = self.draw_block_parts(material, draw, header);
        [prefix, &bytes].concat()
    }

    pub(crate) fn draw_block_parts<'a>(&self, material: &dyn MaterialPasses, draw: &DrawContext<'_>, header: &'a [u8]) -> (&'a [u8], Vec<u8>) {
        if let StageKind::H4LevelFlares(flares) = &self.kind
            && let Some(block) = flares.block(draw.instance)
        {
            return (&[], block);
        }
        let (prefix, mut bytes) = match material.draw_block(self.entry, draw) {
            Some(block) => (&[][..], block),
            None => (header, material.draw_uniforms(self.entry, draw)),
        };
        if let Some(layout) = draw.pass.interface.as_ref().and_then(|interface| interface.block.as_ref()) {
            for (name, value) in self.kind.draw_constants() {
                if let Some(member) = layout.members.iter().find(|member| member.name == *name) {
                    write_member(&mut bytes, member, value);
                }
            }
        }
        (prefix, bytes)
    }
}

impl Default for StageDesc {
    /// A stage that clears nothing and draws nothing: fill in what differs.
    fn default() -> Self {
        Self {
            name: "stage",
            kind: StageKind::Clear,
            targets: TargetSet::default(),
            clear: None,
            select: Select { tags: DrawableTags(0), pass: PassFilter::All },
            entry: EntryName(""),
            order: DrawOrder::StateSorted,
            state_override: None,
            stencil_reference: 0,
            depth_read_only: false,
            view: None,
            blend_constant: None,
            scissor: None,
        }
    }
}

/// A frame: its targets and stages, in order.
#[derive(Debug, Clone, Default)]
pub struct FrameDesc {
    pub targets: Vec<TargetDesc>,
    pub stages: Vec<StageDesc>,
    /// Shader stages the frame's stages name (full-screen shaders with
    /// constants baked in), registered by `run_frame` before it draws.
    pub shaders: Vec<ShaderStage>,
}

impl FrameDesc {
    /// MCC levels keep the packed accumulation through static lighting,
    /// transparents and post: surface 12 in H4/H2AMP, and surface 15 in
    /// Reach (Sapien `0x140B83390`, default `0x1423C6104 = 1`). Halo 3's and
    /// ODST's surface 15 is 8-bit sRGB (Halo 3 Sapien table `0x141610F20`,
    /// ODST Sapien `0x1416F7790`): it holds light up to 1, and the dark
    /// target beside it holds the rest.
    /// Debug and standalone object frames keep their own RGBA target.
    pub fn hdr_format(&self, gpu: &crate::rasterizer::Gpu) -> wgpu::TextureFormat {
        self.hdr_format_for_device(gpu.packed_hdr_targets())
    }

    fn hdr_format_for_device(&self, packed_hdr_targets: bool) -> wgpu::TextureFormat {
        use crate::render::views::render_player_view::STATIC_LIGHTING as H3_STATIC_LIGHTING;
        use crate::render::views::render_player_view_halo4::STATIC_LIGHTING as H4_STATIC_LIGHTING;
        use crate::render::views::render_player_view_reach::STATIC_LIGHTING as REACH_STATIC_LIGHTING;
        let lights_with = |entries: &[EntryName]| self.stages.iter().any(|s| entries.contains(&s.entry) && s.targets.color.contains(&TargetRef::Hdr));
        if lights_with(&[H3_STATIC_LIGHTING]) {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else if packed_hdr_targets && lights_with(&[H4_STATIC_LIGHTING, REACH_STATIC_LIGHTING]) {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            wgpu::TextureFormat::Rgba16Float
        }
    }

    /// Add full-screen `stage`, whose shader the frame already registers,
    /// unless a stage here asks for the same pipeline (a loading pass's
    /// variants, many of them alike).
    pub(crate) fn add_full_screen_variant(&mut self, stage: StageDesc) {
        let shader = stage.kind.full_screen_shader();
        if !self.stages.iter().any(|known| {
            known.kind.full_screen_shader() == shader && known.targets == stage.targets
                && known.state_override == stage.state_override && known.depth_read_only == stage.depth_read_only
        }) {
            self.stages.push(stage);
        }
    }

    /// The frame target named `name` (its first, if two share a name).
    pub fn target_named(&self, name: &str) -> Option<TargetRef> {
        self.targets.iter().position(|t| t.name == name).map(|i| TargetRef::Frame(i as u32))
    }

    /// Frame target `index`'s size at scene size `scene`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn target_size(&self, index: u32, scene: [u32; 2]) -> Option<[u32; 2]> {
        self.target_layout(scene, true).get(index as usize).map(|&(_, size, _)| size)
    }

    /// For each frame target, how many earlier ones share its format and
    /// size: with the format and size, what keeps two targets of one format
    /// apart in the frame buffers. Uses the declared formats.
    pub fn target_ordinals(&self, scene: [u32; 2]) -> Vec<u32> {
        self.target_layout(scene, true).into_iter().map(|(_, _, nth)| nth).collect()
    }

    /// Layout for a view using the preferred HDR format on this device.
    pub fn targets_for_gpu(&self, gpu: &crate::rasterizer::Gpu, scene: [u32; 2]) -> Vec<(wgpu::TextureFormat, [u32; 2], u32)> {
        self.resolved_layout(scene, gpu.unorm16_targets(), self.hdr_format(gpu))
    }

    /// Format, extent and cache ordinal for submission and readback, even
    /// for a retained scene or an explicit RGBA control on a capable GPU.
    pub fn targets_for_output(&self, gpu: &crate::rasterizer::Gpu, out: &crate::rasterizer::SceneTargets) -> Vec<(wgpu::TextureFormat, [u32; 2], u32)> {
        self.resolved_layout(out.size, gpu.unorm16_targets(), out.hdr.format)
    }

    pub(crate) fn target_layout(&self, scene: [u32; 2], unorm16_targets: bool) -> Vec<(wgpu::TextureFormat, [u32; 2], u32)> {
        self.resolved_layout(scene, unorm16_targets, wgpu::TextureFormat::Rgba16Float)
    }

    /// Count ordinals after resolving formats: both substitution paths
    /// can make targets share a format and size without sharing a texture.
    fn resolved_layout(&self, scene: [u32; 2], unorm16_targets: bool, hdr: wgpu::TextureFormat) -> Vec<(wgpu::TextureFormat, [u32; 2], u32)> {
        // Only direct, full-resolution copies follow the backing format.
        // Downsamples, bloom, fog, and unblended RGBA probes retain alpha.
        let mut copies = Vec::new();
        if hdr != wgpu::TextureFormat::Rgba16Float {
            for stage in &self.stages {
                if let StageKind::Copy { from, to } = stage.kind {
                    match (TargetRef::from_index(from), TargetRef::from_index(to)) {
                        (TargetRef::Hdr, TargetRef::Frame(i)) | (TargetRef::Frame(i), TargetRef::Hdr) => copies.push(i as usize),
                        _ => {}
                    }
                }
            }
        }
        let mut counts = std::collections::HashMap::new();
        let compact_ssao = super::render_lightmap_shadows_reach::compact_ssao_targets(self, scene);
        self.targets
            .iter()
            .enumerate()
            .map(|(index, target)| {
                let size = compact_ssao.iter().flatten().find(|&&(at, _)| at == index)
                    .map_or_else(|| target.size_at(scene), |&(_, size)| size);
                let format = if target.format == wgpu::TextureFormat::Rgba16Float && size == scene && copies.contains(&index) {
                    hdr
                } else {
                    crate::sky_atm::light_shafts_halo4::shaft_target_format(target, unorm16_targets)
                };
                let next = counts.entry((format, size)).or_insert(0);
                let nth = *next;
                *next += 1;
                (format, size, nth)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_world_accumulation_and_its_copy_follow_the_device() {
        use crate::render::views::render_player_view_reach::{ALBEDO_TARGET, BLOOM_SMALL, NORMAL_TARGET, SCENE_COPY_TARGET, reach_level_frame};
        use wgpu::TextureFormat::{Rg11b10Ufloat, Rgb10a2Unorm, Rgba8UnormSrgb, Rgba16Float};

        let size = [800, 600];
        let mut frame = reach_level_frame(ShaderId(1), Vec::new());
        frame.stages.push(StageDesc {
            kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: SCENE_COPY_TARGET.index() },
            ..StageDesc::default()
        });
        for (capable, expected) in [(true, Rg11b10Ufloat), (false, Rgba16Float)] {
            let hdr = frame.hdr_format_for_device(capable);
            assert_eq!(hdr, expected);
            let layout = frame.resolved_layout(size, true, hdr);
            let format = |target: TargetRef| match target {
                TargetRef::Frame(i) => layout[i as usize].0,
                _ => unreachable!(),
            };
            assert_eq!(format(SCENE_COPY_TARGET), expected, "surface 15 and its alternate specialization agree");
            assert_eq!(format(ALBEDO_TARGET), Rgba8UnormSrgb);
            assert_eq!(format(NORMAL_TARGET), Rgb10a2Unorm);
            assert_eq!(format(BLOOM_SMALL), Rgba16Float, "bloom keeps its intensity alpha");
        }
        assert_eq!(FrameDesc::default().hdr_format_for_device(true), Rgba16Float, "no level lighting stage");
    }

    /// Halo 3's and ODST's lit targets are the games' own on every device:
    /// surface 15 and the copy the water and the distortion read are 8-bit
    /// sRGB; surface 16, the dark target, is 8-bit sRGB in Halo 3 (Sapien
    /// table `0x141610F20`) and linear `R10G10B10A2` in ODST (Sapien table
    /// `0x1416F7790`). The control is the float stand-in a test draws into,
    /// whose copy stays float.
    #[test]
    fn halo3_and_odst_levels_light_the_games_own_targets() {
        use crate::render::screen_postprocess::PostChainOf as _;
        use crate::render::views::render_player_view::{DARK_TARGET, SCENE_COPY, halo3_frame};
        use crate::render::views::render_player_view_odst::{OdstFrameExtras, odst_frame};
        use blam_sim::render::camera_fx_settings::CameraFxValues;
        use wgpu::TextureFormat::{Rgb10a2Unorm, Rgba8UnormSrgb, Rgba16Float};

        let post = CameraFxValues::default().post_chain();
        let frames = [
            ("Halo 3", halo3_frame(&post, &[], &[]), Rgba8UnormSrgb),
            ("ODST", odst_frame(&post, &[], &[], &OdstFrameExtras::default()).0, Rgb10a2Unorm),
        ];
        for (game, mut frame, dark) in frames {
            frame.stages.push(StageDesc {
                kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: SCENE_COPY.index() },
                ..StageDesc::default()
            });
            let format = |hdr, target: TargetRef| match target {
                TargetRef::Frame(i) => frame.resolved_layout([800, 600], true, hdr)[i as usize].0,
                _ => unreachable!(),
            };
            for packed in [true, false] {
                assert_eq!(frame.hdr_format_for_device(packed), Rgba8UnormSrgb, "{game}'s main target");
            }
            assert_eq!(format(Rgba8UnormSrgb, SCENE_COPY), Rgba8UnormSrgb, "{game}'s scene copy");
            assert_eq!(format(Rgba8UnormSrgb, DARK_TARGET), dark, "{game}'s dark target");
            assert_eq!(format(Rgba16Float, SCENE_COPY), Rgba16Float, "{game}, control");
        }
    }

    #[test]
    fn only_direct_scene_copies_take_the_packed_format() {
        use wgpu::TextureFormat::{Rg11b10Ufloat, Rgba16Float};
        let frame = FrameDesc {
            targets: vec![
                crate::render::render_water_halo4::water_scene_copy_target(),
                crate::render::render_water_h2a::underwater_copy_target(),
                TargetDesc::default(),
                TargetDesc::divided("bloom", Rgba16Float, 2),
            ],
            stages: [0, 1].map(|i| StageDesc {
                kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: TargetRef::Frame(i).index() },
                ..Default::default()
            }).to_vec(),
            ..Default::default()
        };
        let size = [1230, 784];
        assert_eq!(frame.resolved_layout(size, true, Rg11b10Ufloat), [
            (Rg11b10Ufloat, size, 0), (Rg11b10Ufloat, size, 1),
            (Rgba16Float, size, 0), (Rgba16Float, [615, 392], 0),
        ]);
        assert_eq!(frame.resolved_layout(size, false, Rgba16Float), [
            (Rgba16Float, size, 0), (Rgba16Float, size, 1),
            (Rgba16Float, size, 2), (Rgba16Float, [615, 392], 0),
        ]);
    }

    #[test]
    fn shaft_target_layout_follows_each_device_without_aliasing() {
        use blam_tags::game::GameId;
        use crate::sky_atm::light_shafts_halo4::shaft_targets;
        use wgpu::TextureFormat::{Rgba8Unorm, Rgba16Unorm};

        let frame_for = |game| FrameDesc {
            targets: [
                TargetDesc::divided("bloom quarter size", Rgba8Unorm, 4),
                TargetDesc::divided("unrelated UNORM16 target", Rgba16Unorm, 4),
            ].into_iter().chain(shaft_targets(game)).collect(),
            ..FrameDesc::default()
        };
        let size = [1000, 800];
        let frame = frame_for(GameId::Halo4);
        let expected_native = [
            (Rgba8Unorm, [250, 200], 0),
            (Rgba16Unorm, [250, 200], 0),
            (Rgba16Unorm, [500, 400], 0),
            (Rgba16Unorm, [250, 200], 1),
            (Rgba8Unorm, [250, 200], 1),
        ];
        let expected_fallback = [
            (Rgba8Unorm, [250, 200], 0),
            (Rgba16Unorm, [250, 200], 0),
            (Rgba8Unorm, [500, 400], 0),
            (Rgba8Unorm, [250, 200], 1),
            (Rgba8Unorm, [250, 200], 2),
        ];

        assert_eq!(frame.target_layout(size, true), expected_native);
        assert_eq!(frame.target_layout(size, false), expected_fallback);
        assert_eq!(frame.target_layout(size, true), expected_native, "another device did not change the retained frame");
        let h2amp = frame_for(GameId::Halo2Amp);
        assert_eq!(h2amp.target_layout(size, true), expected_fallback);
        assert_eq!(h2amp.target_layout(size, false), expected_fallback);
    }

    #[test]
    fn divided_targets_follow_the_scene() {
        let frame = FrameDesc { targets: vec![TargetDesc::divided("half", wgpu::TextureFormat::Rgba16Float, 2), TargetDesc::divided("whole", wgpu::TextureFormat::Rgba16Float, 1)], ..FrameDesc::default() };
        assert_eq!(frame.target_size(0, [1001, 700]), Some([501, 350]), "500.5 rounds up");
        assert_eq!(frame.target_size(0, [1, 1]), Some([1, 1]), "never empty");
        assert_eq!(frame.target_size(1, [640, 360]), Some([640, 360]));
        // The control: a fixed size ignores the scene.
        assert_eq!(TargetDesc { name: "fixed", format: wgpu::TextureFormat::Rgba16Float, size: Some([8, 8]) }.size_at([640, 360]), [8, 8]);
        assert_eq!(frame.target_ordinals([640, 360]), vec![0, 0], "320×180 and 640×360 are two sizes");
    }

    #[test]
    fn target_numbers_round_trip_and_sets_hash_by_format() {
        for target in [TargetRef::Hdr, TargetRef::Ldr, TargetRef::Depth, TargetRef::Frame(4)] {
            assert_eq!(TargetRef::from_index(target.index()), target);
        }
        let frame = FrameDesc {
            targets: vec![TargetDesc { name: "extra", format: wgpu::TextureFormat::Rgba16Float, size: None }],
            stages: Vec::new(),
            shaders: Vec::new(),
        };
        let formats = TargetFormats::scene(&frame);
        let hdr = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let extra = TargetSet { color: vec![TargetRef::Frame(0)], ..hdr.clone() };
        let ldr = TargetSet { color: vec![TargetRef::Ldr], ..hdr.clone() };
        assert_eq!(hdr.id(&formats), extra.id(&formats), "the same formats share pipelines");
        assert_ne!(hdr.id(&formats), ldr.id(&formats));
        let no_depth = TargetSet { depth: None, ..hdr.clone() };
        assert_ne!(hdr.id(&formats), no_depth.id(&formats));
        assert!(PassFilter::Opaque.admits(PartKind::Opaque) && !PassFilter::Opaque.admits(PartKind::Transparent));
    }

    #[test]
    fn frame_targets_of_one_format_stay_apart_and_are_found_by_name() {
        let float = |name| TargetDesc { name, format: wgpu::TextureFormat::Rgba16Float, size: None };
        let frame = FrameDesc {
            targets: vec![
                float("albedo"),
                float("normal"),
                TargetDesc { name: "shadow", format: wgpu::TextureFormat::Depth32Float, size: Some([512, 512]) },
                float("scene copy"),
                // The same format at another size is another texture anyway.
                TargetDesc { name: "small", format: wgpu::TextureFormat::Rgba16Float, size: Some([64, 64]) },
            ],
            stages: Vec::new(),
            shaders: Vec::new(),
        };
        assert_eq!(frame.target_ordinals([1280, 720]), vec![0, 1, 0, 2, 0], "albedo, normal and the copy are three textures");
        // At a scene size of 64 × 64 the small one joins them.
        assert_eq!(frame.target_ordinals([64, 64]), vec![0, 1, 0, 2, 3]);
        assert_eq!(frame.target_named("normal"), Some(TargetRef::Frame(1)));
        assert_eq!(frame.target_named("scene copy"), Some(TargetRef::Frame(3)));
        assert_eq!(frame.target_named("depth_buffer"), None);
        assert_eq!(frame.target_size(2, [1280, 720]), Some([512, 512]));
        assert_eq!(frame.target_size(0, [1280, 720]), Some([1280, 720]));
        assert_eq!(frame.target_size(9, [1280, 720]), None);
    }
}
