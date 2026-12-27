//! The HUD's shader passes as the rasterizer draws them, under the binding
//! convention ([`blam_shade::interface`]).
//!
//! - **Halo 3, ODST and Reach** draw through the kit's own HUD shaders
//!   (`chud_meter`), which the shader library knows as shaders of the engine.
//! - **Halo 2 and CE** draw through the kit's own too: Halo 2's
//!   `pixel_shaders_dx9` over the `screen` vertex shader, CE's `shaders\\fx`
//!   over `screen.vsh`, `screen2.vsh` or `convolution.vsh`. Their vertices come
//!   placed on the screen ([`HudPass::placed`]).
//! - **Bitmaps** ([`Look::Bitmaps`](super::chud_draw::Look)) draw each bitmap as
//!   it is, bent through the curvature by `BITMAPS_VERTEX`. This look is the
//!   app's, for every game and without the kit's shader source. No one
//!   shader of the games draws it: Halo 3's and Reach's read a bitmap's channels
//!   as masks for the widget's colors (`chud_simple`: green picks one of two,
//!   blue adds a third).
//!   [`Look::Game`](super::chud_draw::Look) never falls back to it.
//!
//! Every vertex stage also reads the HUD's own block (`HUD_BLOCK`): its
//! placement, for our vertex stage, and [`HudVertex::clip`], which every stage
//! applies last. A host may draw the whole screen where it reaches past the
//! window's edges (zoomed in), and a wgpu viewport can't reach past them,
//! so the stage maps the whole screen's clip space onto the part in view.

use std::fmt::Write as _;
use std::sync::{Arc, LazyLock};

use blam_shade::hlsl::wgpu_layout::{attribute_location, varying_location};
use blam_shade::interface::{Attribute, BlockLifetime, SamplerBinding, TextureBinding, TextureKind, ValueType, WgpuInterface, sampler_binding, texture_binding};
use blam_shade::shader_library::{EngineShaderId, PassRequest, TranslatedPass};
use blam_shade::stage::{ShaderStage, StageSource};
use blam_tags::game::GameId;
use blam_tags::render_method::Gen3Dialect;

/// Constants of a vertex stage, by register.
pub type Registers = &'static [(u32, [f32; 4])];

/// A HUD pass, ready for a pipeline.
pub struct HudPass {
    pub vertex: Arc<ShaderStage>,
    pub pixel: Arc<ShaderStage>,
    /// The pass's own bindings and the vertex stage's attributes. The HUD's
    /// own block is not in it.
    pub interface: Arc<WgpuInterface>,
    /// Its vertices are sent in clip space, placed on the whole screen,
    /// with the bitmap's own texture coordinates and the widget's vertex
    /// color, as Halo 2 (white) and CE send theirs; else across the sprite, 0
    /// to 1.
    pub placed: bool,
    /// What the vertex stage of a placed pass reads: it leaves the vertices
    /// where they are. A widget can give rows of its own in their place.
    pub vertex_registers: Registers,
    /// The register of a texture that is sampled without a filter.
    pub point_sampled: Option<u32>,
}

/// The lifetime whose place in the uniform group the HUD's own block takes: no
/// pass of the HUD stands for an object.
pub const HUD_LIFETIME: BlockLifetime = BlockLifetime::Object;

/// The HUD's own block: what [`HudVertex`] writes. Its binding is
/// [`HUD_LIFETIME`]'s.
const HUD_BLOCK: &str = "layout(std140, set = 3, binding = 2) uniform HudVertex {
    vec4 clip;
    vec4 screen_size;
    vec4 scale_and_offset;
    vec4 transform1;
    vec4 transform2;
    vec4 texture_transform;
    vec4 basis_01;
    vec4 basis_23;
    vec4 basis_45;
    vec4 basis_67;
    vec4 basis_8;
} hud;
";

/// The HUD's own block's values, in `HUD_BLOCK`'s order.
#[derive(Clone, Copy, Default)]
pub struct HudVertex {
    /// The whole screen's clip space onto the part in view: `xy` the
    /// scale, `zw` the offset.
    pub clip: [f32; 4],
    /// The rest as the game's uniforms of the same names (`chud_*`).
    pub screen_size: [f32; 4],
    pub scale_and_offset: [f32; 4],
    pub transform1: [f32; 4],
    pub transform2: [f32; 4],
    pub texture_transform: [f32; 4],
    /// The curvature's nine points, two a row. The last row has one, and in
    /// its `z` the widget's fade, for our own pixel stage.
    pub basis: [[f32; 4]; 5],
}

/// `HUD_BLOCK`'s size in bytes: eleven rows of 16.
pub const HUD_BLOCK_BYTES: u64 = 176;

impl HudVertex {
    /// The block's bytes.
    pub fn bytes(&self) -> Vec<u8> {
        let rows = [
            self.clip,
            self.screen_size,
            self.scale_and_offset,
            self.transform1,
            self.transform2,
            self.texture_transform,
        ];
        rows.iter().chain(&self.basis).flatten().flat_map(|value| value.to_ne_bytes()).collect()
    }
}

/// What every vertex stage does last: [`HudVertex::clip`], and a depth
/// inside wgpu's range (0 to 1, where GL's runs from -1).
const FIT_CLIP: &str = "    gl_Position.xy = gl_Position.xy * hud.clip.xy + hud.clip.zw * gl_Position.w;
    gl_Position.z = 0.5 * gl_Position.w;
";

/// `vertex`'s text with the HUD's block and [`FIT_CLIP`] after its own `main`,
/// its y turned back first when it was `turned`.
fn fitted(vertex: &ShaderStage, turned: bool) -> Result<Arc<ShaderStage>, String> {
    let StageSource::Glsl { source, fragment: false } = vertex.source() else {
        return Err("a HUD's vertex stage is no translated one".to_owned());
    };
    let (version, rest) = source.split_once('\n').ok_or("an empty vertex stage")?;
    if !rest.contains("void main()") {
        return Err("a vertex stage with no main".to_owned());
    }
    let turn = if turned { "    gl_Position.y = -gl_Position.y;\n" } else { "" };
    let rest = rest.replacen("void main()", "void hud_stage_main()", 1);
    let text = format!("{version}\n{HUD_BLOCK}{rest}\nvoid main() {{\n    hud_stage_main();\n{turn}{FIT_CLIP}}}\n");
    Ok(ShaderStage::new("hud vertex", StageSource::Glsl { source: text.into(), fragment: false }, "main"))
}

impl HudPass {
    /// A Halo 3, ODST or Reach HUD shader, which places its vertices itself.
    pub fn of_engine(pass: &TranslatedPass) -> Result<Self, String> {
        Self::of(pass, None, None)
    }

    /// A pass of Halo 2's or CE's, whose vertices the game sends already
    /// placed on the screen. Its vertex stage is linked with the engine's y
    /// turn (its targets keep GL's rows; a HUD's don't), which is turned
    /// back.
    pub fn of_placed(pass: &TranslatedPass, vertex_registers: Registers, point_sampled: Option<u32>) -> Result<Self, String> {
        Self::of(pass, Some(vertex_registers), point_sampled)
    }

    fn of(pass: &TranslatedPass, placed: Option<Registers>, point_sampled: Option<u32>) -> Result<Self, String> {
        let interface = &pass.interface;
        if interface.block(HUD_LIFETIME).is_some() {
            return Err("a HUD pass that reads an object".to_owned());
        }
        if !interface.buffers.is_empty() {
            return Err("a HUD pass that reads storage buffers".to_owned());
        }
        if let Some(texture) = interface.textures.iter().find(|texture| texture.kind != TextureKind::D2) {
            return Err(format!("a {:?} texture, {}", texture.kind, texture.name));
        }
        Ok(Self {
            vertex: fitted(&pass.vertex, placed.is_some())?,
            pixel: pass.fragment.clone().ok_or("a HUD pass with no pixel stage")?,
            interface: Arc::clone(interface),
            placed: placed.is_some(),
            vertex_registers: placed.unwrap_or_default(),
            point_sampled,
        })
    }
}

pub(super) fn engine_request(game: Option<GameId>, file: &str) -> Option<PassRequest> {
    let dialect = match game? {
        GameId::Halo3 | GameId::Halo3Odst => Gen3Dialect::Halo3,
        GameId::HaloReach | GameId::CampaignEvolved => Gen3Dialect::Reach,
        GameId::Halo4 | GameId::Halo2Amp => Gen3Dialect::Halo4,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo5 | GameId::HaloCeSpeartest => return None,
    };
    Some(PassRequest::Engine { shader: EngineShaderId::named(dialect, file)?, case: 0 })
}

/// The vertex attributes of [`BITMAPS_VERTEX`].
fn attributes() -> Vec<Attribute> {
    ["POSITION0", "TEXCOORD0"]
        .iter()
        .filter_map(|semantic| {
            let location = attribute_location(semantic)?;
            Some(Attribute { semantic: (*semantic).to_owned(), location, ty: ValueType::Vec2 })
        })
        .collect()
}

/// A vertex stage's head: its version, the HUD's block, its two attributes.
fn vertex_head() -> String {
    let mut head = format!("#version 450 core\n{HUD_BLOCK}");
    for attribute in attributes() {
        let _ = writeln!(head, "layout(location = {}) in vec2 a_{};", attribute.location, attribute.semantic);
    }
    head
}

/// The varying at `semantic`'s location.
fn varying(ty: &str, name: &str, semantic: &str) -> String {
    format!("layout(location = {}) out {ty} {name};\n", varying_location(semantic).unwrap_or_default())
}

/// [`Look::Bitmaps`](super::chud_draw::Look): the quad placed as the HUD's own
/// vertex shader places it, bent through the curvature's basis as the
/// game's shaders bend it (a flat basis leaves it as it is).
static BITMAPS_VERTEX: LazyLock<String> = LazyLock::new(|| {
    let mut source = vertex_head();
    source.push_str(&varying("vec4", "v_tc0", "TEXCOORD0"));
    source.push_str(
        "void main() {
    vec4 local = vec4(a_POSITION0, 0.0, 1.0);
    vec2 share = vec2(dot(local, hud.transform1), dot(local, hud.transform2)) / hud.screen_size.zw;
    float x = 2.0 * share.x - 1.0;
    float y = 2.0 * share.y - 1.0;
    vec2 bent = x * x * y * y * hud.basis_01.xy + x * x * y * hud.basis_01.zw
        + x * x * hud.basis_23.xy + x * y * y * hud.basis_23.zw
        + x * y * hud.basis_45.xy + x * hud.basis_45.zw
        + y * y * hud.basis_67.xy + y * hud.basis_67.zw + hud.basis_8.xy;
    vec2 pixel = hud.scale_and_offset.xz + hud.scale_and_offset.yw * (1.0 + bent);
    gl_Position = vec4(2.0 * pixel.x / hud.screen_size.x - 1.0, 1.0 - 2.0 * pixel.y / hud.screen_size.y, 0.0, 1.0);
    v_tc0 = vec4(a_TEXCOORD0 * hud.texture_transform.xy + hud.texture_transform.zw, 0.0, 1.0);
",
    );
    source.push_str(FIT_CLIP);
    source.push_str("}\n");
    source
});

/// [`Look::Bitmaps`](super::chud_draw::Look)' pixel stage: the bitmap's own
/// color, faded by the widget's alpha ([`HudVertex::basis`]).
static BITMAPS_PIXEL: LazyLock<String> = LazyLock::new(|| {
    format!(
        "#version 450 core
{HUD_BLOCK}layout(set = 1, binding = {}) uniform texture2D s0;
layout(set = 1, binding = {}) uniform sampler s0_sampler;
layout(location = {}) in vec4 v_tc0;
layout(location = 0) out vec4 out_color;
void main() {{
    vec4 color = texture(sampler2D(s0, s0_sampler), v_tc0.xy);
    out_color = vec4(color.rgb, color.a * hud.basis_8.z);
}}
",
        texture_binding(0),
        sampler_binding(0),
        varying_location("TEXCOORD0").unwrap_or_default(),
    )
});

/// `BITMAPS_PIXEL` over `BITMAPS_VERTEX`.
pub static BITMAPS_PASS: LazyLock<Arc<HudPass>> = LazyLock::new(|| {
    let stage = |label, text: &str, fragment| ShaderStage::new(label, StageSource::Glsl { source: text.into(), fragment }, "main");
    Arc::new(HudPass {
        vertex: stage("hud vertex", &BITMAPS_VERTEX, false),
        pixel: stage("hud bitmap", &BITMAPS_PIXEL, true),
        interface: Arc::new(WgpuInterface {
            textures: vec![TextureBinding { name: "s0".to_owned(), kind: TextureKind::D2, binding: texture_binding(0), sampler_slot: 0 }],
            samplers: vec![SamplerBinding { slot: 0, binding: sampler_binding(0) }],
            attributes: attributes(),
            ..WgpuInterface::default()
        }),
        placed: false,
        vertex_registers: &[],
        point_sampled: None,
    })
});

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::hlsl::emit::Stage;
    use blam_shade::hlsl::naga_check::naga_check;
    use blam_shade::interface::UNIFORM_GROUP;

    /// The HUD's own pass is GLSL naga reads, and its block is where the
    /// rasterizer binds it, of the size [`HudVertex::bytes`] writes.
    #[test]
    fn the_huds_own_pass_validates() {
        for (stage, kind) in [(&BITMAPS_PASS.vertex, Stage::Vertex), (&BITMAPS_PASS.pixel, Stage::Pixel)] {
            let text = stage.source().text();
            naga_check(text, kind).unwrap_or_else(|error| panic!("{error}\n{text}"));
        }
        assert!(HUD_BLOCK.contains(&format!("set = {UNIFORM_GROUP}, binding = {})", HUD_LIFETIME.binding())));
        assert_eq!(HudVertex::default().bytes().len() as u64, HUD_BLOCK_BYTES);
    }

    /// A translated stage keeps its version line first and its own `main` in
    /// full; a placed one is turned back before the clip is fitted.
    #[test]
    fn a_fitted_stage_runs_its_own_main_first() {
        let own = "#version 450 core\nlayout(location = 0) in vec4 a;\nvoid main() {\n    gl_Position = a;\n}\n";
        let stage = ShaderStage::new("test", StageSource::Glsl { source: own.into(), fragment: false }, "main");
        for turned in [false, true] {
            let made = fitted(&stage, turned).unwrap();
            let text = made.source().text();
            naga_check(text, Stage::Vertex).unwrap_or_else(|error| panic!("{error}\n{text}"));
            assert_eq!(text.matches("gl_Position.y = -gl_Position.y;").count(), usize::from(turned));
        }
        let pixel = ShaderStage::new("test", StageSource::Glsl { source: own.into(), fragment: true }, "main");
        assert!(fitted(&pixel, false).is_err());
    }
}
