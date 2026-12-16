//! Halo 2's dx9 passes as wgpu stages (H2-B): the GL preview's own vertex
//! stage text (`dx9/stage`, `Dx9VertexStage::source`) and its translated
//! pixel stage (`shader_translate::h2`, the `Dx9DrawPass`'s fragment),
//! rewritten for the binding convention (`blam_shade::interface`) and
//! linked into one pass with one uniform block (the text is blam-shade's,
//! `link_dx9`; this module holds the stages the renderer compiles).
//!
//! What the rewrite does, and nothing more, so the GL preview stays the
//! pixel oracle of the same text:
//!
//! - **Uniforms.** Every loose `uniform` of either stage becomes a member of
//!   one std140 block (`hlsl_Params`, group 0 binding 0), declared alike in
//!   both stages, with the executor's 96-byte header first
//!   (`HEADER_MEMBERS`): view-projection, eye, params.
//! - **Attributes and varyings.** The vertex stage's `a_*` inputs sit at the
//!   fixed locations of their semantics (`core::hlsl::wgpu`), its `v_*`
//!   outputs at the locations the pixel stage's inputs have
//!   (`H2_VARYINGS`, the same table `shader_translate::h2` uses). The GL
//!   prelude's own outputs (`v_uv`, `v_normal`, ...), which no pass reads,
//!   become private globals.
//! - **Clip space.** `gl_Position = clip_position(...)` becomes
//!   [`BABOON_CLIP`]: under the object view's `GlFixup` (header `params.x`)
//!   the GL preview's own projection with the reversed-depth fix-up
//!   `z = (w - z) / 2`; under the level view's `Direct` depth the header's
//!   view-projection. Then the pass's decal bias (`baboon_depth_bias`, the
//!   GL `polygon_offset` of `depth_bias × DEPTH_UNITS`, which moves window
//!   depth by `depth_bias`; reversed depth moves it the other way), then the
//!   y turn every renderer stage makes (FrontFace `Cw`). The turn keeps the
//!   targets in GL's rows, so a varying computed from `gl_Position` (the
//!   texaccum and frame-copy reads) must read GL's clip: every pass, the
//!   object path's ([`pass_stages`], SW-H2CE) and the level path's
//!   ([`level_pass_stages`], [`link`], F3-H2CE), turns after the GL `main`
//!   (`ClipTurn::AfterMain`); read after the turn it would land on the
//!   mirror row (`1 − v`). `ClipTurn::InClip` is kept for the tests'
//!   control.
//!
//! - **PRT** (SW-H2b): the PRT stages' cluster and weights inputs are rows
//!   of `H2_ATTRIBUTES` (`TEXCOORD1`, `TEXCOORD2`: the level's world
//!   lightmap inputs' locations, which no object stage reads), fed by the
//!   object mesh's PRT stream (`materials::h2_prt_stream`). The level path
//!   ([`level_pass_stages`]) refuses them: the level vertex carries no PRT
//!   stream.
//! - **Self shadow** (SW-H2b, `dx9::shadow`): the caster's own clip write
//!   (`gl_Position = u_shadow_matrix * …`, after the camera's) goes through
//!   `BABOON_SHADOW_CLIP` (reversed depth, the y turn) into the shadow
//!   map; the mask's read of the map is turned back into GL's depth
//!   ([`SHADOW_MASK_READ`]), the map storing reversed depth.
//! - **Gel mask** (`h2/shaders/gel_mask.frag`): its output `color` gets
//!   location 0.
//!
//! Refused: a decorator's own vertex source and Halo CE's stages.


use std::sync::Arc;

use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use crate::render_methods::render_method_submit_dx9::PASS_GLSL_VERSION;
use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::render::render::HEADER_BYTES;
use blam_shade::interface::WgpuInterface;
use blam_shade::link_dx9::{LinkedStages, link, link_translated, link_translated_turned_in_bank, link_turned};
// The link's text is blam-shade's; the names the renderer's materials use
// stay reachable here.
pub use blam_shade::link_dx9::{
    BABOON_CLIP, BABOON_CLIP_HELD, BABOON_SHADOW_CLIP, BABOON_SHADOW_CLIP_HELD, BABOON_TRANSLATED_CLIP, BABOON_TRANSLATED_CLIP_TURNED_IN_BANK,
    ClipTurn, DEPTH_BIAS_MEMBER, H2_ATTRIBUTES, H2_VARYINGS, HEADER_MEMBERS, PIN_FAR_MEMBER, TRANSLATED_FED, TURN_AFTER_MAIN,
};

const _: () = assert!(HEADER_BYTES == 64 + 16 + 16, "HEADER_MEMBERS must cover the executor's header exactly");


/// The caster stage's clip write, as `Dx9VertexStage::ShadowCaster` writes it.
pub const SHADOW_CASTER_WRITE: &str = "gl_Position = u_shadow_matrix * vec4(position, 1.0);";

/// The mask's read of the map (`dx9/passes/shaders/shadow_mask.frag`), and
/// what replaces it: the map holds reversed depth, the mask compares GL's.
pub const SHADOW_MASK_READ: (&str, &str) = ("texture(u_shadow_map, place.xy).r", "(1.0 - texture(u_shadow_map, place.xy).r)");

/// The gel mask's output (`h2/shaders/gel_mask.frag`), and its placed form.
pub const GEL_MASK_OUTPUT: (&str, &str) = ("out vec4 color;", "layout(location = 0) out vec4 color;");

/// A pass's two stages and the one interface they share.
#[derive(Debug, Clone)]
pub struct H2Stages {
    pub vertex: ShaderStage,
    pub fragment: ShaderStage,
    pub interface: Arc<WgpuInterface>,
}

impl From<LinkedStages> for H2Stages {
    fn from(linked: LinkedStages) -> Self {
        H2Stages {
            vertex: ShaderStage { label: "halo 2 vertex", source: StageSource::Glsl { source: Arc::from(linked.vertex), fragment: false }, entry: "main".to_owned() },
            fragment: ShaderStage { label: "halo 2 pixel", source: StageSource::Glsl { source: Arc::from(linked.fragment), fragment: true }, entry: "main".to_owned() },
            interface: linked.interface,
        }
    }
}

/// Why `stage` cannot be drawn on wgpu yet, if it cannot.
pub fn refused_stage(stage: Dx9VertexStage) -> Option<&'static str> {
    match stage {
        Dx9VertexStage::Decorator(_) => Some("a decorator's own vertex source (not ported)"),
        _ if is_ce(stage) => Some("a Halo CE stage"),
        _ => None,
    }
}

/// Halo CE's stages, which share the enum.
fn is_ce(stage: Dx9VertexStage) -> bool {
    matches!(
        stage,
        Dx9VertexStage::CeModel
            | Dx9VertexStage::CeTransparent
            | Dx9VertexStage::CeTransparentReflection
            | Dx9VertexStage::CeTransparentObject
            | Dx9VertexStage::CeTransparentViewer
            | Dx9VertexStage::CeTransparentScreen
            | Dx9VertexStage::CeGlassLit
            | Dx9VertexStage::CeGlassFlat
            | Dx9VertexStage::CeMeter
            | Dx9VertexStage::CeWaterOpacity
            | Dx9VertexStage::CePlasma
            | Dx9VertexStage::CeActiveCamo
            | Dx9VertexStage::DetailObject(_)
    )
}

/// `pass` as linked wgpu stages for the object frame, or why not: its clip
/// turned after its `main` (`ClipTurn::AfterMain`).
pub fn pass_stages(pass: &Dx9DrawPass) -> Result<H2Stages, String> {
    pass_stages_turned(pass, ClipTurn::AfterMain)
}

/// `pass` as linked wgpu stages turned as `turn` says, or why not.
pub fn pass_stages_turned(pass: &Dx9DrawPass, turn: ClipTurn) -> Result<H2Stages, String> {
    if let Some(why) = refused_stage(pass.stage) {
        return Err(format!("{:?}: {why}", pass.stage));
    }
    if pass.vertex_source.is_some() {
        return Err(format!("{:?}: a vertex stage translated from its tag (not ported)", pass.stage));
    }
    let mut vertex = pass.stage.source(PASS_GLSL_VERSION);
    let mut pixel = pass.fragment.glsl().to_string();
    match pass.stage {
        Dx9VertexStage::ShadowCaster => {
            if vertex.matches(SHADOW_CASTER_WRITE).count() != 1 {
                return Err("the shadow caster's clip write is not the GL preview's".to_owned());
            }
            vertex = vertex.replace(SHADOW_CASTER_WRITE, "gl_Position = baboon_shadow_clip(u_shadow_matrix * vec4(position, 1.0));");
        }
        Dx9VertexStage::ShadowMask => {
            if pixel.matches(SHADOW_MASK_READ.0).count() != 1 {
                return Err("the shadow mask's map read is not the GL preview's".to_owned());
            }
            pixel = pixel.replace(SHADOW_MASK_READ.0, SHADOW_MASK_READ.1);
        }
        _ => {}
    }
    if pixel.contains("uniform sampler2D u_gel_map;") {
        pixel = pixel.replace(GEL_MASK_OUTPUT.0, GEL_MASK_OUTPUT.1);
    }
    link_turned(&vertex, turn, &pixel).map(H2Stages::from)
}

/// A level pass (LV-2) as linked wgpu stages: [`pass_stages`], and a world
/// lightmap pass through the GL stage its pass carries (written by
/// `h2::shader::level_resolve` from its dynamic twin's, so it goes through
/// `clip_position` like every written-out stage); a decorator's translated
/// stage through [`link_translated`]. Every one turned after its `main`
/// (`ClipTurn::AfterMain`, F3-H2CE), as the object path's.
pub fn level_pass_stages(pass: &Dx9DrawPass) -> Result<H2Stages, String> {
    // A PRT pass draws through its level stage (`level_resolve::
    // level_prt_stage`: the cluster and weights in the level vertex's
    // world-lightmap slots, F16 H2-MAT); without it the level vertex carries
    // no PRT data.
    if matches!(pass.stage, Dx9VertexStage::Prt | Dx9VertexStage::PrtDetail) && !pass.vertex_source.as_deref().is_some_and(|s| s.contains("vec4(a_lightmap_texcoord.y, a_incident_radiosity)")) {
        return Err(format!("{:?}: a PRT stage (the level vertex carries no PRT stream)", pass.stage));
    }
    match pass.vertex_source.as_deref() {
        Some(source) if source.starts_with("#version") && source.contains("gl_Position = clip_position(") => {
            if let Some(why) = refused_stage(pass.stage) {
                return Err(format!("{:?}: {why}", pass.stage));
            }
            link(source, pass.fragment.glsl()).map(H2Stages::from)
        }
        Some(source) if matches!(pass.stage, Dx9VertexStage::Decorator(_)) => link_translated(source, pass.fragment.glsl()).map(H2Stages::from),
        // A water pool pass carries the kit's translated stage
        // (`level_resolve::water_pool_static_stage`, H2-TUNNEL), which
        // projects the frame copy's read from its clip position: linked
        // turned in its bank (the level material turns `c[1]`,
        // [`level_bank_is_turned`]).
        Some(source) if level_bank_is_turned(pass) => link_translated_turned_in_bank(source, pass.fragment.glsl()).map(H2Stages::from),
        _ => pass_stages_turned(pass, ClipTurn::AfterMain),
    }
}

/// Whether a level pass's translated stage reads the engine bank with its
/// clip turned in it ([`turn_bank_clip`]): a water pool's kit stage.
pub fn level_bank_is_turned(pass: &Dx9DrawPass) -> bool {
    pass.stage == Dx9VertexStage::Water && pass.vertex_source.as_deref().is_some_and(|source| !source.contains("gl_Position = clip_position("))
}

/// The y turn in the engine bank: `c[1]`, the view-projection's y row,
/// negated (for `link_translated_turned_in_bank`).
pub fn turn_bank_clip(bank: &mut [[f32; 4]]) {
    if let Some(row) = bank.get_mut(1) {
        *row = row.map(|v| -v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::link_dx9::BLOCK_OPENING;


    const VERTEX: &str = "#version 330\nin vec3 a_position;\nin vec2 a_texcoord;\nuniform vec3 u_center;\nuniform vec4 u_bones[6];\nout vec2 v_uv;\nvec4 clip_position(vec3 p) { return vec4(p - u_center, 1.0); }\ninvariant gl_Position;\nout vec4 v_tc0;\nout float v_fog;\nuniform vec4 u_texture_rows[10];\nvoid main() {\n    vec3 position = a_position;\n    gl_Position = clip_position(position);\n    v_tc0 = vec4(a_texcoord, 0.0, 1.0) * u_texture_rows[0];\n    v_fog = 1.0;\n}\n";

    const PIXEL: &str = "#version 330\nin vec4 v_color0;\nin vec4 v_tc0;\nin float v_fog;\nout vec4 out_color;\nuniform vec4 c1;\nuniform sampler2D s0;\nvec4 pixel_main() {\n    return texture(s0, v_tc0.xy) * c1;\n}\nvoid main() { out_color = pixel_main(); }\n";

    /// blam-shade's link as the renderer's stages.
    fn link(gl_vertex: &str, gl_pixel: &str) -> Result<H2Stages, String> {
        blam_shade::link_dx9::link(gl_vertex, gl_pixel).map(H2Stages::from)
    }

    /// blam-shade's translated link as the renderer's stages.
    fn link_translated(translated_vertex: &str, gl_pixel: &str) -> Result<H2Stages, String> {
        blam_shade::link_dx9::link_translated(translated_vertex, gl_pixel).map(H2Stages::from)
    }

    /// The stages refused: Halo CE's; PRT and the self shadow link (SW-H2b).
    #[test]
    fn refused_stages() {
        assert!(refused_stage(Dx9VertexStage::CeModel).is_some() && refused_stage(Dx9VertexStage::Lightmap).is_none());
        assert!(refused_stage(Dx9VertexStage::Prt).is_none() && refused_stage(Dx9VertexStage::ShadowMask).is_none(), "SW-H2b links PRT and the self shadow");
    }

    /// A world lightmap stage (LV-2) links with its three extra attributes
    /// at their semantics' locations and validates in naga; a level pass
    /// carrying such a stage links through it, one carrying a translated
    /// stage is refused; the control, an attribute no stream feeds, is
    /// refused.
    #[test]
    fn world_lightmap_stages_link_and_validate() {
        use crate::render::render_structure_halo2::world_stage_source;
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;
        for per_vertex in [false, true] {
            let source = world_stage_source(Dx9VertexStage::Lightmap, per_vertex);
            let linked = link(&source, PIXEL).unwrap();
            let StageSource::Glsl { source: vertex, .. } = &linked.vertex.source else { panic!("GLSL") };
            assert!(vertex.contains("layout(location = 8) in vec2 a_lightmap_texcoord;"), "{vertex}");
            assert!(vertex.contains("layout(location = 9) in vec3 a_incident_radiosity;"));
            assert!(vertex.contains("layout(location = 7) in vec3 a_lightmap_color;"));
            assert_eq!(linked.interface.attributes.len(), 10);
            naga_check(vertex, Stage::Vertex).unwrap_or_else(|why| panic!("per vertex {per_vertex}: {why}"));
        }
        let mut pass = Dx9DrawPass::new(Dx9VertexStage::Lightmap, String::from(PIXEL), crate::render_methods::render_method_submit_dx9::Dx9Depth::default());
        pass.vertex_source = Some(Arc::from(world_stage_source(Dx9VertexStage::Lightmap, false)));
        assert!(level_pass_stages(&pass).is_ok());
        assert!(pass_stages(&pass).is_err(), "the object path refuses a carried stage");
        pass.vertex_source = Some(Arc::from("#version 410 core\nvoid main() {}\n"));
        assert!(level_pass_stages(&pass).is_err(), "a translated stage on a world stage is refused");
        let renamed = world_stage_source(Dx9VertexStage::Lightmap, false).replace("a_lightmap_color", "a_bucket_colour");
        assert!(link(&renamed, PIXEL).is_err());
    }

    /// A translated stage links: the engine bank joins the block, fed
    /// inputs sit at their locations, unfed ones become D3D's default, the
    /// clip write goes through the translated fix-up, and it validates in

    /// The kit's decorator vertex shader, translated for each class, links
    /// and validates (`h2::shader::decorator_stage`'s translation).
    #[test]
    fn kit_decorator_stages_link_translated() {
        use blam_shade::translate::decorator_vertex_shaders_halo2::decorator_vertex_source;
        use blam_sim::decorators::decorators_halo2::DecoratorSlot;
        use blam_sim::tag_files::test_kits::kit_source;
        use blam_sim::tag_files::tag_loader::TagReader;
        use blam_tags::game::GameId;
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;
        let Some(source) = kit_source(GameId::Halo2) else {
            eprintln!("kit_decorator_stages_link_translated: kit skipped (no Halo 2 kit)");
            return;
        };
        let reader = TagReader::new(&source);
        let mut linked = 0;
        for slot in [DecoratorSlot::World, DecoratorSlot::Rigid, DecoratorSlot::ScreenFacing, DecoratorSlot::AxisRotating] {
            let path = "rasterizer\\vertex_shaders_dx9\\decorator";
            let translated = reader
                .load(path, "vertex_shader", *b"vrtx")
                .map_err(|error| format!("{path}: {error}"))
                .and_then(|tag| decorator_vertex_source(&tag, path, slot.classification(), &slot))
                .unwrap_or_else(|why| panic!("{slot:?}: {why}"));
            let stages = link_translated(&translated, PIXEL).unwrap_or_else(|why| panic!("{slot:?}: {why}"));
            let StageSource::Glsl { source: vertex, .. } = &stages.vertex.source else { panic!("GLSL") };
            naga_check(vertex, Stage::Vertex).unwrap_or_else(|why| panic!("{slot:?}: {why}\n{vertex}"));
            linked += 1;
        }
        eprintln!("NOTE {linked} decorator classifications linked and valid");
    }

    /// The self shadow's stages (SW-H2b) link from the GL preview's own
    /// text: the caster's clip write goes through `baboon_shadow_clip`
    /// (defined before `main`), the mask reads the map turned back into GL's
    /// depth, and both validate in naga; the gel mask's output is placed.
    /// The controls: a caster whose write is not the GL preview's, and a
    /// mask whose read is not, are refused; the shadow clip stores GL's

    /// The self shadow's stages (SW-H2b) link from the GL preview's own
    /// text: the caster's clip write goes through `baboon_shadow_clip`
    /// (defined before `main`), the mask reads the map turned back into GL's
    /// depth, and both validate in naga; the gel mask's output is placed.
    /// The controls: a caster whose write is not the GL preview's, and a
    /// mask whose read is not, are refused; the shadow clip stores GL's
    /// near (`z` −1) as reversed 1 and far as 0.
    #[test]
    fn self_shadow_and_gel_stages_link_and_validate() {
        use crate::render::render_lightmap_shadows_dx9::dx9_shadow_passes;
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;
        let [(_, caster), (_, mask)] = dx9_shadow_passes();
        let linked = pass_stages(&caster).unwrap_or_else(|why| panic!("caster: {why}"));
        let StageSource::Glsl { source: vertex, .. } = &linked.vertex.source else { panic!("GLSL") };
        assert!(vertex.contains("gl_Position = baboon_shadow_clip(u_shadow_matrix * vec4(position, 1.0));"), "{vertex}");
        assert!(vertex.find("vec4 baboon_shadow_clip(").unwrap() < vertex.find("void main()").unwrap());
        assert!(linked.interface.block.as_ref().unwrap().members.iter().any(|m| m.name == "u_shadow_matrix"));
        validate(&linked).unwrap_or_else(|why| panic!("caster: {why}"));
        let linked = pass_stages(&mask).unwrap_or_else(|why| panic!("mask: {why}"));
        let StageSource::Glsl { source: pixel, .. } = &linked.fragment.source else { panic!("GLSL") };
        assert!(pixel.contains(SHADOW_MASK_READ.1), "{pixel}");
        assert!(linked.interface.textures.iter().any(|t| t.name == "u_shadow_map"));
        validate(&linked).unwrap_or_else(|why| panic!("mask: {why}"));
        let StageSource::Glsl { source: plain, .. } = &pass_stages(&mask).unwrap().vertex.source else { panic!("GLSL") };
        assert!(!plain.contains("vec4 baboon_shadow_clip("), "only the caster carries the shadow clip");
        let (_, gel) = crate::render::render_lights_halo2::gel_mask_pass();
        let linked = pass_stages(&gel).unwrap_or_else(|why| panic!("gel mask: {why}"));
        let StageSource::Glsl { source: pixel, .. } = &linked.fragment.source else { panic!("GLSL") };
        assert!(pixel.contains(GEL_MASK_OUTPUT.1), "{pixel}");
        validate(&linked).unwrap_or_else(|why| panic!("gel mask: {why}"));
        naga_check(pixel, Stage::Pixel).unwrap();
        // The controls: a mask that reads no map is not the GL preview's.
        let wrong = Dx9DrawPass::new(Dx9VertexStage::ShadowMask, String::from("#version 330\nvoid main() {}\n"), mask.depth);
        assert!(pass_stages(&wrong).is_err());
        let clip = |z: f32| (1.0 - z) * 0.5;
        assert_eq!((clip(-1.0), clip(1.0)), (1.0, 0.0));
        assert!(BABOON_SHADOW_CLIP.contains("clip.z = (clip.w - clip.z) * 0.5;") && BABOON_SHADOW_CLIP.contains("clip.y = -clip.y;"));
    }

    /// SW-H2CE: an object stage that reads its clip position (the texaccum
    /// read of `LightmapTarget`) reads GL's, before the y turn, which comes
    /// once, after the GL `main` (renamed `h2_stage_main`); the clip
    /// function holds y; the stage validates in naga. F3-H2CE: the level
    /// path's link of the same pass, and of a world lightmap stage written
    /// from `LightmapTarget`, does the same. The control: the same pass
    /// turned in its clip function (`ClipTurn::InClip`), whose read lands

    /// SW-H2CE: an object stage that reads its clip position (the texaccum
    /// read of `LightmapTarget`) reads GL's, before the y turn, which comes
    /// once, after the GL `main` (renamed `h2_stage_main`); the clip
    /// function holds y; the stage validates in naga. F3-H2CE: the level
    /// path's link of the same pass, and of a world lightmap stage written
    /// from `LightmapTarget`, does the same. The control: the same pass
    /// turned in its clip function (`ClipTurn::InClip`), whose read lands
    /// on `1 − v` (the mirror row: `v(y) + v(−y) = 1`).
    #[test]
    fn object_stages_read_the_clip_before_the_turn() {
        use crate::render_methods::render_method_submit_dx9::Dx9Depth;
        let pass = Dx9DrawPass::new(Dx9VertexStage::LightmapTarget, String::from(PIXEL), Dx9Depth::default());
        let object = pass_stages(&pass).unwrap_or_else(|why| panic!("{why}"));
        let StageSource::Glsl { source: vertex, .. } = &object.vertex.source else { panic!("GLSL") };
        let read = vertex.find("v_tc0 = vec4((gl_Position.xy + gl_Position.w)").expect("the texaccum read");
        let own = vertex.find("void h2_stage_main()").expect("the GL main, renamed");
        let turn = vertex.rfind("gl_Position.y = -gl_Position.y;").expect("the turn");
        assert!(own < read && read < turn, "{vertex}");
        assert_eq!(vertex.matches("gl_Position.y = -gl_Position.y;").count(), 1);
        assert!(vertex.trim_end().ends_with(TURN_AFTER_MAIN.trim_end()));
        assert!(!vertex.contains("clip.y = -clip.y;"), "the clip function holds y");
        validate(&object).unwrap_or_else(|why| panic!("{why}"));
        let level = level_pass_stages(&pass).unwrap_or_else(|why| panic!("{why}"));
        let StageSource::Glsl { source: level_vertex, .. } = &level.vertex.source else { panic!("GLSL") };
        assert_eq!(level_vertex, vertex, "the level path links the object path's stage");
        let world = crate::render::render_structure_halo2::world_stage_source(Dx9VertexStage::LightmapTarget, false);
        let world = link(&world, PIXEL).unwrap_or_else(|why| panic!("{why}"));
        let StageSource::Glsl { source: world_vertex, .. } = &world.vertex.source else { panic!("GLSL") };
        let read = world_vertex.find("v_tc0 = vec4((gl_Position.xy + gl_Position.w)").expect("the world stage's texaccum read");
        let turn = world_vertex.rfind("gl_Position.y = -gl_Position.y;").expect("the world stage's turn");
        assert!(read < turn && !world_vertex.contains("clip.y = -clip.y;"), "{world_vertex}");
        let control = pass_stages_turned(&pass, ClipTurn::InClip).unwrap_or_else(|why| panic!("{why}"));
        let StageSource::Glsl { source: control, .. } = &control.vertex.source else { panic!("GLSL") };
        assert!(control.contains("clip.y = -clip.y;") && !control.contains("h2_stage_main"), "the control turns in its clip");
        let v = |y: f32, w: f32| (y + w) * 0.5 / w;
        assert!((v(0.5, 1.0) + v(-0.5, 1.0) - 1.0).abs() < 1e-6);
        // The caster's own clip holds y too: one turn, after its main.
        let [(_, caster), _] = crate::render::render_lightmap_shadows_dx9::dx9_shadow_passes();
        let StageSource::Glsl { source: caster, .. } = &pass_stages(&caster).unwrap().vertex.source else { panic!("GLSL") };
        assert!(caster.contains(BABOON_SHADOW_CLIP_HELD) && caster.matches("gl_Position.y = -gl_Position.y;").count() == 1);
    }

    /// The fix-up: under `GlFixup` near (z = -w) lands on 1 and far on 0; a

    #[test]
    fn kit_object_passes_link_and_validate_in_naga() {
        use crate::render::views::object_view_halo2::H2FrameOptions;
        use crate::render::views::object_view_halo2::h2_object_layers;
        use blam_sim::tag_files::test_kits::kit_source;
        use blam_tags::game::GameId;
        let Some(source) = kit_source(GameId::Halo2) else {
            eprintln!("kit_object_passes_link_and_validate_in_naga: kit skipped (no Halo 2 kit)");
            return;
        };
        let (mut linked, mut refused, mut failures) = (0usize, 0usize, Vec::new());
        let mut seen = std::collections::HashSet::new();
        // The layers the object frame draws (both lighting looks).
        use blam_sim::render::render_layers_dx9::Dx9Layer;
        let mut layers: Vec<_> = h2_object_layers(H2FrameOptions { default_lights: true, prt: false, self_shadow: false }).into_iter().map(|(layer, _)| layer).collect();
        // The object path's lightmap, and SW-H2b's: PRT, the self shadow, the
        // gel lights and the bloom layers.
        layers.extend([
            Dx9Layer::ObjectLightmap,
            Dx9Layer::Prt,
            Dx9Layer::ShadowCaster,
            Dx9Layer::ShadowMask,
            Dx9Layer::GelMask,
            Dx9Layer::LightGel,
            Dx9Layer::LightFrustum,
            Dx9Layer::Bloom,
            Dx9Layer::HologramBloom,
        ]);
        for (model, kind) in crate::render::views::object_view_halo2::GATE_OBJECTS {
            let frame = crate::render::views::object_view_halo2::tests::kit_frame(&source, model, kind);
            for material in frame.textures.as_ref().unwrap().iter() {
                for &layer in &layers {
                    for pass in &material.dx9_layers[layer as usize] {
                        if !seen.insert((pass.stage, pass.fragment.key())) {
                            continue;
                        }
                        if refused_stage(pass.stage).is_some() || pass.vertex_source.is_some() {
                            refused += 1;
                            continue;
                        }
                        match pass_stages(pass).and_then(|stages| validate(&stages)) {
                            Ok(()) => linked += 1,
                            Err(why) => failures.push(format!("{model} {layer:?} {:?}: {why}", pass.stage)),
                        }
                    }
                }
            }
        }
        eprintln!("NOTE halo 2 object passes: {linked} linked and valid, {refused} refused, {} failed", failures.len());
        assert!(linked > 0, "no pass linked");
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Both stages through naga as wgpu takes them, and every writer a wgpu

    pub(crate) fn validate(stages: &H2Stages) -> Result<(), String> {
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;
        for (stage, kind) in [(&stages.vertex, Stage::Vertex), (&stages.fragment, Stage::Pixel)] {
            let StageSource::Glsl { source, .. } = &stage.source else { return Err("not GLSL".to_owned()) };
            naga_check(source, kind).map_err(|why| format!("{kind:?}: {why}"))?;
        }
        Ok(())
    }
}
