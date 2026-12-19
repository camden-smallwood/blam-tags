//! Halo 2's HUD shaders: each widget's `shader`, its template's one pass
//! drawn over the widget's bitmap.

use std::path::Path;
use std::sync::Arc;

use blam_shade::link_dx9::link_translated;
use blam_shade::translate::decorator_vertex_shaders_halo2::decorator_vertex_source;
use blam_shade::translate::translate_halo2::{PixelShaderOptions, translate};
use blam_sim::bitmaps::bitmap_images::{Gen3Bitmap, ImageTexels};
use blam_sim::interface::chud::chud_bitmaps::read_hud_bitmap;
use blam_sim::interface::chud::chud_layout::Values;
use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::render::pass_animation_dx9::Dx9Clock;
use blam_sim::render_methods::render_method_definitions_halo2::passes::{reads_frame_copy, resolve_h2_layer_passes};
use blam_sim::render_methods::render_method_definitions_halo2::{Dx9ParameterValue, Dx9Pass};
use blam_sim::tag_files::kit_files::kit_file;
use blam_sim::tag_files::tag_fields::elements;
use blam_sim::tag_files::tag_loader::TagLoader;

use super::chud_shader_definitions::HudPass;
use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
use crate::render_methods::render_method_submit_dx9::{Dx9DrawPass, Dx9TextureSource, PASS_GLSL_VERSION};
use crate::render_methods::render_method_submit_halo2::prepare_draw_pass;

/// Whether a pass reads the scene already drawn behind it (the framebuffer,
/// a copy of the frame, depth, texaccum): a HUD widget that does distorts
/// the game world, which a HUD drawn on its own has none of.
fn h2_pass_reads_scene(pass: &Dx9Pass) -> bool {
    pass.textures.iter().any(|texture| {
        matches!(
            &texture.value,
            Dx9ParameterValue::Extern(name) if name.starts_with("GLOBAL target") || reads_frame_copy(name)
        )
    })
}

/// The HUD's own colours, which the game sets as it plays: the shield bar
/// reads them as its flash, its gradient's dark end and its light end.
/// These stand-ins are the blues of an in-game shot.
fn hud_custom_color(name: &str) -> Option<[f32; 3]> {
    match name {
        "HUD custom color 1" => Some([0.6, 0.85, 1.0]),
        "HUD custom color 2" => Some([0.25, 0.55, 0.85]),
        "HUD custom color 3" => Some([0.32, 0.68, 1.0]),
        "HUD custom color 4" => Some([1.0; 3]),
        _ => None,
    }
}
/// A Halo 2 widget's shader, drawn as the game draws it: its template's
/// pass's pixel shader (the kit's `rasterizer\pixel_shaders_dx9` source,
/// translated) over the widget's bitmap, with the shader's colours, which
/// it keeps as animated parameters, filled in.
pub struct H2Shading {
    /// The pass, as the HUD draws it.
    pub pass: Arc<HudPass>,
    /// The pass's path, its program's key.
    pub key: String,
    /// The constants and their animations.
    pub draw: Dx9DrawPass,
    /// The register components the widget's fade fills (`global_alpha`).
    pub alpha: Vec<(u32, usize)>,
    /// The shader's own bitmaps (a mask, say), each on its sampler slot;
    /// every other slot samples the widget's bitmap.
    pub maps: ShaderMaps,
    /// The game values its animations read besides the widget's own
    /// inputs (`hud_input1`, `hud_input2`).
    pub reads: Vec<String>,
    /// It distorts the game world behind the HUD (a scope's blur): over a
    /// plain background that looks like nothing at all, so it isn't drawn.
    pub reads_screen: bool,
}

/// A Halo 2 HUD shader's own bitmaps: what they're known by (the texture
/// bind groups' key), and each with its sampler slot.
#[derive(Clone)]
pub struct ShaderMaps {
    pub key: Arc<str>,
    pub maps: Arc<[ShaderMap]>,
}

/// One of a shader's own bitmaps, on sampler slot `slot`.
pub struct ShaderMap {
    pub slot: u32,
    /// Path and image index: what the texture is kept under.
    pub key: (String, usize),
    pub bitmap: Gen3Bitmap,
}

impl H2Shading {
    /// The pass's constants at `seconds`, faded to `alpha`, with the
    /// widget's `inputs` as `hud_input1` and `hud_input2` and the game
    /// `values` for the rest it reads.
    pub fn constants(&self, seconds: f32, alpha: f32, inputs: [f32; 2], game: &Values) -> Vec<(u32, [f32; 4])> {
        let values: FunctionValues =
            [("hud_input1".to_owned(), inputs[0]), ("hud_input2".to_owned(), inputs[1])]
                .into_iter()
                .chain(self.reads.iter().map(|name| (name.clone(), game.get(name))))
                .collect();
        let clock = Dx9Clock { time: seconds, values: Some(&values) };
        let mut constants = self.draw.constants.clone();
        for (register, value) in &mut constants {
            self.draw.animate_constant(*register, value, clock);
            for (faded, component) in &self.alpha {
                if faded == register {
                    value[*component] = alpha;
                }
            }
        }
        constants
    }
}

/// Whether the Halo 2 HUD shader at `path` distorts the world behind the
/// HUD, read from its pass alone: a shader whose source can't be drawn
/// here is still left out if it does, rather than shown as its bitmap.
pub fn h2_shader_reads_scene(loader: &TagLoader, path: &str) -> bool {
    h2_pass_of(loader, path).is_ok_and(|pass| h2_pass_reads_scene(&pass))
}

/// The one pass of the Halo 2 HUD shader at `path`, the game's HUD colours
/// in place of the externs it reads them by.
fn h2_pass_of(loader: &TagLoader, path: &str) -> Result<Dx9Pass, String> {
    let shader = loader.load(path, "shader", *b"shad").map_err(|error| format!("{path}: {error}"))?;
    let load = |path: &str, group: &str, tag: &[u8; 4]| loader.load(path, group, *tag).ok();
    // A HUD template's one pass, on whatever layer it names.
    let template_path = shader.root().read_tag_ref_path("template").filter(|path| !path.is_empty());
    let template = template_path
        .as_deref()
        .and_then(|template| load(template, "shader_template", b"stem"))
        .ok_or_else(|| format!("{path} has no template"))?;
    let layer = elements(template.root(), "LODs")
        .first()
        .and_then(|lod| elements(*lod, "pass").first().and_then(|pass| pass.read_enum_option("layer")))
        .ok_or_else(|| format!("{path}'s template has no pass"))?;
    let mut pass = resolve_h2_layer_passes(&shader, load, &layer, 0)?
        .into_iter()
        .next()
        .ok_or_else(|| format!("{path}'s template has no pass"))?;
    for (_, value) in &mut pass.parameters {
        if let Dx9ParameterValue::Extern(name) = value
            && let Some(color) = hud_custom_color(name)
        {
            *value = Dx9ParameterValue::Color(color);
        }
    }
    Ok(pass)
}

/// What a HUD pass that names no vertex shader of its own draws through, as
/// nearly every one that names one does.
const SCREEN_VERTEX_SHADER: &str = r"rasterizer\vertex_shaders_dx9\screen";

/// `pass`'s vertex shader, translated from the source its tag carries: its
/// first geometry classification, which every screen shader has.
fn h2_vertex_source(loader: &TagLoader, pass: &Dx9Pass) -> Result<Arc<str>, String> {
    let path = if pass.vertex_shader.is_empty() { SCREEN_VERTEX_SHADER } else { &pass.vertex_shader };
    let tag = loader.load(path, "vertex_shader", *b"vrtx").map_err(|error| format!("{path}: {error}"))?;
    decorator_vertex_source(&tag, path, 0, &"a HUD pass")
}

/// The shading of the Halo 2 HUD shader at `path`, its source under the
/// kit's `tags` folder.
pub fn h2_shading(loader: &TagLoader, tags: Option<&Path>, path: &str) -> Result<H2Shading, String> {
    let pass = h2_pass_of(loader, path)?;
    let root = tags.ok_or("Halo 2 HUD shaders need a loose kit")?;
    // The tag names the file in whatever case; Linux's disks care.
    let shader_file = pass.pixel_shader_file();
    let names = ["rasterizer", "pixel_shaders_dx9", shader_file.as_str()];
    let file = kit_file(root, &names).ok_or_else(|| format!("{}: not found", names.join("/")))?;
    let psh = std::fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?;
    let psh = String::from_utf8_lossy(&psh);
    let alpha = translate(&psh, PASS_GLSL_VERSION, &PixelShaderOptions::default())?
        .constants
        .iter()
        .filter(|binding| binding.source.trim_start_matches('$') == "global_alpha")
        .flat_map(|binding| {
            binding.components.chars().map(|component| {
                let index = match component {
                    'r' | 'x' => 0,
                    'g' | 'y' => 1,
                    'b' | 'z' => 2,
                    _ => 3,
                };
                (binding.register, index)
            })
        })
        .collect();
    let vertex = h2_vertex_source(loader, &pass)?;
    // Its own bitmaps decode as the widget's do.
    let mut loaded: Vec<(String, Gen3Bitmap)> = Vec::new();
    let draw = prepare_draw_pass(
        &pass,
        &psh,
        Default::default(),
        1.0,
        |path, _| {
            let mut bitmap = read_hud_bitmap(loader, path, 0)?;
            // Read raw, as the widget's own (Halo 2's HUD shaders apply no
            // sRGB curve).
            bitmap.1 = ImageTexels::Linear;
            let image = Arc::clone(&bitmap.0);
            loaded.push((path.to_owned(), bitmap));
            Some(image)
        },
        |_| [1.0, 1.0],
        Some((Dx9VertexStage::Default, Arc::clone(&vertex))),
    )?;
    let maps: Arc<[ShaderMap]> = draw
        .textures
        .iter()
        .filter_map(|texture| {
            let Dx9TextureSource::Image(Some(image)) = &texture.source else {
                return None;
            };
            let (path, bitmap) = loaded.iter().find(|(_, bitmap)| Arc::ptr_eq(&bitmap.0, image))?;
            Some(ShaderMap { slot: texture.slot, key: (path.clone(), 0), bitmap: bitmap.clone() })
        })
        .collect();
    let key = maps.iter().map(|map| format!("{}={}", map.slot, map.key.0)).collect::<Vec<_>>().join(";");
    let linked = link_translated(&vertex, &draw.fragment)?;
    let drawn = HudPass::placed(&linked.vertex, linked.fragment, linked.interface.as_ref().clone())?;
    let mut reads: Vec<String> = draw
        .function_inputs()
        .filter(|name| !name.is_empty() && !name.starts_with("hud_input"))
        .map(str::to_owned)
        .collect();
    reads.sort();
    reads.dedup();
    let reads_screen = h2_pass_reads_scene(&pass);
    Ok(H2Shading {
        pass: Arc::new(drawn),
        key: format!("h2:{}", pass.path),
        draw,
        alpha,
        maps: ShaderMaps { key: Arc::from(key), maps },
        reads,
        reads_screen,
    })
}
