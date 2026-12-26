//! Halo 2's screen effects over the whole picture: those of the scenario's list
//! that draw while no script runs (`screen_effects_at_rest`). MCC Sapien
//! draws the list after the bloom and before the suns (`0xA6AA60`), each pass
//! with the shader's `transparent` layer on a strip over the screen
//! (`0xAADC40`).
//!
//! A pass that reads the picture reads a copy of it. An effect with a pass
//! that needs more than that (a convolution, the texaccum target) is left out
//! whole, with a note: of the kit's only the blur is one, and no level starts
//! with it.

use std::sync::Arc;

use blam_sim::effects::screen_effect_halo2::{Halo2ScreenEffect, Halo2ScreenPass};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::render_method_definitions_halo2::Dx9Pass;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_tags::TagReferenceAt;
use blam_tags::math::real_math::Aabb;

use crate::decorators::decorators_halo2::{DecoratorVertex, decorator_layout};
use crate::main::preview_load::{LoadCx, LoadError};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, StageDesc, TargetRef};
use crate::render::screen_postprocess::ScreenQuad;
use crate::render::screen_postprocess_halo2::into_color;
use crate::render::views::game_views::Halo2Game;
use crate::render::views::render_player_view_halo2::entries::SCREEN_EFFECT;
use crate::render_methods::dx9_material::Dx9Material;
use crate::render_methods::material_build::{MaterialBuild, guarded_result};
use crate::render_methods::render_method_submit::{MaterialId, MaterialPasses, VertexKind};
use crate::render_methods::render_method_submit_halo2::FRAME_COPY_TARGET;

/// The passes, in the order they are drawn.
pub(crate) struct Halo2ScreenEffects {
    quads: Vec<ScreenQuad>,
}

impl Halo2ScreenEffects {
    /// `None`: no screen effect draws in this level.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let assembly = cx.level.and_then(|level| level.assembly.halo2());
        let effects = assembly.map(|assembly| assembly.screen_effects.as_slice()).unwrap_or_default();
        if effects.is_empty() {
            return Ok(None);
        }
        let build = cx.materials()?;
        let mut quads = Vec::new();
        for effect in effects {
            match materials(build, effect) {
                Ok(passes) => quads.extend(passes.into_iter().map(|pass| ScreenQuad::in_layer(sink, SCREEN_EFFECT, Layer::Post, pass, screen_mesh))),
                Err(why) => cx.note(format!("{}: this screen effect is left out: {why}", effect.path)),
            }
        }
        Ok((!quads.is_empty()).then_some(Self { quads }))
    }
}

/// A material for each pass of `effect`, or why it cannot be drawn.
fn materials(cx: &MaterialBuild<'_>, effect: &Halo2ScreenEffect) -> Result<Vec<Arc<dyn MaterialPasses>>, String> {
    let group = effect.shader.group.ok_or("its shader has no group")?;
    let reference = TagReferenceAt { group, name: &effect.shader.path };
    let shader = surface_shader(cx.tags, Some(reference));
    let tag = match &shader {
        SurfaceShader::Halo2(tag) => tag,
        SurfaceShader::Failed { why, .. } => return Err(why.to_string()),
        SurfaceShader::Halo1(_) | SurfaceShader::Method(_) | SurfaceShader::Material(_) => return Err("no Halo 2 shader".to_owned()),
    };
    let key = cx.tags.key(reference).ok();
    let layer = tag.levels.first().map(|level| &*level.layers[Dx9Layer::Transparent as usize]).unwrap_or_default();
    if layer.is_empty() && !tag.missing.is_empty() {
        return Err(tag.missing.join("; "));
    }
    let mut made = Vec::new();
    for pass in &effect.passes {
        let Some(form) = form_of(layer, pass)? else { continue };
        let material = guarded_result(cx.tags, key.as_ref(), || Dx9Material::for_screen_effect(cx, &shader, form, decorator_layout().id()))?;
        if material.pass(SCREEN_EFFECT, VertexKind::World).is_none() {
            return Err(format!("{} has no drawable pass", form.path));
        }
        let material: Arc<dyn MaterialPasses> = material;
        made.push(material);
    }
    Ok(made)
}

/// The pass of the shader's `layer` that `pass` names. `None`: there is no such
/// pass, and the game draws nothing.
fn form_of<'a>(layer: &'a [Dx9Pass], pass: &Halo2ScreenPass) -> Result<Option<&'a Dx9Pass>, String> {
    if let Some(beyond) = pass.beyond {
        return Err(format!("a pass needs {beyond}"));
    }
    let Some(form) = layer.get(pass.layer_pass) else { return Ok(None) };
    // The layer holds each pass at the implementation of a surface's draw.
    if form.implementation != pass.implementation {
        return Err(format!("{} is drawn with implementation {}", form.path, pass.implementation));
    }
    // The vertices have the coordinates of stage 0 alone.
    if form.textures.len() > 1 {
        return Err(format!("{} reads more than the picture", form.path));
    }
    Ok(Some(form))
}

/// The whole screen in clip space, reading a target of ours: `v` is 0 at the
/// bottom row, which is stored first.
fn screen_mesh(material: MaterialId) -> MeshDesc {
    let mut vertices = Vec::new();
    for [x, y] in [[-1.0f32, 1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]] {
        DecoratorVertex { position: [x, y, 0.0], texcoord: [0.5 + 0.5 * x, 0.5 + 0.5 * y], color: [1.0; 4], ..DecoratorVertex::default() }.write(&mut vertices);
    }
    let bounds = Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] };
    MeshDesc::new(decorator_layout(), vertices, vec![0u32, 1, 2, 2, 1, 3], vec![MeshPart::new(0, 6, material)], bounds)
}

impl FrameFeature<Halo2Game> for Halo2ScreenEffects {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        for quad in &self.quads {
            out.push(Halo2Slot::ScreenEffects, StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, FRAME_COPY_TARGET));
            out.push(Halo2Slot::ScreenEffects, quad.draw(StageId::ScreenShaders, &cx.input.view, into_color(TargetRef::Ldr), &[FRAME_COPY_TARGET], DrawOverrides::default()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_that_needs_more_than_the_picture_is_refused() {
        let layer = [Dx9Pass::default()];
        let plain = Halo2ScreenPass { layer_pass: 0, implementation: 0, beyond: None };
        assert_eq!(form_of(&layer, &plain), Ok(Some(&layer[0])));
        assert_eq!(form_of(&[], &plain), Ok(None), "the game draws nothing either");
        assert!(form_of(&layer, &Halo2ScreenPass { beyond: Some("a convolution"), ..plain }).is_err());
        assert!(form_of(&layer, &Halo2ScreenPass { implementation: 1, ..plain }).is_err());
    }

    /// The main menu's desaturation with the kit's own two shaders: one map,
    /// which is the copy of the picture, and stages that validate.
    #[test]
    fn the_main_menus_desaturation_reads_the_picture() {
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_shade::stage::StageSource;
        use blam_sim::effects::screen_effect_halo2::screen_effects_at_rest;
        use blam_sim::tag_files::test_kits::kit;
        use blam_tags::game::GameId;

        use crate::cache::texture_table::TextureTable;
        use crate::main::load_pool::RequestSink;
        use crate::rasterizer::rasterizer_states::CullKey;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let menu = tags.skim(("scenario", r"scenarios\ui\mainmenu\mainmenu")).unwrap_or_else(|why| panic!("{why}"));
        let effects = screen_effects_at_rest(&menu.root(), &tags);
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        let session = stores.session(&tags);
        let cx = stores.build(GameId::Halo2, &tags, &session);
        let [effect] = effects.as_slice() else { panic!("one effect draws: {effects:?}") };
        let made = materials(&cx, effect).unwrap_or_else(|why| panic!("{why}"));
        let [material] = made.as_slice() else { panic!("one pass draws") };
        let pass = material.pass(SCREEN_EFFECT, VertexKind::World).expect("the pass");
        assert_eq!(pass.state.cull, CullKey::NONE);
        let interface = pass.interface.as_deref().expect("a linked pass");
        assert_eq!(interface.textures.iter().map(|texture| texture.name.as_str()).collect::<Vec<_>>(), ["s0"]);
        for stage in std::iter::once(&pass.vertex).chain(pass.fragment.as_ref()) {
            let StageSource::Glsl { source, fragment } = stage.source() else { continue };
            naga_check(source, if *fragment { Stage::Pixel } else { Stage::Vertex }).unwrap_or_else(|why| panic!("{}: {why}", stage.label()));
        }
    }
}
