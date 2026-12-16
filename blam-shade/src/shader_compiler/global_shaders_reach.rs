//! Reach's global shaders as passes (Ares `rasterizer/rasterizer_global_shaders.cpp`, Reach): the `light_apply`
//! explicit shaders the screen-space lights draw with, over a full-screen triangle. Which of them a light reads is
//! the renderer's (`blam_render::render::render_lights_reach`).

use std::sync::Arc;

use crate::hlsl::emit::{Stage, Translated};
use crate::shader_compiler::shader_compiler_gen3::{Gen3Pass, SCREEN_VERTEX, VERTEX_SKINNED, pass_of};
use crate::shader_compiler::shader_define_gen3::base_defines;
use crate::shader_compiler::shader_include_gen3::Gen3Sources;

impl Gen3Sources {
    /// One of Reach's `light_apply` explicit shaders (`lights\\<file>`): its
    /// pixel stage only, over a triangle that covers the picture. The game
    /// draws it over the light's volume behind a stencil; outside a light's
    /// reach its falloff is 0, so the whole picture serves. `bones` is the
    /// skinning node limit (blam-sim `models::render_models::SKINNING_NODE_LIMIT`).
    pub fn reach_light_pass(&mut self, file: &str, bones: usize) -> Result<Arc<Gen3Pass>, String> {
        let main = format!("#include \"lights\\{file}.hlsl\"\n");
        let defines = base_defines(self.dialect(), VERTEX_SKINNED, Stage::Pixel);
        let pixel = self.compile(&defines, &main, "default_ps", Stage::Pixel)?;
        let vertex = Translated {
            source: SCREEN_VERTEX.to_owned(),
            uniforms: Vec::new(),
            textures: Vec::new(),
            attributes: Vec::new(),
            interface: None,
            bindings: None,
        };
        // `pass_of` merges the stages' uniforms and textures, which the
        // pixel stage alone has here, but it also rewrites the vertex source
        // as the object passes need it (an invariant position, varyings
        // widened to the pixel stage's, node slots); the full-screen
        // triangle takes none of that, so its own source goes back in.
        let mut pass = pass_of(vertex, pixel, bones);
        SCREEN_VERTEX.clone_into(&mut pass.vertex);
        pass.fullscreen = true;
        Ok(Arc::new(pass))
    }
}
