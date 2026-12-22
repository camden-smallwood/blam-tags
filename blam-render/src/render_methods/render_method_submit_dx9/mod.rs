//! A dx9 pass: its blend, depth, cull, textures and constants, and the pass as drawn.

use blam_sim::render::pass_animation_dx9::Dx9AnimatedTint;
use blam_sim::render::pass_animation_dx9::Dx9AnimatedRow;
use blam_sim::render::pass_animation_dx9::Dx9Animation;
use blam_sim::render::pass_animation_dx9::Dx9Clock;
use blam_sim::render::pass_animation_dx9::PassAnimation;
use blam_sim::render::pass_animation_dx9::PassVisibility;
use blam_sim::render::pass_animation_dx9::animated_vector;
use blam_sim::render::render_globals_dx9::fill_components;
use blam_sim::render::render_blend_dx9::Dx9Blend;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_tags::bitmap::SamplerKind;

pub use blam_sim::render_methods::render_state_dx9::{Dx9Address, Dx9Compare, Dx9Cull, Dx9Depth};

/// One texture unit of a pass: its slot, its shape, and what it is bound to.
#[derive(Debug, Clone)]
pub struct Dx9DrawTexture {
    pub slot: u32,
    pub kind: SamplerKind,
    pub source: Dx9TextureSource,
    /// The levels the map's bitmap stores past it (Halo 2's `h2_stored_mips`): empty for a
    /// bitmap built without mips; `None` to take the ones its decode registered
    /// (`materials::stored_levels`, Halo CE's), and only an image no bitmap stores gets a
    /// generated chain (MIP-RULE).
    pub mips: Option<std::sync::Arc<[Image]>>,
    /// The stage's own address modes U, V, W from its pass (Halo 2's
    /// `address state[0]`), which MCC sets on the stage's sampler for every
    /// pass (`rasterizer_dx11_shader_submit_new.cpp`, halo2_mcc_tool
    /// `sub_B1AB70` → `sub_B23320(stage, 1..3, …)`); `None` keeps the
    /// bitmap's own.
    pub address: Option<[Dx9Address; 3]>,
}

/// What a pass's texture unit is bound to: one of the material's images, or
/// one of the targets and generated maps the renderer keeps.
#[derive(Debug, Clone)]
pub enum Dx9TextureSource {
    /// An image; `None` draws the unit's placeholder.
    Image(Option<std::sync::Arc<Image>>),
    /// The generated normalization cube.
    Normalization,
    /// The preview's texaccum target.
    Texaccum,
    /// A copy of the frame so far.
    FrameCopy,
    /// A white volume. A default light's radius puts a model at the middle
    /// of its falloff, which reads 1.
    Falloff,
    /// Each light's own `gel map`.
    Gel,
}

impl Dx9DrawTexture {
    /// A unit bound to `image`, or to its placeholder for none.
    pub fn image(slot: u32, kind: SamplerKind, image: Option<std::sync::Arc<Image>>) -> Self {
        Self {
            slot,
            kind,
            source: Dx9TextureSource::Image(image),
            mips: None,
            address: None,
        }
    }

    /// The image it is bound to, when it is bound to one.
    #[cfg(any(test, feature = "test-support"))]
    pub fn bound_image(&self) -> Option<&std::sync::Arc<Image>> {
        match &self.source {
            Dx9TextureSource::Image(image) => image.as_ref(),
            _ => None,
        }
    }
}

/// A pass's fragment source, shared by the copies of its pass, and the key
/// its program is cached by, hashed once when the source is made rather than
/// on every lookup (the source runs to kilobytes, and a lookup runs per pass
/// per batch per layer every frame).
#[derive(Debug, Clone)]
pub struct Dx9Fragment {
    glsl: std::sync::Arc<str>,
    #[cfg_attr(not(any(test, feature = "test-support")), allow(dead_code, reason = "read only by the test-support diagnostics (`Self::key`)"))]
    key: u64,
}

impl Dx9Fragment {
    /// The hash of the source, which the program cache keys by; the source
    /// itself settles a collision.
    #[cfg(any(test, feature = "test-support"))]
    pub fn key(&self) -> u64 {
        self.key
    }

    pub fn glsl(&self) -> &std::sync::Arc<str> {
        &self.glsl
    }

    /// Whether `other` is this source: the same text, shared or not.
    #[cfg(any(test, feature = "test-support"))]
    pub fn same_source(&self, other: &std::sync::Arc<str>) -> bool {
        std::sync::Arc::ptr_eq(&self.glsl, other) || *self.glsl == **other
    }
}

impl From<String> for Dx9Fragment {
    fn from(glsl: String) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        glsl.hash(&mut hasher);
        Self {
            glsl: glsl.into(),
            key: hasher.finish(),
        }
    }
}

impl std::ops::Deref for Dx9Fragment {
    type Target = str;

    fn deref(&self) -> &str {
        &self.glsl
    }
}

/// A pass ready for the renderer: resolved, translated and decoded on the
/// worker, with no GL state yet.
#[derive(Debug, Clone)]
pub struct Dx9DrawPass {
    pub stage: Dx9VertexStage,
    /// The vertex stage's own source, where it is translated rather than
    /// written out by `stage` (`Dx9VertexStage::Decorator`).
    pub vertex_source: Option<std::sync::Arc<str>>,
    pub fragment: Dx9Fragment,
    pub blend: Option<Dx9Blend>,
    pub depth: Dx9Depth,
    /// Added to its window depth, below 0 nearer: what Halo CE's
    /// `rasterizer_dx9_set_decal_zbias` sets, and Halo 2's shader and pass
    /// biases (`Dx9Pass::depth_bias`).
    pub depth_bias: f32,
    /// The bias per unit of the surface's depth slope, of the same sign
    /// (Halo 2's; Halo CE sets none).
    pub depth_slope_scale: f32,
    pub cull: Dx9Cull,
    /// Faded out entirely on a fully camouflaged object.
    pub hidden_by_camo: bool,
    /// Drawn only while this shows: one digit of a Halo CE numeric display.
    pub numeric: Option<std::sync::Arc<dyn PassVisibility>>,
    pub channels: [bool; 4],
    pub textures: Vec<Dx9DrawTexture>,
    /// Pixel constant registers, by register index.
    pub constants: Vec<(u32, [f32; 4])>,
    pub texture_rows: [[f32; 4]; DX9_TEXTURE_ROWS],
    pub tint_facing: [f32; 4],
    pub tint_glancing: [f32; 4],
    /// Constant components filled from the object's change colors at draw
    /// time: register, component, channel.
    pub change_colors: Vec<(u32, usize, usize)>,
    /// Constant components filled from the current light: register, component.
    pub light_colors: Vec<(u32, usize)>,
    /// Registers and components of `OBJECT active camo amount`, which holds
    /// for the object as it is drawn: plenty of passes read it with no camo on.
    pub camo_amounts: Vec<(u32, usize)>,
    /// The vectors a lightmap pass lights by. Most passes keep them in the
    /// tag, each as its pixel shader expects: some negate them.
    pub light_direct: [f32; 3],
    pub light_indirect: [f32; 3],
    /// Components of `constants` the shader animates: register, component.
    pub animated_constants: Vec<(u32, usize, Vec<Dx9Animation>)>,
    pub animated_rows: Vec<Dx9AnimatedRow>,
    /// One component of a row a stage reads as a value, and the value
    /// animations that replace it (`sub_6DE0F0`): row, component.
    pub animated_row_values: Vec<(usize, usize, Vec<Dx9Animation>)>,
    pub animated_tint_facing: Vec<Dx9AnimatedTint>,
    pub animated_tint_glancing: Vec<Dx9AnimatedTint>,
    /// Halo CE reworks its rows and a constant by its own functions.
    pub own_animation: Option<std::sync::Arc<dyn PassAnimation>>,
}

impl Dx9DrawPass {
    /// A pass with nothing bound, its stage's values and textures to fill.
    pub fn new(
        stage: Dx9VertexStage,
        fragment: impl Into<Dx9Fragment>,
        depth: Dx9Depth,
    ) -> Self {
        Self {
            stage,
            vertex_source: None,
            fragment: fragment.into(),
            blend: None,
            depth,
            depth_bias: 0.0,
            depth_slope_scale: 0.0,
            cull: Dx9Cull::Frame,
            hidden_by_camo: false,
            numeric: None,
            channels: [true; 4],
            textures: Vec::new(),
            constants: Vec::new(),
            texture_rows: [[0.0; 4]; DX9_TEXTURE_ROWS],
            tint_facing: [1.0; 4],
            tint_glancing: [1.0; 4],
            change_colors: Vec::new(),
            light_colors: Vec::new(),
            camo_amounts: Vec::new(),
            light_direct: [0.0; 3],
            light_indirect: [0.0; 3],
            animated_constants: Vec::new(),
            animated_rows: Vec::new(),
            animated_row_values: Vec::new(),
            animated_tint_facing: Vec::new(),
            animated_tint_glancing: Vec::new(),
            own_animation: None,
        }
    }

    /// Whether this pass looks different from one moment to the next.
    pub fn moves(&self) -> bool {
        self.animated_constants
            .iter()
            .flat_map(|(_, _, animations)| animations)
            .chain(self.animated_rows.iter().flat_map(|row| &row.animations))
            .chain(
                self.animated_row_values
                    .iter()
                    .flat_map(|(_, _, animations)| animations),
            )
            .chain(self.animated_tints())
            .any(Dx9Animation::moves)
            || self
                .own_animation
                .as_ref()
                .is_some_and(|animation| animation.moves())
    }

    /// Whether it moves by itself while `outputs` hold.
    pub fn moves_with(&self, outputs: &[f32; 4]) -> bool {
        self.own_animation
            .as_ref()
            .is_some_and(|animation| animation.moves_with(outputs))
    }

    /// The object functions its animations read.
    pub fn function_inputs(&self) -> impl Iterator<Item = &str> {
        let constants = self
            .animated_constants
            .iter()
            .flat_map(|(_, _, animations)| animations);
        constants
            .chain(self.animated_rows.iter().flat_map(|row| &row.animations))
            .chain(
                self.animated_row_values
                    .iter()
                    .flat_map(|(_, _, animations)| animations),
            )
            .chain(self.animated_tints())
            .flat_map(|animation| [&animation.held_input, &animation.range_input])
            .filter_map(|input| input.as_ref().map(|(name, _)| name.as_str()))
    }

    /// Whether it changes with the object's outputs.
    pub fn reads_outputs(&self) -> bool {
        self.numeric.is_some()
            || self
                .own_animation
                .as_ref()
                .is_some_and(|animation| animation.reads_outputs())
    }

    pub fn texture_rows_at(
        &self,
        clock: Dx9Clock<'_>,
        outputs: &[f32; 4],
    ) -> [[f32; 4]; DX9_TEXTURE_ROWS] {
        let mut rows = self.texture_rows;
        self.animated_rows
            .iter()
            .for_each(|row| row.apply(&mut rows, clock));
        for (row, channel, animations) in &self.animated_row_values {
            if let Some(vector) = animated_vector(animations, clock) {
                rows[*row][*channel] = vector[*channel];
            }
        }
        if let Some(animation) = &self.own_animation {
            animation.apply_rows(&mut rows, clock.time, outputs);
        }
        rows
    }

    fn animated_tints(&self) -> impl Iterator<Item = &Dx9Animation> {
        self.animated_tint_facing
            .iter()
            .chain(&self.animated_tint_glancing)
            .flat_map(|(_, animations)| animations)
    }

    pub fn tints_at(&self, clock: Dx9Clock<'_>) -> ([f32; 4], [f32; 4]) {
        let at = |mut tint: [f32; 4], animated: &[Dx9AnimatedTint]| {
            for (mask, animations) in animated {
                if let Some(vector) = animated_vector(animations, clock) {
                    fill_components(&mut tint, vector, *mask);
                }
            }
            tint
        };
        (
            at(self.tint_facing, &self.animated_tint_facing),
            at(self.tint_glancing, &self.animated_tint_glancing),
        )
    }

    /// Fill what the shader animates of `value`, the constant at `register`.
    pub fn animate_constant(
        &self,
        register: u32,
        value: &mut [f32; 4],
        clock: Dx9Clock<'_>,
    ) {
        for (animated, component, animations) in &self.animated_constants {
            if *animated == register
                && let Some(vector) = animated_vector(animations, clock)
            {
                value[*component] = vector[*component];
            }
        }
    }
}

/// One face of the cube that normalizes a vector by sampling it, in the GL
/// face order: each texel holds its own direction, packed to 0..1.
pub fn normalization_face(face: usize, size: usize) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let direction = match face {
                0 => [1.0, -v, -u],
                1 => [-1.0, -v, u],
                2 => [u, 1.0, v],
                3 => [u, -1.0, -v],
                4 => [u, -v, 1.0],
                _ => [-u, -v, -1.0],
            };
            let length = direction
                .iter()
                .map(|axis: &f32| axis * axis)
                .sum::<f32>()
                .sqrt();
            for axis in direction {
                rgba.push(((axis / length * 0.5 + 0.5) * 255.0).round() as u8);
            }
            rgba.push(255);
        }
    }
    rgba
}

/// The GL version every translated shader and vertex stage declares.
pub const PASS_GLSL_VERSION: &str = "#version 330\n";

/// Reflection vectors in the game carry a scale of about 2.
pub const DX9_REFLECTION_SCALE: f32 = 2.0;

/// Rows of an identity 2D transform: `x` in even registers, `y` in odd ones.
pub fn identity_rows() -> [[f32; 4]; DX9_TEXTURE_ROWS] {
    std::array::from_fn(|row| {
        if row % 2 == 0 {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0, 0.0]
        }
    })
}

#[cfg(test)]
mod fragment_tests {
    use crate::render_methods::render_method_submit_dx9::Dx9Fragment;

    /// One text makes one key, shared or copied; another text is another
    /// source even where it would share the key.
    #[test]
    fn a_fragment_keys_by_its_text_and_tells_another_text_apart() {
        let first = Dx9Fragment::from("void main() {}".to_owned());
        let again = Dx9Fragment::from("void main() {}".to_owned());
        let other = Dx9Fragment::from("void main() { discard; }".to_owned());
        assert_eq!(first.key(), again.key());
        assert_ne!(first.key(), other.key());
        assert!(first.same_source(again.glsl()), "an equal copy is the same source");
        assert!(first.clone().same_source(first.glsl()), "a shared one too");
        let colliding = Dx9Fragment {
            glsl: other.glsl().clone(),
            key: first.key(),
        };
        assert!(!first.same_source(colliding.glsl()), "the key alone does not make it the same");
    }
}

// What the DX9 pipeline does to a model's resolved materials: the layers
// an object's overlay and damage shaders share with every material of it,
// the object lightmap's fallback, and the preview's shadow passes.

use crate::render_methods::render_method_submit::ResolvedMaterial;
use blam_sim::models::models::RenderModelMaterial;
use blam_sim::render::render_layers_dx9::Dx9Layer;

/// Every resolved material's DX9 layers, finished once the model's are all
/// resolved.
pub fn finish_dx9_layers(
    materials: &[RenderModelMaterial],
    textures: &mut [ResolvedMaterial],
    shadow_passes: &[(Dx9Layer, Dx9DrawPass)],
) {
    share_object_layers(materials, textures);
    for texture in textures {
        // A pass with no object implementation still has the fallback's.
        if texture.dx9_layers[Dx9Layer::ObjectLightmap as usize].is_empty() {
            let lightmap = texture.dx9_layers[Dx9Layer::Lightmap as usize].clone();
            texture.dx9_layers[Dx9Layer::ObjectLightmap as usize] = lightmap;
        }
        let lit = [Dx9Layer::Lightmap, Dx9Layer::Prt]
            .iter()
            .flat_map(|layer| &texture.dx9_layers[*layer as usize])
            .any(|pass| pass.stage != Dx9VertexStage::CeModel);
        if lit || texture.gen3.is_some() {
            let written = texture
                .dx9_layers
                .iter()
                .flatten()
                .find(|pass| pass.depth.write)
                .map(|pass| (pass.depth_bias, pass.depth_slope_scale));
            for (layer, pass) in shadow_passes {
                let mut pass = pass.clone();
                // An equal depth test only meets what the material wrote at
                // the bias it wrote it.
                if let (Some(Dx9Compare::Equal), Some((bias, slope_scale))) =
                    (pass.depth.compare, written)
                {
                    pass.depth_bias += bias;
                    pass.depth_slope_scale += slope_scale;
                }
                texture.dx9_layers[*layer as usize] = vec![pass];
            }
        }
    }
}

/// A model's hologram shader is on no batch: every material of its object
/// takes its passes. So do its damage shaders, which take their turn over the
/// object; a hologram shader's bloom passes go to the frame's bloom with the
/// rest. A held weapon is an object of its own, without them.
pub fn share_object_layers(
    materials: &[RenderModelMaterial],
    textures: &mut [ResolvedMaterial],
) {
    let transparent = Dx9Layer::Transparent as usize;
    let bloom = Dx9Layer::Bloom as usize;
    if let Some(overlay) = materials
        .iter()
        .position(|material| material.overlays_object())
    {
        let passes = std::mem::take(&mut textures[overlay].dx9_layers[transparent]);
        share_with_object(
            materials,
            textures,
            materials[overlay].object,
            Dx9Layer::Hologram as usize,
            &passes,
        );
    }
    for (layer, from) in [
        (Dx9Layer::ShieldDamaged, transparent),
        (Dx9Layer::Overshield, transparent),
        (Dx9Layer::HologramBloom, bloom),
    ] {
        if let Some(owner) = materials
            .iter()
            .position(|material| material.shield_layer() == Some(layer))
        {
            let passes = std::mem::take(&mut textures[owner].dx9_layers[from]);
            share_with_object(
                materials,
                textures,
                materials[owner].object,
                layer as usize,
                &passes,
            );
        }
    }
}

/// Give every material of `object` a copy of `passes` as its `layer`.
fn share_with_object(
    materials: &[RenderModelMaterial],
    textures: &mut [ResolvedMaterial],
    object: u8,
    layer: usize,
    passes: &[Dx9DrawPass],
) {
    for (material, texture) in materials.iter().zip(textures) {
        if material.object == object {
            texture.dx9_layers[layer] = passes.to_vec();
        }
    }
}

#[cfg(test)]
mod resolved_tests {
    use super::*;

    /// The shadow and gel masks test for the depth the material wrote, so
    /// they take its bias; the caster, drawn into a map of its own, does not.
    #[test]
    fn the_equal_depth_masks_take_their_materials_bias() {
        let mut lit = Dx9DrawPass::new(
            Dx9VertexStage::Default,
            String::new(),
            Dx9Depth {
                compare: Some(Dx9Compare::LessOrEqual),
                write: true,
            },
        );
        (lit.depth_bias, lit.depth_slope_scale) = (-0.001, 2.0);
        let materials = [RenderModelMaterial::default(), RenderModelMaterial::default()];
        let mut textures = [ResolvedMaterial::default(), ResolvedMaterial::default()];
        textures[0].dx9_layers[Dx9Layer::Lightmap as usize] = vec![lit.clone()];
        (lit.depth_bias, lit.depth_slope_scale) = (0.0, 0.0);
        textures[1].dx9_layers[Dx9Layer::Lightmap as usize] = vec![lit];
        let mut passes = crate::render::render_lightmap_shadows_dx9::dx9_shadow_passes().to_vec();
        passes.push(crate::render::render_lights_halo2::gel_mask_pass());
        finish_dx9_layers(&materials, &mut textures, &passes);
        let bias = |material: usize, layer: Dx9Layer| {
            let pass = &textures[material].dx9_layers[layer as usize][0];
            (pass.depth_bias, pass.depth_slope_scale)
        };
        for mask in [Dx9Layer::ShadowMask, Dx9Layer::GelMask] {
            assert_eq!(bias(0, mask), (-0.001, 2.0));
            assert_eq!(bias(1, mask), (0.0, 0.0));
        }
        assert_eq!(bias(0, Dx9Layer::ShadowCaster), (0.0, 0.0));
    }

    /// The model's hologram and damage passes go to its own materials, never
    /// to a held weapon's.
    #[test]
    fn a_models_overlay_passes_stay_on_its_own_object() {
        let material = |object, overlay, shield| {
            let mut material = RenderModelMaterial {
                object,
                ..Default::default()
            };
            material.ce.overlay = overlay;
            material.h2.shield = shield;
            material
        };
        let materials = [
            material(0, false, None),
            material(0, true, None),
            material(0, false, Some(Dx9Layer::ShieldDamaged)),
            material(1, false, None),
        ];
        let mut textures = vec![ResolvedMaterial::default(); materials.len()];
        let [(_, pass), ..] = crate::render::render_lightmap_shadows_dx9::dx9_shadow_passes();
        textures[1].dx9_layers[Dx9Layer::Transparent as usize] = vec![pass.clone()];
        textures[2].dx9_layers[Dx9Layer::Transparent as usize] = vec![pass];
        share_object_layers(&materials, &mut textures);
        let has =
            |index: usize, layer: Dx9Layer| !textures[index].dx9_layers[layer as usize].is_empty();
        for layer in [Dx9Layer::Hologram, Dx9Layer::ShieldDamaged] {
            assert!(
                has(0, layer) && has(1, layer) && has(2, layer),
                "{layer:?} on the model"
            );
            assert!(!has(3, layer), "{layer:?} on the weapon");
        }
    }
}

#[cfg(test)]
mod tests;
