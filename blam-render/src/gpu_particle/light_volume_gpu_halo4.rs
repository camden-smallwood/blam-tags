//! Ares `gpu_particle/light_volume_gpu` for Halo 4: a light volume drawn
//! through its material from each profile's packed state. The frame
//! (`light_volume_update.fx`'s outputs) is blam-sim's
//! (`effects::light_volumes::light_volumes_halo4`); here its profiles are
//! packed as `WriteProfileMemexportedState` writes them, and the volume's
//! `actual material` resolves through its compiled pass (the simulation's
//! `light_volume_reader` hook, [`read_h4_definition`]).

use blam_sim::effects::light_volumes::light_volumes_halo4::{H4ProfileState, H4VolumeFrame};
use blam_sim::effects::light_volumes::{Gen3LightVolumeAt, Gen3VolumeDefinition, read_material_definition};
use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::render::render_view::ViewFrame;
use blam_tags::TagStruct;

use blam_tags::math::floating_point_tools::f32_to_half;
use crate::gpu_particle::common_gpu::pack_argb8;
use crate::render_methods::render_method_submit_halo4::H4EffectMaterial;
use crate::render_methods::render_method_submit_halo4::resolve_h4_effect_material;

/// `c_light_volume_definition::postprocess_block_proc` (MCC 0x1403ABF50):
/// Reach's, through the `actual material`, and never precompiled, which MCC
/// clears every time and could not draw ("not implemented for D3D11").
pub fn read_h4_definition(
    loader: &blam_sim::tag_files::tag_loader::TagLoader,
    element: TagStruct<'_>,
) -> Option<Gen3VolumeDefinition> {
    // The material resolves through the preview's resolve caches, which
    // the loader the simulation hands back keeps as its host state.
    let reader = loader;
    let material =
        blam_tags::material::Material::from_struct(&element.descend("actual material?")?);
    let resolved = resolve_h4_effect_material(reader, &material, "light_volume")
        .map_err(|error| reader.note(format!("Halo 4 light volume material not drawn: {error}")))
        .ok()?;
    let appearance = element.read_int_any("appearance flags").unwrap_or(0) as u32;
    let sort_layer = blam_sim::render::render_quads::held_sort_layer(material.sort_layer);
    read_material_definition(element, sort_layer, (Box::new(resolved), appearance))
}

/// What a light volume is to Halo 4's drawing: its material, and its frame's
/// packed profile states.
pub trait H4LightVolume {
    /// Halo 4's material, when it is Halo 4's.
    fn h4_material(&self) -> Option<&H4EffectMaterial>;

    /// Halo 4's draw this frame: `SetMaterialState`'s overall state and,
    /// for each profile, the state `light_volume_update.fx` writes, packed.
    fn h4_draw(
        &self,
        values: Option<&FunctionValues>,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        time: f32,
        onset: f32,
    ) -> Option<H4VolumeDraw>;

    /// [`Self::h4_draw`] with `appearance flags` of `appearance`.
    fn h4_frame(
        &self,
        appearance: u32,
        values: Option<&FunctionValues>,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        time: f32,
        onset: f32,
    ) -> Option<H4VolumeDraw>;
}

/// `WriteProfileMemexportedState`: `RawProfileState`'s eight words, the
/// thickness and intensity as halves, the colour as ARGB8, the pad 0.
pub fn pack_profile_state(state: &H4ProfileState) -> [u32; 8] {
    let [x, y, z] = state.position.map(f32::to_bits);
    let misc = u32::from(f32_to_half(state.thickness)) | (u32::from(f32_to_half(state.intensity)) << 16);
    [
        x,
        y,
        z,
        state.percentile.to_bits(),
        misc,
        pack_argb8(state.color),
        0,
        0,
    ]
}

/// One Halo 4 volume's frame: `LightVolumeOverallState` and its profiles'
/// packed states, in row order.
#[derive(Debug, Clone)]
pub struct H4VolumeDraw {
    pub appearance: f32,
    pub brightness_ratio: f32,
    pub offset: f32,
    /// `numProfiles`: `length × density`, whole or not.
    pub profiles: f32,
    /// `profileDistance`.
    pub distance: f32,
    /// `profileLength`.
    pub side_length: f32,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub inputs: [f32; 10],
    pub states: Vec<[u32; 8]>,
}

impl H4LightVolume for Gen3LightVolumeAt {
    fn h4_material(&self) -> Option<&H4EffectMaterial> {
        self.effect_material()
    }

    fn h4_draw(
        &self,
        values: Option<&FunctionValues>,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        time: f32,
        onset: f32,
    ) -> Option<H4VolumeDraw> {
        let (_, appearance) = self.definition.effect_material.as_ref()?;
        self.h4_frame(*appearance, values, bones, view, time, onset)
    }

    fn h4_frame(
        &self,
        appearance: u32,
        values: Option<&FunctionValues>,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        time: f32,
        onset: f32,
    ) -> Option<H4VolumeDraw> {
        let H4VolumeFrame {
            appearance,
            brightness_ratio,
            offset,
            profiles,
            distance,
            side_length,
            origin,
            direction,
            inputs,
            states,
        } = self.h4_volume_frame(appearance, values, bones, view, time, onset)?;
        Some(H4VolumeDraw {
            appearance,
            brightness_ratio,
            offset,
            profiles,
            distance,
            side_length,
            origin,
            direction,
            inputs,
            states: states.iter().map(pack_profile_state).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `WriteProfileMemexportedState`: the position and percentile as they
    /// are, thickness and intensity as halves, the colour saturated into
    /// ARGB8 (`PackARGB8`), which an intensity over 1 survives.
    #[test]
    fn a_profile_packs_as_the_update_writes_it() {
        let state = H4ProfileState {
            position: [1.0, -2.0, 3.5],
            percentile: 0.25,
            color: [2.0, 0.5, -1.0, 1.0],
            thickness: 0.5,
            intensity: 3.0,
        };
        let words = pack_profile_state(&state);
        assert_eq!(words[..4], [1.0f32, -2.0, 3.5, 0.25].map(f32::to_bits));
        // Half 0.5 is 0x3800, half 3 is 0x4200.
        assert_eq!(words[4], 0x3800 | (0x4200 << 16));
        // Red saturates to 255, blue to 0; green truncates 127.5 to 127.
        assert_eq!(words[5], (255 << 24) | (255 << 16) | (127 << 8));
        assert_eq!(words[6..], [0, 0]);
        let dimmer = pack_profile_state(&H4ProfileState {
            intensity: 1.0,
            ..state
        });
        assert_ne!(
            dimmer[4], words[4],
            "intensity rides in the halves, not the colour"
        );
        assert_eq!(dimmer[5], words[5]);
    }
}
