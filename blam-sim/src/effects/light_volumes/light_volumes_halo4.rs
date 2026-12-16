//! Halo 4's light volumes a frame at a time: `light_volume_update.fx`'s
//! outputs worked out over the shared layout ([`VolumeLayout`]), each
//! profile's state as `light_volume_main` writes it, before the packing the
//! card reads (blam-render `gpu_particle::light_volume_gpu_halo4`).

use crate::effects::light_volumes::{Gen3LightVolumeAt, Gen3VolumeInput, VolumeLayout, percentile};
use crate::objects::object_functions::FunctionValues;
use crate::render::render_view::ViewFrame;

/// `light_volume_state_input_enum`'s order, the order of
/// `LightVolumeOverallState.inputs`; `allocate_random_seed` leaves nothing
/// reading `random`.
pub const H4_STATE_ORDER: [Gen3VolumeInput; 10] = [
    Gen3VolumeInput::Percentile,
    Gen3VolumeInput::GameTime,
    Gen3VolumeInput::Age,
    Gen3VolumeInput::Random,
    Gen3VolumeInput::Seed(0),
    Gen3VolumeInput::Seed(1),
    Gen3VolumeInput::Lod,
    Gen3VolumeInput::EffectA,
    Gen3VolumeInput::EffectB,
    Gen3VolumeInput::Invalid,
];

/// `ProfileMemexportedState`, as `light_volume_main` writes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4ProfileState {
    pub position: [f32; 3],
    pub percentile: f32,
    /// Unclamped; the packing saturates it.
    pub color: [f32; 4],
    pub thickness: f32,
    pub intensity: f32,
}

/// One Halo 4 volume's frame: `LightVolumeOverallState` and its profiles'
/// states, in row order.
#[derive(Debug, Clone)]
pub struct H4VolumeFrame {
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
    pub states: Vec<H4ProfileState>,
}

impl Gen3LightVolumeAt {
    /// Halo 4's frame with `appearance flags` of `appearance`, or none while
    /// it draws no profile.
    pub fn h4_volume_frame(
        &self,
        appearance: u32,
        values: Option<&FunctionValues>,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        time: f32,
        onset: f32,
    ) -> Option<H4VolumeFrame> {
        let volume = &*self.definition;
        let VolumeLayout {
            mut state,
            origin,
            direction,
            count,
            profiles,
            distance,
            offset,
            side_length,
        } = self.layout(values, bones, view, time, onset)?;
        if count <= 0 {
            return None;
        }
        // `inputs[]`: every state but the profile's own place, which the
        // update reads from the profile.
        let inputs = H4_STATE_ORDER.map(|input| match input {
            Gen3VolumeInput::Percentile => 0.0,
            other => other.of(&state),
        });
        let states = (0..count)
            .map(|index| {
                state.percentile = percentile(index, profiles);
                let along = offset + distance * index as f32;
                let position: [f32; 3] =
                    std::array::from_fn(|axis| origin[axis] + direction[axis] * along);
                let [red, green, blue] = volume.color.color(&state);
                H4ProfileState {
                    position,
                    percentile: state.percentile,
                    color: [red, green, blue, volume.alpha.scalar(&state)],
                    thickness: volume.thickness.scalar(&state),
                    intensity: volume.intensity.scalar(&state),
                }
            })
            .collect();
        Some(H4VolumeFrame {
            appearance: appearance as f32,
            brightness_ratio: volume.brightness_ratio,
            offset,
            profiles,
            distance,
            side_length,
            origin,
            direction,
            inputs,
            states,
        })
    }
}
