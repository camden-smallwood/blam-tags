//! The part of a Reach decorator's bindings shared by every block of a set.

use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::interface::{TextureBinding, WgpuInterface};
use blam_sim::render::render_exposure::stops_exposure;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_types::Gen3Value;

use crate::render::render::frame_caches_off;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::{MaterialTexture, MemberValue, camera_matrices, write_member};

use super::{BlockDraw, CAMPAIGN_REACH_DECOR};

const WHITE: [u8; 4] = [255; 4];
const BLACK: [u8; 4] = [0, 0, 0, 255];

enum TextureSlot {
    Fixed(MaterialTexture),
    Wind(MaterialTexture),
}

#[derive(Clone, Copy)]
enum Compression {
    PositionScale,
    InstanceOffset,
    InstanceScale,
}

impl Compression {
    fn of(name: &str) -> Option<Self> {
        Some(match name {
            "Position_Compression_Scale" => Self::PositionScale,
            "instance_compression_offset" => Self::InstanceOffset,
            "instance_compression_scale" => Self::InstanceScale,
            _ => return None,
        })
    }

    fn value(self, block: &BlockDraw, drawn: bool) -> Option<MemberValue> {
        Some(floats(match self {
            // A level the view leaves out collapses to the block's origin.
            Self::PositionScale if drawn => return None,
            Self::PositionScale => [0.0; 4],
            Self::InstanceOffset => block.offset,
            Self::InstanceScale if drawn => block.scale,
            Self::InstanceScale => [0.0; 4],
        }))
    }
}

/// All inputs that can change the set-wide bytes. Use the actual stage
/// camera (which can differ from the LOD frame camera), with bitwise
/// equality so signed zero and NaN payloads are not conflated.
#[derive(PartialEq, Eq)]
struct UniformKey {
    view: [[u32; 4]; 4],
    projection: [[u32; 4]; 4],
    position: [u32; 3],
    forward: [u32; 3],
    stops: u32,
    wind: [[u32; 4]; 2],
}

struct UniformInputs<'a> {
    view: &'a View,
    stops: u32,
    wind: [[f32; 4]; 2],
}

impl UniformInputs<'_> {
    fn key(&self) -> UniformKey {
        UniformKey {
            view: self.view.view.map(|row| row.map(f32::to_bits)),
            projection: self.view.projection.map(|row| row.map(f32::to_bits)),
            position: self.view.position.map(f32::to_bits),
            forward: self.view.forward.map(f32::to_bits),
            stops: self.stops,
            wind: self.wind.map(|row| row.map(f32::to_bits)),
        }
    }
}

pub(super) struct SetBindings {
    pub(super) interface: Arc<WgpuInterface>,
    diffuse: Option<MaterialTexture>,
    values: Vec<(String, [f32; 4])>,
    textures: Vec<TextureSlot>,
    compression: Vec<(usize, Compression)>,
    uniform: Mutex<Option<(UniformKey, Vec<u8>)>>,
}

impl SetBindings {
    pub(super) fn new(interface: Arc<WgpuInterface>, diffuse: Option<MaterialTexture>, values: Vec<(String, [f32; 4])>) -> Self {
        let textures = sorted_textures(&interface).into_iter().map(|binding| {
            if binding.name.contains("diffuse_texture") {
                TextureSlot::Fixed(diffuse.clone().unwrap_or_else(|| constant_texture(binding.kind, WHITE)))
            } else if binding.name.contains("wind") {
                TextureSlot::Wind(constant_texture(binding.kind, BLACK))
            } else {
                TextureSlot::Fixed(constant_texture(binding.kind, WHITE))
            }
        }).collect();
        let compression = interface.block.iter().flat_map(|block| block.members.iter().enumerate())
            .filter_map(|(index, member)| Some((index, Compression::of(&member.name)?)))
            .collect();
        Self { interface, diffuse, values, textures, compression, uniform: Mutex::default() }
    }

    pub(super) fn textures(&self, wind: impl Fn() -> Option<MaterialTexture>) -> Vec<MaterialTexture> {
        if frame_caches_off(CAMPAIGN_REACH_DECOR) {
            return sorted_textures(&self.interface).into_iter().map(|binding| {
                if binding.name.contains("diffuse_texture") {
                    self.diffuse.clone().unwrap_or_else(|| constant_texture(binding.kind, WHITE))
                } else if binding.name.contains("wind") {
                    wind().unwrap_or_else(|| constant_texture(binding.kind, BLACK))
                } else {
                    constant_texture(binding.kind, WHITE)
                }
            }).collect();
        }

        self.textures.iter().map(|slot| match slot {
            TextureSlot::Fixed(texture) => texture.clone(),
            TextureSlot::Wind(fallback) => wind().unwrap_or_else(|| fallback.clone()),
        }).collect()
    }

    pub(super) fn uniforms(&self, view: &View, stops: u32, wind: [[f32; 4]; 2], block: &BlockDraw, drawn: bool) -> Vec<u8> {
        let Some(layout) = self.interface.block.as_ref() else { return Vec::new() };
        let inputs = UniformInputs { view, stops, wind };
        let serialize = |block_values: Option<(&BlockDraw, bool)>| {
            let mut bytes = vec![0; layout.size as usize];
            for member in &layout.members {
                let value = block_values.and_then(|(block, drawn)| Compression::of(&member.name)?.value(block, drawn))
                    .or_else(|| self.shared_value(&member.name, &inputs));
                if let Some(value) = value {
                    write_member(&mut bytes, member, &value);
                }
            }
            bytes
        };
        if frame_caches_off(CAMPAIGN_REACH_DECOR) {
            return serialize(Some((block, drawn)));
        }

        let mut bytes = {
            let key = inputs.key();
            let mut cached = self.uniform.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((last, bytes)) = cached.as_ref() && *last == key {
                bytes.clone()
            } else {
                let bytes = serialize(None);
                *cached = Some((key, bytes.clone()));
                bytes
            }
        };
        // The translated std140 members occupy disjoint ranges. Patch only
        // the compression members, retaining the exact set/view bytes.
        for &(index, compression) in &self.compression {
            if let Some(value) = compression.value(block, drawn) {
                write_member(&mut bytes, &layout.members[index], &value);
            }
        }
        bytes
    }

    fn shared_value(&self, name: &str, inputs: &UniformInputs<'_>) -> Option<MemberValue> {
        let view = inputs.view;
        Some(match name {
            "View_Projection" => {
                let vp = view.view_projection();
                MemberValue::Matrix(std::array::from_fn(|i| vp[i / 4][i % 4]))
            }
            "View" | "Camera_To_World" => {
                let up = [view.view[0][1], view.view[1][1], view.view[2][1]];
                let (view_matrix, camera_to_world) = camera_matrices(view.forward, up, view.position);
                MemberValue::Matrix(if name == "View" { view_matrix } else { camera_to_world })
            }
            "Camera_Position" | "Camera_Position_PS" => {
                let [x, y, z] = view.position;
                floats([x, y, z, 0.0])
            }
            "g_exposure" => floats(stops_exposure(f32::from_bits(inputs.stops))),
            "wind_data" => floats(inputs.wind[0]),
            "wind_data2" => floats(inputs.wind[1]),
            _ => floats(self.values.iter().find(|(known, _)| known == name)?.1),
        })
    }
}

fn sorted_textures(interface: &WgpuInterface) -> Vec<&TextureBinding> {
    let mut bindings: Vec<_> = interface.textures.iter().collect();
    bindings.sort_by_key(|binding| binding.binding);
    bindings
}

fn floats(value: [f32; 4]) -> MemberValue {
    MemberValue::Value(Gen3Value::Floats(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::interface::{TextureKind, UniformBlock, UniformMember, ValueType};
    use crate::render::render::FRAME_PART_OFF;

    fn uncached<T>(f: impl FnOnce() -> T) -> T {
        FRAME_PART_OFF.with(|off| {
            let previous = off.replace(Some(CAMPAIGN_REACH_DECOR));
            let result = f();
            off.set(previous);
            result
        })
    }

    #[test]
    fn shared_uniform_bytes_follow_the_stage_view_and_keep_each_blocks_compression() {
        use ValueType::{Mat4, Vec4};
        let members = [
            ("View_Projection", Mat4, 0),
            ("View", Mat4, 64),
            ("Camera_To_World", Mat4, 128),
            ("Camera_Position", Vec4, 192),
            ("Camera_Position_PS", Vec4, 208),
            ("g_exposure", Vec4, 224),
            ("wind_data", Vec4, 240),
            ("wind_data2", Vec4, 256),
            ("Position_Compression_Scale", Vec4, 272),
            ("instance_compression_offset", Vec4, 288),
            ("instance_compression_scale", Vec4, 304),
            ("contrast", Vec4, 320),
            ("instance_data", Vec4, 336),
        ].into_iter().map(|(name, ty, offset)| UniformMember { name: name.into(), ty, offset, stride: 0, count: 1 }).collect();
        let interface = Arc::new(WgpuInterface { block: Some(UniformBlock { size: 352, members }), ..Default::default() });
        let values = vec![
            ("Position_Compression_Scale".into(), [2.0, 2.0, 2.0, 1.0]),
            ("contrast".into(), [1.4, -1.0, 0.0, 0.0]),
        ];
        let bindings = SetBindings::new(interface, None, values);
        let make_block = |offset, scale| BlockDraw { offset, scale, centre: [0.0; 3], radius: 0.0, lod: Mutex::default() };
        let first = make_block([1.0, 2.0, 3.0, 1.0], [4.0, 5.0, 6.0, 1.0]);
        let second = make_block([21.0, 22.0, 23.0, 1.0], [24.0, 25.0, 26.0, 1.0]);
        let identity = std::array::from_fn(|row| std::array::from_fn(|column| if row == column { 1.0 } else { 0.0 }));
        let view = View { view: identity, projection: identity, forward: [0.0, 0.0, 1.0], ..Default::default() };
        let other = View { position: [12.0, 0.0, 1.0], ..view };
        let signed_zero = View { position: [-0.0, 0.0, 0.0], ..view };
        let wind = [[1.0; 4], [2.0; 4]];
        let other_wind = [[3.0; 4], [4.0; 4]];
        for (view, stops, wind, block, drawn) in [
            (view, 0.0f32, wind, &first, true),
            (view, 0.0, wind, &second, true),
            (view, 0.0, wind, &second, false),
            (signed_zero, 0.0, wind, &second, true),
            (other, 0.0, wind, &second, true),
            (other, 1.5, wind, &second, true),
            (other, 1.5, other_wind, &second, true),
            (view, 0.0, wind, &first, true),
        ] {
            let bytes = bindings.uniforms(&view, stops.to_bits(), wind, block, drawn);
            let expected = uncached(|| bindings.uniforms(&view, stops.to_bits(), wind, block, drawn));
            assert_eq!(bytes, expected);
            let read = |at| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            assert_eq!(read(192).to_bits(), view.position[0].to_bits());
            assert_eq!(read(224), stops_exposure(stops)[0]);
            assert_eq!(read(240), wind[0][0]);
            assert_eq!(read(256), wind[1][0]);
            assert_eq!(read(272), if drawn { 2.0 } else { 0.0 });
            assert_eq!(read(288), block.offset[0]);
            assert_eq!(read(304), if drawn { block.scale[0] } else { 0.0 });
            assert_eq!(read(320), 1.4);
            assert_eq!(&bytes[336..], &[0; 16]);
        }
    }

    #[test]
    fn shared_texture_slots_keep_binding_order_and_follow_the_wind_selection() {
        use TextureKind::{Cube, D2, D2Array};
        let binding = |name: &str, kind, binding| TextureBinding { name: name.into(), kind, binding, sampler_slot: 0 };
        let interface = Arc::new(WgpuInterface {
            textures: vec![
                binding("clouds", Cube, 6),
                binding("wind_texture", D2Array, 4),
                binding("diffuse_texture", D2, 0),
            ],
            ..Default::default()
        });
        let diffuse = constant_texture(D2, [85, 80, 75, 255]);
        let gust = constant_texture(D2Array, [30, 60, 90, 255]);
        for diffuse in [Some(diffuse), None] {
            let bindings = SetBindings::new(Arc::clone(&interface), diffuse.clone(), Vec::new());
            for gust_now in [None, Some(&gust), None] {
                let wind = || gust_now.cloned();
                let textures = bindings.textures(wind);
                let expected = uncached(|| bindings.textures(wind));
                assert_eq!(textures.len(), 3);
                for (actual, expected) in textures.iter().zip(expected) {
                    assert_eq!((&actual.key, actual.sampler), (&expected.key, expected.sampler));
                }
                assert_eq!(textures[0].key, diffuse.clone().unwrap_or_else(|| constant_texture(D2, WHITE)).key);
                assert_eq!(textures[1].key, wind().unwrap_or_else(|| constant_texture(D2Array, BLACK)).key);
                assert_eq!(textures[2].key, constant_texture(Cube, WHITE).key);
            }
        }
    }
}
