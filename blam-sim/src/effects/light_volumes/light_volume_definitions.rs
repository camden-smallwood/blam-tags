//! The finished form of a light volume tag: Halo 2's `light_volume`, and the
//! later games' `light_volume_system` with each of its volumes.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::render_method::{AlphaBlendMode, GlobalSortLayer};
use blam_tags::{TagLoadError, TagStruct};

use super::light_volume_definitions_reach::{DistanceVolumeLod, precompiled_rows};
use super::light_volume_properties::{Gen3VolumeProperty, Gen3VolumeState, VolumeProperties};
use crate::effects::light_volumes_halo2::{H2VolumeDefinition, read_light_volume_halo2};
use crate::effects::particles::shader::SpriteShader;
use crate::effects::sort_bias::SortBias;
use crate::render::camera_fx_settings::{ExposureStops, SelfIllum};
use crate::render::render_exposure::H3_RENDER_EXPOSURE;
use crate::render_methods::render_method_definitions::{LightVolumeAlbedo, RenderMethodCategory, RenderMethodOptionName};
use crate::render_methods::render_method_forms::{FinishedRenderMethod, MethodPlace};
use crate::render_methods::render_method_types::Gen3Value;
use crate::render_methods::surface_shader::SurfaceShader;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// What a volume's row can hold, whatever its tag says; also the most
/// Reach's postprocess bakes.
pub const MOST_PROFILES: i32 = 128;

/// A `light_volume` or a `light_volume_system`.
#[derive(Debug)]
pub enum LightVolumeDefinition {
    /// A `light_volume`, with all its volumes.
    Halo2(H2VolumeDefinition),
    /// One element of a `light_volume_system`: the first of its tag, which
    /// holds the others ([`LightVolumeDefinition::elements`]).
    Later(Box<Gen3VolumeDefinition>),
}

impl RuntimeTag for LightVolumeDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        if cx.key().group == u32::from_be_bytes(*b"MGS2") {
            read_light_volume_halo2(cx).map(Self::Halo2)
        } else {
            read_light_volumes(cx).map(|volume| Self::Later(Box::new(volume)))
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Halo2(volume) => volume.heap_bytes(),
            Self::Later(volume) => size_of::<Gen3VolumeDefinition>() + volume.heap_bytes(),
        }
    }
}

impl LightVolumeDefinition {
    /// Every volume the tag of `definition` stands for: itself, and a system's
    /// further elements. Each runs as a part of its own.
    pub fn elements(definition: &Arc<Self>) -> impl Iterator<Item = &Arc<Self>> {
        let others: &[Arc<Self>] = match &**definition {
            Self::Halo2(_) => &[],
            Self::Later(volume) => &volume.others,
        };
        std::iter::once(definition).chain(others)
    }
}

/// One of a `light_volume_system`'s `light_volumes`.
#[derive(Debug, Clone)]
pub struct Gen3VolumeDefinition {
    pub game: GameId,
    pub length: Gen3VolumeProperty,
    pub offset: Gen3VolumeProperty,
    pub density: Gen3VolumeProperty,
    pub profile_length: Gen3VolumeProperty,
    pub thickness: Gen3VolumeProperty,
    pub color: Gen3VolumeProperty,
    pub alpha: Gen3VolumeProperty,
    pub intensity: Gen3VolumeProperty,
    pub brightness_ratio: f32,
    /// Reach's and Halo 4's: its own color, exposure and level of detail.
    pub own_terms: bool,
    /// Reach's `albedo` `circular`: `center_offset` and `falloff`. Such a
    /// volume samples no map.
    pub circular: Option<[f32; 2]>,
    pub lod: Option<DistanceVolumeLod>,
    /// Reach's precompiled rows (`s_light_volume_pre_vertex`), at
    /// `max profile count`: each profile's color times its intensity
    /// squared times its alpha, and its thickness.
    pub precompiled: Option<Vec<([f32; 3], f32)>>,
    pub sort: SortBias,
    /// Halo 4's and Halo 2 Anniversary's `appearance flags`, which their update
    /// shader reads.
    pub appearance: u32,
    /// The `actual shader`, or the `actual material` it draws through. Its fog
    /// (Halo 3's `light_volume_fx.hlsl` l.152-158, Reach's
    /// `lights\light_volume.hlsl` l.287-296) dims each profile's color by the
    /// atmosphere's extinction from the eye to the profile, and adds its
    /// in-scatter at `v_exposure.x` in Halo 3 and ODST.
    pub shader: Arc<SpriteShader>,
    /// The tag's further elements, each a volume that runs beside this one.
    /// Empty in an element.
    pub others: Vec<Arc<LightVolumeDefinition>>,
    static_profiles: Option<Vec<ProfileValues>>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ProfileValues {
    pub color: [f32; 3],
    pub alpha: f32,
    pub intensity: f32,
    pub thickness: f32,
}

#[derive(Default)]
pub(super) struct ProfileCache {
    color: Option<[f32; 3]>,
    alpha: Option<f32>,
    intensity: Option<f32>,
    thickness: Option<f32>,
}

fn profile_value<T: Copy>(slot: &mut Option<T>, varies: bool, evaluate: impl FnOnce() -> T) -> T {
    if varies { evaluate() } else { *slot.get_or_insert_with(evaluate) }
}

impl Gen3VolumeDefinition {
    /// `postprocess_build_precompiled_verts_if_needed`'s rows: profile `i` of
    /// `most` at `i / (most - 0.5)` with every other state 0 (a fresh
    /// `c_light_volume_states`), unclamped.
    pub(super) fn bake(&self, most: usize) -> Vec<([f32; 3], f32)> {
        let place = |index: usize| index as f32 / ((most as f32 + 0.5) - 1.0);
        (0..most)
            .map(|index| {
                let state = Gen3VolumeState {
                    percentile: place(index),
                    ..Default::default()
                };
                let intensity = self.intensity.scalar(&state);
                let factor = intensity * intensity * self.alpha.scalar(&state);
                (
                    self.color.color(&state).map(|channel| channel * factor),
                    self.thickness.scalar(&state),
                )
            })
            .collect()
    }

    /// What `light_volume.hlsl` multiplies a profile's color by in a view whose
    /// exposure is `stops` away: `V_ILLUM_EXPOSURE`, unless it multiplies what
    /// is behind it.
    pub(super) fn exposure(&self, stops: f32) -> f32 {
        if !self.own_terms {
            H3_RENDER_EXPOSURE
        } else if self.shader.blend == AlphaBlendMode::Multiply {
            1.0
        } else {
            ExposureStops { stops, illum: SelfIllum { preferred: 0.0, scale: 0.3 } }.alt_exposure()[1]
        }
    }

    pub(super) fn animates(&self) -> bool {
        [&self.length, &self.offset, &self.density, &self.profile_length, &self.thickness, &self.color, &self.alpha, &self.intensity]
            .iter().any(|property| property.reads(|input| input == super::Gen3VolumeInput::GameTime))
    }

    fn profile_properties(&self) -> [&Gen3VolumeProperty; 4] {
        [&self.color, &self.alpha, &self.intensity, &self.thickness]
    }

    fn bake_static_profiles(&self) -> Option<Vec<ProfileValues>> {
        if ![&self.length, &self.density].iter().all(|property| property.function.is_constant() && property.adds.is_none())
            || !self.profile_properties().iter().all(|property| property.is_a_row())
        {
            return None;
        }
        let mut state = Gen3VolumeState::default();
        let (count, profiles, _) = super::profile_layout(self.length.scalar(&state), self.density.scalar(&state));
        let mut cache = ProfileCache::default();
        Some((0..count).map(|index| {
            state.percentile = super::percentile(index, profiles);
            self.profile(index, &state, &mut cache)
        }).collect())
    }

    pub(super) fn profile(&self, index: i32, state: &Gen3VolumeState, cache: &mut ProfileCache) -> ProfileValues {
        if let Some(values) = self.static_profiles.as_ref().and_then(|rows| rows.get(index as usize)) {
            return *values;
        }
        let along = |property: &Gen3VolumeProperty| property.reads(|input| input == super::Gen3VolumeInput::Percentile);
        ProfileValues {
            color: profile_value(&mut cache.color, along(&self.color), || self.color.color(state)),
            alpha: profile_value(&mut cache.alpha, along(&self.alpha), || self.alpha.scalar(state)),
            intensity: profile_value(&mut cache.intensity, along(&self.intensity), || self.intensity.scalar(state)),
            thickness: profile_value(&mut cache.thickness, along(&self.thickness), || self.thickness.scalar(state)),
        }
    }

    fn heap_bytes(&self) -> usize {
        // A mapping function's data, as most tags have it.
        const FUNCTION: usize = 96;
        let rows = self.precompiled.as_ref().map_or(0, |rows| size_of_val(rows.as_slice()));
        let others = self.others.iter().map(|other| size_of::<LightVolumeDefinition>() + other.heap_bytes());
        let static_rows = self.static_profiles.as_ref().map_or(0, |rows| size_of_val(rows.as_slice()));
        8 * FUNCTION + size_of::<SpriteShader>() + rows + static_rows + others.sum::<usize>()
    }
}

/// The tag's elements. One without a property or a shader the game needs is
/// left out.
fn read_light_volumes(cx: &BuildContext<'_>) -> Result<Gen3VolumeDefinition, TagLoadError> {
    let tag = cx.own()?;
    let elements = tag.root().elements("light_volumes").into_iter().enumerate();
    let mut volumes = elements.filter_map(|(at, element)| read_light_volume(cx, at, element));
    let Some(first) = volumes.next() else {
        return Err(TagLoadError::NotUsable {
            file: format!("{}.light_volume_system", cx.key().name),
            why: "none of its light_volumes can be drawn".into(),
        });
    };
    let others = volumes.map(|volume| Arc::new(LightVolumeDefinition::Later(Box::new(volume)))).collect();
    Ok(Gen3VolumeDefinition { others, ..first })
}

fn read_light_volume(cx: &BuildContext<'_>, at: usize, element: TagStruct<'_>) -> Option<Gen3VolumeDefinition> {
    let by_material = match cx.game() {
        Some(GameId::Halo4 | GameId::Halo2Amp) => true,
        Some(
            GameId::HaloCe
            | GameId::Halo2
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::CampaignEvolved
            | GameId::Halo5,
        )
        | None => false,
    };
    let (shader, circular) = if by_material {
        (read_volume_material(cx, at, element)?, None)
    } else {
        read_volume_method(cx, at, element)?
    };
    let own_terms = by_material || cx.rules().effects.light_volume_terms;
    let read = VolumeProperties::read(element)?;
    let brightness_ratio = read.brightness_ratio(element);
    // Halo 4's postprocess (0x1403ABF50) clears its rows every time, and could
    // not draw them ("not implemented for D3D11").
    let rows = if own_terms && !by_material { precompiled_rows(element, &read) } else { None };
    let VolumeProperties { length, offset, density, profile_length, thickness, color, alpha, intensity } = read.postprocessed();
    let mut volume = Gen3VolumeDefinition {
        game: cx.game()?,
        length,
        offset,
        density,
        profile_length,
        thickness,
        color,
        alpha,
        intensity,
        brightness_ratio,
        own_terms,
        circular,
        lod: if own_terms { DistanceVolumeLod::read(element) } else { None },
        precompiled: None,
        // No game's light volumes have one (Reach 0x140937950, 0x140937A90 and
        // 0x140937C60 submit with 0).
        sort: SortBias::default(),
        appearance: if by_material { element.int("appearance flags") as u32 } else { 0 },
        shader: Arc::new(shader),
        others: Vec::new(),
        static_profiles: None,
    };
    volume.precompiled = rows.map(|most| volume.bake(most));
    if volume.precompiled.is_none() {
        volume.static_profiles = volume.bake_static_profiles();
    }
    Some(volume)
}

/// Halo 4's `actual material`, which it sorts by within the passes: an invalid
/// layer is the pre-pass.
fn read_volume_material(cx: &BuildContext<'_>, at: usize, element: TagStruct<'_>) -> Option<SpriteShader> {
    let place = MethodPlace::Embedded(format!("light_volumes[{at}]/actual material?").into());
    let mut shader = SpriteShader::read(cx, element.descend("actual material?")?, &place)?;
    shader.sort_layer = shader.sort_layer.clamp(GlobalSortLayer::PrePass, GlobalSortLayer::PostPass);
    Some(shader)
}

/// The earlier games' `actual shader`, and Reach's disc where its albedo is one.
fn read_volume_method(cx: &BuildContext<'_>, at: usize, element: TagStruct<'_>) -> Option<(SpriteShader, Option<[f32; 2]>)> {
    let place = MethodPlace::Embedded(format!("light_volumes[{at}]/actual shader?").into());
    let mut shader = SpriteShader::read(cx, element.descend("actual shader?")?, &place)?;
    if !cx.rules().effects.light_volume_terms {
        // `light_volume_fx.hlsl` has no such option.
        shader.depth_fade = None;
        shader.maps[0].as_ref()?;
        return Some((shader, None));
    }
    // `lights__light_volume.hlsl` l.288-296; the defaults are
    // `albedo_circular.render_method_option`'s.
    let circular = match &shader.material {
        SurfaceShader::Method(method) if is_circular(method) => {
            Some([number(method, "center_offset", 1.1), number(method, "falloff", 2.0)])
        }
        SurfaceShader::Method(_)
        | SurfaceShader::Material(_)
        | SurfaceShader::Halo1(_)
        | SurfaceShader::Halo2(_)
        | SurfaceShader::Failed { .. } => None,
    };
    if circular.is_some() {
        shader.maps = [const { None }; 4];
    } else {
        shader.maps[0].as_ref()?;
    }
    Some((shader, circular))
}

fn is_circular(method: &FinishedRenderMethod) -> bool {
    method.option(RenderMethodCategory::Albedo.name()).and_then(LightVolumeAlbedo::named) == Some(LightVolumeAlbedo::Circular)
}

fn number(method: &FinishedRenderMethod, name: &str, missing: f32) -> f32 {
    match method.parameter(name).map(|parameter| &parameter.value) {
        Some(Gen3Value::Floats([first, ..])) => *first,
        Some(Gen3Value::Integer(number)) => *number as f32,
        Some(Gen3Value::FloatArray(_)) | None => missing,
    }
}
