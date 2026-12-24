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
/// Reach's postprocess bakes. Halo 3 allocates rows of 16 profiles up to the
/// element's `runtime m_max_profile_count` (`c_light_volume_gpu::create`
/// 0x14084DEF0), but hands the shader at most 8 rows: 0x14084F470 counts the
/// rows to 8 (0x14084F4E1) and past them logs "Light volume exceeded max
/// profiles per strip (128). Some profiles will not be drawn." (0x14084F536)
/// before it uploads the count and the 8 row indices (0x14084F5C4).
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

#[cfg(test)]
mod tests {
    use super::super::light_volume_properties::tests::{fixed, reading};
    use super::super::light_volume_properties::Gen3VolumeInput;
    use super::super::{VolumeQuad, percentile};
    use super::*;
    use crate::effects::effect_world::CarriedNow;
    use crate::effects::particles::rules::POSTPROCESS_EPSILON;
    use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
    use crate::render::render_view::View;
    use crate::tag_files::test_kits::{kit, kit_root, tags_under};

    fn white() -> Gen3VolumeProperty {
        Gen3VolumeProperty::fixed_color(0xFFFF_FFFF).unwrap()
    }

    /// A row of 4 profiles a unit apart along x from the origin, half a unit
    /// each way, white at intensity 2, alpha by `alpha`: Reach's with
    /// `own_terms`, else Halo 3's.
    fn definition(own_terms: bool, alpha: Gen3VolumeProperty) -> Gen3VolumeDefinition {
        Gen3VolumeDefinition {
            game: if own_terms { GameId::HaloReach } else { GameId::Halo3 },
            length: fixed(4.0),
            offset: fixed(0.0),
            density: fixed(1.0),
            profile_length: fixed(0.5),
            thickness: fixed(0.5),
            color: white(),
            alpha,
            intensity: fixed(2.0),
            brightness_ratio: 1.0,
            own_terms,
            circular: None,
            lod: None,
            precompiled: None,
            sort: SortBias::default(),
            appearance: 0,
            shader: Arc::new(SpriteShader::plain(AlphaBlendMode::AddSrcTimesSrcAlpha)),
            others: Vec::new(),
            static_profiles: None,
        }
    }

    /// At the origin pointing along x, with the primary scale `scale`.
    fn now(scale: FunctionValue) -> CarriedNow<'static> {
        CarriedNow {
            object: None,
            frame: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            functions: FunctionsAt::EMPTY,
            change_color: None,
            scales: [scale, FunctionValue::ON],
            time: 0.0,
            age: 0.0,
            made_by_effect: false,
        }
    }

    /// Side on, from `distance` out along -y.
    fn view(distance: f32) -> View {
        View { position: [0.0, -distance, 0.0], forward: [0.0, 1.0, 0.0], ..View::default() }
    }

    const SEEDS_FOR_TESTS: usize = super::super::SEEDS;

    fn quads_at(volume: &Gen3VolumeDefinition, scale: FunctionValue, stops: f32) -> Vec<VolumeQuad> {
        let mut out = Vec::new();
        volume.quads(&now(scale), None, [0.0; SEEDS_FOR_TESTS], &view(10.0), stops, &mut out);
        out
    }

    /// Reach's `V_ILLUM_EXPOSURE` at `stops`, with its self-illumination's
    /// preferred 0 and scale 0.3: `2^(0.3 stops) / 8`.
    fn illum_exposure(stops: f32) -> f32 {
        (0.3 * stops).exp2() / 8.0
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5 * b.abs().max(1.0)
    }

    /// Reach's state 6 is the LOD amount, 1 without `lod enabled`; Halo 3's
    /// reads 0.
    #[test]
    fn reachs_lod_input_reads_the_amount_and_halo_3s_none() {
        let state = Gen3VolumeState { lod: 0.7, ..Default::default() };
        assert_eq!(Gen3VolumeInput::Lod.of(&state), 0.7);
        let alpha_of = |own_terms: bool| {
            quads_at(&definition(own_terms, reading(Gen3VolumeInput::Lod, 0.0, 1.0)), FunctionValue::ON, 0.0)
                .first()
                .map(|quad| quad.color[3])
        };
        assert!(alpha_of(true).is_some_and(|alpha| alpha > 0.0), "{:?}", alpha_of(true));
        assert_eq!(alpha_of(false), Some(0.0), "Halo 3's lod is the nearest, 0");
    }

    /// `lights__light_volume.hlsl`: alpha is by intensity in both games; Reach's
    /// color at `V_ILLUM_EXPOSURE` by the stops, Halo 3's at its fixed exposure,
    /// a multiply at none; a baked row's color unclamped with alpha 1. The
    /// first profile, side on, has a brightness ratio of 1 and an overdraw of
    /// half a unit over a unit's spacing.
    #[test]
    fn a_profile_colour_takes_intensity_on_alpha_and_each_games_exposure() {
        let overdrawn = 0.5;
        let reach = definition(true, fixed(0.5));
        let first = quads_at(&reach, FunctionValue::ON, 0.0)[0];
        assert!(close(first.color[0], 2.0 * illum_exposure(0.0)), "{:?}", first.color);
        assert!(close(first.color[3], 0.5 * 2.0 / overdrawn), "{:?}", first.color);
        let brighter = quads_at(&reach, FunctionValue::ON, 1.0)[0];
        assert!(close(brighter.color[0], 2.0 * illum_exposure(1.0)), "the stops reach it: {:?}", brighter.color);
        let halo3 = quads_at(&definition(false, fixed(0.5)), FunctionValue::ON, 1.0)[0];
        assert!(close(halo3.color[0], 2.0 * H3_RENDER_EXPOSURE), "{:?}", halo3.color);
        assert!(close(halo3.color[3], 0.5 * 2.0 / overdrawn), "Halo 3's alpha scales by intensity too: {:?}", halo3.color);
        let baked = Gen3VolumeDefinition { precompiled: Some(vec![([3.0, 0.0, 0.0], 0.5); 4]), ..definition(true, fixed(0.5)) };
        let row = quads_at(&baked, FunctionValue::ON, 0.0)[0];
        assert!(close(row.color[0], 3.0 * illum_exposure(0.0)), "unclamped: {:?}", row.color);
        assert!(close(row.color[3], 1.0 / overdrawn), "a baked row's alpha is the ratio over the overdraw: {:?}", row.color);
        let mut multiply = definition(true, fixed(0.5));
        multiply.shader = Arc::new(SpriteShader::plain(AlphaBlendMode::Multiply));
        assert!(close(quads_at(&multiply, FunctionValue::ON, 1.0)[0].color[0], 2.0), "a multiply is not exposed");
    }

    /// `postprocess_build_precompiled_verts_if_needed` (tool 0x140DD2080): row
    /// `i` of `max` at `i / (max - 0.5)`, its color by intensity squared by
    /// alpha; the volume draws `max` of them on the live spacing.
    #[test]
    fn a_baked_row_is_placed_by_its_max_and_draws_that_many() {
        let mut volume = definition(true, reading(Gen3VolumeInput::Percentile, 0.0, 1.0));
        let rows = volume.bake(3);
        assert_eq!(rows.len(), 3);
        for (index, (color, thickness)) in rows.iter().enumerate() {
            let alpha = index as f32 / 2.5;
            assert!(close(color[0], 4.0 * alpha), "{index}: {color:?}");
            assert_eq!(*thickness, 0.5);
        }
        volume.precompiled = Some(rows);
        let quads = quads_at(&volume, FunctionValue::ON, 0.0);
        assert_eq!(quads.len(), 3, "the max, not the live 4");
        let middle = |quad: &VolumeQuad| quad.corners.iter().map(|(corner, _)| corner[0]).sum::<f32>() / 4.0;
        assert!((middle(&quads[1]) - middle(&quads[0]) - 1.0).abs() < 1e-5, "a unit apart, as live");
    }

    /// `effect_update_object` (Reach 360 tag_debug 0x82EB3128, Halo 4 360
    /// 0x82F148D8) stops a looping effect while its `a` function is off, so a
    /// volume draws nothing while its primary scale reads 0. The controls: the
    /// scale on draws, and no scale (always on) draws.
    #[test]
    fn a_volume_draws_nothing_while_its_scale_reads_off() {
        let volume = definition(true, fixed(1.0));
        assert!(quads_at(&volume, FunctionValue { value: 0.0, on: true }, 0.0).is_empty(), "off by its scale");
        assert!(quads_at(&volume, FunctionValue::OFF, 0.0).is_empty());
        assert_eq!(quads_at(&volume, FunctionValue { value: 1.0, on: true }, 0.0).len(), 4, "the control: on by its scale");
        assert_eq!(quads_at(&volume, FunctionValue::ON, 0.0).len(), 4, "the control: no scale is always on");
        assert!(volume.frame(&now(FunctionValue::OFF), None, [0.0; SEEDS_FOR_TESTS], &view(10.0)).is_none(), "nor does Halo 4's frame");
    }

    /// Halo 4's frame: profiles a spacing apart from the offset along the
    /// direction, each with its own place, the overall state the whole product
    /// of length and density, the LOD amount in state 6 and effect a in 7.
    #[test]
    fn a_halo_4_frame_places_its_profiles_and_fills_its_inputs() {
        let volume = Gen3VolumeDefinition {
            game: GameId::Halo4,
            length: fixed(3.5),
            offset: fixed(0.5),
            density: fixed(2.0),
            color: reading(Gen3VolumeInput::Percentile, 0.0, 1.0),
            appearance: 3,
            ..definition(true, fixed(1.0))
        };
        let frame = volume.frame(&now(FunctionValue::ON), None, [0.0; SEEDS_FOR_TESTS], &view(10.0)).expect("a frame");
        assert_eq!(frame.profiles, 7.0, "3.5 × 2");
        assert_eq!(frame.distance, 0.5);
        assert_eq!(frame.states.len(), 7);
        assert_eq!(frame.appearance, 3.0);
        assert_eq!(frame.states[0].position[0], 0.5);
        assert_eq!(frame.states[6].position[0], 0.5 + 0.5 * 6.0);
        assert_eq!(frame.states[0].percentile, 0.0);
        assert_eq!(frame.states[6].percentile, percentile(6, 7.0));
        assert_eq!(frame.states[6].percentile, 1.0);
        assert!(frame.states[6].color[0] > frame.states[0].color[0], "the color reads the place");
        assert_eq!(frame.inputs[0], 0.0, "the place is the profile's");
        assert_eq!(frame.inputs[6], 1.0, "no lod enabled: the full amount");
        assert_eq!(frame.inputs[7], 1.0, "no scale named: effect a is 1");
    }

    fn later(definition: &LightVolumeDefinition) -> &Gen3VolumeDefinition {
        match definition {
            LightVolumeDefinition::Later(volume) => volume,
            LightVolumeDefinition::Halo2(_) => panic!("a Halo 2 light volume"),
        }
    }

    /// With `BLAM_TEST_HREK`: Reach's volumes draw the `circular` disc from its
    /// option's defaults (`albedo_circular`'s 1.1 and 2.0) with no map, fade by
    /// `depth_fade` `on` (its default range 0.1), and a `lod enabled` one
    /// (roof_glow: in 30 over 15, out 100 over 0) reads its distances.
    #[test]
    fn kit_reach_volumes_read_circular_depth_fade_and_lod() {
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let read = |path: &str| {
            tags.runtime::<LightVolumeDefinition>((b"ltvl", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"))
        };
        let headlights = read(r"objects\vehicles\human\civilian\cargo_truck\fx\headlights");
        let headlights = later(&headlights);
        assert!(headlights.own_terms);
        assert_eq!(headlights.circular, Some([1.1, 2.0]));
        assert!(headlights.shader.maps.iter().all(Option::is_none), "a disc samples no map");
        assert_eq!(headlights.shader.depth_fade, Some(0.1));
        assert!(headlights.lod.is_none());
        let roof = read(r"levels\solo\m52\fx\roof_glow\roof_glow");
        let lod = later(&roof).lod.expect("lod enabled");
        assert_eq!((lod.near, lod.feather_in, lod.far, lod.feather_out, lod.always_one), (30.0, 15.0, 100.0, 0.0, false));
        assert_eq!(lod.inverse_in, 1.0 / 15.0);
        assert_eq!(lod.inverse_out, POSTPROCESS_EPSILON.recip(), "a feather of 0 is inverted over epsilon");
    }

    /// With `BLAM_TEST_H3EK`: Halo 3's volumes keep their map and have none of
    /// Reach's disc, depth fade, lod or baked rows.
    #[test]
    fn kit_halo_3_volumes_keep_their_map() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let path = r"objects\characters\masterchief\fx\flashlight";
        let flashlight = kit.tags().runtime::<LightVolumeDefinition>((b"ltvl", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let volume = later(&flashlight);
        assert!(!volume.own_terms && volume.shader.maps[0].is_some());
        assert!(volume.circular.is_none() && volume.shader.depth_fade.is_none() && volume.lod.is_none());
        assert!(volume.precompiled.is_none());
    }

    /// With `BLAM_TEST_H4EK`: every volume of the kit reads onto its `actual
    /// material`, with none of Reach's disc or baked rows, and the plasma
    /// turret's tripod lays out a frame at rest.
    #[test]
    fn kit_halo_4_volumes_draw_through_their_material() {
        let (Some(kit), Some(root)) = (kit(GameId::Halo4), kit_root(GameId::Halo4)) else { return };
        let tags = kit.tags();
        let path = r"objects\vehicles\covenant\turrets\plasma_turret\fx\tripod_light_volume";
        let tripod = tags.runtime::<LightVolumeDefinition>((b"ltvl", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let frame = later(&tripod).frame(&now(FunctionValue::ON), None, [0.0; SEEDS_FOR_TESTS], &view(2.0)).expect("it draws at rest");
        assert!(!frame.states.is_empty());
        let (mut read, mut total, mut failures) = (0, 0, Vec::new());
        for relative in tags_under(&root, &root, "light_volume_system") {
            let elements = tags.tag((b"ltvl", relative.as_str())).map_or(0, |tag| tag.root().elements("light_volumes").len());
            total += elements;
            let Ok(definition) = tags.runtime::<LightVolumeDefinition>((b"ltvl", relative.as_str()), &()) else {
                failures.push(relative);
                continue;
            };
            let on_material = LightVolumeDefinition::elements(&definition)
                .map(|element| later(element))
                .filter(|volume| matches!(volume.shader.material, SurfaceShader::Material(_)))
                .inspect(|volume| assert!(volume.circular.is_none() && volume.precompiled.is_none(), "{relative}"))
                .count();
            if on_material != elements {
                failures.push(relative);
            }
            read += on_material;
        }
        eprintln!("Halo 4: {read} of {total} volumes read, failed: {failures:?}");
        assert!(failures.is_empty(), "{failures:?}");
        assert!(read > 150, "volumes read: {read}");
    }
}
