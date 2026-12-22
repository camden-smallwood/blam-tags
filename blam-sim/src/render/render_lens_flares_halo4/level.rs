//! The level's emitters keep the native H4 tag. The common sky discovery
//! supplies both direct sky attachments and its verified persistent effects.

use std::collections::HashMap;
use std::sync::Arc;

use crate::effects::lens_flares_halo4::{H4LensFlare, read_h4_lens_flare};
use crate::game::game_rules::{game_tick_rate, halo4_engine_game};
use crate::game::game_time::AUTHORED_TICK_RATE;
use crate::objects::light_locations::LightSearch;
use crate::objects::lights::Halo3Lights;
use crate::objects::object_definitions::halo3_object_definition;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_lights_halo4::{ATTACHED_CREATION_TICK, h4_object_light_flares};
use crate::objects::object_placement::LevelObjects;
use crate::render::render_lens_flares::{AttachmentScales, FlareOwner, FlareTable, Halo3Flares, LiveFlare, attachment_scales, flare_attachment_places, halo3_flare_sources, view_selected_sky_flare_sources};
use crate::render::render_lens_flares_reach::ListedLight;
use crate::render::render_view::View;
use crate::scenario::scenario_level_assembly_halo4::{Halo4AttachedAtFlag, cone_forward};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::{BackendTags, normalize_tag_path};
use blam_tags::TagStruct;

use super::{FLAG_OWNER_OBJECT, FLAG_OWNER_SKY, H4FlareInput, halo4_effect_flag_flares};

/// When an effect's flares are submitted. An effect the camera can't see is
/// marked invisible, and an invisible one submits none
/// (`effect_update_visibility`: H4 Sapien 0x140653A90, read at 0x140651740;
/// H2AMP Sapien 0x140651970, read at 0x14064F620).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectVisibility {
    /// While its location's cluster is in the PVS of the camera's cluster.
    CameraPvs,
    /// Wherever the camera is.
    Always,
}

impl EffectVisibility {
    /// By the `effect`'s flags.
    pub fn read(effect: &TagStruct<'_>) -> Self {
        let always = ["can penetrate walls (expensive)", "play effect even outside bsps (expensive)"];
        if always.iter().any(|flag| has_flag(*effect, "flags", flag)) { Self::Always } else { Self::CameraPvs }
    }
}

/// One emitter. The same tag can be referenced by several independent emitters.
pub struct H4LevelFlareSource {
    pub owner: FlareOwner,
    pub flare: Arc<H4LensFlare>,
    pub rest: H4FlareInput,
    /// Named scales on a direct object attachment. Keep even sources that
    /// are off at rest so a frame can turn them on without rebuilding.
    pub attachment_scales: Option<AttachmentScales>,
    /// A light's or a started effect's tint and scale, where they move.
    pub live: Option<LiveFlare>,
    pub listed_light: Option<ListedLight>,
    /// Where a light is looked for, which lists it in the map's clusters.
    pub light_search: Option<LightSearch>,
    /// A light's creation in game seconds, which its flare's age counts from
    /// (H4 Sapien 0x1412FBBC0, H2AMP Sapien 0x1412FA740); an object's or a
    /// sky's attachment passes an age of 0.
    pub light_created: Option<f32>,
    /// What the effect of an effect's flare asks of the camera.
    pub effect_visibility: Option<EffectVisibility>,
    /// The root and parallax of a camera-following sky, as for its geometry.
    pub sky_follow: Option<([f32; 3], f32)>,
}

impl H4LevelFlareSource {
    pub fn new(owner: FlareOwner, flare: Arc<H4LensFlare>, rest: H4FlareInput) -> Self {
        Self {
            owner, flare, rest, attachment_scales: None, live: None, listed_light: None, light_search: None, light_created: None,
            effect_visibility: None, sky_follow: None,
        }
    }

    /// World flags use the legacy synthetic sky owner, but are not gated by
    /// a sky. Ordinary sky emitters share the model's selected sky index.
    pub fn admitted(&self, view: &View, active_sky: Option<u16>, owner_delta: Option<&[f32; 12]>) -> bool {
        if let FlareOwner::Sky { sky, .. } = self.owner
            && sky != FLAG_OWNER_SKY
            && Some(sky) != active_sky.map(u32::from)
        {
            return false;
        }
        self.listed_light.is_none_or(|mut light| {
            if let Some(delta) = owner_delta {
                light.sphere = light.sphere.transformed(delta);
            }
            light.listed(view)
        })
    }

    /// The placed scene's inputs at `time` on its clock. Owners with a live
    /// pose or effect clock supply their current inputs instead.
    pub fn input_at(&self, objects: &LevelObjects, time: f32) -> (H4FlareInput, Option<FunctionValues>) {
        let mut input = H4FlareInput { time, ..self.rest };
        if let Some(created) = self.light_created {
            input.age = time - created;
        }
        if let Some(live) = &self.live {
            (input.tint, input.scale) = live.at(time);
        }
        let object = match self.owner {
            FlareOwner::Object { object, .. } => object as usize,
            _ => return (input, None),
        };
        if let Some(scales) = &self.attachment_scales {
            input.scale = scales.flare_scale(|name| objects.function_at(object, name, time));
        }
        let names = [&self.flare.time_color, &self.flare.age_color].into_iter()
            .flatten().map(|curve| &curve.input).filter(|name| !name.is_empty()).cloned().collect::<Vec<_>>();
        (input, Some(objects.function_values_at(object, &names, time)))
    }
}

#[derive(Default)]
pub struct H4LevelFlareSources {
    pub sources: Vec<H4LevelFlareSource>,
    pub warnings: Vec<String>,
}

/// Discover direct attachments, world flags and listed object lights. The sky
/// walk also discovers the known persistent sky effects. Object and flag
/// effects retain the legacy first-event admission and scale until their
/// live event feed is modeled. They draw through the same H4 path.
pub fn h4_level_flare_sources(
    level: &Level,
    objects: &LevelObjects,
    flags: &[Halo4AttachedAtFlag],
    effects: &[Halo4AttachedAtFlag],
    provider: &mut BackendTags,
    reader: &TagLoader,
) -> H4LevelFlareSources {
    let mut out = H4LevelFlareSources::default();
    let mut tags = HashMap::<String, Option<Arc<H4LensFlare>>>::new();
    let mut lens = |path: &str, warnings: &mut Vec<String>| {
        tags.entry(normalize_tag_path(path)).or_insert_with(|| {
            let read = read_h4_lens_flare(reader, path);
            if read.is_none() {
                warnings.push(format!("lens_flare {path}: no readable reflections"));
            }
            read.filter(|tag| !tag.flags.first_person_only).map(Arc::new)
        }).clone()
    };
    let input = |position, forward, scale, tint| H4FlareInput {
        position, forward, scale, tint, time: 0.0, age: 0.0, object_attached: false, effect_autofades: None,
    };
    let mut scales = HashMap::new();
    for (index, object) in objects.objects.iter().enumerate() {
        let Some(definition_index) = object.definition else { continue };
        let Some(definition) = objects.definition_of(index) else { continue };
        for (attachment, at) in definition.attachments.iter().enumerate() {
            if at.kind.group != Some(u32::from_be_bytes(*b"lens")) {
                continue;
            }
            let markers = flare_attachment_places(objects, index, &at.marker);
            if markers.is_empty() {
                continue;
            }
            let Some(flare) = lens(&at.kind.path, &mut out.warnings) else { continue };
            let names = scales.entry(definition_index).or_insert_with(|| attachment_scales(provider, &definition.tag));
            let Some(names) = names.get(attachment) else {
                out.warnings.push(format!("lens_flare {}: attachment scales unavailable in {}", at.kind.path, definition.tag.path));
                continue;
            };
            let tint = at.change_color.and_then(|channel| object.change_colors.get(channel).copied()).unwrap_or([1.0; 3]);
            for marker in markers {
                let mut source = H4LevelFlareSource::new(
                    FlareOwner::Object { object: index as u32, attachment: attachment as u32 },
                    flare.clone(),
                    input(marker.position, marker.axes[0], 1.0, tint),
                );
                source.attachment_scales = Some(names.clone());
                source.rest.object_attached = true;
                out.sources.push(source);
            }
        }
    }
    let (mut sky_tags, mut skies) = (FlareTable::default(), Halo3Flares::default());
    view_selected_sky_flare_sources(level, &mut sky_tags, &mut skies, provider);
    out.warnings.append(&mut skies.warnings);
    let mut sky_definitions = HashMap::new();
    for source in skies.sources {
        let FlareOwner::Sky { sky, attachment } = source.owner else { continue };
        let Some(tag) = sky_tags.tags.get(source.tag as usize) else { continue };
        let Some(flare) = lens(&tag.path, &mut out.warnings) else { continue };
        let mut made = H4LevelFlareSource::new(source.owner, flare, input(source.position, source.forward, source.scale, source.tint));
        let Some(definition) = sky_definitions.entry(sky).or_insert_with(|| {
            let reference = level.scenario.skies.get(sky as usize)?.sky.as_ref()?;
            halo3_object_definition(provider, reference, &mut out.warnings).map(|(definition, _)| definition)
        }) else { continue };
        made.rest.object_attached = definition.attachments.get(attachment as usize)
            .is_some_and(|at| at.kind.group == Some(u32::from_be_bytes(*b"lens")));
        if !made.rest.object_attached {
            made.rest.effect_autofades = Some(made.flare.flags.autofades);
        }
        made.sky_follow = source.sky_follow;
        out.sources.push(made);
    }
    for (index, flag) in flags.iter().enumerate() {
        if flag.tag.group != Some(u32::from_be_bytes(*b"lens")) {
            continue;
        }
        let Some(flare) = lens(&flag.tag.path, &mut out.warnings) else { continue };
        out.sources.push(H4LevelFlareSource::new(
            FlareOwner::Sky { sky: FLAG_OWNER_SKY, attachment: index as u32 },
            flare,
            input(flag.position, cone_forward(flag.facing), 1.0, [1.0; 3]),
        ));
    }
    let tick_rate = game_tick_rate(halo4_engine_game(reader.game())).unwrap_or(AUTHORED_TICK_RATE);
    for light in h4_object_light_flares(objects, reader) {
        let Some(flare) = lens(&light.lens_flare, &mut out.warnings) else { continue };
        let mut source = H4LevelFlareSource::new(
            FlareOwner::ObjectLight { object: light.object, light: light.light },
            flare,
            input(light.position, light.forward, light.scale, light.color),
        );
        source.listed_light = Some(light.listed);
        source.light_search = light.search;
        source.light_created = Some(ATTACHED_CREATION_TICK / tick_rate);
        source.live = light.live;
        out.sources.push(source);
    }
    // The legacy walk also finds the direct attachments and sky effects,
    // already read above. Reuse only its indirect world/object effect rows.
    let mut started = halo3_flare_sources(level, objects, &Halo3Lights::default(), 0.0, provider, reader.rules());
    halo4_effect_flag_flares(&mut started, effects, provider);
    let mut visibilities = HashMap::new();
    for source in started.sources {
        let FlareOwner::Effect { object, attachment, .. } = source.owner else { continue };
        let Some(tag) = started.tags.get(source.tag as usize) else { continue };
        let Some(flare) = lens(&tag.path, &mut out.warnings) else { continue };
        let mut emitted = input(source.position, source.forward, source.scale, source.tint);
        emitted.effect_autofades = Some(flare.flags.autofades);
        let mut made = H4LevelFlareSource::new(source.owner, flare, emitted);
        made.live = source.live;
        let effect = if object == FLAG_OWNER_OBJECT {
            effects.get(attachment as usize).map(|flag| &flag.tag)
        } else {
            objects.definition_of(object as usize).and_then(|definition| definition.attachments.get(attachment as usize)).map(|at| &at.kind)
        };
        made.effect_visibility = effect.map(|effect| {
            *visibilities.entry(normalize_tag_path(&effect.path)).or_insert_with(|| {
                provider.read_tag("effect", &effect.path).map_or(EffectVisibility::CameraPvs, |tag| EffectVisibility::read(&tag.root()))
            })
        });
        out.sources.push(made);
    }
    out.warnings.extend(started.warnings);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_tags::tag_file_backends::TagSource;
    use blam_tags_definitions::runtime::TagReference;

    use crate::game::game_rules::{HALO2AMP_SIM_RULES, HALO4_SIM_RULES, SimRules};
    use crate::objects::object_placement::{CreationOptions, Halo3ObjectInputs, ObjectType, level_objects};
    use crate::scenario::scenario_zone_state::level_load;

    fn kit(game: GameId, rules: &'static SimRules) -> Option<(BackendTags, TagLoader)> {
        let tags = blam_tags::test_kits::game_kit_tags(game)?;
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = BackendTags::kit_folder(game, tags.clone(), definitions.clone());
        let reader = TagLoader::new(
            Arc::new(TagSource::LooseFolder { root: tags, game: Some(game), definitions_root: definitions.clone() }),
            definitions, rules, true,
        );
        Some((provider, reader))
    }

    /// A `lens` attachment hangs on every marker of its name, 16 at most,
    /// and on none for a name the model lacks; `root` and an empty name are
    /// the object's root, even past a marker called `root`.
    #[test]
    fn an_attachment_flares_at_each_marker_of_its_name() {
        use crate::objects::object_definitions::{Halo3ObjectModel, ModelMarker};
        use crate::objects::object_placement::test_placed_object;
        let at = |x: f32| {
            let mut frame = IDENTITY_TRANSFORM;
            frame[9] = x;
            frame
        };
        let marker = |group: &str, x| ModelMarker { group: group.to_owned(), region: None, permutation: None, frame: at(x) };
        let mut markers = vec![marker("root", 50.0), marker("lamp", 1.0), marker("lamp", 2.0)];
        markers.extend((0..20).map(|n| marker("strip", n as f32)));
        let objects = LevelObjects {
            objects: vec![test_placed_object(0, "", at(100.0))],
            models: vec![Halo3ObjectModel { markers, ..Default::default() }],
            ..Default::default()
        };
        let places = |name: &str| flare_attachment_places(&objects, 0, name).iter().map(|marker| marker.position[0]).collect::<Vec<_>>();
        assert_eq!(places("LAMP"), [101.0, 102.0]);
        assert_eq!(places("strip").len(), 16);
        assert!(places("lost").is_empty());
        assert_eq!(places(""), [100.0]);
        assert_eq!(places("root"), [100.0]);
    }

    /// Either of an effect's two flags frees its flares from the camera's
    /// PVS; no other does.
    #[test]
    fn two_flags_keep_an_effect_visible_everywhere() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            for (flag, visibility) in [
                ("can penetrate walls (expensive)", EffectVisibility::Always),
                ("play effect even outside bsps (expensive)", EffectVisibility::Always),
                ("play even on hidden objects", EffectVisibility::CameraPvs),
            ] {
                let mut tag = blam_tags::TagFile::new(blam_tags::test_kits::definitions_root().join(game.as_str()).join("effect.json")).unwrap();
                assert_eq!(EffectVisibility::read(&tag.root()), EffectVisibility::CameraPvs);
                tag.root_mut().field_mut("flags").unwrap().flag_mut(flag).unwrap().set(true).unwrap();
                assert_eq!(EffectVisibility::read(&tag.root()), visibility, "{game:?} {flag}");
            }
        }
    }

    /// A light's flare ages from the light's creation, a tick before the
    /// level's first; any other source's age stays as it was made.
    #[test]
    fn only_a_lights_flare_ages_with_the_clock() {
        let flare = super::super::tests::bare_flare_at().flare;
        let rest = H4FlareInput {
            position: [0.0; 3], forward: [1.0, 0.0, 0.0], scale: 1.0, tint: [1.0; 3],
            time: 0.0, age: 0.0, object_attached: false, effect_autofades: None,
        };
        let mut light = H4LevelFlareSource::new(FlareOwner::ObjectLight { object: 0, light: 0 }, flare.clone(), rest);
        light.light_created = Some(ATTACHED_CREATION_TICK / 60.0);
        let objects = LevelObjects::default();
        let (input, _) = light.input_at(&objects, 5.0);
        assert_eq!((input.time, input.age), (5.0, 5.0 + 1.0 / 60.0));
        let sky = H4LevelFlareSource::new(FlareOwner::Sky { sky: 0, attachment: 0 }, flare, rest);
        assert_eq!(sky.input_at(&objects, 5.0).0.age, 0.0);
    }

    /// A direct attachment's scales, and a light's or an effect's own tint
    /// and scale, are read for the frame's moment.
    #[test]
    fn a_flares_inputs_follow_the_clock() {
        let objects = crate::objects::object_functions::live::blinking_test_level();
        let flare = super::super::tests::bare_flare_at().flare;
        let rest = H4FlareInput {
            position: [0.0; 3], forward: [1.0, 0.0, 0.0], scale: 1.0, tint: [1.0; 3],
            time: 0.0, age: 0.0, object_attached: false, effect_autofades: None,
        };
        let mut attached = H4LevelFlareSource::new(FlareOwner::Object { object: 0, attachment: 0 }, flare.clone(), rest);
        attached.attachment_scales = Some(AttachmentScales { primary: "blink".into(), secondary: String::new() });
        let mut light = H4LevelFlareSource::new(FlareOwner::ObjectLight { object: 0, light: 0 }, flare, rest);
        light.live = Some(LiveFlare::new(|time| ([time; 3], 2.0 * time)));
        for (time, blink) in [(0.0, 0.0), (0.75, 0.75), (1.25, 0.0)] {
            assert!((attached.input_at(&objects, time).0.scale - blink).abs() < 1e-2, "at {time}");
            let (input, _) = light.input_at(&objects, time);
            assert_eq!((input.tint, input.scale), ([time; 3], 2.0 * time));
        }
    }

    #[test]
    fn halo4_tower_keeps_both_suns_and_the_unclamped_occlusion_radius() {
        let Some((mut provider, reader)) = kit(GameId::Halo4, &HALO4_SIM_RULES) else { return };
        let level = level_load(&provider, r"levels\multi\ca_tower\ca_tower", None, &CreationOptions::default()).unwrap();
        let result = h4_level_flare_sources(&level, &LevelObjects::default(), &[], &[], &mut provider, &reader);
        let suns: Vec<_> = result.sources.iter().filter(|source| matches!(source.owner, FlareOwner::Sky { sky: 0, .. })).collect();
        assert_eq!(suns.len(), 2, "{:?}", result.warnings);
        assert!(suns.iter().all(|sun| sun.rest.effect_autofades == Some(true)));
        let mut profiles: Vec<_> = suns.iter().map(|sun| (sun.flare.reflections.len(), sun.flare.inner_scale)).collect();
        profiles.sort_by_key(|profile| profile.0);
        assert_eq!(profiles, [(1, 2_000_000.0), (2, 1.0)]);
    }

    #[test]
    fn legacy_world_and_object_effects_keep_independent_h4_emitters() {
        let Some((mut provider, reader)) = kit(GameId::Halo2Amp, &HALO2AMP_SIM_RULES) else { return };
        let level = level_load(&provider, r"levels\sway\ca_zanzibar\ca_zanzibar", None, &CreationOptions::default()).unwrap();
        // Put a second copy of this kit's effect on an ordinary object,
        // with the same marker but a translated world location.
        let sky = level.scenario.skies[0].sky.as_ref().unwrap();
        let (definition, model) = halo3_object_definition(&provider, sky, &mut Vec::new()).unwrap();
        let model = model.unwrap();
        let mut object = level_objects(&level, &Halo3ObjectInputs::default(), &provider).objects.into_iter().next().unwrap();
        object.kind = ObjectType::Scenery;
        object.definition = Some(0);
        object.model = Some(0);
        object.permutations = model.region_permutations(definition.variant(""));
        object.transform = IDENTITY_TRANSFORM;
        object.transform[9] = 256.0;
        let objects = LevelObjects { objects: vec![object], definitions: vec![definition], models: vec![model], ..Default::default() };
        let position = [12.0, 34.0, 56.0];
        let flag = Halo4AttachedAtFlag {
            bsp: 0, position, facing: [0.0; 3],
            tag: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: r"levels\sway\ca_zanzibar\fx\zanz_sunflare".to_owned() },
        };
        let result = h4_level_flare_sources(&level, &objects, &[], &[flag], &mut provider, &reader);
        let owner = |who| {
            let mut matching = result.sources.iter().filter(|source| source.owner == who);
            let only = matching.next().expect("one emitter for the specified owner");
            assert!(matching.next().is_none(), "the legacy walk must not duplicate the emitter");
            only
        };
        let sky = owner(FlareOwner::Sky { sky: 0, attachment: 0 });
        let attached = owner(FlareOwner::Effect { object: 0, attachment: 0, part: 0 });
        let world = owner(FlareOwner::Effect { object: FLAG_OWNER_OBJECT, attachment: 0, part: 0 });
        assert_eq!(world.rest.position, position);
        assert_eq!(attached.rest.position, [sky.rest.position[0] + 256.0, sky.rest.position[1], sky.rest.position[2]]);
        for effect in [attached, world] {
            assert!(Arc::ptr_eq(&effect.flare, &sky.flare), "share the tag data, not the source");
            assert_eq!(effect.rest.scale, 1.0);
            assert_eq!(effect.rest.effect_autofades, Some(false));
            assert!(effect.effect_visibility.is_some(), "an effect answers to the camera, not to its object");
        }
        assert_eq!(sky.effect_visibility, None);
        assert!(!sky.admitted(&View::default(), None, None));
        assert!(world.admitted(&View::default(), None, None), "structure flags are not sky-owned");
    }
}
