//! What Halo CE's objects carry and how they rest, over `a30` and `a10`:
//!
//! - lights (`objects::carried`): those of an object's own definition in the
//!   order of its tag. A `dynamic` light shines once an attachment, at the first
//!   marker or without one at the origin (`light_reconnect_to_map`); its lens
//!   flare stands at every marker found, up to eight (`lights_preprocess_scene`);
//! - device power: a device without a power group has none exactly when it is
//!   `initially off`; what is no device has no power at all;
//! - shadow casters: a caster's shadow matrix holds its bounding sphere's center
//!   in its receiver box, and not a point 5 radii above it.
//!
//! Kit from `BLAM_TEST_HCEEK`; without it the tests pass over.

mod visibility_common;

use blam_sim::objects::carried::{CarriedThings, carried};
use blam_sim::objects::light_definitions::LightDefinition;
use blam_sim::objects::object_attachments::CarriedSource;
use blam_sim::objects::object_attachments_halo1::Halo1ShadowMatrix;
use blam_sim::objects::object_placement::ObjectOrigin;
use blam_sim::objects::object_states::ObjectLight;
use blam_tags::game::GameId;
use std::collections::BTreeMap;
use visibility_common::{kit, loaded_level};

const LEVELS: [&str; 2] = [r"levels\a30\a30", r"levels\a10\a10"];

#[test]
fn the_crashed_lifepod_loads_its_gbxmodel() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, LEVELS[0], None);
    let path = r"scenery\vehicles\lifepod_crashed\lifepod_crashed";
    let object = level.objects.iter().find_map(|(index, object)| {
        let definition = level.objects.definition_of(index)?;
        (matches!(object.origin, ObjectOrigin::Placed { .. }) && definition.tag.path.eq_ignore_ascii_case(path)).then_some(index)
    }).expect("a placed crashed lifepod");
    let model = level.objects.model_of(object).expect("the placed lifepod has a render model");
    assert_eq!(model.render_model.group, Some(u32::from_be_bytes(*b"mod2")));
    assert!(model.render_model.path.eq_ignore_ascii_case(path));
    assert!(
        model.regions.iter().flat_map(|region| &region.permutations).any(|permutation| permutation.sections.iter().any(|&section| section >= 0)),
        "the lifepod has drawable geometry"
    );
}

/// The most markers of one name a light is hung at.
const MOST_MARKERS: usize = 8;

/// How many lights an attachment hangs up, and how many of them shine.
#[derive(Debug, Default, PartialEq, Eq)]
struct HungUp {
    lights: usize,
    shining: usize,
}

#[test]
fn objects_carry_the_lights_of_their_tags() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    for path in LEVELS {
        let level = loaded_level(&tags, path, None);
        let things = carried(&level.objects, &tags);
        // By object and attachment.
        let mut hung: BTreeMap<(u32, u16), HungUp> = BTreeMap::new();
        let mut order = Vec::new();
        for light in &things.lights {
            let CarriedSource::Attachment { index } = light.source else { panic!("{path}: a light that no attachment made: {:?}", light.source) };
            let LightDefinition::Halo1(definition) = &*light.definition else { panic!("{path}: a light of another game") };
            let attachments = &level.objects.definition_of(light.at.object).expect("a definition").attachments;
            let attachment = attachments.iter().find(|attachment| attachment.index == index).expect("the attachment of the light");
            assert!(attachment.tag.path.eq_ignore_ascii_case(&definition.tag.path), "{path}: {} for {}", definition.tag.path, attachment.tag.path);
            assert_eq!((light.scales.primary, light.scales.secondary), (attachment.primary_scale, attachment.secondary_scale), "{path}");
            assert_eq!(light.change_color, attachment.change_color, "{path}");
            let up = hung.entry((light.at.object.0, index)).or_default();
            up.lights += 1;
            up.shining += usize::from(definition.dynamic);
            order.push((light.at.object.0, index));
        }
        assert!(order.is_sorted(), "{path}: object by object, attachment by attachment");

        let mut wanted: BTreeMap<(u32, u16), HungUp> = BTreeMap::new();
        for (index, object) in level.objects.iter() {
            if matches!(object.origin, ObjectOrigin::Sky { .. }) {
                continue;
            }
            let Some(definition) = level.objects.definition_of(index) else { continue };
            for attachment in definition.attachments.iter().filter(|attachment| attachment.tag.group == Some(u32::from_be_bytes(*b"ligh"))) {
                let light = tags.runtime::<LightDefinition>(&attachment.tag, &()).unwrap_or_else(|error| panic!("{path}: {error}"));
                let LightDefinition::Halo1(light) = &*light else { panic!("{path}: a light of another game") };
                let markers = match level.objects.model_of(index) {
                    _ if attachment.marker.is_empty() => 1,
                    Some(model) => model.drawn_markers(&attachment.marker, &object.permutations).count().min(MOST_MARKERS),
                    None => 0,
                };
                let shining = usize::from(light.dynamic);
                let lights = if light.flare.is_some() { markers.max(shining) } else { shining };
                if lights > 0 {
                    wanted.insert((index.0, attachment.index), HungUp { lights, shining });
                }
            }
        }
        eprintln!("{path}: {} objects, {} lights at {} attachments", level.objects.objects.len(), things.lights.len(), wanted.len());
        assert_eq!(hung, wanted, "{path}");
        assert!(!wanted.is_empty(), "{path}: the level has lamps");
    }
}

#[test]
fn a_dynamic_light_still_hangs_on_an_owner_without_a_model() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let level = loaded_level(&tags, LEVELS[0], None);
    let things = carried(&level.objects, &tags);
    let light = things.lights.iter().find(|light| {
        light.at.marker.is_some() && matches!(&*light.definition, LightDefinition::Halo1(definition) if definition.dynamic)
    }).expect("a dynamic light with a model marker");
    let mut objects = (*level.objects).clone();
    objects.objects[light.at.object.at()].model = None;

    let model_less = CarriedThings::of(&objects, &[light.at.object], &tags);
    let mut same = model_less.lights.iter().filter(|other| other.source == light.source);
    let origin = same.next().expect("an origin fallback for the dynamic light");
    assert!(same.next().is_none());
    assert_eq!((origin.at.object, origin.at.marker), (light.at.object, None));
    assert!(matches!(&*origin.definition, LightDefinition::Halo1(definition) if definition.dynamic && definition.flare.is_none()));
}

#[test]
fn devices_have_the_power_their_placement_gives() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    for path in LEVELS {
        let level = loaded_level(&tags, path, None);
        let (mut off, mut on) = (0, 0);
        for (index, object) in level.objects.iter() {
            assert_eq!(object.device.is_some(), object.kind.is_device(), "{path}: object {}", index.0);
            let (Some(device), ObjectOrigin::Placed { placement, .. }) = (object.device, object.origin) else { continue };
            let placed = level.scenario.placements.get(placement as usize).and_then(|placement| placement.device.as_ref());
            if let Some(placed) = placed.filter(|placed| placed.power_group.is_none()) {
                assert_eq!(device.power == 0.0, placed.initially_off, "{path}: placement {placement}");
            }
            *if device.power == 0.0 { &mut off } else { &mut on } += 1;
        }
        eprintln!("{path}: {off} devices off, {on} on");
        assert!(on > 0, "{path}: a door has power");
    }
}

#[test]
fn a_shadow_box_holds_its_caster() {
    let Some(kit) = kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    for path in LEVELS {
        let level = loaded_level(&tags, path, None);
        let mut casters = 0;
        for (index, object) in level.objects.iter() {
            let ObjectLight::Halo1(light) = level.lighter.light_one(&level.objects, index, &object.transform) else { continue };
            let Some(definition) = level.objects.definition_of(index) else { continue };
            let sphere = definition.lighting_bounds.world(&object.transform);
            let (center, radius) = (sphere.center, sphere.radius);
            if !light.casts_shadow || radius <= 0.0 {
                continue;
            }
            let up = light.lighting.shadow_vector;
            let matrix = Halo1ShadowMatrix::new(center, radius, up);
            assert!(matrix.box_contains(matrix.position), "{path}: object {}", index.0);
            let above: [f32; 3] = std::array::from_fn(|axis| center[axis] - up[axis] * 5.0 * radius);
            assert!(!matrix.box_contains(above), "{path}: object {}: the box ends half a radius behind the center", index.0);
            casters += 1;
        }
        eprintln!("{path}: {casters} shadow casters with a radius");
        assert!(casters > 0, "{path}: no caster has a radius");
    }
}
