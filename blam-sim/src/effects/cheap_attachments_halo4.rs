//! What a Halo 4 level's started effects submit beside their particles where
//! Halo 4 differs from Reach ([`cheap_attachments_reach`](crate::effects::cheap_attachments_reach)):
//! a `shit` part's effect scale A, which `render_object_internal` reads where
//! Reach reads vitality 1 (M 0x1408EDD00), and an object's own render-always
//! shield as its settings; and the hosts of a level's cheap particles.
//!
//! Cheap particles: `EffectsSubmitCheapParts` (MCC 0x14037A7B0) walks every
//! live effect's running events each frame; the `cpem` case of
//! `EffectsSubmitCheapAttachment` (MCC 0x14036B960) adds an active emitter
//! (MCC 0x1403829C0) at every location instance of the part, at the effect's
//! scale A × B where the part's flags (0x20) take them, with its lightprobe's
//! intensity (`s_lightmap_sample::get_intensity`, MCC 0x1408E71A0; 1 when
//! the effect has none). Unlike the `gldf` and `ligh` cases it asks nothing
//! of the event's duration (`cheap_needs_event_duration`). The hosts are each
//! object's started attachments (lit by its root object's sample, as
//! `effect_lightprobe_update_from_effect` adopts it) and each
//! `structure_meta` flag's effect, on its spawn's stand-in object at the flag
//! and lit by the flag's own sample. An effect at a flag has no object: its
//! emitters' spawn reads the render time and the roll (MCC 0x1403839A0).

use std::sync::Arc;

use crate::effects::cheap_attachments_reach::{CheapHost, object_hosts};
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::lights::OBJECT_FUNCTION_TIME;
use crate::scenario::scenario_level_assembly_halo4::{Halo4AttachedAtFlag, Halo4LevelAssembly};
use crate::objects::object_placement::LevelObjects;
use crate::tag_files::tag_loader::TagLoader;

/// One started effect's `shit` part on a Halo 4 level object, as M
/// 0x1408EDD00 keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct H4EffectShieldPart {
    /// Reach's walk's part: object, `shield_impact`, age over duration and
    /// the location's first instance.
    pub part: crate::effects::cheap_attachments_reach::EffectShieldPart,
    /// The effect's scale A (its attachment's primary scale at rest, 1 when
    /// it names none), which `render_object_internal` reads where Reach
    /// reads vitality 1.
    pub scale: f32,
}

/// The `shit` parts object `index`'s started effects submit at rest (module
/// doc).
pub fn h4_effect_shield_parts(objects: &LevelObjects, index: usize, tag: &blam_tags::TagFile, reader: &TagLoader) -> Vec<H4EffectShieldPart> {
    use crate::objects::object_functions::object_value;
    let parts = crate::effects::cheap_attachments_reach::effect_shield_parts(objects, index, tag, reader);
    if parts.is_empty() {
        return Vec::new();
    }
    // Each part's effect's primary scale, by the shield it names.
    let mut scales = Vec::new();
    crate::effects::effects::for_each_attached_part(reader, tag, |part| {
        if part.group == u32::from_be_bytes(*b"shit") {
            scales.push((part.path.clone(), part.effect.scale_by.clone()));
        }
    });
    parts
        .into_iter()
        .map(|part| {
            let name = scales.iter().find(|(path, _)| *path == part.path).map(|(_, name)| name.clone()).unwrap_or_default();
            let scale = if name.is_empty() {
                1.0
            } else {
                let values = objects.function_values_at_rest(index, std::slice::from_ref(&name), OBJECT_FUNCTION_TIME);
                object_value(Some(&values), &name)
            };
            H4EffectShieldPart { part, scale }
        })
        .collect()
}

/// The object's own third-person shield where it renders always at rest
/// (module doc): its settings and path.
pub fn h4_always_shield(reader: &TagLoader, tag: &blam_tags::TagFile) -> Option<(crate::render::render_shield_reach::ShieldSettings, String)> {
    let model = crate::tag_files::tag_fields::object_block(tag, "model")?.read_tag_ref_path("model").filter(|path| !path.is_empty())?;
    let model = reader.load(&model, "model", *b"hlmt").ok()?;
    let path = crate::render::render_shield_reach::shield_impact_path(&model)?;
    let settings = crate::render::render_shield_reach::ShieldSettings::read(reader, &path)?;
    settings.showing(0.0).then_some((settings, path))
}

/// Every object of `objects` and every spawned flag effect of `flags` as a
/// cheap particle host (module doc). `definitions` is the definitions root
/// the flags' stand-in objects are made from.
pub fn h4_cheap_hosts(
    objects: &LevelObjects,
    assembly: &Halo4LevelAssembly,
    flags: &[&Halo4AttachedAtFlag],
    reader: &TagLoader,
    definitions: &std::path::Path,
) -> Vec<CheapHost> {
    use crate::render::render_exposure::effect_probe_intensity;
    // An attachment's lightprobe is its root object's cached lighting.
    let intensity_of = |index: usize| {
        let object = objects.objects.get(index)?;
        let root = objects.objects.get(object.root as usize).map_or(object.created, |root| root.created);
        let sample = assembly.object_lights.get(root as usize).and_then(|light| light.sample.as_ref());
        Some(effect_probe_intensity(sample))
    };
    let mut hosts = object_hosts(objects, reader, &intensity_of);
    for flag in flags {
        let sample = assembly.effects.iter().position(|known| std::ptr::eq(known, *flag)).and_then(|at| assembly.effect_samples.get(at)).and_then(Option::as_ref);
        hosts.extend(h4_flag_host(reader, flag, effect_probe_intensity(sample), definitions));
    }
    hosts
}

/// A flag's effect as a host: its spawn's stand-in object at the flag, lit
/// at `intensity`, with no object.
pub fn h4_flag_host(reader: &TagLoader, flag: &Halo4AttachedAtFlag, intensity: f32, definitions: &std::path::Path) -> Option<CheapHost> {
    let path = flag.tag.path.as_str();
    let object = crate::objects::object_definitions::stand_in_object(definitions, crate::game::game_rules::halo4_engine_game(reader.game()), path).ok()?;
    let effect = reader.load(path, "effect", *b"effe").ok()?;
    let names: Vec<String> = std::iter::once(String::new())
        .chain(crate::tag_files::tag_fields::elements(effect.root(), "locations").into_iter().map(|location| crate::effects::effects::marker_name(location, "marker name")))
        .collect();
    Some(CheapHost {
        tag: Arc::new(object),
        markers: flag_world_markers(&names, flag.position, flag.facing),
        origin: flag.position,
        cluster: None,
        intensity: Some(intensity),
        object: None,
    })
}

/// [`flag_markers`](crate::scenario::structure_meta_halo4::flag_markers) placed at the flag: each at the flag's
/// frame (`flag_transform`).
fn flag_world_markers(names: &[String], position: [f32; 3], facing: [f32; 3]) -> Vec<RenderModelPreviewMarker> {
    let m = crate::scenario::structure_meta_halo4::flag_transform(position, facing);
    let axes = [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]];
    crate::scenario::structure_meta_halo4::flag_markers(names)
        .into_iter()
        .map(|marker| RenderModelPreviewMarker { position, axes, ..marker })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flag's markers stand at the flag, turned by its facing (the
    /// control: no facing keeps the unturned frame).
    #[test]
    fn flag_markers_stand_at_the_flag() {
        let names = vec![String::new(), "marker".to_owned()];
        let still = flag_world_markers(&names, [1.0, 2.0, 3.0], [0.0; 3]);
        assert_eq!(still.len(), 2);
        assert!(still.iter().all(|m| m.position == [1.0, 2.0, 3.0]));
        assert_eq!(still[0].axes[0], [1.0, 0.0, 0.0]);
        let turned = flag_world_markers(&names, [0.0; 3], [std::f32::consts::FRAC_PI_2, 0.0, 0.0]);
        assert!(turned[0].axes[0][0].abs() < 1e-6 && (turned[0].axes[0][1] - 1.0).abs() < 1e-6, "{:?}", turned[0].axes);
    }
}
