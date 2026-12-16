//! What a Halo 4 level's started effects submit beside their particles where
//! Halo 4 differs from Reach ([`cheap_attachments_reach`](crate::effects::cheap_attachments_reach)):
//! a `shit` part's effect scale A, which `render_object_internal` reads where
//! Reach reads vitality 1 (M 0x1408EDD00), and an object's own render-always
//! shield as its settings.

use crate::objects::lights::OBJECT_FUNCTION_TIME;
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
