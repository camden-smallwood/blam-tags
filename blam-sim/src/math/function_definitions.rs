//! A function a tag drives by name: what it reads as its input and range,
//! and its `Mapping`. How each game samples one differs, and stays with it.

use std::sync::Arc;

use blam_tags::{TagFunction, TagStruct};

use crate::objects::object_functions::names::FunctionName;

/// `Input Variable`, `Range Variable` and `Mapping` under one field. An empty
/// name is [`FunctionName::NONE`].
#[derive(Debug, Clone)]
pub struct NamedFunction {
    pub input: FunctionName,
    pub range: FunctionName,
    pub function: Arc<TagFunction>,
}

impl NamedFunction {
    /// The function under `root`'s `name`, or none when it has no mapping.
    pub fn read(root: TagStruct<'_>, name: &str) -> Option<Self> {
        let holder = root.descend(name)?;
        Some(Self {
            input: FunctionName::of(holder.string_id("Input Variable")),
            range: FunctionName::of(holder.string_id("Range Variable")),
            function: Arc::new(tag_function_at(&holder, "Mapping")?),
        })
    }
}

/// The function under `holder`'s struct `name`, at its `function` field:
/// how Halo 2's light volumes and liquids hold theirs.
pub fn function_of(holder: TagStruct<'_>, name: &str) -> Option<TagFunction> {
    tag_function_at(&holder.descend(name)?, "function")
}

/// The `mapping_function` `name` under `holder`, as the engine's function:
/// a later engine's blob, a Halo 2 byte block, or Halo 2's laid-out fields.
pub fn tag_function_at(
    holder: &TagStruct<'_>,
    name: &str,
) -> Option<TagFunction> {
    let Some(field) = holder.field_path(&format!("{name}/data")) else {
        return laid_out_function(holder.descend(name)?);
    };
    // Later engines keep the bytes as one blob, in their own encoding.
    if let Some(data) = field.as_data() {
        return TagFunction::parse(data).ok();
    }
    let data = field.as_block()?;
    let bytes: Vec<u8> = (0..data.len())
        .filter_map(|index| data.element(index))
        .filter_map(|byte| byte.read_int_any("Value").map(|value| value as i8 as u8))
        .collect();
    blam_tags::TagFunction::parse_encoded(blam_tags::FunctionEncoding::H2, &bytes).ok()
}

/// Some of Halo 2's functions lay the engine's block out as fields: the header,
/// its four colors and the graphs' reals. Put back together it is what `data` is.
fn laid_out_function(mapping: TagStruct<'_>) -> Option<TagFunction> {
    // Raw, for what a ranged function keeps in its colors is its clamps, as
    // reals, and read as colors they would lose their top bytes. Older tags
    // stop short of the last two slots.
    let mut bytes = mapping.raw().to_vec();
    bytes.resize(blam_tags::tag_function::h2::HEADER_SIZE, 0);
    for value in mapping.elements("Values") {
        bytes.extend(value.read_real("Value")?.to_le_bytes());
    }
    blam_tags::TagFunction::parse_encoded(blam_tags::FunctionEncoding::H2, &bytes).ok()
}

/// What tool's `c_function_definition_editor` makes of a fixed value: a
/// Halo 2 function of type `kind`, clamped to `value` at both ends.
pub fn clamped_function(
    kind: blam_tags::tag_function::FunctionType,
    value: f32,
) -> Option<TagFunction> {
    use blam_tags::tag_function::{FunctionEncoding, H2Function};
    let mut function = H2Function::new(kind);
    function.set_clamp_range(value, value).ok()?;
    TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).ok()
}
