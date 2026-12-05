//! The parsers: walkers from `&TagFile` / `&TagStruct` to the runtime
//! types declared in the parent module, and the block readers they share.

use super::*;
use crate::api::{TagBlock, TagStruct};
use crate::fields::TagFieldType;
use crate::file::TagFile;
use crate::math::ArgbColor;
use crate::typed_enums::{EnumRead, Flags};

const GROUP_RM:   [u8; 4] = *b"rm  ";
const GROUP_RMDF: [u8; 4] = *b"rmdf";
const GROUP_RMOP: [u8; 4] = *b"rmop";
const GROUP_RMT2: [u8; 4] = *b"rmt2";

fn check_group(tag: &TagFile, allowed: &[[u8; 4]]) -> Result<(), RenderMethodError> {
    let actual = tag.group().tag.to_be_bytes();
    if allowed.iter().any(|g| g == &actual) {
        Ok(())
    } else {
        Err(RenderMethodError::WrongGroup { expected: allowed.first().copied().unwrap_or_default(), actual })
    }
}

// ---- RenderMethod ----

/// The `c_render_method` a subclass's root inherits: the struct reached by
/// following first fields that are structs until one is named
/// "render_method". `None` when the chain ends first.
fn inherited_render_method(root: TagStruct<'_>) -> Option<TagStruct<'_>> {
    let mut current = root;
    loop {
        let first = current.fields().next()?;
        if first.field_type() != TagFieldType::Struct {
            return None;
        }
        let name = first.clean_name();
        let next = current.descend(&name)?;
        if name == "render_method" {
            return Some(next);
        }
        current = next;
    }
}

impl RenderMethod {
    /// Parse the base `rm  ` tag or any group that inherits it. A child
    /// group embeds its parent's struct as the first field of its root
    /// (and a grandchild its parent's, which embeds `c_render_method` in
    /// turn), so every `rm**` subclass (rmsh, rmtr, ODST's rmss and rmbk,
    /// Reach's rmgl and rmmx, H4's rmwf, ...) reaches a struct named
    /// "render_method" by following first fields. That is the test, not a
    /// list of groups, which would miss each new subclass a game adds.
    pub fn from_tag(tag: &TagFile) -> Result<Self, RenderMethodError> {
        let group_tag = tag.group().tag;
        let root = tag.root();
        let rm = if group_tag.to_be_bytes() == GROUP_RM {
            Some(root)
        } else {
            inherited_render_method(root)
        }
        .ok_or(RenderMethodError::WrongGroup {
            expected: GROUP_RM,
            actual: group_tag.to_be_bytes(),
        })?;
        let mut out = Self::from_struct(&rm)?;
        out.group_tag = group_tag;
        out.class = RenderMethodClass::from_group_tag(group_tag.to_be_bytes())
            .unwrap_or_default();
        // Read the subclass's OUTER `sted` material name(s) — they live
        // on `root` (the subclass struct), siblings of the embedded
        // `render_method` field, so they're only reachable here (not in
        // `from_struct`). Each subclass declares its own: terrain one per
        // blend channel (`material name 0`-`3`), Reach's mux up to 8,
        // most others one `material name`, some none.
        if group_tag.to_be_bytes() != GROUP_RM {
            for field in root.fields() {
                let name = field.clean_name();
                if field.field_type() == TagFieldType::StringId
                    && (name == "material name" || name.starts_with("material name "))
                {
                    out.material_names.push(root.read_string_id(&name).unwrap_or_default());
                }
            }
        }
        Ok(out)
    }

    /// Parse from an in-place `c_render_method` struct view. Used both
    /// by [`Self::from_tag`] and by callers that already have a
    /// `TagStruct` cursor (e.g., walking an embedded render_method
    /// inside a different group).
    pub fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        let definition_path = s.read_tag_ref_path("definition")
            .unwrap_or_default();

        let options = s.field("options")
            .and_then(|f| f.as_block())
            .map(|b| read_short_block(&b))
            .unwrap_or_default();

        let parameters = s.field("parameters")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec(&b, RenderMethodParameter::from_struct))
            .unwrap_or_default();

        let postprocess_definition = s.field("postprocess")
            .and_then(|f| f.as_block())
            .filter(|b| !b.is_empty())
            .and_then(|b| b.element(0))
            .map(|e| RenderMethodPostprocessDefinition::from_struct(&e))
            .transpose()?;

        // Field-name lookups are markup-insensitive (field_name_matches cleans
        // both sides), so the bare name matches whether a tag stored the clean
        // form or kept a `*`/`!` marker — no need to try both forms.
        let flags = s.flags_named("shader flags").unwrap_or_default();
        let sort_layer = s.enum_or_default("sort layer");
        let runtime_flags = s.flags_named("runtime flags").unwrap_or_default();
        let custom_fog_setting_index = s.read_int_any("Custom fog setting index")
            .unwrap_or(0) as i32;
        let prediction_atom_index = s.read_int_any("prediction atom index")
            .unwrap_or(-1) as i32;

        let reference = s.read_tag_ref_with_group("reference");
        let is_template = s.read_int_any("is template").unwrap_or(0) != 0;
        let locked_options = s.read_int_any("locked options").unwrap_or(0) as u32;
        let locked_parameters = s.field("locked parameters")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec(&b, RenderMethodLockedParameter::from_struct))
            .unwrap_or_default();
        let version = s.read_int_any("version").unwrap_or(0) as u8;

        Ok(Self {
            definition_path,
            version,
            reference,
            is_template,
            locked_options,
            locked_parameters,
            options,
            parameters,
            postprocess_definition,
            flags,
            sort_layer,
            runtime_flags,
            custom_fog_setting_index,
            prediction_atom_index,
            group_tag: 0,  // overridden by from_tag; from_struct callers don't have outer context
            class: RenderMethodClass::Base, // overridden by from_tag / embedded walkers
            material_names: Vec::new(),      // outer-struct fields: from_tag only
        })
    }
}

// ---- RenderMethodDefinition ----

impl RenderMethodDefinition {
    pub fn from_tag(tag: &TagFile) -> Result<Self, RenderMethodError> {
        check_group(tag, &[GROUP_RMDF])?;
        Self::from_struct(&tag.root())
    }

    pub fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        let global_options_path = s.read_tag_ref_path("global options").unwrap_or_default();

        let categories = s.field("categories")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec(&b, RenderMethodDefinitionCategory::from_struct))
            .unwrap_or_default();

        let shared_pixel_shaders_path = s.read_tag_ref_path("shared pixel shaders")
            .unwrap_or_default();
        let shared_vertex_shaders_path = s.read_tag_ref_path("shared vertex shaders")
            .unwrap_or_default();

        let flags = s.read_int_any("flags").unwrap_or(0) as u32;
        let version = s.read_int_any("version").unwrap_or(0) as u32;

        Ok(Self {
            global_options_path,
            categories,
            shared_pixel_shaders_path,
            shared_vertex_shaders_path,
            flags,
            version,
        })
    }
}

impl RenderMethodDefinitionCategory {
    fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        Ok(Self {
            category_name: s.read_string_id("category name").unwrap_or_default(),
            vertex_function: s.read_string_id("vertex function").unwrap_or_default(),
            pixel_function: s.read_string_id("pixel function").unwrap_or_default(),
            options: s.field("options")
                .and_then(|f| f.as_block())
                .map(|b| read_block_vec(&b, RenderMethodDefinitionCategoryOption::from_struct))
                .unwrap_or_default(),
        })
    }
}

impl RenderMethodDefinitionCategoryOption {
    fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        Ok(Self {
            option_name: s.read_string_id("option name").unwrap_or_default(),
            option_path: s.read_tag_ref_path("option").unwrap_or_default(),
            vertex_function: s.read_string_id("vertex function").unwrap_or_default(),
            pixel_function: s.read_string_id("pixel function").unwrap_or_default(),
        })
    }
}

// ---- RenderMethodOption ----

/// Every option name of the enum field `field`, in schema order.
/// A stored filter mode, resolved by its option name in this game's schema
/// (as the rmop default is), since later games reuse Halo 3's positions 3,
/// 5, 8 and 9 for other modes. A field the schema does not name falls back to
/// Halo 3's positions.
fn read_filter_mode(s: &TagStruct<'_>, field: &str) -> BitmapFilterMode {
    if let Some(mode) = s.enum_value::<BitmapFilterMode, i16>(field).and_then(EnumRead::known) {
        return mode.get();
    }
    s.read_int_any(field).and_then(BitmapFilterMode::from_index).unwrap_or_default()
}

fn enum_option_names(s: &TagStruct<'_>, field: &str) -> Vec<String> {
    match s.field(field).and_then(|f| f.options()) {
        Some(crate::TagOptions::Enum { names, .. }) => names.into_iter().map(str::to_owned).collect(),
        _ => Vec::new(),
    }
}

impl RenderMethodOption {
    pub fn from_tag(tag: &TagFile) -> Result<Self, RenderMethodError> {
        check_group(tag, &[GROUP_RMOP])?;
        Self::from_struct(&tag.root())
    }

    pub fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        let block = s.field("parameters").and_then(|f| f.as_block());
        let parameters = block
            .as_ref()
            .map(|b| read_block_vec(b, RenderMethodOptionParameter::from_struct))
            .unwrap_or_default();
        // The names come from the schema, through any one element.
        let first = block.as_ref().and_then(|b| b.element(0));
        let names = |field: &str| first.as_ref().map(|e| enum_option_names(e, field)).unwrap_or_default();
        Ok(Self {
            parameters,
            filter_mode_names: names("default filter mode"),
            address_mode_names: names("default address mode"),
        })
    }
}

impl RenderMethodOptionParameter {
    fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        let default_color = match s.field("default color").and_then(|f| f.value()) {
            Some(crate::fields::TagFieldData::ArgbColor(c)) => c,
            _ => ArgbColor(0),
        };
        Ok(Self {
            parameter_name: s.read_string_id("parameter name").unwrap_or_default(),
            parameter_type: s.enum_value("parameter type").and_then(EnumRead::known),
            source_extern: s.enum_value("source extern").and_then(EnumRead::known),
            default_bitmap_path: s.read_tag_ref_path("default bitmap").unwrap_or_default(),
            default_real_value: s.read_real("default real value").unwrap_or(0.0),
            default_int_bool_value: s.read_int_any("default int/bool value").unwrap_or(0) as i32,
            flags: s.read_int_any("flags").unwrap_or(0) as i16,
            // rmop defaults are true schema enums — resolve by embedded
            // name (drift-immune).
            default_filter_mode: s.enum_or_default("default filter mode"),
            default_comparison_function: s.enum_or_default("default comparison function"),
            default_address_mode: s.enum_or_default("default address mode"),
            default_filter_mode_index: s.read_int_any("default filter mode").unwrap_or(0) as i16,
            default_address_mode_index: s.read_int_any("default address mode").unwrap_or(0) as i16,
            anisotropy_amount: s.read_int_any("anisotropy amount").unwrap_or(0) as i16,
            default_color,
            default_bitmap_scale: s.read_real("default bitmap scale").unwrap_or(0.0),
            help_text: s.field("help text")
                .and_then(|f| f.as_data())
                .and_then(|b| std::str::from_utf8(b).ok())
                .map(|s| s.trim_end_matches('\0').to_owned())
                .unwrap_or_default(),
        })
    }
}

// ---- RenderMethodTemplate ----

impl RenderMethodTemplate {
    pub fn from_tag(tag: &TagFile) -> Result<Self, RenderMethodError> {
        check_group(tag, &[GROUP_RMT2])?;
        Self::from_struct(&tag.root())
    }

    pub fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        // For MCC tags, the rmt2's top-level passes/routing/constants
        // are EMPTY. The PC platform's data lives in `other platforms[0]`
        // (a `s_platform_data` struct). Try the top level first; fall
        // through to `other platforms[0]` whenever a block is empty.
        let other_platforms = s.field("other platforms").and_then(|f| f.as_block());
        let pc_platform = other_platforms
            .as_ref()
            .and_then(|b| b.element(0));

        // Pick the source for each block: prefer top-level if non-empty,
        // else fall through to other_platforms[0].
        let pick_block = |name: &str| -> Option<crate::api::TagBlock<'_>> {
            let top = s.field(name).and_then(|f| f.as_block());
            if top.as_ref().is_some_and(|b| !b.is_empty()) {
                return top;
            }
            pc_platform.as_ref()
                .and_then(|p| p.field(name))
                .and_then(|f| f.as_block())
        };

        Ok(Self {
            vertex_shader_path: s.read_tag_ref_path("vertex shader")
                .or_else(|| pc_platform.as_ref().and_then(|p| p.read_tag_ref_path("vertex shader")))
                .unwrap_or_default(),
            pixel_shader_path: s.read_tag_ref_path("pixel shader")
                .or_else(|| pc_platform.as_ref().and_then(|p| p.read_tag_ref_path("pixel shader")))
                .unwrap_or_default(),
            // Like the blocks: MCC Halo 3, ODST and Reach templates hold 0 at
            // the top level and the real bits in `other platforms[0]`, and
            // `flags_named` is `Some` whenever the field exists, so an empty
            // top-level value has to fall through rather than win.
            available_entry_points: s.flags_named("available entry points")
                .filter(|f: &Flags<EntryPointFlags, u32>| !f.is_empty())
                .or_else(|| pc_platform.as_ref().and_then(|p| p.flags_named("available entry points")))
                .unwrap_or_default(),
            entry_points: pick_block("entry points")
                .map(|b| read_tag_block_index_block(&b))
                .unwrap_or_default(),
            passes: pick_block("passes")
                .map(|b| read_block_vec_infallible(&b, RenderMethodTemplatePass::from_struct))
                .unwrap_or_default(),
            routing_info: pick_block("routing info")
                .map(|b| read_block_vec_infallible(&b, RenderMethodRoutingInfo::from_struct))
                .unwrap_or_default(),
            float_constants: read_constant_table_or(s, pc_platform.as_ref(), "float constants"),
            int_constants: read_constant_table_or(s, pc_platform.as_ref(), "int constants"),
            bool_constants: read_constant_table_or(s, pc_platform.as_ref(), "bool constants"),
            textures: read_constant_table_or(s, pc_platform.as_ref(), "textures"),
        })
    }
}

/// Read a constant-table block, preferring the top-level field when
/// non-empty and falling through to `other platforms[0]` for MCC's
/// per-platform schema.
fn read_constant_table_or(
    top: &TagStruct<'_>,
    pc_platform: Option<&TagStruct<'_>>,
    name: &str,
) -> Vec<String> {
    let top_block = top.field(name).and_then(|f| f.as_block());
    if top_block.as_ref().is_some_and(|b| !b.is_empty()) {
        return read_constant_table(top, name);
    }
    if let Some(p) = pc_platform {
        return read_constant_table(p, name);
    }
    Vec::new()
}

impl RenderMethodTemplatePass {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            bitmaps:                       read_packed_block_index(s, "bitmaps"),
            vertex_real_constants:         read_packed_block_index(s, "vertex real constants"),
            vertex_int_constants:          read_packed_block_index(s, "vertex int constants"),
            vertex_bool_constants:         read_packed_block_index(s, "vertex bool constants"),
            pixel_real_constants:          read_packed_block_index(s, "pixel real constants"),
            pixel_int_constants:           read_packed_block_index(s, "pixel int constants"),
            pixel_bool_constants:          read_packed_block_index(s, "pixel bool constants"),
            extern_bitmaps:                read_packed_block_index(s, "extern bitmaps"),
            extern_vertex_real_constants:  read_packed_block_index(s, "extern vertex real constants"),
            extern_vertex_int_constants:   read_packed_block_index(s, "extern vertex int constants"),
            extern_pixel_real_constants:   read_packed_block_index(s, "extern pixel real constants"),
            extern_pixel_int_constants:    read_packed_block_index(s, "extern pixel int constants"),
            pixel_parameters_size:         s.read_int_any("pixel parameters size").unwrap_or(0) as u16,
            vertex_parameters_size:        s.read_int_any("vertex parameters size").unwrap_or(0) as u16,
            alpha_blend_mode:              s.read_int_any("alpha blend mode").unwrap_or(0) as i32,
        }
    }
}

impl RenderMethodRoutingInfo {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            destination_index: s.read_int_any("destination index").unwrap_or(0) as u16,
            source_index:      s.read_int_any("source index").unwrap_or(0) as u8,
            type_specific:     s.read_int_any("type specific").unwrap_or(0) as u8,
        }
    }
}

// ---- RenderMethodPostprocessDefinition ----

impl RenderMethodPostprocessDefinition {
    fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        let textures = s.field("textures")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec_infallible(&b, RenderMethodPostprocessTexture::from_struct))
            .unwrap_or_default();

        let real_constants = s.field("real vectors")
            .and_then(|f| f.as_block())
            .map(|b| read_real_vector4d_block(&b))
            .unwrap_or_default();

        let int_constants = s.field("int constants")
            .and_then(|f| f.as_block())
            .map(|b| read_int_block(&b))
            .unwrap_or_default();

        let bool_constants = s.read_int_any("bool constants").unwrap_or(0) as u32;

        let entry_points = s.field("entry points")
            .and_then(|f| f.as_block())
            .map(|b| read_tag_block_index_block(&b))
            .unwrap_or_default();

        let passes = s.field("passes")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec_infallible(&b, RenderMethodPostprocessPass::from_struct))
            .unwrap_or_default();

        let routing_info = s.field("routing info")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec_infallible(&b, RenderMethodRoutingInfo::from_struct))
            .unwrap_or_default();

        let overlays = s.field("overlays")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec(&b, RenderMethodAnimatedParameter::from_struct))
            .unwrap_or_default();

        let blend_mode = s.read_int_any("blend mode").unwrap_or(0) as i32;
        let flags = s.read_int_any("flags").unwrap_or(0) as i32;

        let mut runtime_queryable_properties = [-1i16; 8];
        if let Some(arr) = s.field("runtime queryable properties table").and_then(|f| f.as_array()) {
            for (i, slot) in runtime_queryable_properties.iter_mut().enumerate() {
                if let Some(elem) = arr.element(i) {
                    *slot = elem.read_int_any("index").unwrap_or(-1) as i16;
                }
            }
        }

        Ok(Self {
            template_path: s.read_tag_ref_path("shader template").unwrap_or_default(),
            textures,
            real_constants,
            int_constants,
            bool_constants,
            entry_points,
            passes,
            routing_info,
            overlays,
            blend_mode,
            flags,
            runtime_queryable_properties,
        })
    }
}

impl RenderMethodPostprocessPass {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        Self {
            bitmaps: read_packed_block_index(s, "bitmaps"),
            vertex_real_constants: read_packed_block_index(s, "vertex real"),
            pixel_real_constants: read_packed_block_index(s, "pixel real"),
        }
    }
}

impl RenderMethodPostprocessTexture {
    fn from_struct(s: &TagStruct<'_>) -> Self {
        let texture_transform_overlay_indices = s
            .descend("texture transform overlay indices")
            .map(|inner| read_packed_block_index(&inner, "block index data"))
            .unwrap_or_default();
        // The `address mode` byte packs `address_mode_x : 4` (low) and
        // `address_mode_y : 4` (high) per Ares
        // `s_render_method_postprocess_texture` layout. Split into the
        // typed enum fields directly.
        let address_packed = s.read_int_any("address mode").unwrap_or(0) as u8;
        let address_mode_x = BitmapAddressMode::from_index((address_packed & 0x0F) as i128)
            .unwrap_or_default();
        let address_mode_y = BitmapAddressMode::from_index((address_packed >> 4) as i128)
            .unwrap_or_default();
        Self {
            bitmap_path: s.read_tag_ref_path("bitmap reference").unwrap_or_default(),
            bitmap_index: s.read_int_any("bitmap index").unwrap_or(-1) as i16,
            address_mode_x,
            address_mode_y,
            filter_mode: read_filter_mode(s, "filter mode"),
            comparison_function: s.read_int_any("comparison function")
                .and_then(BitmapComparisonFunction::from_index)
                .unwrap_or_default(),
            extern_texture_mode: s.read_int_any("extern texture mode")
                .and_then(RenderMethodBitmapExternMode::from_index),
            texture_transform_constant_index: s.read_int_any("texture transform constant index")
                .unwrap_or(-1) as i8,
            texture_transform_overlay_indices,
        }
    }
}

// ---- RenderMethodParameter / animated ----

impl RenderMethodLockedParameter {
    fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        Ok(Self {
            parameter_name: s.read_string_id("parameter name").unwrap_or_default(),
            parameter_type: s.enum_value("parameter type").and_then(EnumRead::known),
            animated_parameter_flags: s.read_int_any("animated parameter flags").unwrap_or(0) as u32,
        })
    }
}

impl RenderMethodParameter {
    fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        let animated_parameters = s.field("animated parameters")
            .and_then(|f| f.as_block())
            .map(|b| read_block_vec(&b, RenderMethodAnimatedParameter::from_struct))
            .unwrap_or_default();

        Ok(Self {
            parameter_name: s.read_string_id("parameter name").unwrap_or_default(),
            parameter_type: s.enum_value("parameter type").and_then(EnumRead::known),
            bitmap_path: s.read_tag_ref_path("bitmap").unwrap_or_default(),
            real_parameter: s.read_real("real").unwrap_or(0.0),
            int_parameter: s.read_int_any("int/bool").unwrap_or(0) as i32,
            color_parameter: match s.field("color").and_then(|f| f.value()) {
                Some(crate::fields::TagFieldData::ArgbColor(c)) => c,
                Some(crate::fields::TagFieldData::RgbColor(c)) => ArgbColor(c.0 | 0xFF00_0000),
                _ => ArgbColor(0),
            },
            bitmap_flags: s.read_int_any("bitmap flags").unwrap_or(0) as i16,
            bitmap_filter_mode: read_filter_mode(s, "bitmap filter mode"),
            bitmap_comparison_function: s.read_int_any("bitmap comparison function")
                .and_then(BitmapComparisonFunction::from_index)
                .unwrap_or_default(),
            bitmap_address_mode: s.read_int_any("bitmap address mode")
                .and_then(BitmapAddressMode::from_index)
                .unwrap_or_default(),
            bitmap_address_mode_x: s.read_int_any("bitmap address mode x")
                .and_then(BitmapAddressMode::from_index)
                .unwrap_or_default(),
            bitmap_address_mode_y: s.read_int_any("bitmap address mode y")
                .and_then(BitmapAddressMode::from_index)
                .unwrap_or_default(),
            bitmap_anisotropy_amount: s.read_int_any("bitmap anisotropy amount").unwrap_or(0) as i16,
            bitmap_extern_mode: s.read_int_any("bitmap extern RTT mode")
                .and_then(RenderMethodBitmapExternMode::from_index),
            bitmap_sharpen_mode: s.read_int_any("bitmap sharpen mode").unwrap_or(0) as i16,
            animated_parameters,
        })
    }
}

impl RenderMethodAnimatedParameter {
    fn from_struct(s: &TagStruct<'_>) -> Result<Self, RenderMethodError> {
        Ok(Self {
            parameter_type: s.enum_value("type").and_then(EnumRead::known),
            input_name: s.read_string_id("input name").unwrap_or_default(),
            range_name: s.read_string_id("range name").unwrap_or_default(),
            // Schema field name is `"time period"` (no suffix). The
            // The `:seconds` unit hint some schemas carry is name markup,
            // which the lookup cleans from both sides.
            time_period_in_seconds: s.read_real("time period")
                .unwrap_or(0.0),
            function: s.field("function")
                .and_then(|f| f.as_struct())
                .and_then(|inner| inner.field("data"))
                .and_then(|f| f.as_function()),
        })
    }
}

// =============================================================================
// Block readers (the schema wraps single-field "value blocks" — short,
// int, real_vector4d, tag_block_index — that decode 1:1 to Vec<T>).
// =============================================================================

fn read_block_vec<T, F>(block: &TagBlock<'_>, f: F) -> Vec<T>
where
    F: Fn(&TagStruct<'_>) -> Result<T, RenderMethodError>,
{
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        if let Some(elem) = block.element(i)
            && let Ok(v) = f(&elem)
        {
            out.push(v);
        }
    }
    out
}

fn read_block_vec_infallible<T, F>(block: &TagBlock<'_>, f: F) -> Vec<T>
where
    F: Fn(&TagStruct<'_>) -> T,
{
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        if let Some(elem) = block.element(i) {
            out.push(f(&elem));
        }
    }
    out
}

fn read_short_block(block: &TagBlock<'_>) -> Vec<i16> {
    read_block_vec_infallible(block, |elem| elem.read_int_any("short").unwrap_or(0) as i16)
}

fn read_int_block(block: &TagBlock<'_>) -> Vec<i32> {
    read_block_vec_infallible(block, |elem| elem.read_int_any("int value").unwrap_or(0) as i32)
}

fn read_tag_block_index_block(block: &TagBlock<'_>) -> Vec<TagBlockIndex> {
    read_block_vec_infallible(block, |elem| {
        // The schema wraps each value as { struct "block index" { short_integer "block index data" } }
        let packed = elem
            .descend("block index")
            .and_then(|inner| inner.read_int_any("block index data"))
            .or_else(|| elem.read_int_any("block index data"))
            .unwrap_or(0) as u16;
        TagBlockIndex(packed)
    })
}

fn read_real_vector4d_block(block: &TagBlock<'_>) -> Vec<[f32; 4]> {
    read_block_vec_infallible(block, |elem| {
        let v = elem.read_vec3("vector");
        let w = elem.read_real("vector w").unwrap_or(0.0);
        [v.i, v.j, v.k, w]
    })
}

fn read_packed_block_index(s: &TagStruct<'_>, name: &str) -> TagBlockIndex {
    TagBlockIndex(s.read_int_any(name).unwrap_or(0) as u16)
}

fn read_constant_table(s: &TagStruct<'_>, field_name: &str) -> Vec<String> {
    let Some(block) = s.field(field_name).and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    read_block_vec_infallible(&block, |elem| elem.read_string_id("parameter name").unwrap_or_default())
}
