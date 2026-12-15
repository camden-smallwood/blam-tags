//! Halo 2 shader parameter edits. A classic Halo 2 shader holds its
//! parameters by name in `parameters[]`, each with `animation properties[]`
//! (functions by `type`); the shader grid edits a parameter its template has
//! whether or not the tag holds one yet, so these find or create the
//! parameter and the animation property, and remove whatever they created
//! when a later step fails.

use crate::render_method::editing::{ShaderParamInitialField, write_function_wrapper_fields};
use crate::render_method::{Halo2ShaderAnimationType, Halo2ShaderParameterType};
use crate::tag_files::tag_group_editing::{
    Ensured, FieldInputParser, TagEditError, delete_block_element, find_element_with_name, set_enum_field,
    set_field_from_input, with_new_element,
};
use crate::tag_function::editing_halo2::replace_halo2_function_byte_block;
use crate::typed_enums::SchemaEnum;
use crate::{H2Function, TagFile, clean_field_name};

/// Atomic structural mutations needed by classic Halo 2 shader parameters.
/// These operations defer block creation and byte writes until immutable render
/// borrows have ended; unknown bytes in existing function blobs must survive.
#[derive(Clone, Debug)]
pub enum H2ShaderParamOp {
    EnsureAnimationProperty {
        parameters_block_path: String,
        parameter_name: String,
        /// The `type` a parameter this creates gets.
        parameter_type: Halo2ShaderParameterType,
        /// The animation property's `type`, found or created by it.
        animation_type: Halo2ShaderAnimationType,
        initial_function_data: Vec<u8>,
        /// The function's own fields beside its data:
        /// [`crate::render_method::editing::ShaderOp::wrapper_fields`].
        wrapper_fields: Vec<ShaderParamInitialField>,
    },
    EditFunctionData {
        block_path: String,
        data: Vec<u8>,
    },
    EditTemplateBackedValue {
        parameters_block_path: String,
        parameter_name: String,
        parameter_type: Halo2ShaderParameterType,
        field: String,
        input: String,
    },
}

/// Whether `op` failing could leave `tag` changed. An element the op creates
/// is deleted again when it fails, taking whatever was written into it; what
/// it writes into elements that were already there stays. That is a function
/// byte block replaced in place, which starts writing once the bytes parse.
pub fn h2_shader_param_op_failure_may_change(tag: &TagFile, op: &H2ShaderParamOp) -> bool {
    match op {
        H2ShaderParamOp::EditFunctionData { data, .. } => H2Function::parse(data).is_ok(),
        H2ShaderParamOp::EnsureAnimationProperty {
            parameters_block_path,
            parameter_name,
            animation_type,
            initial_function_data,
            ..
        } => {
            H2Function::parse(initial_function_data).is_ok()
                && h2_shader_parameter_index(tag, parameters_block_path, parameter_name).is_some_and(|parameter| {
                    h2_animation_property_index(
                        tag,
                        &format!("{parameters_block_path}[{parameter}]/animation properties"),
                        *animation_type,
                    )
                    .is_some()
                })
        }
        H2ShaderParamOp::EditTemplateBackedValue { .. } => false,
    }
}

/// Apply one Halo 2 shader-parameter op, parsing what it carries with
/// `parser`. Returns the status line.
///
/// The parser's game is not decoration here: a Halo 2 parameter whose
/// template type is a shader holds a tag reference, and `shader` is Halo 2's
/// `shad`. A parser without the game answers from a table whose entry is the
/// majority one — `rmsh`, Halo 3 and later — which in an H2 tag is a group
/// the game has never heard of.
pub fn apply_h2_shader_param_op(
    tag: &mut TagFile,
    op: &H2ShaderParamOp,
    parser: &dyn FieldInputParser,
) -> Result<String, TagEditError> {
    match op {
        H2ShaderParamOp::EnsureAnimationProperty {
            parameters_block_path,
            parameter_name,
            parameter_type,
            animation_type,
            initial_function_data,
            wrapper_fields,
        } => {
            let parameter = ensure_h2_shader_parameter(tag, parameters_block_path, parameter_name, *parameter_type, parser)?;
            let mut animation = None;
            let result = (|| {
                let property = ensure_h2_animation_property(tag, parameters_block_path, parameter.index, *animation_type, parser)?;
                animation = Some(property);
                let data_path = format!(
                    "{}[{}]/animation properties[{}]/function/data",
                    parameters_block_path, parameter.index, property.index
                );
                replace_halo2_function_byte_block(tag, &data_path, initial_function_data, parser)?;
                write_function_wrapper_fields(
                    tag,
                    &format!("{}[{}]/animation properties[{}]", parameters_block_path, parameter.index, property.index),
                    wrapper_fields,
                    parser,
                )
            })();
            if result.is_err() {
                // Remove whatever this op made, outermost first: deleting a
                // created parameter takes its animation properties with it.
                if parameter.created {
                    delete_block_element(tag, parameters_block_path, parameter.index);
                } else if let Some(property) = animation.filter(|property| property.created) {
                    delete_block_element(
                        tag,
                        &format!("{parameters_block_path}[{}]/animation properties", parameter.index),
                        property.index,
                    );
                }
            }
            result?;
            Ok(format!("Created H2 function row '{}' type {}", parameter_name, animation_type.schema_name()))
        }
        H2ShaderParamOp::EditFunctionData { block_path, data } => {
            replace_halo2_function_byte_block(tag, block_path, data, parser)?;
            Ok(format!("Edited H2 function data at {block_path}"))
        }
        H2ShaderParamOp::EditTemplateBackedValue { parameters_block_path, parameter_name, parameter_type, field, input } => {
            let parameter = ensure_h2_shader_parameter(tag, parameters_block_path, parameter_name, *parameter_type, parser)?;
            let path = format!("{}[{}]/{}", parameters_block_path, parameter.index, clean_field_name(field));
            // A value that does not parse must not leave behind the empty
            // parameter created to hold it.
            if let Err(error) = set_field_from_input(tag, &path, input, parser) {
                if parameter.created {
                    delete_block_element(tag, parameters_block_path, parameter.index);
                }
                return Err(error);
            }
            Ok(format!("Edited H2 parameter '{}' {}", parameter_name, field))
        }
    }
}

fn ensure_h2_shader_parameter(
    tag: &mut TagFile,
    parameters_block_path: &str,
    parameter_name: &str,
    parameter_type: Halo2ShaderParameterType,
    parser: &dyn FieldInputParser,
) -> Result<Ensured, TagEditError> {
    if let Some(index) = h2_shader_parameter_index(tag, parameters_block_path, parameter_name) {
        return Ok(Ensured { index, created: false });
    }
    let index = with_new_element(tag, parameters_block_path, |tag, index| {
        set_field_from_input(tag, &format!("{parameters_block_path}[{index}]/name"), parameter_name, parser)?;
        set_enum_field(tag, &format!("{parameters_block_path}[{index}]/type"), parameter_type, parser)?;
        Ok(index)
    })?;
    Ok(Ensured { index, created: true })
}

/// The parameter named `parameter_name`, found by its `name` string id.
fn h2_shader_parameter_index(tag: &TagFile, parameters_block_path: &str, parameter_name: &str) -> Option<usize> {
    find_element_with_name(tag, parameters_block_path, "name", parameter_name)
}

fn ensure_h2_animation_property(
    tag: &mut TagFile,
    parameters_block_path: &str,
    parameter_index: usize,
    animation_type: Halo2ShaderAnimationType,
    parser: &dyn FieldInputParser,
) -> Result<Ensured, TagEditError> {
    let animation_block_path = format!("{parameters_block_path}[{parameter_index}]/animation properties");
    if let Some(index) = h2_animation_property_index(tag, &animation_block_path, animation_type) {
        return Ok(Ensured { index, created: false });
    }
    let index = with_new_element(tag, &animation_block_path, |tag, index| {
        set_enum_field(tag, &format!("{animation_block_path}[{index}]/type"), animation_type, parser)?;
        Ok(index)
    })?;
    Ok(Ensured { index, created: true })
}

/// The animation property of `animation_type`, found by the name its `type`
/// stores, as the grid finds it (`h2_find_animation_by_type`).
fn h2_animation_property_index(
    tag: &TagFile,
    animation_block_path: &str,
    animation_type: Halo2ShaderAnimationType,
) -> Option<usize> {
    let block = tag.root().field_path(animation_block_path).and_then(|field| field.as_block())?;
    block.iter().enumerate().find_map(|(index, element)| {
        (element.read_enum_name("type").and_then(|name| Halo2ShaderAnimationType::from_schema_name(&name))
            == Some(animation_type))
        .then_some(index)
    })
}
