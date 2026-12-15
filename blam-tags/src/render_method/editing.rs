//! Shader edits an editor stages while it draws and applies afterwards: a new
//! `parameters[]` element with its initial fields, and a new animated
//! parameter (a function) under one. Render methods and Halo 4-era materials
//! share these: their parameter blocks name the same fields, but their enums
//! order their options differently, so kinds are written by option name.

use crate::material::{MaterialFunctionType, MaterialParameterType};
use crate::render_method::{Halo2ShaderAnimationType, RenderMethodAnimatedParameterType, RenderMethodParameterType};
use crate::tag_files::tag_group_editing::{
    FieldInputParser, TagEditError, set_data_field, set_enum_field, set_field_from_input, with_new_element,
};
use crate::{TagFile, clean_field_name};

/// A shader parameter's `parameter type`, in the enum of the block it is
/// written into: a render method's `parameters[]` or a material's
/// `material parameters[]`. The two enums order their options differently
/// (a material's `real` is 1, a render method's 2), so an edit carries the
/// option and is written by its name, never by an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderParameterKind {
    RenderMethod(RenderMethodParameterType),
    Material(MaterialParameterType),
}

/// What a function drives, named by the enum of the block it came from: a
/// render method's animated parameter, a material's function parameter, or
/// a Halo 2 shader's animation property. Their indices mean different
/// things, so they are never compared across sources, and a function's
/// `type` is written by the option's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionOutput {
    RenderMethod(RenderMethodAnimatedParameterType),
    Material(MaterialFunctionType),
    Halo2(Halo2ShaderAnimationType),
}

impl FunctionOutput {
    /// The option's schema name.
    pub fn name(self) -> &'static str {
        match self {
            Self::RenderMethod(kind) => kind.into(),
            Self::Material(kind) => kind.into(),
            Self::Halo2(kind) => kind.into(),
        }
    }
}

/// A deferred shader mutation: append one `animated parameters[]` element to
/// the given block path, then initialise its `type` and `function/data`
/// fields. Applied after the frame's draw pass, like a block edit, but in its
/// own pass so the add + field init can be done atomically.
#[derive(Clone, Debug)]
pub struct ShaderOp {
    /// Absolute path to the `animated parameters` block, e.g.
    /// `render_method/parameters[2]/animated parameters`.
    pub animated_block_path: String,
    /// What the function drives: its `type`, written by name.
    pub output: FunctionOutput,
    /// The initial `mapping_function` blob, written into `function/data` as
    /// it is.
    pub initial_function: Vec<u8>,
    /// The function's own fields beside its data (`input name`, `range
    /// name`, `time period`), set on the new element: a pasted function
    /// brings them along. A field this tag's layout lacks is skipped.
    pub wrapper_fields: Vec<ShaderParamInitialField>,
}

/// A deferred shader mutation: create a new `parameters[]` element, set its
/// `parameter name`, then initialise one or more leaf fields. Used when the
/// user edits a shader parameter that has no existing instance in the tag.
#[derive(Clone, Debug)]
pub struct ShaderParamOp {
    /// Absolute path to the `parameters` block, e.g. `render_method/parameters`.
    pub parameters_block_path: String,
    /// The parameter name to write into the new element's `parameter name`.
    pub parameter_name: String,
    /// The new element's `parameter type`, written by name before
    /// `initial_fields`; `None` leaves the block's default.
    pub parameter_type: Option<ShaderParameterKind>,
    /// Leaf field edits relative to the newly-created parameter element.
    pub initial_fields: Vec<ShaderParamInitialField>,
    /// Animated parameter children to append below the newly-created element.
    pub animated_parameters: Vec<ShaderParamInitialAnimated>,
}

/// One field of a new element, by name, and the text typed for it.
#[derive(Clone, Debug)]
pub struct ShaderParamInitialField {
    pub field: String,
    pub input: String,
}

/// A function to append below a new parameter.
#[derive(Clone, Debug)]
pub struct ShaderParamInitialAnimated {
    /// [`ShaderOp::output`].
    pub output: FunctionOutput,
    /// [`ShaderOp::initial_function`].
    pub initial_function: Vec<u8>,
    /// [`ShaderOp::wrapper_fields`].
    pub wrapper_fields: Vec<ShaderParamInitialField>,
}

/// Apply a [`ShaderParamOp`]: a new parameter, named and typed, with its
/// initial fields (parsed by `parser`) and functions. A step that fails
/// removes the parameter again, so a failed op leaves the tag as it was.
/// Returns the status line.
pub fn apply_shader_param_op(
    tag: &mut TagFile,
    op: &ShaderParamOp,
    parser: &dyn FieldInputParser,
) -> Result<String, TagEditError> {
    let block_path = &op.parameters_block_path;
    with_new_element(tag, block_path, |tag, new_idx| {
        let name_path = format!("{block_path}[{new_idx}]/parameter name");
        set_field_from_input(tag, &name_path, &op.parameter_name, parser)?;
        if let Some(kind) = op.parameter_type {
            write_parameter_kind(tag, &format!("{block_path}[{new_idx}]/parameter type"), kind, parser)?;
        }
        for initial in &op.initial_fields {
            let field = clean_field_name(&initial.field);
            set_field_from_input(tag, &format!("{block_path}[{new_idx}]/{field}"), &initial.input, parser)?;
        }
        for animated in &op.animated_parameters {
            apply_shader_op(
                tag,
                &ShaderOp {
                    animated_block_path: format!("{block_path}[{new_idx}]/animated parameters"),
                    output: animated.output,
                    initial_function: animated.initial_function.clone(),
                    wrapper_fields: animated.wrapper_fields.clone(),
                },
                parser,
            )?;
        }
        Ok(format!("Created parameter '{}' at {block_path}[{new_idx}]", op.parameter_name))
    })
}

/// The blocks of functions a parameter carries, by game: a render method's
/// `parameters[]` call theirs `animated parameters`, a Halo 4 material's
/// `material parameters[]` (and H2A's and Halo 5's) `function parameters`.
/// The fields inside (`type`, `input name`, `range name`, `time period`,
/// `function/data`) are the same in both.
const PARAMETER_FUNCTION_BLOCKS: [&str; 2] = ["animated parameters", "function parameters"];

/// `path`, a parameter's function block named as a render method names it,
/// turned into the block this tag's parameter has. The shader grid's rows
/// are shared by render methods and materials, and name the block the
/// render-method way; the parameter's own schema says which it is.
fn parameter_function_block(tag: &TagFile, path: &str) -> String {
    let Some(parameter) = PARAMETER_FUNCTION_BLOCKS
        .iter()
        .find_map(|block| path.strip_suffix(block).and_then(|rest| rest.strip_suffix('/')))
    else {
        return path.to_owned();
    };
    PARAMETER_FUNCTION_BLOCKS
        .iter()
        .map(|block| format!("{parameter}/{block}"))
        .find(|candidate| tag.root().field_path(candidate).is_some())
        .unwrap_or_else(|| path.to_owned())
}

/// Apply a [`ShaderOp`]: a new function under a parameter, its `type`
/// written by name, its bytes as given and its wrapper fields parsed by
/// `parser`. A step that fails removes the function again. Returns the
/// status line.
pub fn apply_shader_op(tag: &mut TagFile, op: &ShaderOp, parser: &dyn FieldInputParser) -> Result<String, TagEditError> {
    let block_path = &parameter_function_block(tag, &op.animated_block_path);
    with_new_element(tag, block_path, |tag, new_idx| {
        let type_path = format!("{block_path}[{new_idx}]/type");
        write_function_output(tag, &type_path, op.output, parser)?;
        // The initial `mapping_function` blob goes into `function/data`.
        let data_path = format!("{block_path}[{new_idx}]/function/data");
        set_data_field(tag, &data_path, &op.initial_function)?;
        write_function_wrapper_fields(tag, &format!("{block_path}[{new_idx}]"), &op.wrapper_fields, parser)?;
        Ok(format!("Added animated parameter (type {}) at {block_path}[{new_idx}]", op.output.name()))
    })
}

/// Write a parameter's `parameter type` by name ([`set_enum_field`]).
fn write_parameter_kind(
    tag: &mut TagFile,
    path: &str,
    kind: ShaderParameterKind,
    parser: &dyn FieldInputParser,
) -> Result<(), TagEditError> {
    match kind {
        ShaderParameterKind::RenderMethod(kind) => set_enum_field(tag, path, kind, parser),
        ShaderParameterKind::Material(kind) => set_enum_field(tag, path, kind, parser),
    }
}

/// Write a function's `type` by name ([`set_enum_field`]). A render
/// method's output in a material's block (or the other way round) finds no
/// option of its name past `value` and `color`, which mean the same in both,
/// and fails rather than landing on whatever shares its index.
fn write_function_output(
    tag: &mut TagFile,
    path: &str,
    output: FunctionOutput,
    parser: &dyn FieldInputParser,
) -> Result<(), TagEditError> {
    match output {
        FunctionOutput::RenderMethod(kind) => set_enum_field(tag, path, kind, parser),
        FunctionOutput::Material(kind) => set_enum_field(tag, path, kind, parser),
        FunctionOutput::Halo2(kind) => set_enum_field(tag, path, kind, parser),
    }
}

/// Set a new function's own fields beside its data (`input name`, `range
/// name`, `time period`) on the element at `element_path`. Halo 2 calls the
/// time field `time period in seconds` in some layouts; a field the layout
/// lacks altogether is skipped, as the function editor never offers it.
pub fn write_function_wrapper_fields(
    tag: &mut TagFile,
    element_path: &str,
    fields: &[ShaderParamInitialField],
    parser: &dyn FieldInputParser,
) -> Result<(), TagEditError> {
    for initial in fields {
        let field = initial.field.as_str();
        let names: &[&str] =
            if field == "time period" { &["time period", "time period in seconds"] } else { std::slice::from_ref(&field) };
        let path = names
            .iter()
            .map(|name| format!("{element_path}/{}", clean_field_name(name)))
            .find(|path| tag.root().field_path(path).is_some());
        if let Some(path) = path {
            set_field_from_input(tag, &path, &initial.input, parser)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TagFieldData;
    use crate::tag_files::tag_group_editing::test_parser;
    use crate::test_kits::definition;

    const PARAMETERS: &str = "render_method/parameters";

    fn parameter_count(tag: &TagFile) -> usize {
        tag.root()
            .field_path(PARAMETERS)
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .expect("a Halo 3 shader has a parameters block")
    }

    fn halo3_shader() -> TagFile {
        TagFile::new(definition("halo3_mcc/shader.json")).unwrap()
    }

    /// A value typed into a new scalar row that does not parse must fail the
    /// whole op. It used to fail only its last step, leaving the parameter it
    /// had just added — named, empty, and unknown to the dirty flag.
    #[test]
    fn a_failed_shader_parameter_op_leaves_no_parameter_behind() {
        let mut tag = halo3_shader();
        let before = parameter_count(&tag);
        let op = |input: &str| ShaderParamOp {
            parameters_block_path: PARAMETERS.to_owned(),
            parameter_name: "specular_coefficient".to_owned(),
            parameter_type: None,
            initial_fields: vec![ShaderParamInitialField { field: "real".to_owned(), input: input.to_owned() }],
            animated_parameters: Vec::new(),
        };

        let result = apply_shader_param_op(&mut tag, &op("not a number"), &test_parser);
        assert!(result.is_err());
        assert_eq!(parameter_count(&tag), before);

        // And the same op with a value that parses still adds one.
        apply_shader_param_op(&mut tag, &op("0.5"), &test_parser).unwrap();
        assert_eq!(parameter_count(&tag), before + 1);
    }

    /// A new parameter's `parameter type` and its function's `type` are
    /// written by option name, and the function's bytes as they are: the tag
    /// reads back the options named, not whatever an index meant.
    #[test]
    fn a_shader_parameter_op_writes_its_kinds_by_name_and_its_function_bytes_as_given() {
        let mut tag = halo3_shader();
        let bytes = crate::tag_function::BlobFunction::new_constant(0.25).to_bytes();
        apply_shader_param_op(
            &mut tag,
            &ShaderParamOp {
                parameters_block_path: PARAMETERS.to_owned(),
                parameter_name: "tint".to_owned(),
                parameter_type: Some(ShaderParameterKind::RenderMethod(RenderMethodParameterType::ArgbColor)),
                initial_fields: Vec::new(),
                animated_parameters: vec![ShaderParamInitialAnimated {
                    output: FunctionOutput::RenderMethod(RenderMethodAnimatedParameterType::Alpha),
                    initial_function: bytes.clone(),
                    wrapper_fields: Vec::new(),
                }],
            },
            &test_parser,
        )
        .unwrap();
        let root = tag.root();
        let parameter = root.descend(&format!("{PARAMETERS}[0]")).unwrap();
        assert_eq!(parameter.read_enum_option("parameter type").as_deref(), Some("argb color"));
        let function = root.descend(&format!("{PARAMETERS}[0]/animated parameters[0]")).unwrap();
        assert_eq!(function.read_enum_option("type").as_deref(), Some("alpha"));
        let data = root
            .field_path(&format!("{PARAMETERS}[0]/animated parameters[0]/function/data"))
            .and_then(|field| field.value());
        assert_eq!(data, Some(TagFieldData::Data(bytes)));
    }

    /// The disagreeing case: a material's output has no option of its name in
    /// a render method's `animated parameter type` (`scale u` is a render
    /// method's `scale x` by index), so the op fails, and takes the parameter
    /// it made with it, rather than writing the index.
    #[test]
    fn a_material_output_in_a_render_method_block_is_refused_not_written_by_index() {
        let mut tag = halo3_shader();
        let before = parameter_count(&tag);
        let result = apply_shader_param_op(
            &mut tag,
            &ShaderParamOp {
                parameters_block_path: PARAMETERS.to_owned(),
                parameter_name: "base_map".to_owned(),
                parameter_type: None,
                initial_fields: Vec::new(),
                animated_parameters: vec![ShaderParamInitialAnimated {
                    output: FunctionOutput::Material(MaterialFunctionType::ScaleU),
                    initial_function: crate::tag_function::BlobFunction::new_constant(1.0).to_bytes(),
                    wrapper_fields: Vec::new(),
                }],
            },
            &test_parser,
        );
        assert!(result.is_err(), "{result:?}");
        assert_eq!(parameter_count(&tag), before);
    }
}
