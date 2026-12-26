//! `c_render_method_shader::version_update` (MCC tool.exe 0x141188ED0; the
//! MCC client runs the same code, reach_tag_test `sub_1407F57A0`): Reach
//! brings a `shader` tag up to version 9 when it loads it, rewriting options
//! and parameters older tags authored differently. A reader that skips it
//! draws those tags as the game never does: version 6 and 7 Spartan helmets
//! keep `misc` option 1, `rotating_bitmaps_super_slow`, which the update
//! turns off, and every map on them turns by a radian.
//!
//! Each step falls through to the next, as the game's switch does. Only the
//! `shader` group has this update. Water, terrain and mux have one short step
//! of their own, for tags of version 0.

#![allow(clippy::indexing_slicing, reason = "every parameter index here comes from find or find_or_add on the same list, and every category index from a position() on the definition, a line or two above")]

use crate::tag_function::editor::{ExponentParams, FoundationMasterType, FunctionEditError, TagFunctionEditor};
use crate::tag_function::{BlobFunction, ColorGraphType, FunctionType, TagFunction};

use crate::typed_enums::Enum;

use super::types::{
    RenderMethod, RenderMethodAnimatedParameter, RenderMethodAnimatedParameterType, RenderMethodClass,
    RenderMethodDefinition, RenderMethodParameter, RenderMethodParameterType,
};

/// The version every step leads to.
pub const SHADER_VERSION: u8 = 9;

/// `function` after `edit` through the function editor; `None` when the
/// editor refuses it.
fn edited(
    function: &TagFunction,
    edit: impl FnOnce(&mut TagFunctionEditor) -> Result<(), FunctionEditError>,
) -> Option<TagFunction> {
    let mut editor = TagFunctionEditor::from_function(function.clone());
    edit(&mut editor).ok()?;
    Some(editor.into_function())
}

/// `c_function_definition_editor::set_function_type(constant)` then
/// `set_constant(0, value)`: a constant function of `value`.
fn constant(value: f32) -> TagFunction {
    let mut editor = TagFunctionEditor::from_function(BlobFunction::new(FunctionType::Constant).into());
    // A new function is scalar, so it always has an output range to set.
    let _ = editor.set_clamp_range(value, 0.0);
    editor.into_function()
}

/// `c_function_definition::evaluate_scalar` with no inputs.
fn evaluate(function: &TagFunction) -> f32 {
    function.evaluate(0.0, 0.0)
}

/// `math:functions:rescale` (tool 0x140B5DFE0): the output range and both
/// exclusion bounds times `by`.
fn rescaled(function: &TagFunction, by: f32) -> Option<TagFunction> {
    edited(function, |editor| editor.rescale(by))
}

/// The color `get_color(0)` reads: the first stored color under every color
/// graph type (`byte_141E412B0` maps index 0 to slot 0 in every row, the
/// scalar one included).
fn first_color(function: &TagFunction) -> Option<u32> {
    Some(function.as_blob()?.header().colors()[0])
}

/// `set_function_type(exponent)`, the function relaid as its editor does.
fn as_exponent(function: &TagFunction) -> Option<TagFunction> {
    edited(function, |editor| editor.set_master_type(FoundationMasterType::Exponent))
}

fn with_exponent(function: &TagFunction, exponent: f32) -> Option<TagFunction> {
    edited(function, |editor| {
        let params = editor
            .exponent_params(0)
            .ok_or(FunctionEditError::InvalidOperation("not an exponent function"))?;
        editor.set_exponent_params(0, ExponentParams { exponent: exponent.max(0.0), ..params })
    })
}

/// The seed of a new `specular_color_by_angle`: a constant made an exponent,
/// with two colors, both white.
fn white_two_color_exponent() -> Option<TagFunction> {
    edited(&constant(0.0), |editor| {
        editor.set_master_type(FoundationMasterType::Exponent)?;
        editor.set_color_graph_type(ColorGraphType::TwoColor)?;
        for index in 0..2 {
            editor.set_color(index, 0xFFFF_FFFF)?;
        }
        Ok(())
    })
}

fn kind_of(kind: RenderMethodParameterType) -> Option<Enum<RenderMethodParameterType, i32>> {
    Some(Enum::from_variant(kind))
}

fn animated(kind: RenderMethodAnimatedParameterType, function: Option<TagFunction>) -> RenderMethodAnimatedParameter {
    RenderMethodAnimatedParameter {
        parameter_type: Some(Enum::from_variant(kind)),
        input_name: String::new(),
        range_name: String::new(),
        time_period_in_seconds: 0.0,
        function,
    }
}

impl RenderMethod {
    /// `c_render_method::find_parameter_index`: by name and type.
    fn find(&self, name: &str, kind: RenderMethodParameterType) -> Option<usize> {
        self.parameters
            .iter()
            .position(|parameter| parameter.parameter_name == name && parameter.parameter_type.map(|t| t.get()) == Some(kind))
    }

    /// A parameter of `name` and `kind`, added empty if there is none.
    fn find_or_add(&mut self, name: &str, kind: RenderMethodParameterType) -> usize {
        self.find(name, kind).unwrap_or_else(|| {
            self.parameters.push(RenderMethodParameter {
                parameter_name: name.to_owned(),
                parameter_type: kind_of(kind),
                ..Default::default()
            });
            self.parameters.len() - 1
        })
    }

    /// `s_render_method_parameter::clone` of `from` into `name`.
    fn clone_parameter(&mut self, from: usize, name: &str, kind: RenderMethodParameterType) -> usize {
        let at = self.find_or_add(name, kind);
        let mut copy = self.parameters[from].clone();
        name.clone_into(&mut copy.parameter_name);
        self.parameters[at] = copy;
        at
    }

    /// The first animated function of a parameter, made to exist.
    fn first_function(&mut self, at: usize) -> &mut RenderMethodAnimatedParameter {
        let parameter = &mut self.parameters[at];
        if parameter.animated_parameters.is_empty() {
            parameter.animated_parameters.push(animated(RenderMethodAnimatedParameterType::Value, None));
        }
        &mut parameter.animated_parameters[0]
    }

    /// `sub_141166E60`: whether a category is set to the option of that name.
    fn has_option(&self, definition: &RenderMethodDefinition, category: &str, option: &str) -> bool {
        let Some(index) = definition.categories.iter().position(|c| c.category_name == category) else {
            return false;
        };
        let wanted = definition.categories[index].options.iter().position(|o| o.option_name == option);
        let current = self.options.get(index).copied().unwrap_or(-1);
        wanted.is_some_and(|wanted| current >= 0 && wanted == current as usize)
    }

    /// `sub_141166D90`: set a category to the option of that name.
    fn set_option(&mut self, definition: &RenderMethodDefinition, category: &str, option: &str) {
        let Some(index) = definition.categories.iter().position(|c| c.category_name == category) else {
            return;
        };
        if let Some(wanted) = definition.categories[index].options.iter().position(|o| o.option_name == option)
            && let Some(slot) = self.options.get_mut(index) {
                *slot = wanted as i16;
            }
    }

    /// Bring a Reach `shader` tag's options and parameters up to
    /// [`SHADER_VERSION`] as the game does on load; `definition` is its
    /// render method definition. Nothing happens to one already current.
    pub fn version_update(&mut self, definition: &RenderMethodDefinition) {
        use RenderMethodParameterType::Real;
        let mut version = self.version;
        if version == 0 {
            // `material_model` 7, as category 4 held it.
            if self.options.len() >= 5 && self.options[4] == 7 {
                let roughness = self.find("roughness", Real).map_or(1.0, |at| {
                    // `sub_141188930`: the first value function, evaluated.
                    let parameter = &self.parameters[at];
                    let value = parameter.animated_parameters.iter().find(|animated| {
                        animated.parameter_type.map(|t| t.get()) == Some(RenderMethodAnimatedParameterType::Value)
                    });
                    value.and_then(|animated| animated.function.as_ref()).map_or(0.0, evaluate)
                });
                if let Some(at) = self.find("analytical_specular_contribution", Real) {
                    let by = roughness * roughness * roughness * roughness * 9.869_605;
                    let parameter = &mut self.parameters[at];
                    parameter.real_parameter *= by;
                    if let Some(function) = parameter.animated_parameters.first_mut().and_then(|a| a.function.as_mut())
                        && let Some(scaled) = rescaled(function, by) {
                            *function = scaled;
                        }
                }
            }
            version = 1;
        }
        if version == 1 {
            if self.has_option(definition, "material_model", "single_lobe_phong") {
                self.set_option(definition, "material_model", "two_lobe_phong");
            }
            if self.has_option(definition, "material_model", "hair") {
                self.set_option(definition, "material_model", "none");
            }
            self.specular_color_by_angle(definition);
            self.powers_to_roughness();
            version = 2;
        }
        if version == 2 {
            self.split_specular_coefficient();
            if let (Some(scale), Some(roughness)) = (self.find("env_roughness_scale", Real), self.find("roughness", Real)) {
                let value = self.parameter_value(roughness);
                let scale = self.parameters[scale].real_parameter;
                let at = self.find_or_add("env_roughness_offset", Real);
                self.parameters[at].real_parameter = (value * scale - value) * 0.5 + 0.5;
            }
            version = 3;
        }
        if version == 3 {
            if self.find("analytical_roughness", Real).is_none()
                && let Some(roughness) = self.find("roughness", Real) {
                    let value = self.parameter_value(roughness);
                    let at = self.find_or_add("analytical_roughness", Real);
                    self.parameters[at].real_parameter = value;
                    self.parameters[at].animated_parameters =
                        vec![animated(RenderMethodAnimatedParameterType::Value, Some(constant(value)))];
                }
            version = 4;
        }
        if version == 4 {
            if let Some(at) = self.find("area_specular_contribution", Real) {
                let pi = std::f32::consts::PI;
                self.parameters[at].real_parameter /= pi;
                // The game evaluates whatever function sits first; one the
                // tag lacks is taken as the stored value [inferred].
                let existing = self.parameters[at].animated_parameters.first().and_then(|a| a.function.clone());
                let value = existing.as_ref().map_or(self.parameters[at].real_parameter * pi, evaluate);
                let slot = self.first_function(at);
                slot.parameter_type = Some(Enum::from_variant(RenderMethodAnimatedParameterType::Value));
                slot.function = Some(constant(value / pi));
                self.parameters[at].animated_parameters.truncate(1);
            }
            version = 5;
        }
        if version == 5 {
            self.move_sharpen_modes_up();
            version = 6;
        }
        if version == 6 || version == 7 {
            // `misc`: the old option 3 is now 1; any other set option is the
            // default, so old `rotating_bitmaps_super_slow` (1) turns off.
            if let Some(index) = definition.categories.iter().position(|c| c.category_name == "misc")
                && let Some(option) = self.options.get_mut(index) {
                    if *option == 3 {
                        *option = 1;
                    } else if *option != -1 {
                        *option = 0;
                    }
                }
            version = 8;
        }
        if version == 8 {
            // `fix_real_paramter_animation_block`.
            for name in ["analytical_roughness", "env_roughness_offset"] {
                if let Some(at) = self.find(name, Real)
                    && self.parameters[at].animated_parameters.is_empty() {
                        let value = self.parameters[at].real_parameter;
                        self.parameters[at].animated_parameters =
                            vec![animated(RenderMethodAnimatedParameterType::Value, Some(constant(value)))];
                    }
            }
            version = SHADER_VERSION;
        }
        self.version = version;
    }

    /// A real parameter's value: its stored real, or its first function when
    /// it has one (the game asserts the real is 0 then).
    fn parameter_value(&self, at: usize) -> f32 {
        let parameter = &self.parameters[at];
        match parameter.animated_parameters.first().and_then(|a| a.function.as_ref()) {
            Some(function) => evaluate(function),
            None => parameter.real_parameter,
        }
    }

    /// `sub_1411880B0`: `specular_coefficient` folded into the three
    /// contributions, each scaled by it, and left at 1.
    fn split_specular_coefficient(&mut self) {
        use RenderMethodParameterType::Real;
        let Some(coefficient) = self.find("specular_coefficient", Real) else {
            return;
        };
        let Some(scale) = self.parameters[coefficient]
            .animated_parameters
            .first()
            .and_then(|a| a.function.as_ref())
            .map(evaluate)
        else {
            return;
        };
        let parts = [
            ("analytical_specular_contribution", 0.5),
            ("area_specular_contribution", 0.5),
            ("environment_map_specular_contribution", 0.0),
        ];
        for (name, default) in parts {
            let at = match self.find(name, Real) {
                Some(at) => at,
                None => {
                    let at = self.clone_parameter(coefficient, name, Real);
                    if let Some(first) = self.parameters[at].animated_parameters.first_mut() {
                        first.parameter_type = Some(Enum::from_variant(RenderMethodAnimatedParameterType::Value));
                        first.function = Some(constant(default));
                    }
                    at
                }
            };
            if let Some(function) = self.parameters[at].animated_parameters.first_mut().and_then(|a| a.function.as_mut())
                && let Some(scaled) = rescaled(function, scale) {
                    *function = scaled;
                }
        }
        if let Some(first) = self.parameters[coefficient].animated_parameters.first_mut() {
            first.function = Some(constant(1.0));
        }
    }

    /// `sub_1411873D0` (direction 0): specular powers become roughnesses,
    /// `pow(power, -0.4551) * 0.553773` clamped to [0, 1].
    fn powers_to_roughness(&mut self) {
        use RenderMethodParameterType::Real;
        let power = self.find("normal_specular_power", Real).or_else(|| self.find("specular_power", Real));
        let pairs = [(power, "roughness"), (self.find("glancing_specular_power", Real), "glancing_roughness")];
        for (from, name) in pairs {
            let Some(from) = from else {
                continue;
            };
            let at = self.clone_parameter(from, name, Real);
            let Some(first) = self.parameters[at].animated_parameters.first_mut() else {
                continue;
            };
            let value = first.function.as_ref().map_or(0.0, evaluate);
            let value = if value.max(0.01) >= 2000.0 { 2000.0 } else if value <= 0.01 { 0.01 } else { value };
            let roughness = (value.powf(-0.4551) * 0.553_773).clamp(0.0, 1.0);
            first.function = Some(constant(roughness));
        }
    }

    /// `sub_1411876A0` (direction 0): the two tints and the fresnel
    /// steepness gathered into `specular_color_by_angle`, a two-color
    /// exponent function.
    fn specular_color_by_angle(&mut self, definition: &RenderMethodDefinition) {
        use RenderMethodParameterType::{Color, Real};
        let names = if self.has_option(definition, "material_model", "two_lobe_phong") {
            Some(["normal_specular_tint", "glancing_specular_tint"])
        } else if self.has_option(definition, "material_model", "cook_torrance")
            || self.has_option(definition, "material_model", "organism")
        {
            Some(["specular_tint", "fresnel_color"])
        } else {
            None
        };
        let Some(names) = names else {
            return;
        };
        let sources = [self.find(names[0], Color), self.find(names[1], Color), self.find("fresnel_curve_steepness", Real)];
        if sources.iter().all(Option::is_none) {
            return;
        }
        let target = match self.find("specular_color_by_angle", Color) {
            Some(at) => at,
            None => {
                let at = self.find_or_add("specular_color_by_angle", Color);
                self.parameters[at].animated_parameters =
                    vec![animated(RenderMethodAnimatedParameterType::Color, white_two_color_exponent())];
                at
            }
        };
        let Some(mut function) = self.parameters[target].animated_parameters.first().and_then(|a| a.function.clone()) else {
            return;
        };
        let kind = function.function_type();
        if kind != FunctionType::Exponent && kind != FunctionType::Identity {
            function = as_exponent(&function).unwrap_or(function);
        }
        for (index, source) in sources.into_iter().enumerate() {
            let Some(source) = source else {
                continue;
            };
            match index {
                0 | 1 => {
                    function = edited(&function, |editor| editor.set_color_graph_type(ColorGraphType::TwoColor))
                        .unwrap_or(function);
                    // Read only: `first_function` would add an empty
                    // animation to a tint that has none.
                    let color = self.parameters[source]
                        .animated_parameters
                        .first()
                        .and_then(|a| a.function.as_ref())
                        .and_then(first_color);
                    if let Some(argb) = color {
                        function = edited(&function, |editor| editor.set_color(index, argb)).unwrap_or(function);
                    }
                }
                _ => {
                    let parameter = &self.parameters[source];
                    let exponent = parameter
                        .animated_parameters
                        .first()
                        .and_then(|a| a.function.as_ref())
                        .map_or(parameter.real_parameter, evaluate);
                    function = with_exponent(&function, exponent).unwrap_or(function);
                }
            }
        }
        if let Some(first) = self.parameters[target].animated_parameters.first_mut() {
            first.function = Some(function);
        }
    }
}

/// `0x140B337F0`: the specular power a roughness stands for, the inverse of
/// [`RenderMethod::version_update`]'s step from version 1.
pub fn specular_power(roughness: f32) -> f32 {
    0.272_91 * roughness.max(0.01).powf(-1.3973)
}

/// The two colors a `specular_color_by_angle` holds, along the normal and at a
/// glance, and its exponent. Colors are read through the color graph's slots
/// (`c_function_definition::get_color`, `byte_141926F60`); the exponent is the
/// exponent graph's (`0x140512600`), 1 for a function of another type.
pub fn color_by_angle(function: &TagFunction) -> ([Option<u32>; 2], f32) {
    // `byte_141926F60`: each color graph type's color index → stored slot.
    const SLOTS: [[usize; 4]; 5] = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 3, 0, 0], [0, 1, 3, 0], [0, 1, 2, 3]];
    let color = |index: usize| -> Option<u32> {
        let header = function.as_blob()?.header();
        let slot = SLOTS.get(header.color_graph_type as usize)?.get(index).copied()?;
        header.colors().get(slot).copied()
    };
    let exponent = if function.function_type() == FunctionType::Exponent {
        TagFunctionEditor::from_function(function.clone()).exponent_params(0).map_or(1.0, |p| p.exponent)
    } else {
        1.0
    };
    ([color(0), color(1)], exponent)
}

/// `0x140B335B0`: the factor between the two bases of the water fog formula.
const WATER_MURKINESS_SCALE: f32 = std::f32::consts::LOG2_E;

impl RenderMethod {
    /// What Reach's `shader` step (`0x140B32C00`, MCC Reach Sapien) works out
    /// after [`Self::version_update`] and the merge with the reference
    /// ([`Self::apply_reference_shader`]): numbers the pixel shaders read and
    /// no tag holds. Before the merge a shader that takes its material model
    /// from the reference would be missed. In order: the tints from
    /// `specular_color_by_angle`, the powers from the roughnesses, and
    /// `approximate_specular_type`.
    ///
    /// `analytical_roughness` is the default of the chosen options, for a
    /// shader that has none of its own; `None` when no option declares it.
    ///
    /// `shader_terrain`, `_mux`, `_decal` and `_water` have steps of their
    /// own, and a method inside an effect tag has none: they are left alone.
    pub fn specular_step(&mut self, definition: &RenderMethodDefinition, analytical_roughness: Option<f32>) {
        match self.class {
            RenderMethodClass::Shader
            | RenderMethodClass::Halogram
            | RenderMethodClass::Cortana
            | RenderMethodClass::Custom
            | RenderMethodClass::Foliage
            | RenderMethodClass::Skin
            | RenderMethodClass::Screen
            | RenderMethodClass::Black
            | RenderMethodClass::Glass
            | RenderMethodClass::Fur
            | RenderMethodClass::FurStencil => {}
            RenderMethodClass::Base
            | RenderMethodClass::Terrain
            | RenderMethodClass::Water
            | RenderMethodClass::Decal
            | RenderMethodClass::Beam
            | RenderMethodClass::LightVolume
            | RenderMethodClass::Particle
            | RenderMethodClass::Contrail
            | RenderMethodClass::Mux
            | RenderMethodClass::MuxMaterial
            | RenderMethodClass::Waterfall
            | RenderMethodClass::Other(_) => return,
        }
        self.specular_color_by_angle_to_components(definition);
        self.roughness_to_powers(definition);
        self.approximate_specular_type(analytical_roughness);
    }

    /// `0x140B33890(method, 1)`: the three powers of `two_lobe_phong` from
    /// its roughnesses, each written as a constant (created when missing).
    fn roughness_to_powers(&mut self, definition: &RenderMethodDefinition) {
        if !self.has_option(definition, "material_model", "two_lobe_phong") {
            return;
        }
        let pairs = [
            ("roughness", "normal_specular_power"),
            ("glancing_roughness", "glancing_specular_power"),
            ("analytical_roughness", "analytical_power"),
        ];
        for (roughness, power) in pairs {
            if let Some(at) = self.find(roughness, RenderMethodParameterType::Real) {
                self.set_real(power, specular_power(self.parameter_value(at)));
            }
        }
    }

    /// `0x140B35050`: how wide the highlight of a screen-space light is, from
    /// the analytical power: 0.66 up to 12, 0.33 up to 30, else 0
    /// (`0x140B350FB`-`0x140B35125`).
    fn approximate_specular_type(&mut self, default_roughness: Option<f32>) {
        let own = self.find("analytical_roughness", RenderMethodParameterType::Real).map(|at| self.parameter_value(at));
        let Some(roughness) = own.or(default_roughness) else {
            return;
        };
        let power = specular_power(roughness);
        let kind = if power <= 12.0 {
            0.66
        } else if power <= 30.0 {
            0.33
        } else {
            0.0
        };
        self.set_real("approximate_specular_type", kind);
    }

    /// Write a real parameter as a constant, created when missing.
    fn set_real(&mut self, name: &str, value: f32) {
        let at = self.find_or_add(name, RenderMethodParameterType::Real);
        self.parameters[at].real_parameter = value;
        self.parameters[at].animated_parameters =
            vec![animated(RenderMethodAnimatedParameterType::Value, Some(constant(value)))];
    }

    /// `sub_141188D40`: a bitmap's sharpen mode, under flag 0x20, moves up
    /// past the eight modes inserted ahead of it.
    fn move_sharpen_modes_up(&mut self) {
        for parameter in &mut self.parameters {
            let is_bitmap = parameter.parameter_type.map(|kind| kind.get()) == Some(RenderMethodParameterType::Bitmap);
            if is_bitmap && parameter.bitmap_flags & super::bitmap_flags::COMPARISON_OR_SHARPEN != 0 {
                parameter.bitmap_sharpen_mode = parameter.bitmap_sharpen_mode.wrapping_add(8);
            }
        }
    }

    /// Reach's `shader_terrain` and `shader_mux` step (`0x140B32F20`,
    /// `0x140B33160`): the sharpen modes of a tag of version 0 are numbered as
    /// before the eight new ones. Nothing happens to a later version or
    /// another group.
    pub fn terrain_version_update(&mut self) {
        if !matches!(self.class, RenderMethodClass::Terrain | RenderMethodClass::Mux) || self.version != 0 {
            return;
        }
        self.move_sharpen_modes_up();
        self.version = 1;
    }

    /// Reach's `shader_water` step (`0x140B335B0`): the fog formula changed
    /// its base after version 0, so `water_murkiness` of such a tag is scaled
    /// once. Nothing happens to a later version or another group.
    pub fn water_version_update(&mut self) {
        if self.class != RenderMethodClass::Water || self.version != 0 {
            return;
        }
        self.version = 1;
        let Some(at) = self.find("water_murkiness", RenderMethodParameterType::Real) else {
            return;
        };
        let parameter = &mut self.parameters[at];
        parameter.real_parameter *= WATER_MURKINESS_SCALE;
        if let Some(function) = parameter.animated_parameters.first_mut().and_then(|a| a.function.as_mut())
            && let Some(scaled) = rescaled(function, WATER_MURKINESS_SCALE) {
                *function = scaled;
            }
    }

    /// `sub_140B33B60(method, 1)`, the first part of [`Self::specular_step`]:
    /// the direction-1 inverse of `specular_color_by_angle`'s gathering. The
    /// shaders hold only `specular_color_by_angle`, a two-color exponent
    /// (bottom color the normal direction, top the glancing one); the pixel
    /// shaders read the parts:
    /// - `cook_torrance` / `organism`: `specular_tint` its color 0,
    ///   `fresnel_color` its color 1, `fresnel_curve_steepness` its
    ///   exponent;
    /// - `two_lobe_phong`: `normal_specular_tint`, `glancing_specular_tint`
    ///   and `fresnel_curve_steepness` alike.
    ///
    /// Each part is (re)written as a constant (created when missing); a
    /// method without `specular_color_by_angle`, or of another material
    /// model, is left as it is. They are read by [`color_by_angle`]; a function
    /// that is neither an identity nor an exponent is first made an exponent,
    /// as the game does.
    pub fn specular_color_by_angle_to_components(&mut self, definition: &RenderMethodDefinition) {
        use RenderMethodParameterType::Color;
        let names = if self.has_option(definition, "material_model", "two_lobe_phong") {
            ["normal_specular_tint", "glancing_specular_tint"]
        } else if self.has_option(definition, "material_model", "cook_torrance")
            || self.has_option(definition, "material_model", "organism")
        {
            ["specular_tint", "fresnel_color"]
        } else {
            return;
        };
        let Some(source) = self.find("specular_color_by_angle", Color) else {
            return;
        };
        let Some(mut function) = self.parameters[source].animated_parameters.first().and_then(|a| a.function.clone()) else {
            return;
        };
        let kind = function.function_type();
        if kind != FunctionType::Exponent && kind != FunctionType::Identity {
            function = as_exponent(&function).unwrap_or(function);
        }
        let (colors, exponent) = color_by_angle(&function);
        for (name, argb) in names.iter().zip(colors) {
            let Some(argb) = argb else { continue };
            let at = self.find_or_add(name, Color);
            self.parameters[at].animated_parameters =
                vec![animated(RenderMethodAnimatedParameterType::Color, Some(BlobFunction::new_constant_color(argb).into()))];
        }
        self.set_real("fresnel_curve_steepness", exponent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A color index past a graph type's colors is refused rather than
    /// written over another color.
    #[test]
    fn a_color_index_out_of_range_is_refused() {
        let function = constant(0.5);
        assert_eq!(first_color(&function), Some(0.5f32.to_bits()));
        assert!(edited(&function, |editor| editor.set_color(4, 0)).is_none());
        let two = edited(&function, |editor| editor.set_color_graph_type(ColorGraphType::TwoColor)).unwrap();
        assert!(edited(&two, |editor| editor.set_color(2, 0)).is_none());
    }

    #[test]
    fn a_constant_evaluates_to_its_value() {
        assert!((evaluate(&constant(0.25)) - 0.25).abs() < 1e-6);
        assert!((evaluate(&rescaled(&constant(0.25), 4.0).unwrap()) - 1.0).abs() < 1e-6);
        // Laid out as the editor lays a constant out: the value at bytes 4..8.
        let mut bytes = vec![0u8; 32];
        bytes[0] = FunctionType::Constant as u8;
        bytes[4..8].copy_from_slice(&0.25f32.to_le_bytes());
        assert_eq!(constant(0.25).to_bytes(), bytes);
    }

    fn real(name: &str, value: f32) -> RenderMethodParameter {
        RenderMethodParameter {
            parameter_name: name.to_owned(),
            parameter_type: kind_of(RenderMethodParameterType::Real),
            real_parameter: value,
            ..Default::default()
        }
    }

    fn at_version(version: u8, options: &[i16], parameters: Vec<RenderMethodParameter>) -> RenderMethod {
        RenderMethod { version, parameters, ..crate::render_method::fixtures::method(options) }
    }

    /// Step 6/7 to 8: `misc` option 3 becomes 1, any other set option 0, and
    /// an unset one (-1) stays unset.
    #[test]
    fn the_misc_option_is_renumbered_from_version_six() {
        use crate::render_method::fixtures::category;
        let definition = RenderMethodDefinition {
            categories: vec![category("albedo", &["default"]), category("misc", &["a", "b", "c", "d"])],
            ..Default::default()
        };
        for (before, after) in [(3, 1), (1, 0), (2, 0), (0, 0), (-1, -1)] {
            for version in [6, 7] {
                let mut shader = at_version(version, &[0, before], Vec::new());
                shader.version_update(&definition);
                assert_eq!(shader.options, [0, after], "misc {before} at version {version}");
                assert_eq!(shader.version, SHADER_VERSION);
            }
        }
        // A version-8 shader's misc is already current.
        let mut current = at_version(8, &[0, 3], Vec::new());
        current.version_update(&definition);
        assert_eq!(current.options, [0, 3]);
    }

    /// Step 5 to 6: a bitmap flagged 0x20 has its sharpen mode moved up past
    /// the eight modes inserted ahead of it; an unflagged one keeps its own.
    #[test]
    fn a_flagged_bitmaps_sharpen_mode_moves_up_by_eight() {
        let bitmap = |flags: i16| RenderMethodParameter {
            parameter_type: kind_of(RenderMethodParameterType::Bitmap),
            bitmap_flags: flags,
            bitmap_sharpen_mode: 2,
            ..Default::default()
        };
        let mut shader = at_version(5, &[], vec![bitmap(0x20), bitmap(0)]);
        shader.version_update(&RenderMethodDefinition::default());
        assert_eq!(shader.parameters[0].bitmap_sharpen_mode, 10);
        assert_eq!(shader.parameters[1].bitmap_sharpen_mode, 2);
        // A terrain has the same step from version 0, once; a decal has none.
        let mut terrain = at_version(0, &[], vec![bitmap(0x20), bitmap(0)]);
        terrain.class = RenderMethodClass::Terrain;
        terrain.terrain_version_update();
        terrain.terrain_version_update();
        assert_eq!((terrain.parameters[0].bitmap_sharpen_mode, terrain.parameters[1].bitmap_sharpen_mode), (10, 2));
        assert_eq!(terrain.version, 1);
        let mut decal = at_version(0, &[], vec![bitmap(0x20)]);
        decal.class = RenderMethodClass::Decal;
        decal.terrain_version_update();
        assert_eq!((decal.parameters[0].bitmap_sharpen_mode, decal.version), (2, 0));
    }

    /// Step 4 to 5: `area_specular_contribution` is divided by pi, and its
    /// first function becomes a constant of the old value over pi.
    #[test]
    fn area_specular_contribution_is_divided_by_pi() {
        let pi = std::f32::consts::PI;
        let mut shader = at_version(4, &[], vec![real("area_specular_contribution", pi)]);
        shader.version_update(&RenderMethodDefinition::default());
        let parameter = &shader.parameters[0];
        assert!((parameter.real_parameter - 1.0).abs() < 1e-6);
        assert_eq!(parameter.animated_parameters.len(), 1);
        let function = parameter.animated_parameters[0].function.as_ref().unwrap();
        assert!((evaluate(function) - 1.0).abs() < 1e-6);
    }

    /// Step 8 to 9: the two roughness reals gain a constant function of
    /// their stored value when they have none.
    #[test]
    fn version_eight_roughness_reals_gain_a_constant_function() {
        let mut shader = at_version(8, &[], vec![real("analytical_roughness", 0.25), real("env_roughness_offset", 0.5)]);
        shader.version_update(&RenderMethodDefinition::default());
        for (parameter, value) in shader.parameters.iter().zip([0.25, 0.5]) {
            let function = parameter.animated_parameters[0].function.as_ref().unwrap();
            assert!((evaluate(function) - value).abs() < 1e-6, "{}", parameter.parameter_name);
        }
    }
    /// A `shader` whose material model is `model`, with these reals.
    fn lit(model: &str, parameters: Vec<RenderMethodParameter>) -> (RenderMethod, RenderMethodDefinition) {
        use crate::render_method::fixtures::category;
        let definition =
            RenderMethodDefinition { categories: vec![category("material_model", &[model])], ..Default::default() };
        let shader = RenderMethod { class: RenderMethodClass::Shader, ..at_version(9, &[0], parameters) };
        (shader, definition)
    }

    fn value(shader: &RenderMethod, name: &str) -> Option<f32> {
        shader.find(name, RenderMethodParameterType::Real).map(|at| shader.parameter_value(at))
    }

    /// `0x140B33890`: `two_lobe_phong` gets its three powers from its
    /// roughnesses; another material model gets none.
    #[test]
    fn two_lobe_phong_takes_its_powers_from_the_roughnesses() {
        let reals = || vec![real("roughness", 0.25), real("glancing_roughness", 0.0), real("analytical_roughness", 0.5)];
        let (mut shader, definition) = lit("two_lobe_phong", reals());
        shader.specular_step(&definition, None);
        assert!((value(&shader, "normal_specular_power").unwrap() - 0.27291 * 0.25f32.powf(-1.3973)).abs() < 1e-4);
        let sharpest = value(&shader, "glancing_specular_power").unwrap();
        assert!((sharpest - 0.27291 * 0.01f32.powf(-1.3973)).abs() < 1e-2, "a roughness under 0.01 counts as 0.01");
        assert!(value(&shader, "analytical_power").is_some());

        let (mut other, definition) = lit("cook_torrance", reals());
        other.specular_step(&definition, None);
        assert_eq!(value(&other, "normal_specular_power"), None);
    }

    /// `0x140B35050`: every material model gets the type, from the option's
    /// default where the shader has no roughness of its own.
    #[test]
    fn the_specular_type_follows_the_analytical_power() {
        // Powers 0.72, 6.8 and 170; and 21 at a roughness of 0.045.
        for (roughness, kind) in [(0.5, 0.66), (0.1, 0.66), (0.045, 0.33), (0.01, 0.0)] {
            let (mut shader, definition) = lit("cook_torrance", vec![real("analytical_roughness", roughness)]);
            shader.specular_step(&definition, Some(0.01));
            assert_eq!(value(&shader, "approximate_specular_type"), Some(kind), "roughness {roughness}");
        }
        let (mut shader, definition) = lit("cook_torrance", Vec::new());
        shader.specular_step(&definition, Some(0.5));
        assert_eq!(value(&shader, "approximate_specular_type"), Some(0.66));
        let (mut shader, definition) = lit("cook_torrance", Vec::new());
        shader.specular_step(&definition, None);
        assert_eq!(value(&shader, "approximate_specular_type"), None);
    }

    /// `0x140B32C00` is no step of terrain, mux, decal or water.
    #[test]
    fn terrain_has_no_specular_step() {
        let (mut shader, definition) = lit("two_lobe_phong", vec![real("analytical_roughness", 0.5)]);
        shader.class = RenderMethodClass::Terrain;
        shader.specular_step(&definition, Some(0.5));
        assert_eq!(shader.parameters.len(), 1);
    }

    /// `0x140B335B0`: only version 0, only once, only water.
    #[test]
    fn old_water_gets_murkier_once() {
        let water = |version| RenderMethod {
            class: RenderMethodClass::Water,
            ..at_version(version, &[], vec![real("water_murkiness", 10.0)])
        };
        let mut old = water(0);
        old.water_version_update();
        old.water_version_update();
        assert!((value(&old, "water_murkiness").unwrap() - 14.42695).abs() < 1e-4);
        let mut current = water(1);
        current.water_version_update();
        assert_eq!(value(&current, "water_murkiness"), Some(10.0));
        let mut shader = RenderMethod { class: RenderMethodClass::Shader, ..water(0) };
        shader.water_version_update();
        assert_eq!(value(&shader, "water_murkiness"), Some(10.0));
    }
}
