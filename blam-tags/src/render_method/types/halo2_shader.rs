//! The classic Halo 2 shader's parameter type, and the alpha test a pass
//! folds in.

/// What a classic Halo 2 shader parameter holds: the halo2_mcc `type` enum
/// of `shader_parameter_block` (`shader`) and its `shader_template`
/// counterpart, both `bitmap`, `value`, `color`, `switch`. Resolved by
/// option name, so the stored index never matters.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum Halo2ShaderParameterType {
    #[strum(serialize = "bitmap")] Bitmap = 0,
    #[strum(serialize = "value")]  Value  = 1,
    #[strum(serialize = "color")]  Color  = 2,
    #[strum(serialize = "switch")] Switch = 3,
}

/// How a pass's alpha test compares, as the game's shader defines name it
/// (`ALPHA_TEST_GREATER`, `_LESS`, `_NOT_EQUAL`): Halo 2's template passes
/// and Halo CE's effects both fold one in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaCompare {
    Greater,
    Less,
    NotEqual,
}

/// A pass's alpha test: how it compares, and against what.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlphaTest {
    pub compare: AlphaCompare,
    pub reference: f32,
}

#[cfg(test)]
mod tests {
    use super::Halo2ShaderParameterType;
    use crate::typed_enums::SchemaEnum;

    /// Every option of the `type` enum in halo2_mcc's `shader` and
    /// `shader_template` definitions has a variant, at its own index; and a
    /// name the enum lacks does not resolve.
    #[test]
    fn every_halo2_shader_parameter_type_option_has_a_variant() {
        let root = crate::test_kits::definitions_root().join("halo2_mcc");
        for group in ["shader.json", "shader_template.json"] {
            let bytes = std::fs::read(root.join(group)).unwrap();
            let value: serde_json::Value =
                serde_json::from_slice(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes)).unwrap();
            let options = value["enums_flags"]["type"]["options"].as_array().unwrap();
            assert_eq!(options.len(), Halo2ShaderParameterType::variants().len(), "{group}");
            for (index, option) in options.iter().enumerate() {
                let name = option.as_str().unwrap();
                let variant = Halo2ShaderParameterType::from_schema_name(name)
                    .unwrap_or_else(|| panic!("{group}: no variant for {name:?}"));
                assert_eq!(variant.to_index() as usize, index, "{group}: {name}");
                assert_eq!(variant.schema_name(), name);
            }
        }
        assert_eq!(Halo2ShaderParameterType::from_schema_name("real"), None);
    }
}
