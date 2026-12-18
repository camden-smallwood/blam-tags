//! An object's functions at rest, the one rule every reader shares: the
//! sound plan's owners (`sound_scene`'s `OwnerRest`), the level's object
//! table ([`LevelObjects::function_at_rest`](crate::objects::object_placement::LevelObjects::function_at_rest))
//! and a host that keeps no object table of its own (Baboon's scene
//! `RestObject`), and the definition read they evaluate
//! ([`read_object_rest_definition`]).

use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::game::GameId;

use crate::geometry::geometry_sampling::object_struct;
use crate::objects::object_definitions::{Halo3ObjectDefinition, VariantObject, elements, tag_ref};
use crate::objects::object_functions::{FunctionValues, ObjectFunctions, read_gen3_object_functions, read_object_functions};
use crate::tag_files::BackendTags;

/// How many parents up a rest walk asks at most: a child of a child asks
/// on up, capped as the variant children are created
/// (`create_variant_children`'s depth, four levels, with room to spare).
pub const DEEPEST_REST_PARENT: usize = 8;

/// One object's step of `object_get_function_value` at rest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RestStep {
    /// The object answers: the value and whether it is on.
    Value(f32, bool),
    /// The object does not answer the name and has a parent to ask.
    AskParent,
}

/// `object_get_function_value` of `name` at one object, at rest, `time`
/// seconds in (Ares `objects.cpp:4022`; Halo 2 `halo2_tag_test`
/// `0x86F2F0`; MCC `halo3.dll` `sub_1803463B0`): a name its definition
/// answers (`ObjectFunctions::answers`: `""`, `one`, `zero`, a type export,
/// a function or a switch) is its own (`ObjectFunctions::at_rest`, with
/// `inputs` and the handle `object`); with no functions read, `""` and
/// `one` read 1 and on; any other name its parent's when it has one
/// (`has_parent`: a model variant's child, `_object_created_with_parent_bit`,
/// Ares `objects.cpp:4076`; Halo 2 object flags `+4` mask `0x4000000`, a
/// bit only `object_create_children` `0x86D8A0` sets), except `zero`; else
/// 0 and off.
///
/// `inputs` is asked only when the object answers (a caller that builds
/// them, the level's table, pays for that only then).
pub fn rest_step<I: std::borrow::Borrow<FunctionValues>>(functions: Option<&ObjectFunctions>, name: &str, inputs: impl FnOnce() -> I, time: f32, object: u32, has_parent: bool) -> RestStep {
    if let Some(functions) = functions
        && functions.answers(name)
    {
        let (value, on) = functions.at_rest(name, inputs().borrow(), time, object);
        return RestStep::Value(value, on);
    }
    if name.is_empty() || name == "one" {
        return RestStep::Value(1.0, true);
    }
    if has_parent && name != "zero" {
        return RestStep::AskParent;
    }
    RestStep::Value(0.0, false)
}

/// The model variant an object made as `variant` is, as its rest inputs'
/// `variant` read it ([`halo3_rest_inputs`](crate::objects::object_functions::halo3_rest_inputs)):
/// its index by the shared variant rule
/// ([`Halo3ObjectDefinition::variant_index`] →
/// [`crate::models::models::choose_variant_index`]) and the model's
/// variant count (its `variants` block, whichever of the two lists the
/// definition was read with).
pub fn rest_variant(lookup: &Halo3ObjectDefinition, variant: &str) -> Option<(usize, usize)> {
    lookup.variant_index(variant).map(|index| (index, lookup.variant_objects.len().max(lookup.variants.len())))
}

/// What an object definition gives its functions at rest and its model
/// variants' children, read as the sound plan reads it.
#[derive(Default)]
pub struct ObjectRestDefinition {
    /// The object's `default model variant`, the game's unknown-variant
    /// rule, and its `.model`'s `variants` with their `objects` (each entry
    /// with a `child object`: the slots a variant child's locator counts).
    pub lookup: Halo3ObjectDefinition,
    /// Its `.model` (Halo 2 on), when it was read.
    pub model: Option<Arc<TagFile>>,
    /// The `.model` reference's path and why it could not be read.
    pub model_error: Option<(String, String)>,
    /// Halo 2 on: its functions (Halo 2's `read_object_functions` with its
    /// type exports, the gen3 families' `read_gen3_object_functions` with
    /// their rest exporters). Halo CE's four outputs are read apart
    /// (`read_ce_object_functions`): none here.
    pub functions: Option<ObjectFunctions>,
}

impl ObjectRestDefinition {
    /// The variant child at `slot` of the object made as `variant`: the
    /// entry of its chosen variant's `objects`
    /// ([`Halo3ObjectDefinition::variant_children`], the plan's
    /// `add_owner` walk); the child is made as its `child variant name`.
    pub fn child(&self, variant: &str, slot: u16) -> Option<&VariantObject> {
        self.lookup.variant_children(variant).get(usize::from(slot))
    }
}

/// Read `tag`'s [`ObjectRestDefinition`]: its `default model variant`,
/// its `.model`'s variants and their child objects (Halo 2 on; Halo CE's
/// `gbxmodel` has none), and its functions.
pub fn read_object_rest_definition(tags: &BackendTags, tag: &TagFile, game: GameId) -> ObjectRestDefinition {
    let root = tag.root();
    let object = object_struct(root, 0).unwrap_or(root);
    let mut out = ObjectRestDefinition {
        lookup: Halo3ObjectDefinition {
            default_variant: object.read_string_id("default model variant").unwrap_or_default(),
            unknown_variant_takes_default: crate::models::models::unknown_variant_takes_default(Some(game)),
            ..Halo3ObjectDefinition::default()
        },
        ..ObjectRestDefinition::default()
    };
    if let Some(model) = tag_ref(&object, "model").filter(|r| r.group == Some(u32::from_be_bytes(*b"hlmt"))) {
        match tags.read_reference_shared(&model) {
            Ok(read) => {
                out.lookup.variant_objects = elements(&read.root(), "variants")
                    .iter()
                    .map(|v| {
                        let objects = elements(v, "objects")
                            .iter()
                            .filter_map(|o| {
                                Some(VariantObject {
                                    parent_marker: o.read_string_id("parent marker").unwrap_or_default(),
                                    child_marker: o.read_string_id("child marker").unwrap_or_default(),
                                    child_variant: o.read_string_id("child variant name").unwrap_or_default(),
                                    child: tag_ref(o, "child object")?,
                                })
                            })
                            .collect();
                        (v.read_string_id("name").unwrap_or_default(), objects)
                    })
                    .collect();
                out.model = Some(read);
            }
            Err(error) => out.model_error = Some((model.path.clone(), error.to_string())),
        }
    }
    if game != GameId::HaloCe {
        let model = out.model.as_deref();
        out.functions = match game.family().filter(|family| !family.is_dx9()) {
            Some(family) => read_gen3_object_functions(family, tag, model),
            None => read_object_functions(tag, model),
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::halo3_test_functions;

    /// The one step: a name the object answers is its own; the constants
    /// answer with no functions read; a child asks its parent for any
    /// other name but `zero`; a root reads an unknown name 0 and off.
    #[test]
    fn a_rest_step_answers_asks_or_reads_the_constants() {
        let functions = halo3_test_functions(*b"scen", 0, &[("", "engine", 0.5)]);
        let inputs = FunctionValues::new();
        assert_eq!(rest_step(Some(&functions), "engine", || &inputs, 0.0, 0, true), RestStep::Value(0.5, true));
        assert_eq!(rest_step(Some(&functions), "idle", || &inputs, 0.0, 0, true), RestStep::AskParent);
        assert_eq!(rest_step(Some(&functions), "idle", || &inputs, 0.0, 0, false), RestStep::Value(0.0, false));
        assert_eq!(rest_step(None, "", || &inputs, 0.0, 0, true), RestStep::Value(1.0, true));
        assert_eq!(rest_step(None, "one", || &inputs, 0.0, 0, false), RestStep::Value(1.0, true));
        assert_eq!(rest_step(None, "zero", || &inputs, 0.0, 0, true), RestStep::Value(0.0, false));
        assert_eq!(rest_step(None, "idle", || &inputs, 0.0, 0, true), RestStep::AskParent);
        assert_eq!(rest_step(None, "idle", || &inputs, 0.0, 0, false), RestStep::Value(0.0, false));
    }

    /// The rest `variant` counts the model's variants whichever list the
    /// definition holds them in.
    #[test]
    fn the_rest_variant_counts_either_variant_list() {
        let lookup = Halo3ObjectDefinition {
            variant_objects: vec![("a".into(), Vec::new()), ("b".into(), Vec::new())],
            ..Halo3ObjectDefinition::default()
        };
        assert_eq!(rest_variant(&lookup, "b"), Some((1, 2)));
        assert_eq!(rest_variant(&Halo3ObjectDefinition::default(), "b"), None);
    }
}
