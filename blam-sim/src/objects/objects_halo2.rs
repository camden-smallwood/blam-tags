//! A Halo 2 object's own features when it is opened (`object_new`'s
//! attachments and widgets, as Halo 2 makes them): what hangs on it, read as
//! an attached object's are ([`read_h2_attached_features`]).

use crate::models::models::{LoadedObject, LoadedRenderModel};
use crate::objects::object_attachments_halo2::read_h2_attached_features;
use crate::objects::objects::{ObjectLoad, ObjectReader};
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::object_load::load_guard::{feature, feature_into};
use blam_tags::TagFile;
use blam_tags::game::GameId;
use std::sync::{Arc, Mutex, PoisonError};

/// A Halo 2 object's own flares, lights, antennas, particles, light volumes,
/// contrails, liquids, cloth and extension weapons, at its markers as their
/// nodes place them ([`own_marker_frame`](crate::objects::object_markers::own_marker_frame)).
pub fn read_h2_object_features<R>(reader: &R, model_tag: &TagFile, preview: &mut LoadedRenderModel)
where
    R: ObjectReader + ?Sized,
{
    let markers = std::mem::take(&mut preview.markers);
    let frame = crate::objects::object_markers::own_marker_frame;
    let cx = LoadCx::own(reader, model_tag, &markers, &frame);
    read_h2_attached_features(&cx, preview);
    preview.markers = markers;
}

impl<R: ObjectReader + ?Sized> ObjectLoad<'_, R> {
    /// A Halo 2 object's change colors and functions, then its own features
    /// ([`read_h2_object_features`]), each noted if its reader crashes.
    pub fn read_h2_features(&self, loaded: &mut LoadedObject, notes: &mut Vec<String>) {
        self.read_colors_and_functions(loaded, notes);
        let preview = Arc::make_mut(&mut loaded.model);
        feature_into(notes, "its lights and effects", preview, |preview| {
            read_h2_object_features(self.reader, self.object, preview);
        });
    }
}

/// A Halo 2 object that draws no model, loaded as what the object itself
/// brings: its change colors, its functions, and what hangs on it. The game
/// submits an object's attachments whether or not it has a model
/// (`render_submit.cpp`, Sapien `0x8208A0`), and with none an unnamed marker
/// is the object's origin and a named one nothing (`0x9C5970`).
pub fn h2_object_without_model<R: ObjectReader + ?Sized>(reader: &R, object: &TagFile) -> LoadedObject {
    use crate::objects::object_functions::{read_change_colors, read_object_functions_for};
    let mut loaded = LoadedObject::default();
    let mut notes = Vec::new();
    loaded.change_colors = feature(&mut notes, "its change colors", || read_change_colors(object));
    loaded.object_functions = feature(&mut notes, "its functions", || read_object_functions_for(Some(GameId::Halo2), object, None));
    feature_into(&mut notes, "its lights and effects", Arc::make_mut(&mut loaded.model), |preview| {
        read_h2_object_features(reader, object, preview);
    });
    loaded.notes = notes;
    loaded
}

/// What an object's passes read of the object itself (W9b): its change
/// colours (`object_choose_change_colors` at creation, then
/// `object_compute_change_colors` by its function values) and its function
/// values, which the passes' animations read by name (`Dx9Clock::values`).
pub struct H2ObjectState {
    /// The definition's change colours and the four the object chose.
    pub change: Option<(Arc<crate::objects::object_change_colors::Halo2ChangeColors>, [[f32; 3]; 4])>,
    /// The definition's functions (the object preview's evaluator).
    pub functions: Option<crate::objects::object_functions::ObjectFunctions>,
    /// Identity the evaluator keys its inputs by (none are set: at rest).
    pub geometry_id: u64,
    /// The names asked for so far, and the values at the last time asked.
    cache: Mutex<H2FunctionCache>,
}

#[derive(Default)]
struct H2FunctionCache {
    names: Vec<String>,
    last: Option<(u32, usize, Arc<crate::objects::object_functions::FunctionValues>)>,
}

impl H2ObjectState {
    pub fn new(
        change: Option<(Arc<crate::objects::object_change_colors::Halo2ChangeColors>, [[f32; 3]; 4])>,
        functions: Option<crate::objects::object_functions::ObjectFunctions>,
        geometry_id: u64,
    ) -> Self {
        Self { change, functions, geometry_id, cache: Mutex::new(H2FunctionCache::default()) }
    }

    /// The object's function values at `time` (no input set: an idle
    /// object, `object_type_export_function_values` giving each export's
    /// rest value), with every name in `wanted` answered (an export the
    /// object lacks reads its type's idle value). `None` without functions.
    pub fn values(&self, time: f32, wanted: &[&str]) -> Option<Arc<crate::objects::object_functions::FunctionValues>> {
        let functions = self.functions.as_ref()?;
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        for name in wanted {
            if !cache.names.iter().any(|known| known == name) {
                cache.names.push((*name).to_owned());
            }
        }
        let key = (time.to_bits(), cache.names.len());
        if let Some((bits, count, values)) = &cache.last
            && (*bits, *count) == key
        {
            return Some(Arc::clone(values));
        }
        let rest = crate::objects::object_functions::FunctionInputs::default();
        let values = Arc::new(functions.values(&rest, self.geometry_id, &cache.names, time, 0));
        cache.last = Some((key.0, key.1, Arc::clone(&values)));
        Some(values)
    }

    /// The four change colours the passes read now: the chosen ones worked
    /// by the colours' functions at `values` (white without change colours).
    pub fn change_colors(&self, values: Option<&crate::objects::object_functions::FunctionValues>) -> [[f32; 3]; 4] {
        let Some((definition, chosen)) = &self.change else { return [[1.0; 3]; 4] };
        let lookup = |name: &str| values.and_then(|v| v.get(name).copied());
        crate::objects::object_change_colors::compute_change_colors(definition, chosen, &lookup)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An object that names no model (01a's red and green look lights)
    /// keeps its flare, at its origin; one at a named marker, which only a
    /// model could have, is nowhere.
    #[test]
    fn an_object_without_a_model_keeps_what_hangs_on_it() {
        use crate::game::game_rules::SimRules;
        use crate::tag_files::BackendTags;
        use crate::tag_files::object_load::ObjectLoader;
        use crate::tag_files::tag_loader::TagLoader;
        use blam_tags::{StringIdData, TagFieldData, TagReferenceData};
        const FLARE: &str = r"scenarios\looker_light";
        let definitions = blam_tags::test_kits::definitions_root();
        let reference = |group: [u8; 4], path: &str| TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())) });
        let mut flare = TagFile::new(definitions.join("halo2_mcc/lens_flare.json")).unwrap();
        flare.root_mut().field_mut("bitmap").unwrap().set(reference(*b"bitm", r"effects\flare")).unwrap();
        let provider = BackendTags::documents_only(GameId::Halo2).with_shared_document("lens_flare", FLARE, Arc::new(flare));
        let loader = TagLoader::new(Arc::clone(provider.backend()), "", SimRules::of_game(Some(GameId::Halo2)), true).with_load_documents(provider.share_documents());
        let reader = ObjectLoader(loader);
        let mut object = crate::objects::object_definitions::stand_in_object(&definitions, GameId::Halo2, "unused").unwrap();
        object.root_mut().field_path_mut("attachments[0]/type").unwrap().set(reference(*b"lens", FLARE)).unwrap();
        let loaded = h2_object_without_model(&reader, &object);
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        let flares = &loaded.model.h2.flares;
        assert_eq!(flares.len(), 1);
        assert_eq!((flares[0].position, flares[0].forward), ([0.0; 3], [1.0, 0.0, 0.0]));
        object.root_mut().field_path_mut("attachments[0]/marker").unwrap().set(TagFieldData::OldStringId(StringIdData { string: "lamp".to_owned() })).unwrap();
        assert!(h2_object_without_model(&reader, &object).model.h2.flares.is_empty());
    }

    /// An object's state (W9b): its chosen colours worked by its function
    /// values (a `darken by` function at 0.5 halves them; the control: with
    /// no value it reads 0, black), white with no change colours; no
    /// functions, no values.
    #[test]
    fn object_state_works_its_change_colors() {
        use crate::objects::object_change_colors::{ChangeColorDefinition, ChangeColorFunction, Halo2ChangeColors};
        let definition = Halo2ChangeColors {
            colors: vec![ChangeColorDefinition {
                permutations: Vec::new(),
                functions: vec![ChangeColorFunction { darken_by: Some("glow".to_owned()), ..ChangeColorFunction::default() }],
            }],
            ..Halo2ChangeColors::default()
        };
        let chosen = [[0.8, 0.4, 0.2], [1.0; 3], [1.0; 3], [1.0; 3]];
        let state = H2ObjectState::new(Some((Arc::new(definition), chosen)), None, 7);
        let values: crate::objects::object_functions::FunctionValues = [("glow".to_owned(), 0.5)].into_iter().collect();
        assert_eq!(state.change_colors(Some(&values))[0], [0.4, 0.2, 0.1]);
        assert_eq!(state.change_colors(None)[0], [0.0; 3]);
        assert_eq!(state.change_colors(None)[1], [1.0; 3], "a colour without functions keeps its choice");
        assert!(state.values(0.0, &["glow"]).is_none(), "no functions, no values");
        assert_eq!(H2ObjectState::new(None, None, 0).change_colors(Some(&values)), [[1.0; 3]; 4]);
    }
}
