//! What a loaded model carries besides its geometry and materials: each kind of
//! light, flare, effect, widget and simulation an object brings, listed once
//! per game so the code that asks about all of them (whether anything draws,
//! whether the frame moves, which functions the panel offers, which show under
//! the chosen regions) asks the lists instead of naming every field.

use std::collections::HashMap;
use std::sync::Arc;

use crate::models::render_model_markers::ModelRegionSelection;
use crate::models::models::LoadedRenderModel;
use crate::models::render_model_markers::marker_active;

/// One of the things a preview carries.
pub trait Feature {
    /// Whether it draws in the object's sprite pass, among the flares,
    /// antennas, effects and particles.
    const SPRITE: bool = false;

    /// Whether a function it names has the opened object's values worked
    /// out for it, though the object has no functions of its own.
    const NEEDS_VALUES: bool = false;

    /// Whether it names any function, on whichever object it hangs.
    fn names_a_function(&self) -> bool {
        false
    }

    /// The region and permutation it shows only under, if any.
    fn only_under(&self) -> Option<&(String, String)> {
        None
    }

    /// Whether it changes with time alone, so the preview keeps drawing.
    fn moves(&self) -> bool {
        false
    }

    /// The function names it reads on `object`, for the panel's sliders:
    /// none unless it hangs on `object`.
    fn inputs(&self, _object: u8) -> Vec<&str> {
        Vec::new()
    }

    /// Names it reads on `object` that the sliders offer only after every one
    /// of its kind has given its [`inputs`](Feature::inputs).
    fn late_inputs(&self, _object: u8) -> Vec<&str> {
        Vec::new()
    }
}

impl<T: Feature> Feature for Arc<T> {
    const SPRITE: bool = T::SPRITE;
    const NEEDS_VALUES: bool = T::NEEDS_VALUES;

    fn names_a_function(&self) -> bool {
        T::names_a_function(self)
    }

    fn only_under(&self) -> Option<&(String, String)> {
        T::only_under(self)
    }

    fn moves(&self) -> bool {
        T::moves(self)
    }

    fn inputs(&self, object: u8) -> Vec<&str> {
        T::inputs(self, object)
    }

    fn late_inputs(&self, object: u8) -> Vec<&str> {
        T::late_inputs(self, object)
    }
}

/// A preview field of one kind of [`Feature`], asked about as a whole.
pub trait FeatureList {
    /// Whether it holds none.
    fn is_empty(&self) -> bool;

    /// Whether any it holds moves.
    fn moves(&self) -> bool;

    /// Whether it holds any that draw in the object's sprite pass.
    fn draws_sprites(&self) -> bool;

    /// Whether it holds any naming a function that needs the opened
    /// object's values ([`Feature::NEEDS_VALUES`]).
    fn needs_values(&self) -> bool;

    /// The function names those on `object` read, in order (each one's
    /// inputs, then each one's late inputs), empty names left out.
    fn inputs_of(&self, object: u8) -> Vec<&str>;

    /// Whether each shows under the chosen regions.
    fn shown(&self, selections: &HashMap<String, ModelRegionSelection>) -> Vec<bool>;

    /// Every one taken out, for the harness's `H2_SHOT_DROP`.
    #[cfg(any(test, feature = "test-support"))]
    fn clear(&mut self);
}

fn inputs_of<'a, T: Feature + 'a>(
    items: impl Iterator<Item = &'a T> + Clone,
    object: u8,
) -> Vec<&'a str> {
    let early = items.clone().flat_map(|item| item.inputs(object));
    early
        .chain(items.flat_map(|item| item.late_inputs(object)))
        .filter(|name| !name.is_empty())
        .collect()
}

fn shown<'a, T: Feature + 'a>(
    items: impl Iterator<Item = &'a T>,
    selections: &HashMap<String, ModelRegionSelection>,
) -> Vec<bool> {
    items
        .map(|item| {
            item.only_under()
                .is_none_or(|only| marker_active(only, selections))
        })
        .collect()
}

impl<T: Feature> FeatureList for Vec<T> {
    fn is_empty(&self) -> bool {
        <[T]>::is_empty(self)
    }

    fn draws_sprites(&self) -> bool {
        T::SPRITE && !<[T]>::is_empty(self)
    }

    fn needs_values(&self) -> bool {
        T::NEEDS_VALUES && self.iter().any(Feature::names_a_function)
    }

    fn moves(&self) -> bool {
        self.iter().any(Feature::moves)
    }

    fn inputs_of(&self, object: u8) -> Vec<&str> {
        inputs_of(self.iter(), object)
    }

    fn shown(&self, selections: &HashMap<String, ModelRegionSelection>) -> Vec<bool> {
        shown(self.iter(), selections)
    }

    #[cfg(any(test, feature = "test-support"))]
    fn clear(&mut self) {
        Vec::clear(self);
    }
}

impl<T: Feature> FeatureList for Option<T> {
    fn is_empty(&self) -> bool {
        self.is_none()
    }

    fn draws_sprites(&self) -> bool {
        T::SPRITE && self.is_some()
    }

    fn needs_values(&self) -> bool {
        T::NEEDS_VALUES && self.iter().any(Feature::names_a_function)
    }

    fn moves(&self) -> bool {
        self.iter().any(Feature::moves)
    }

    fn inputs_of(&self, object: u8) -> Vec<&str> {
        inputs_of(self.iter(), object)
    }

    fn shown(&self, selections: &HashMap<String, ModelRegionSelection>) -> Vec<bool> {
        shown(self.iter(), selections)
    }

    #[cfg(any(test, feature = "test-support"))]
    fn clear(&mut self) {
        *self = None;
    }
}

/// Which of each feature show under the chosen regions, for one frame, by the
/// feature's path: `object_get_markers_by_string_id` finds only the markers of
/// the permutations the object shows, so what hangs on the others is not made.
#[derive(Debug, Clone, Default)]
pub struct FeatureShown {
    lists: Vec<(&'static str, Vec<bool>)>,
}

impl FeatureShown {
    /// Each feature of `preview`, under `selections`.
    pub fn of(
        preview: &LoadedRenderModel,
        selections: &HashMap<String, ModelRegionSelection>,
    ) -> Self {
        #[cfg(any(test, feature = "test-support"))]
        crate::game::game_counters::bump(&crate::game::game_counters::FEATURE_SHOWN_CALLS);
        let mut lists = Vec::new();
        preview.each_feature(&mut |path, list| lists.push((path, list.shown(selections))));
        Self { lists }
    }

    /// Whether each of the feature at `path` shows; empty for a path it
    /// doesn't have.
    pub fn list(&self, path: &str) -> &[bool] {
        self.lists
            .iter()
            .find(|(at, _)| *at == path)
            .map_or(&[], |(_, list)| list.as_slice())
    }

    /// Whether the `index`th of the feature at `path` shows: true for one it
    /// doesn't know, as nothing hides it.
    pub fn is(&self, path: &str, index: usize) -> bool {
        self.list(path).get(index).copied().unwrap_or(true)
    }
}

/// The paths the drawing code asks [`FeatureShown`] about, one constant each,
/// so no call names a path by hand.
pub mod paths {
    /// Each constant, and [`ALL`] of them, from one list.
    macro_rules! paths {
        ($($(#[$doc:meta])* $name:ident => $path:literal),* $(,)?) => {
            $($(#[$doc])* pub const $name: &str = $path;)*
            /// Every path above.
            #[cfg(any(test, feature = "test-support"))]
            pub const ALL: &[&str] = &[$($name),*];
        };
    }

    paths! {
        PARTICLES => "particles",
        ANTENNAS => "antennas",
        CLOTH => "cloth",
        H2_FLARES => "h2.flares",
        H2_POINT_LIGHTS => "h2.point_lights",
        H2_GEL_LIGHTS => "h2.gel_lights",
        H2_LIGHT_VOLUMES => "h2.light_volumes",
        H2_CONTRAILS => "h2.contrails",
        H2_LIQUIDS => "h2.liquids",
        GEN3_CHEAP_EMITTERS => "gen3.cheap_emitters",
        GEN3_FLARES => "gen3.flares",
        GEN3_LIGHT_VOLUMES => "gen3.light_volumes",
        GEN3_STRIPS => "gen3.strips",
        GEN3_SCREEN_EFFECTS => "gen3.screen_effects",
        H3_LIGHTS => "h3.lights",
        REACH_LIGHTS => "reach.lights",
        REACH_CHEAP_LIGHTS => "reach.cheap_lights",
        H4_LIGHTS => "h4.lights",
        H4_CHEAP_LIGHTS => "h4.cheap_lights",
        H4_FLARES => "h4.flares",
        H4_TRACERS => "h4.tracers",
    }
}

/// A group of a preview's features: each field that is one, by its path as
/// the load gate names it after `preview.`.
pub trait Features {
    fn each(&self, visit: &mut dyn FnMut(&'static str, &dyn FeatureList));

    /// [`each`](Features::each), lending each field to change, for the harness.
    #[cfg(any(test, feature = "test-support"))]
    fn each_mut(&mut self, visit: &mut dyn FnMut(&'static str, &mut dyn FeatureList));
}

impl LoadedRenderModel {
    /// Every feature the preview carries, in its fields' order.
    pub fn each_feature(
        &self,
        visit: &mut dyn FnMut(&'static str, &dyn FeatureList),
    ) {
        visit(paths::PARTICLES, &self.particles);
        visit(paths::ANTENNAS, &self.antennas);
        visit(paths::CLOTH, &self.cloth);
        self.h2.each(visit);
        self.gen3.each(visit);
        self.h3.each(visit);
        self.reach.each(visit);
        self.h4.each(visit);
        self.ce.each(visit);
    }

    /// The names the feature at `path` reads on `object`, as
    /// [`FeatureList::inputs_of`] gives them; none for a path it doesn't have.
    pub fn feature_inputs(
        &self,
        path: &str,
        object: u8,
    ) -> Vec<String> {
        let mut names = Vec::new();
        self.each_feature(&mut |at, list| {
            if at == path {
                names.extend(list.inputs_of(object).into_iter().map(str::to_owned));
            }
        });
        names
    }

    /// [`each_feature`](Self::each_feature), lending each to change.
    #[cfg(any(test, feature = "test-support"))]
    pub fn each_feature_mut(
        &mut self,
        visit: &mut dyn FnMut(&'static str, &mut dyn FeatureList),
    ) {
        visit(paths::PARTICLES, &mut self.particles);
        visit(paths::ANTENNAS, &mut self.antennas);
        visit(paths::CLOTH, &mut self.cloth);
        self.h2.each_mut(visit);
        self.gen3.each_mut(visit);
        self.h3.each_mut(visit);
        self.reach.each_mut(visit);
        self.h4.each_mut(visit);
        self.ce.each_mut(visit);
    }

    /// The feature at `path` taken out; false when the preview has none there.
    #[cfg(any(test, feature = "test-support"))]
    pub fn clear_feature(&mut self, path: &str) -> bool {
        let mut found = false;
        self.each_feature_mut(&mut |at, list| {
            if at == path {
                list.clear();
                found = true;
            }
        });
        found
    }

    /// Whether the feature at `path` holds none (true for a path it doesn't have).
    #[cfg(any(test, feature = "test-support"))]
    pub fn feature_is_empty(&self, path: &str) -> bool {
        let mut empty = true;
        self.each_feature(&mut |at, list| {
            if at == path {
                empty = list.is_empty();
            }
        });
        empty
    }

    /// Whether any feature answers `test`.
    pub fn any_feature(
        &self,
        mut test: impl FnMut(&dyn FeatureList) -> bool,
    ) -> bool {
        let mut any = false;
        self.each_feature(&mut |_, list| any = any || test(list));
        any
    }
}

/// `Features` for a group: `each` and `each_mut` from one list of its feature
/// fields by path, the rest named as skipped, so the struct is taken apart
/// whole and a new field must be listed or skipped.
macro_rules! features {
    ($group:path { $($field:ident => $path:literal),* $(,)? ; skip $($skipped:ident),* $(,)? }) => {
        impl $crate::models::model_features::Features for $group {
            fn each(
                &self,
                visit: &mut dyn FnMut(&'static str, &dyn $crate::models::model_features::FeatureList),
            ) {
                let Self { $($field,)* $($skipped: _,)* } = self;
                $(visit($path, $field);)*
            }

            #[cfg(any(test, feature = "test-support"))]
            fn each_mut(
                &mut self,
                visit: &mut dyn FnMut(&'static str, &mut dyn $crate::models::model_features::FeatureList),
            ) {
                let Self { $($field,)* $($skipped: _,)* } = self;
                $(visit($path, $field);)*
            }
        }
    };
}

pub(crate) use features;

/// [`Feature`] for kinds that hang under a region through [`Attached`]: `$moves`
/// and `$inputs` are each kind's rule, `|at|` and `|at, object|`. A kind
/// that draws in the sprite pass is marked `sprite` first, one whose
/// functions need the opened object's values `values` (see
/// [`Feature::NEEDS_VALUES`]).
///
/// [`Attached`]: crate::objects::object_attachments::Attached
macro_rules! attached_feature {
    (sprite values $kind:ty, moves: |$at:ident| $moves:expr, inputs: |$item:ident| $inputs:expr) => {
        $crate::models::model_features::attached_feature!(
            @impl true, true, $kind, moves: |$at| $moves, inputs: |$item| $inputs
        );
    };
    (values $kind:ty, moves: |$at:ident| $moves:expr, inputs: |$item:ident| $inputs:expr) => {
        $crate::models::model_features::attached_feature!(
            @impl false, true, $kind, moves: |$at| $moves, inputs: |$item| $inputs
        );
    };
    (sprite $kind:ty, moves: |$at:ident| $moves:expr, inputs: |$item:ident| $inputs:expr) => {
        $crate::models::model_features::attached_feature!(
            @impl true, false, $kind, moves: |$at| $moves, inputs: |$item| $inputs
        );
    };
    ($kind:ty, moves: |$at:ident| $moves:expr, inputs: |$item:ident| $inputs:expr) => {
        $crate::models::model_features::attached_feature!(
            @impl false, false, $kind, moves: |$at| $moves, inputs: |$item| $inputs
        );
    };
    (
        @impl $sprite:literal, $values:literal, $kind:ty,
        moves: |$at:ident| $moves:expr, inputs: |$item:ident| $inputs:expr
    ) => {
        impl $crate::models::model_features::Feature for $kind {
            const SPRITE: bool = $sprite;
            const NEEDS_VALUES: bool = $values;

            fn names_a_function(&self) -> bool {
                let $item = self;
                let names: Vec<&str> = $inputs;
                names.iter().any(|name| !name.is_empty())
            }

            fn only_under(&self) -> Option<&(String, String)> {
                $crate::objects::object_attachments::Attached::only_under(self)
            }

            fn moves(&self) -> bool {
                let $at = self;
                $moves
            }

            fn inputs(&self, object: u8) -> Vec<&str> {
                let $item = self;
                if $item.object == object {
                    $inputs
                } else {
                    Vec::new()
                }
            }
        }
    };
}

pub(crate) use attached_feature;

attached_feature!(
    sprite crate::effects::particles::ParticleSystem,
    moves: |_at| true,
    inputs: |at| at.scale_names().into_iter().collect()
);
attached_feature!(
    sprite crate::effects::cheap_particles_reach::CheapEmitterAt,
    moves: |_at| true,
    inputs: |at| at.scale_names().into_iter().collect()
);

impl Feature for crate::objects::antennas::Antenna {
    const SPRITE: bool = true;

    fn only_under(&self) -> Option<&(String, String)> {
        crate::objects::object_attachments::Attached::only_under(self)
    }

    /// A spring antenna swings tick by tick on the frame's clock: without
    /// repaints it would freeze mid-swing once nothing else moves.
    fn moves(&self) -> bool {
        self.has_spring()
    }
}

impl Feature for crate::objects::cloth::ClothAt {
    fn moves(&self) -> bool {
        true
    }
}

