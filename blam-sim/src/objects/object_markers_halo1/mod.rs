//! An object's markers as Halo CE's `object_get_marker_by_name` finds them:
//! only those of the permutations its regions show, the lowest region, then
//! permutation, then node first, and its origin when a name finds none.

use crate::objects::object_markers::MarkerFrame;
use crate::models::render_model_markers::marker_active;
use crate::models::render_model_markers::ModelRegionSelection;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::models::render_model_markers::RenderModelPreviewRegion;
use std::collections::HashMap;

/// One marker where it sits in the preview.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeMarker {
    pub node: usize,
    pub position: [f32; 3],
    /// Forward, left and up.
    pub axes: [[f32; 3]; 3],
    /// The marker's own scale, which a lens flare set to `scale by marker`
    /// takes its reflections' radii by.
    pub scale: f32,
}

impl CeMarker {
    /// The object's own frame: `object_get_marker_by_name`'s answer for no
    /// name, and what it leaves in the first slot when a name finds none.
    pub const ORIGIN: Self = Self {
        node: 0,
        position: [0.0; 3],
        axes: MarkerFrame::ORIGIN.axes,
        scale: 1.0,
    };

    pub fn forward(&self) -> [f32; 3] {
        self.axes[0]
    }

    pub fn of(marker: &RenderModelPreviewMarker) -> Self {
        Self {
            node: marker.node_index.max(0) as usize,
            position: marker.position,
            axes: marker.axes,
            scale: marker.scale,
        }
    }
}

impl Default for CeMarker {
    fn default() -> Self {
        Self::ORIGIN
    }
}

impl From<MarkerFrame> for CeMarker {
    fn from(frame: MarkerFrame) -> Self {
        Self {
            node: frame.node.max(0) as usize,
            position: frame.position,
            axes: frame.axes,
            scale: 1.0,
        }
    }
}

/// What `object_get_marker_by_name` answers: how many it found, and its
/// slots, of which the first holds the object's origin when it found none.
#[derive(Debug, Clone, PartialEq)]
pub struct CeFound {
    pub count: usize,
    pub slots: Vec<CeMarker>,
}

impl CeFound {
    /// Those it found, at most as many as were asked for.
    pub fn found(&self) -> &[CeMarker] {
        &self.slots[..self.count]
    }

    /// The first slot, read whatever the count, as lights, antennas, flags
    /// and light volumes read it: the origin when none was found.
    pub fn first(&self) -> CeMarker {
        self.slots[0]
    }
}

/// An object's markers under the permutations it shows, and its origin.
#[derive(Debug, Clone, PartialEq)]
pub struct CeObjectMarkers {
    /// By name, lowercase, each in `model_get_marker_by_name`'s order.
    pub named: Vec<(String, Vec<CeMarker>)>,
    pub origin: CeMarker,
}

impl Default for CeObjectMarkers {
    fn default() -> Self {
        Self::none(CeMarker::ORIGIN)
    }
}

impl CeObjectMarkers {
    /// An object with no model: every name finds nothing, and its origin is
    /// `origin`.
    pub fn none(origin: CeMarker) -> Self {
        Self {
            named: Vec::new(),
            origin,
        }
    }

    /// An object's `markers` where the preview holds them, in the order of
    /// `regions` and their permutations, those of a permutation `picks`
    /// doesn't show left out, and its `origin`. The tool's postprocess sorts
    /// each marker's instances by region, permutation, then node
    /// (`model_get_marker_by_name` walks them in that order); a marker of no
    /// region always counts.
    pub fn of_markers(
        markers: &[RenderModelPreviewMarker],
        regions: &[RenderModelPreviewRegion],
        picks: &HashMap<String, ModelRegionSelection>,
        origin: CeMarker,
    ) -> Self {
        Self::of_shown(markers, regions, |only| marker_active(only, picks), origin)
    }

    /// [`Self::of_markers`] with every permutation's markers counted, as
    /// `model_get_marker_by_name` finds them when it is given no regions
    /// (tag_test 0x7DB890): how `render_sky` asks for its model's.
    pub fn of_every_permutation(
        markers: &[RenderModelPreviewMarker],
        regions: &[RenderModelPreviewRegion],
        origin: CeMarker,
    ) -> Self {
        Self::of_shown(markers, regions, |_| true, origin)
    }

    fn of_shown(
        markers: &[RenderModelPreviewMarker],
        regions: &[RenderModelPreviewRegion],
        shows: impl Fn(&(String, String)) -> bool,
        origin: CeMarker,
    ) -> Self {
        let rank =|only: &Option<(String, String)>| {
            only.as_ref().map_or((0, 0), |(region, permutation)| {
                let at = regions.iter().position(|each| each.name == *region);
                let within = at.and_then(|at| {
                    regions[at]
                        .permutations
                        .iter()
                        .position(|each| each == permutation)
                });
                (at.unwrap_or(usize::MAX), within.unwrap_or(usize::MAX))
            })
        };
        let mut shown: Vec<_> = markers
            .iter()
            .filter(|marker| marker.only_under.as_ref().is_none_or(&shows))
            .map(|marker| {
                let (region, permutation) = rank(&marker.only_under);
                (
                    marker.name.to_lowercase(),
                    (region, permutation, marker.node_index),
                    CeMarker::of(marker),
                )
            })
            .collect();
        // Stable, so instances alike in all three keep the tag's order.
        shown.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut named: Vec<(String, Vec<CeMarker>)> = Vec::new();
        for (name, _, at) in shown {
            match named.last_mut() {
                Some((last, list)) if *last == name => list.push(at),
                _ => named.push((name, vec![at])),
            }
        }
        Self { named, origin }
    }

    /// `object_get_marker_by_name` asked for at most `most`: no name is the
    /// origin, found once; a name it finds none of is nothing found, with
    /// the origin in the first slot.
    pub fn get(&self, name: &str, most: usize) -> CeFound {
        if name.is_empty() {
            return CeFound {
                count: 1,
                slots: vec![self.origin],
            };
        }
        let name = name.to_lowercase();
        let found: Vec<CeMarker> = self
            .named
            .iter()
            .find(|(each, _)| *each == name)
            .map(|(_, list)| list.iter().take(most.max(1)).copied().collect())
            .unwrap_or_default();
        if found.is_empty() {
            CeFound {
                count: 0,
                slots: vec![self.origin],
            }
        } else {
            CeFound {
                count: found.len(),
                slots: found,
            }
        }
    }
}

/// Which permutation each region a pick could move a marker in shows, as a
/// load resolved the object's markers with: those under which any marker
/// sits, even with one permutation, as unticking a region hides its markers
/// too. `None` for a region not shown.
pub type CeMarkerPicks = Vec<(String, Option<String>)>;

/// The picks `markers` depend on, as `picks` has them.
pub fn marker_picks(
    markers: &[RenderModelPreviewMarker],
    regions: &[RenderModelPreviewRegion],
    picks: &HashMap<String, ModelRegionSelection>,
) -> CeMarkerPicks {
    regions
        .iter()
        .filter(|region| {
            markers.iter().any(|marker| {
                marker
                    .only_under
                    .as_ref()
                    .is_some_and(|(at, _)| *at == region.name)
            })
        })
        .map(|region| (region.name.clone(), picked(&region.name, picks)))
        .collect()
}

pub fn picked(region: &str, picks: &HashMap<String, ModelRegionSelection>) -> Option<String> {
    picks
        .get(region)
        .filter(|selection| selection.enabled)
        .map(|selection| selection.permutation.clone())
}

/// Whether `picks` still shows what `loaded` resolved markers with.
pub fn picks_match(
    loaded: &CeMarkerPicks,
    picks: &HashMap<String, ModelRegionSelection>,
) -> bool {
    loaded
        .iter()
        .all(|(region, permutation)| picked(region, picks) == *permutation)
}

#[cfg(test)]
mod own_tests;
