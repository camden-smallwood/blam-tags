//! What Halo 4 and Halo 2 Anniversary do of their own with the area screen
//! effects ([`screen_effect`](crate::effects::screen_effect)): which elements
//! count at all, whom they show to, and their color grading lookup.
//!
//! # What MCC does (`halo4_tag_test`, "M")
//!
//! - **Creation.** `event_generate_part` (M 0x14037A7B0, case `sefc`) makes
//!   an `s_screen_effect_datum` (`screen_effect_new`, M 0x1403BDA10) at the
//!   part's place, on the effect's object where it has one (types 1 and 2)
//!   and on none at a `structure_meta` flag (type 0). It makes none while the
//!   event datum is running already (its flag bit 2) unless the part says
//!   `create even when event loops back to self` (part flag 8).
//! - **Definitions.** The element postprocess (M 0x1403BC540) holds
//!   `maximum distance` ≥ 1e-4 and `delay`, `lifetime` ≥ 0, and sets the
//!   hidden flag `render thread` when any camera setting is on (`renders`);
//!   the block's (M 0x1403BC7B0) gives `play sequentially` effects each the
//!   last one's end as its delay.
//! - **Sample.** `screen_effect_sample` (M 0x1403BDC50, from
//!   `c_player_view::render` M 0x1408B63C0) starts from nothing, accumulates
//!   the scenario's `global screen effect` (scenario +1832; M 0x1403BD6B0:
//!   every `render thread` definition at strength 1, no falloff, no flag
//!   test), then every live datum: each `render thread` definition that
//!   `is_visible` (M 0x1403BD4B0) at the datum's age, at the strength
//!   `evaluate_falloff` (M 0x1403BD2D0) gives from the datum's distance and
//!   angle to the camera, accumulated (M 0x1403BCC70) when above 0. A
//!   `draw precisely one` definition (flag 7) is taken once per frame.
//!   A valid color-grading lookup replaces the current one only at a
//!   strictly greater clamped strength, so ties keep the earlier definition.
//! - **Use.** `setup_camera_fx_parameters(boost − deboost)`
//!   (M 0x1408BA170) hands the stops to `c_camera_fx_values::update`
//!   (M 0x140875C40), which stores them as its +516: the render exposure is
//!   `2^(S + boost)` and the self-illumination's stops are taken at
//!   `S + boost` too (`get_illum_render_scale` M 0x1408B61E0, the +0x258
//!   update writes), so the boost acts as stops added to the view's.
//!
//! The update thread's `fov` and `screen shake` (M 0x1403BE440), the
//! weather's two rain screen effects and the director's ten have other
//! producers. The `draw precisely one` key is the tag and its element
//! (MCC adds the element's index to the tag's).

use blam_tags::game::GameId;
use blam_tags::{TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::screen_effect::{ScreenEffectElement, owned};
use crate::tag_files::runtime_tag::BuildContext;

const GRADING_FIELD: &str = "color grading look-up-texture";

/// Whether `game`'s tags and rules are these.
pub(super) fn is_its(game: Option<GameId>) -> bool {
    match game {
        Some(GameId::Halo4 | GameId::Halo2Amp) => true,
        Some(GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => false,
    }
}

/// The element postprocess's `render thread` test (M 0x1403BC540): any
/// camera setting the render thread's sample reads is on.
pub(super) fn renders(element: TagStruct<'_>) -> bool {
    let above = [
        "horizontal blur",
        "vertical blur",
        "vision mode",
        "contrast enhance",
        "desaturation",
        "exposure boost",
        "exposure deboost",
        "gamma enhance",
        "gamma reduce",
        "hue left",
        "hue right",
        "bright noise",
        "dark noise",
        "saturation",
        "tron",
        "color replace strength",
        "hud fade",
    ];
    above.iter().any(|name| element.real(name) > 0.0)
        || element.real("motion suck") != 0.0
        || element.real("bloom buffer motion suck") != 0.0
        || element.rgb("color filter").iter().any(|channel| *channel < 1.0)
        || element.rgb("color floor").iter().any(|channel| *channel > 0.0)
        || element.reference(GRADING_FIELD).is_some()
        || element.reference("shader effect").is_some()
}

/// The element's color grading lookup, if it names a bitmap that is there: one
/// that is not valid cannot win.
pub(super) fn read_grading(cx: &BuildContext<'_>, element: TagStruct<'_>) -> Option<TagReference> {
    let lookup = element.reference(GRADING_FIELD).filter(|at| names_a_bitmap(*at))?;
    cx.exists(lookup).then(|| owned(lookup))
}

fn names_a_bitmap(at: TagReferenceAt<'_>) -> bool {
    at.group == u32::from_be_bytes(*b"bitm") && !at.name.trim().is_empty()
}

/// `is_visible` (M 0x1403BD4B0) of an element that names a person, for a viewer
/// who is nobody's unit: on no object (a flag's) it shows only if it is
/// `unattached`; on an object that is not the viewer's, `only affects attached
/// object` shows only `unattached`, else `third person` shows
/// (`sub_1408A8FA0`: the object is not the viewer's).
pub(super) fn sees(element: &ScreenEffectElement, on_object: bool) -> bool {
    if on_object && !element.only_attached_object { element.third_person } else { element.unattached }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lookup_is_a_bitmap_with_a_name() {
        let named = |group: &[u8; 4], name| names_a_bitmap(TagReferenceAt { group: u32::from_be_bytes(*group), name });
        assert!(named(b"bitm", r"levels\test\lookup"));
        assert!(!named(b"bitm", " ") && !named(b"sefc", r"levels\test\lookup"));
    }
}
