//! View values for the receiver window of a reflection.

use std::sync::Arc;

use crate::render::render_game_frame::{FrameContext, ViewContext};
use crate::render::render_layer_filter::FeatureList;
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState, MirrorView};
use crate::render::views::render_view_frame::{GameView, ViewInput};

pub(super) fn reflected_view(
    frame: &FrameContext<'_>,
    input: &ViewInput,
    mirror: &MirrorView,
    sky: Option<u16>,
    features: &FeatureList<Halo1Game>,
) -> GameView {
    let cx = ViewContext {
        grain_frame: 0,
        world: frame.world,
        sim: frame.sim,
        input,
        time: f64::from(frame.time),
        dt: 0.0,
        visible: Some(&mirror.visible),
        exposure: frame.exposure,
    };
    let mut out = Halo1View {
        objects: mirror.objects.clone(),
        surfaces: Some(Arc::clone(&mirror.surfaces)),
        sky,
        fog: mirror.fog,
        ..Halo1View::default()
    };
    let mut state = Halo1ViewState { reflected_visibility: mirror.lighting_visibility.clone(), ..Halo1ViewState::default() };
    features.view(&cx, &mut state, &mut out);
    // The reflected window tests its own receivers, but uses the primary
    // camera's fog distances and colors (0x504F1D).
    out.fog = mirror.fog;
    GameView::Halo1(Box::new(out))
}
