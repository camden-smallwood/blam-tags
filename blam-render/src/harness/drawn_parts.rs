//! Which effect parts the frames of a test hand to the card. Each place that
//! lists an effect for a view notes the part when it has passed every gate and
//! its draw is made.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;

use blam_sim::effects::effect_world::PartKey;

use crate::render::render_visibility::WalkLimit;

/// Whose keys: each world of effects counts its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum DrawnKind {
    Particles,
    /// Contrails and beams.
    Trail,
    Volume,
    Tracer,
    Liquid,
    Leaves,
    Flare,
    /// Halo CE's particles, particle systems and widgets.
    Sprite,
}

pub(crate) type DrawnParts = HashSet<(DrawnKind, PartKey)>;

thread_local! {
    static DRAWN: RefCell<Option<DrawnParts>> = const { RefCell::new(None) };
}

pub(crate) fn note(kind: DrawnKind, key: PartKey) {
    DRAWN.with_borrow_mut(|drawn| {
        if let Some(drawn) = drawn {
            drawn.insert((kind, key));
        }
    });
}

thread_local! {
    static LIMIT: Cell<WalkLimit> = const { Cell::new(WalkLimit { far: None, portals: false }) };
}

pub(crate) fn note_limit(limit: WalkLimit) {
    LIMIT.set(limit);
}

/// How far the last walk of this thread was let see.
pub(crate) fn last_limit() -> WalkLimit {
    LIMIT.get()
}

/// What `frame` makes, and the parts it drew. A frame is made on the thread
/// that asks for it.
pub(crate) fn drawn_by<T>(frame: impl FnOnce() -> T) -> (T, DrawnParts) {
    DRAWN.set(Some(HashSet::new()));
    let made = frame();
    (made, DRAWN.take().unwrap_or_default())
}
