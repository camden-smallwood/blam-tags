//! One thing that hangs on an object. A light, a flare, an effect, a sheet of
//! cloth: each is a finished definition at a [`MarkerAt`], with the functions
//! that scale it, the same in a level and in a preview of one object. What an
//! object carries is gathered in [`carried`](crate::objects::carried).

pub use crate::objects::carried::{CarriedSound, CarriedThings, carried};

use crate::effects::effects::started::RunId;
use crate::objects::object_definitions::AttachmentPolicy;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_markers::MarkerAt;
use std::sync::Arc;

/// Something hanging on an object: a finished definition and where it is.
#[derive(Debug)]
pub struct Carried<D> {
    pub definition: Arc<D>,
    pub at: MarkerAt,
    pub scales: Scales,
    /// The object's change color that tints it.
    pub change_color: Option<u8>,
    pub source: CarriedSource,
    pub policy: AttachmentPolicy,
}

// Written out: derived, it would ask a definition to be `Clone`, though only
// its `Arc` is copied.
impl<D> Clone for Carried<D> {
    fn clone(&self) -> Self {
        Self {
            definition: Arc::clone(&self.definition),
            at: self.at,
            scales: self.scales,
            change_color: self.change_color,
            source: self.source,
            policy: self.policy,
        }
    }
}

/// The object functions an attachment is scaled by: its `primary scale` and
/// its `secondary scale`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scales {
    pub primary: FunctionName,
    pub secondary: FunctionName,
}

/// What made a thing. Things of one object with one source belong together:
/// the lines of one contrail, the lights of one attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CarriedSource {
    /// Element of the object's `attachments`.
    Attachment { index: u16 },
    /// A part of a running effect.
    Effect(RunId),
    /// A widget: its place among the object's things of the same kind.
    Widget { index: u16 },
    /// A particle of a system, which carries a trail of its own.
    Particle { system: u32 },
}
