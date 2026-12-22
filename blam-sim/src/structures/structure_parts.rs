//! What collision, sound, visibility, sky and decorators keep of a structure
//! BSP: read by their own readers while the one [`StructureBspModel`] is made,
//! so nobody opens the tag again.
//!
//! [`StructureBspModel`]: crate::structures::structures::StructureBspModel

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::game::game_rules::GameRules;
use crate::physics::collisions::BspCollision;
use crate::sound::structure_sound::StructureSound;
use crate::structures::structure_cluster_palettes::StructurePalettes;
use crate::structures::structure_detail_objects_halo1::StructureDecorators;
use crate::structures::structures::StructureClusterInfo;
use crate::tag_files::LoadReport;
use crate::visibility::structure_visibility::StructureVisibility;

/// Given to every part's reader while the raw tag is open and read whole. A
/// reader is `fn read(root: &TagStruct<'_>, cx: &StructurePartContext<'_>) ->
/// Self` and asks for no other tag.
pub struct StructurePartContext<'a> {
    pub game: GameId,
    pub rules: &'static GameRules,
    pub clusters: &'a [StructureClusterInfo],
    /// For what a reader leaves out. It is kept with the form and given to
    /// every job that gets the form.
    pub notes: &'a LoadReport,
}

/// The parts, each behind its own `Arc`: whoever takes one over from the
/// level before compares `Arc::ptr_eq`. `Default` is a game without it.
#[derive(Clone, Debug, Default)]
pub struct StructureParts {
    pub collision: Arc<BspCollision>,
    /// Palettes, acoustics, `sound PAS data`, audibility, door PAS, kd
    /// membership, registration, portal flags.
    pub sound: Arc<StructureSound>,
    /// Portals, stored PVS, seams, group trees.
    pub visibility: Arc<StructureVisibility>,
    /// Sky, fog, weather, camera effects, Halo CE's environment.
    pub palettes: Arc<StructurePalettes>,
    /// Halo CE's detail objects.
    pub decorators: Arc<StructureDecorators>,
}

impl StructureParts {
    /// Every part of the BSP tag at `root`.
    pub(super) fn read(root: &TagStruct<'_>, cx: &StructurePartContext<'_>) -> Self {
        Self {
            collision: Arc::new(BspCollision::read(root, cx)),
            sound: Arc::new(StructureSound::read(root, cx)),
            visibility: Arc::new(StructureVisibility::read(root, cx)),
            palettes: Arc::new(StructurePalettes::read(root, cx)),
            decorators: Arc::new(StructureDecorators::read(root, cx)),
        }
    }
}
