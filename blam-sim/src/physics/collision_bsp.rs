//! A collision BSP and its point and vector tests over its three layouts
//! (Ares `physics/collision_bsp.cpp`). Planes, leaves, surfaces, edges and
//! vertices come through generated types; packed nodes through
//! `blam_tags::collision_codec`. Owned by package E-C.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::{RealPlane3d, RealPoint3d, RealVector3d};

use crate::physics::bsp2d::{Bsp2dNode, Bsp2dRef};
use crate::physics::bsp3d::KdSupernode;

/// A 3D BSP's nodes in the encoding the tag stores.
#[derive(Debug, Clone)]
pub enum Bsp3dNodes {
    /// Plane, back, front.
    Classic(Vec<[i32; 3]>),
    /// Plane s16, back and front s24, bit 23 = leaf.
    Small(Vec<i64>),
    /// Plane, back, front; negative = leaf.
    Large(Vec<[i32; 3]>),
}

/// A collision BSP, owned.
#[derive(Debug, Clone)]
pub struct CollisionBspModel {
    pub planes: Vec<RealPlane3d>,
    pub nodes: Bsp3dNodes,
    pub supernodes: Option<Vec<KdSupernode>>,
    pub leaves: Vec<CollisionLeaf>,
    pub bsp2d_refs: Vec<Bsp2dRef>,
    pub bsp2d_nodes: Vec<Bsp2dNode>,
    pub surfaces: Vec<CollisionSurface>,
    pub edges: Vec<CollisionEdge>,
    pub vertices: Vec<RealPoint3d>,
}

/// Fields: E-C.
#[derive(Debug, Clone, Default)]
pub struct CollisionLeaf {}

/// Fields: E-C.
#[derive(Debug, Clone, Default)]
pub struct CollisionSurface {}

/// Fields: E-C.
#[derive(Debug, Clone, Default)]
pub struct CollisionEdge {}

/// What a vector test hits and skips. Fields: E-C.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CollisionTestFlags {}

/// Where a vector hit a BSP.
#[derive(Debug, Clone, Copy)]
pub struct BspHit {
    pub t: f32,
    pub point: RealPoint3d,
    pub plane: u32,
    pub surface: u32,
    pub leaf: u32,
}

/// Why a collision BSP couldn't be read. Variants beyond these: E-C.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollisionError {
    /// A block or field the reader needs is missing.
    Missing(String),
}

impl CollisionBspModel {
    /// A structure BSP's collision: Halo CE and Halo 2 inline; Halo 3 onward
    /// the resource interface's `collision bsp[0]`, else `large collision
    /// bsp[0]`.
    pub fn from_structure_bsp(root: TagStruct<'_>, game: GameId) -> Result<Self, CollisionError> {
        let _ = (root, game);
        todo!("E-C")
    }

    /// An instance definition's collision.
    pub fn from_instance_definition(def: TagStruct<'_>, game: GameId) -> Result<Self, CollisionError> {
        let _ = (def, game);
        todo!("E-C")
    }

    /// The leaf holding `p`, or `None` outside the BSP.
    pub fn bsp3d_test_point(&self, p: RealPoint3d) -> Option<u32> {
        let _ = p;
        todo!("E-C")
    }

    /// The first hit along `v` from `p`, within `max_t` of it.
    pub fn test_vector(&self, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Option<BspHit> {
        let _ = (p, v, max_t, f);
        todo!("E-C")
    }
}
