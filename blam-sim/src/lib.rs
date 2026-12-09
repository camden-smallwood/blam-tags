//! Deterministic simulation of Halo objects for every MCC game: Halo CE, Halo 2,
//! Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary.
//!
//! The crate starts as a single-object simulator for Baboon's model preview and
//! grows into a world that holds many objects. It reads tags only through the
//! generated definitions (`blam-tags-definitions`) and never writes a tag.
//!
//! # Organization
//!
//! Modules follow the games' own source organization as Ares (the matching
//! decompilation of MCC Halo 3) recreates it, with the C++ type prefixes
//! (`s_`, `c_`, `e_`, `k_`…) dropped:
//!
//! - [`game`]: the tick, game time, players and player control.
//! - [`objects`]: object type definitions and their part chains, the object
//!   datum, functions, attachments and widgets.
//! - [`units`]: unit control, unit animation, bipeds, vehicles, giants.
//! - [`motor`]: the mover, motor programs, tasks and actions (Halo 3 onward).
//! - [`items`]: items, weapons, projectiles, equipment.
//! - [`devices`]: devices, machines, controls, terminals.
//! - [`physics`]: character physics, vehicle physics and collision queries, over
//!   a backend chosen later.
//! - [`animations`]: the animation manager, graph lookup and mixing.
//! - [`effects`]: effects and their particle, contrail, beam and light volume
//!   states.
//! - [`sound`]: the game side of the sound engine, which hands voices to a mixer.
//! - [`camera`]: the director and its cameras.
//! - [`tag_files`]: tags read and decoded on demand, kept for the world.
//!
//! Where games behave alike, one implementation serves them; where game code
//! differs, the difference lives beside it, named by game, and cites the
//! function it was read from.
//!
//! # Rules
//!
//! - Game code is the source of truth. Each rule cites the function it ports.
//! - No UI, rendering or audio output here: callers drive the simulation with
//!   per-tick input and read a view of its state.
//! - Deterministic: a fixed tick, seeded random numbers, no wall clock.

pub mod animations;
pub mod camera;
pub mod devices;
pub mod effects;
pub mod game;
pub mod items;
pub mod motor;
pub mod objects;
pub mod physics;
pub mod sound;
pub mod tag_files;
pub mod units;
