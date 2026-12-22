//! Deterministic simulation of Halo objects for every MCC game: Halo CE, Halo 2,
//! Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary.
//!
//! It holds objects and the worlds they are in, for Baboon's model and scenario
//! previews. It also reads a level, GPU-free: the scenario and its zone sets,
//! structure and lightmap data, collision queries and the portal walk. It never
//! writes a tag.
//!
//! Every tag is read through [`tag_files::Tags`], one job's reader over an open
//! kit ([`tag_files::TagKit`]): as stored, or finished as the game finishes it
//! when it loads one. What this crate keeps of a tag is a runtime form
//! ([`tag_files::runtime_tag`]), made once and shared by all who ask for it,
//! until something it was made from changes.
//!
//! Tag *metadata* is read only through the generated definitions
//! (`blam-tags-definitions`), decoded per block where a tag is large
//! ([`tag_files::decode_block`]). *Bulk data* (raw vertices and indices, packed
//! BSP nodes, bitmap pixels) is read through blam-tags' own decoders
//! (`render_model`, `collision_codec`, `bitmap`): decoding a structure BSP's
//! vertex blocks into generated structs would allocate tens of millions of
//! them.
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
//! - [`interface`]: the player's HUD, read and laid out.
//! - [`items`]: items, weapons, projectiles, equipment.
//! - [`devices`]: devices, machines, controls, terminals.
//! - [`physics`]: character physics, vehicle physics and collision queries, over
//!   a backend chosen later; the level's BSP point and ray queries.
//! - [`animations`]: the animation manager, graph lookup and mixing.
//! - [`effects`]: effects and their particle, contrail, beam and light volume
//!   states.
//! - [`sound`]: the game side of the sound engine, which hands voices to a mixer.
//! - [`camera`]: the director and its cameras.
//! - [`scenario`]: the scenario, its resource and child merges, zone sets,
//!   skies, PVS and lightmap records, and the loaded level.
//! - [`structures`]: structure BSPs, seams and cluster partitions.
//! - [`geometry`]: level meshes and light probes.
//! - [`visibility`]: projections and volumes, the portal walk and door portals.
//! - [`render`]: the GPU-free render rules — views, object lighting, layers,
//!   fog, exposure, lens flares — that a renderer draws by.
//! - [`render_methods`]: shader and material tags resolved into descriptions.
//! - [`bitmaps`]: bitmaps as stored, for a renderer to upload.
//! - [`text`]: the compiled fonts interface text is written in.
//! - [`tag_files`]: the open kit, a job's reader, the games' load steps, and the
//!   table of runtime forms.
//!
//! Where games behave alike, one implementation serves them; where game code
//! differs, the difference lives beside it, named by game, and cites the
//! function it was read from. Halo 3 (Ares' game) is unsuffixed; the others
//! are `_halo1`, `_halo2`, `_odst`, `_reach`, `_halo4`, `_h2a`,
//! `_campaign_evolved`, and the families `_dx9` (CE, H2) and `_gen3`.
//!
//! # Rules
//!
//! - Game code is the source of truth. Each rule cites the function it ports.
//! - No UI, rendering or audio output here: callers drive the simulation with
//!   per-tick input and read a view of its state.
//! - Deterministic: a fixed tick, seeded random numbers, no wall clock.

pub mod ai;
pub mod animations;
pub mod bitmaps;
pub mod camera;
pub mod cubemaps;
pub mod decorators;
pub mod devices;
pub mod effects;
pub mod game;
pub mod geometry;
pub mod interface;
pub mod items;
pub mod math;
pub mod models;
pub mod motor;
pub mod objects;
pub mod physics;
pub mod render;
pub mod scenario;
pub mod sky_atm;
pub mod sound;
pub mod structures;
pub mod tag_files;
pub mod text;
pub mod units;
pub mod visibility;
pub mod render_methods;
