//! The game side of the sound engine: sound sources, classes, looping sounds
//! and the requests handed to the playback session (Ares `sound/`).
//!
//! See `docs/unified-sound-engine.md` in Baboon for the design. In short:
//! this crate decides *why*, *where*, *what next* and *under which game
//! rules* a sound plays ([`sound_world::SoundWorld`]); `blam-audio` plays
//! what it is told and reports back ([`sound_commands`]).
//!
//! | Module | Ares | What |
//! |---|---|---|
//! | [`sound_rules`] | – | what differs between the games and is a number, a switch or a list |
//! | [`sound_ids`] | – | owner, role, request, media identities with generations |
//! | [`sound_media`] | `sound_cache_file_definitions` | where a recording's bytes live |
//! | [`sound_commands`] | – | ops to the session, feedback from it |
//! | [`sound_definitions`] (+ `_halo1`, `_halo2`) | `sound_definitions` | a `sound` tag as the engine uses it |
//! | [`sound_classes`] | `sound_classes` | per-class defaults and limits; all else the globals say about sound |
//! | [`sound_banks`] | – | Halo 4 / H2AMP: the Wwise banks a scene has to have |
//! | [`sound_permutations`] | `sound_definitions.cpp` (selection) | permutation choice |
//! | [`sound_pitch_ranges`] | `sound_definitions.cpp`, `sound_manager_internals.inl` | pitch ranges: the pick by pitch, overlaps, a loop's pitch limits |
//! | [`looping_sound_definitions`] | `looping_sound_manager.h` | a `sound_looping` tag |
//! | [`looping_sound_manager`] | `looping_sound_manager` | the classic loop controller and choice queues |
//! | [`game_sound_spatialization`] | `game_sound_spatialization` | distance, cone, Doppler, direction |
//! | [`game_sound`] | `game_sound` | impulses from objects, animations, effects, devices |
//! | [`object_sounds`] | – | what an object's own tag says about its sound |
//! | [`structure_sound`] | – | what a level's BSPs, scenario and rooms say about sound |
//! | [`sound_environment_definitions`] | `sound_environment_definitions` | rooms and background sound by listener location |
//! | [`sound_scene`] | – | preparing a scene's plan from a level or an object |
//! | [`sound_world`] | `sound_manager` (game side) | the world: owners, controllers, reconciliation |
//! | [`sound_acoustics_definitions`], [`sound_scenery`] | same | the scenario's acoustic volumes and sound scenery |
//! | [`sound_wwise_emitters`] | – | Halo 4 / H2AMP: each looping attachment's own Wwise game object |
//! | [`sound_object_rtpcs`] | – | Halo 4 / H2AMP objects' `Sound RTPCs`: object functions to Wwise game parameters |
//! | [`sound_object_sweeteners`] | – | Halo 4 / H2AMP objects' `Sound Sweeteners`: a one-shot when an object function crosses its switch point |
//! | [`sound_combiners`] | `sound_combiner_definition` | Halo 4 / H2AMP `sound_combiner` tags: the object impulse posts the last non-`NONE` entry |
//! | [`sound_obstruction`] | `game_sound_transmission` | structure ray obstruction, portal exclusion, door occlusion |
//! | [`sound_admission`] | `sound_manager` (admission) | per-title class limits, priority and channel pools |
//! | [`sound_range_halo2`] | `game_sound` / `sound_manager` (Halo 2) | the record walk's connected-to-map gate, one-shots' inaudible fade |
//! | [`sound_audibility`] | `game_audibility` (Sapien generator) | a zone set's rooms, room distances and door masks, generated in memory |
//! | [`sound_loops_halo3`] | `looping_sound_manager`, `game_sound` (Halo 3 / ODST) | loop track creation gate, unrefreshed-loop deletion, per-definition cull |

pub mod game_sound;
pub mod game_sound_spatialization;
pub mod looping_sound_definitions;
pub mod looping_sound_manager;
pub mod object_sounds;
pub mod sound_acoustics_definitions;
pub mod sound_admission;
pub mod sound_audibility;
pub mod sound_banks;
pub mod sound_classes;
pub mod sound_combiners;
pub mod sound_commands;
pub mod sound_definitions;
pub mod sound_definitions_halo1;
pub mod sound_definitions_halo2;
pub mod sound_environment_definitions;
pub mod sound_environment_state;
pub mod sound_ids;
pub mod sound_loops_halo3;
pub mod sound_media;
pub mod sound_object_rtpcs;
pub mod sound_object_sweeteners;
pub mod sound_obstruction;
pub mod sound_permutations;
pub mod sound_pitch_ranges;
pub mod sound_range_halo2;
pub mod sound_rules;
pub mod sound_scene;
pub mod sound_scenery;
pub mod sound_world;
pub mod sound_wwise_emitters;
pub mod structure_sound;
#[cfg(test)]
mod sound_kit_tests;
#[cfg(test)]
mod sound_eviction_tests;
