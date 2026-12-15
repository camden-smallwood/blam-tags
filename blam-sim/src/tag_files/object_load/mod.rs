//! One object or model tag loaded into what the simulation and a renderer
//! read of it: what every feature reader is handed ([`load_cx`]) and the
//! guards that keep a crashing reader from costing the rest
//! ([`load_guard`]).

pub mod load_cx;
pub mod load_guard;
