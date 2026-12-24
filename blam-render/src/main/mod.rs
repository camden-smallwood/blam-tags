//! Ares `main/`: what happens around the frames. A load, from the tags to a
//! world that can be drawn (`preview_load`), what a change of tags does to it
//! while it is on show (`preview_refresh`), the threads, the cancel and the
//! GPU requests of both (`load_pool`); and pictures read back, in tiles where
//! they are large (`screenshot`).

pub mod load_pool;
pub mod preview_load;
pub mod preview_refresh;
pub mod screenshot;
#[cfg(test)]
mod screenshot_kit_tests;
