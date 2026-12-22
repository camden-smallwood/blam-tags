//! Halo CE, Halo 2 and our own WGSL: a View row that is the header alone and
//! no Object row.
//!
//! The two games' shaders read numbered registers (`c0`..), one bank for
//! everything, and the same number means different things from pass to pass. So
//! no name of theirs stands in a table: a pass says which of its registers its
//! shader and the clock give (`Material`) and which the draw does (`Draw`).

engine_constants! {
    TABLE = Dx9 {}
}

engine_constants! {
    PLAIN = Plain {}
}
