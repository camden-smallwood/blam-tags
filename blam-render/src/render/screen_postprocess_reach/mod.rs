//! Reach's screen post-processing (Ares `render/screen_postprocess`, Reach): the area screen effects' composite with
//! its noise, the object view's composite shaders, the camo bloom source and the frame-end blur. Reach + Halo 4 share
//! the bloom: this is `_reach` (the earlier game).

mod bloom;
pub use bloom::*;
mod level;
pub use level::*;
mod object;
pub use object::*;
mod object_post;
pub use object_post::*;
mod object_shaders;
pub use object_shaders::*;
