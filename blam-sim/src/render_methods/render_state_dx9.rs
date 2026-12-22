//! A dx9 pass's render state as its shader describes it: the depth test,
//! write and bias, the faces it culls and its texture stages' address modes,
//! as Halo CE's shaders and Halo 2's template passes set them (D3D9's
//! `D3DRS_ZFUNC`, `D3DRS_ZWRITEENABLE`, `D3DRS_DEPTHBIAS`,
//! `D3DRS_SLOPESCALEDEPTHBIAS`, `D3DRS_CULLMODE` and
//! `D3DSAMP_ADDRESSU/V/W`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9Compare {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

/// Which faces a pass draws.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Dx9Cull {
    /// As the view's own backface setting has it.
    #[default]
    Frame,
    Back,
    Front,
    /// Both sides, whatever the view's backface setting says.
    None,
}

/// The default tests nothing and writes nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dx9Depth {
    /// `None` turns the depth test off.
    pub compare: Option<Dx9Compare>,
    pub write: bool,
}

/// What a pass adds to the depth it draws at (`D3DRS_DEPTHBIAS` and
/// `D3DRS_SLOPESCALEDEPTHBIAS`): below 0 is nearer the eye.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dx9DepthBias {
    pub offset: f32,
    pub slope_scale: f32,
}

impl std::ops::Add for Dx9DepthBias {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            offset: self.offset + other.offset,
            slope_scale: self.slope_scale + other.slope_scale,
        }
    }
}

/// A pass texture stage's address mode (`shader_texture_state_address_state`'s
/// options `wrap`, `mirror`, `clamp`, `clamp to edge`; `border` is not
/// read: the stage keeps its bitmap's own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9Address {
    Wrap,
    Mirror,
    Clamp,
}

impl Dx9Address {
    /// The option named `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "wrap" => Some(Self::Wrap),
            "mirror" => Some(Self::Mirror),
            "clamp" | "clamp to edge" => Some(Self::Clamp),
            _ => None,
        }
    }
}

