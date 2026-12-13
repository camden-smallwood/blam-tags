//! A dx9 pass's framebuffer blend: its equation and factors.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstColor,
    OneMinusDstColor,
    DstAlpha,
    OneMinusDstAlpha,
    SrcAlphaSaturate,
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9BlendEquation {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dx9Blend {
    pub equation: Dx9BlendEquation,
    pub source: Dx9BlendFactor,
    pub destination: Dx9BlendFactor,
    /// ARGB as stored, for the `constant` factors.
    pub constant: [u8; 4],
}
