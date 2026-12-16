//! A shader's per-frame animation, which the dx9 pass carries and evaluates at draw: maps, colours, meters, plasma, and their readers.

pub use crate::render_methods::render_method_options_halo1::color_channel;
pub use crate::render_methods::render_method_options_halo1::function_source;
use crate::render_methods::render_method_options_halo1::CeDetailMask;
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::PeriodicFunction;
use crate::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use crate::render::pass_animation_dx9::PassAnimation;
use blam_tags::TagStruct;

/// One axis of a `shader_texture_animation`. The tag's zeros mean a default.
#[derive(Debug, Clone, PartialEq)]
pub struct TextureWave {
    pub function: PeriodicFunction,
    pub period: f32,
    pub phase: f32,
    pub scale: f32,
}

impl TextureWave {
    pub fn read(root: TagStruct<'_>, axis: &str, default_scale: f32) -> Self {
        let name = |field: &str| format!("{axis}-animation {field}");
        Self {
            function: PeriodicFunction::read(root, &name("function")).unwrap_or_default(),
            period: Some(root.read_real(&name("period")).unwrap_or(0.0))
                .filter(|period| *period != 0.0)
                .unwrap_or(1.0),
            phase: root.read_real(&name("phase")).unwrap_or(0.0),
            scale: Some(root.read_real(&name("scale")).unwrap_or(0.0))
                .filter(|scale| *scale != 0.0)
                .unwrap_or(default_scale),
        }
    }

    /// With the object output a wave reads, or 1 with none.
    pub fn value(&self, source: Option<usize>, time: f32, outputs: &[f32; 4]) -> f32 {
        let input = source.map_or(1.0, |source| outputs[source]);
        periodic_evaluate(self.function, (self.phase + time) / self.period) * self.scale * input
    }

    pub fn moves(&self) -> bool {
        !self.function.is_constant()
    }
}

/// A map's transform as `shader_texture_animation_evaluate` works it out.
#[derive(Debug, Clone, PartialEq)]
pub struct CeMapAnimation {
    /// The first of its two texture rows.
    pub row: usize,
    /// The object output u, v and rotation read, if any.
    pub sources: [Option<usize>; 3],
    pub waves: [TextureWave; 3],
    pub center: [f32; 2],
    pub scale: [f32; 2],
    pub offset: [f32; 2],
    pub rotation: f32,
}

impl CeMapAnimation {
    /// Whether it moves with no object output doing the moving.
    pub fn moves(&self, outputs: &[f32; 4]) -> bool {
        (0..3).any(|axis| {
            self.waves[axis].moves()
                && self.sources[axis].is_none_or(|source| outputs[source] != 0.0)
        })
    }

    pub fn apply(
        &self,
        rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS],
        time: f32,
        outputs: &[f32; 4],
    ) {
        [rows[self.row], rows[self.row + 1]] = self.transform(time, outputs);
    }

    /// The two rows of its transform at `time`, wherever they go.
    pub fn transform(&self, time: f32, outputs: &[f32; 4]) -> [[f32; 4]; 2] {
        let [u, v, r] =
            std::array::from_fn(|axis| self.waves[axis].value(self.sources[axis], time, outputs));
        let (offset_u, offset_v) = (
            self.offset[0] - self.center[0] + u,
            self.offset[1] - self.center[1] + v,
        );
        let turn = r + self.rotation;
        let (sin, cos) = if turn == 0.0 || turn == 360.0 {
            (0.0, 1.0)
        } else {
            turn.to_radians().sin_cos()
        };
        [
            [
                cos * self.scale[0],
                -sin * self.scale[1],
                0.0,
                cos * offset_u - sin * offset_v + self.center[0],
            ],
            [
                sin * self.scale[0],
                cos * self.scale[1],
                0.0,
                cos * offset_v + sin * offset_u + self.center[1],
            ],
        ]
    }
}

/// A constant color a shader runs between two bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct CeColorAnimation {
    pub register: u32,
    pub function: PeriodicFunction,
    pub period: f32,
    pub lower: [f32; 4],
    pub upper: [f32; 4],
    /// Whether the alpha runs too, or belongs to something else.
    pub animates_alpha: bool,
    /// The change color channel it is tinted by.
    pub channel: Option<usize>,
    /// `A-out controls color0 animation`: the object's output for the wave.
    pub follows_output: bool,
}

impl CeColorAnimation {
    /// Whether it runs on the clock: one that follows `A out` ignores its
    /// function, and moves only as the output does (`reads_outputs`).
    pub fn moves(&self) -> bool {
        !self.follows_output
            && !self.function.is_constant()
            && self.lower != self.upper
    }

    pub fn apply(
        &self,
        value: &mut [f32; 4],
        time: f32,
        change_colors: &[[f32; 3]; 4],
        outputs: &[f32; 4],
    ) {
        let wave = if self.follows_output {
            outputs[0]
        } else {
            periodic_evaluate(self.function, time / self.period)
        };
        let at = |axis: usize| self.lower[axis] + (self.upper[axis] - self.lower[axis]) * wave;
        for axis in 0..3 {
            let tint = self
                .channel
                .map_or(1.0, |channel| change_colors[channel][axis]);
            value[axis] = at(axis) * tint;
        }
        if self.animates_alpha {
            value[3] = at(3);
        }
    }
}

/// What a Halo CE shader works out each frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CeModelAnimation {
    pub maps: Vec<CeMapAnimation>,
    pub colors: Vec<CeColorAnimation>,
    /// The constant that holds the way back along the view.
    pub eye_register: Option<u32>,
    /// The object output a `framebuffer fade source` reads.
    pub fade_source: Option<usize>,
    pub meter: Option<CeMeter>,
    pub plasma: Option<CePlasma>,
    /// Water's ripples: its reflection pass's scroll and ripple registers.
    pub water: Option<crate::render::render_water_halo1::CeWaterRipples>,
}

/// One of plasma's two noise lookups.
#[derive(Debug, Clone, PartialEq)]
pub struct CePlasmaNoise {
    pub period: f32,
    pub direction: [f32; 3],
    pub scale: f32,
}

/// What `rasterizer_plasma_energy_draw` works out from its sources.
#[derive(Debug, Clone, PartialEq)]
pub struct CePlasma {
    pub intensity_source: Option<usize>,
    pub intensity_exponent: f32,
    pub offset_source: Option<usize>,
    pub offset_exponent: f32,
    pub offset_amount: f32,
    pub perpendicular: [f32; 4],
    pub parallel: [f32; 4],
    pub primary: CePlasmaNoise,
    pub secondary: CePlasmaNoise,
}

impl CePlasma {
    pub fn intensity(&self, outputs: &[f32; 4]) -> f32 {
        self.intensity_source
            .map_or(1.0, |source| outputs[source].powf(self.intensity_exponent))
    }

    pub fn apply(&self, rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS], time: f32, outputs: &[f32; 4]) {
        const LEAST_OFFSET: f32 = 0.0005;
        let offset = self.offset_source.map_or(0.0, |source| {
            outputs[source].powf(self.offset_exponent) * self.offset_amount
        });
        let offset = if offset < LEAST_OFFSET { 0.0 } else { offset };
        for (first, noise) in [(0, &self.primary), (3, &self.secondary)] {
            let moved = time / noise.period;
            for axis in 0..3 {
                let mut row = [0.0; 4];
                row[axis] = noise.scale;
                row[3] = noise.direction[axis] * moved;
                rows[first + axis] = row;
            }
        }
        // The game keeps the push in a spare slot of this row, and its vertex
        // shader's dot with position then picks it up as well.
        rows[0][2] = offset;
        let intensity = self.intensity(outputs);
        let [red, green, blue, alpha] = self.perpendicular;
        let parallel = self.parallel;
        rows[6] = [
            red - parallel[0],
            green - parallel[1],
            blue - parallel[2],
            (alpha - parallel[3]) * intensity,
        ];
        rows[7] = [
            parallel[0],
            parallel[1],
            parallel[2],
            parallel[3] * intensity,
        ];
    }
}

/// What `shader_transparent_meter` works out from its sources.
#[derive(Debug, Clone, PartialEq)]
pub struct CeMeter {
    /// Brightness, flash, value and flash extension.
    pub sources: [Option<usize>; 4],
    pub flash: [f32; 3],
    pub maximum: [f32; 3],
    pub minimum: [f32; 3],
    pub background: [f32; 3],
    pub tint: [f32; 3],
    /// `tint mode-2`: meter and background transparency.
    pub transparency: Option<[f32; 2]>,
    pub negative: bool,
}

impl CeMeter {
    /// `c0` to `c5` of the kit's shader. With no source an input is 1.
    pub fn constants(&self, outputs: &[f32; 4]) -> [[f32; 4]; 6] {
        let input = |index: usize| self.sources[index].map_or(1.0, |source| outputs[source]);
        let (brightness, flash, value, extension) = (input(0), input(1), input(2), input(3));
        let with = |[r, g, b]: [f32; 3], w: f32| [r, g, b, w];
        let lit = self.flash.map(|channel| channel * flash);
        let (first_alpha, tint, tint_alpha, background_alpha) = match self.transparency {
            Some([meter, background]) => (
                meter,
                self.tint.map(|channel| channel * brightness),
                meter,
                background,
            ),
            None => (brightness, self.tint, brightness, 0.0),
        };
        let (variable, sign) = if self.negative {
            (lit.map(|c| -c), -1.0)
        } else {
            (lit, 1.0)
        };
        [
            with(lit, first_alpha),
            with(self.maximum, 1.0 / (extension * 8.0f32).max(1.0)),
            with(self.minimum, value),
            with(self.background, background_alpha),
            with(tint, tint_alpha),
            with(variable, sign),
        ]
    }
}

impl PassAnimation for CeModelAnimation {
    fn moves(&self) -> bool {
        self.maps.iter().any(|map| map.moves(&[0.0; 4]))
            || self.colors.iter().any(CeColorAnimation::moves)
            || self.water.is_some()
    }

    /// Whether it moves by itself while `outputs` hold: plasma's noise always
    /// runs, but there is nothing to see of it at no intensity; and a map an
    /// output scales scrolls on the clock while that output is not 0.
    fn moves_with(&self, outputs: &[f32; 4]) -> bool {
        self.plasma
            .as_ref()
            .is_some_and(|plasma| plasma.intensity(outputs) > 0.0)
            || self.maps.iter().any(|map| map.moves(outputs))
            || self.water.is_some()
    }

    /// Which of the object's outputs this reads.
    fn outputs_read(&self) -> [bool; 4] {
        let mut read = [false; 4];
        let sources = self
            .maps
            .iter()
            .flat_map(|map| map.sources)
            .chain(self.meter.iter().flat_map(|meter| meter.sources))
            .chain(
                self.plasma
                    .iter()
                    .flat_map(|plasma| [plasma.intensity_source, plasma.offset_source]),
            )
            .chain([self.fade_source]);
        sources.flatten().for_each(|source| read[source] = true);
        read[0] |= self.colors.iter().any(|color| color.follows_output);
        read
    }

    /// Whether anything here follows an object output.
    fn reads_outputs(&self) -> bool {
        self.fade_source.is_some()
            || self.meter.is_some()
            || self.plasma.is_some()
            || self
                .maps
                .iter()
                .any(|map| map.sources.iter().any(Option::is_some))
            || self.colors.iter().any(|color| color.follows_output)
    }

    fn apply_rows(&self, rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS], time: f32, outputs: &[f32; 4]) {
        self.maps
            .iter()
            .for_each(|map| map.apply(rows, time, outputs));
        if let Some(source) = self.fade_source {
            rows[8][0] = outputs[source];
        }
        if let Some(plasma) = &self.plasma {
            plasma.apply(rows, time, outputs);
        }
        if let Some(water) = &self.water {
            water.apply_rows(rows, time);
        }
    }

    /// The color `register` holds, if it is one of these.
    fn constant(
        &self,
        register: u32,
        value: &mut [f32; 4],
        time: f32,
        change_colors: &[[f32; 3]; 4],
        outputs: &[f32; 4],
    ) {
        for color in self
            .colors
            .iter()
            .filter(|color| color.register == register)
        {
            color.apply(value, time, change_colors, outputs);
        }
        if let Some(meter) = &self.meter
            && let Some(constant) = meter.constants(outputs).get(register as usize)
        {
            *value = *constant;
        }
        if let Some(constant) = self.water.as_ref().and_then(|water| water.constant(register, time)) {
            *value = constant;
        }
    }

    fn eye_register(&self) -> Option<u32> {
        self.eye_register
    }
}

pub fn nonzero(value: Option<f32>, default: f32) -> f32 {
    value.filter(|value| *value != 0.0).unwrap_or(default)
}

/// An effect shader's second map's animation, as the game reads it: no
/// postprocess fills in its zeros, and it is scaled by one. One departure:
/// a period of 0, which the game divides by, reads as 1 here, as
/// [`TextureWave::read`] reads every period.
pub fn read_effect_map_animation(
    root: TagStruct<'_>,
) -> CeMapAnimation {
    let center = root.read_point2d("rotation-animation center");
    CeMapAnimation {
        row: 0,
        sources: [
            function_source(root, "u-animation source"),
            function_source(root, "v-animation source"),
            function_source(root, "rotation-animation source"),
        ],
        waves: [
            TextureWave::read(root, "u", 0.0),
            TextureWave::read(root, "v", 0.0),
            TextureWave::read(root, "rotation", 0.0),
        ],
        center: [center.x, center.y],
        scale: [1.0; 2],
        offset: [0.0; 2],
        rotation: 0.0,
    }
}

impl CeMapAnimation {
    /// The two rows of the transform at a time, for an object's outputs.
    pub fn rows(
        &self,
        time: f32,
        outputs: &[f32; 4],
    ) -> [[f32; 4]; 2] {
        self.transform(time, outputs)
    }
}

pub fn read_map_animation(
    root: TagStruct<'_>,
    row: usize,
    scale: [f32; 2],
    offset: [f32; 2],
    rotation: f32,
) -> CeMapAnimation {
    let center = root.read_point2d("rotation-animation center");
    CeMapAnimation {
        row,
        sources: [
            function_source(root, "u-animation source"),
            function_source(root, "v-animation source"),
            function_source(root, "rotation-animation source"),
        ],
        waves: [
            TextureWave::read(root, "u", 1.0),
            TextureWave::read(root, "v", 1.0),
            TextureWave::read(root, "rotation", 360.0),
        ],
        center: [center.x, center.y],
        scale,
        offset,
        rotation,
    }
}

pub fn read_model_animation(
    root: TagStruct<'_>,
    scale: [f32; 2],
    detail_mask: CeDetailMask,
) -> CeModelAnimation {
    let upper = root.read_rgb("animation color upper bound");
    let lower = root.read_rgb("animation color lower bound");
    CeModelAnimation {
        maps: vec![read_map_animation(root, 0, scale, [0.0; 2], 0.0)],
        // The game only sets this color with no detail mask.
        eye_register: None,
        fade_source: None,
        meter: None,
        plasma: None,
        water: None,
        colors: (detail_mask == CeDetailMask::None)
            .then(|| CeColorAnimation {
                register: 0,
                function: PeriodicFunction::read(root, "animation function").unwrap_or_default(),
                period: nonzero(root.read_real("animation period"), 1.0),
                lower: [lower.red, lower.green, lower.blue, 0.0],
                upper: [upper.red, upper.green, upper.blue, 0.0],
                animates_alpha: false,
                channel: color_channel(root, "color source"),
                follows_output: false,
            })
            .into_iter()
            .collect(),
    }
}

pub fn identity_map_rows() -> [[f32; 4]; DX9_TEXTURE_ROWS] {
    std::array::from_fn(|row| match row {
        0 | 2 | 4 | 6 => [1.0, 0.0, 0.0, 0.0],
        1 | 3 | 5 | 7 => [0.0, 1.0, 0.0, 0.0],
        // The `C_TRANSLUCENCY` a fade source would scale.
        8 => [1.0, 0.0, 0.0, 0.0],
        _ => [0.0; 4],
    })
}

// A Halo CE pass that draws one digit of a number, by an object output.

/// A `numeric` shader: its first map holds digits, and which one draws comes
/// from an object output, as `rasterizer_dx9_transparent_chicago_draw` has it.
#[derive(Debug, Clone, PartialEq)]
pub struct CeNumeric {
    /// The first map, whose images are the digits.
    pub map: String,
    /// How many digits it holds, the base of the count.
    pub count: usize,
    /// `numeric counter limit`.
    pub limit: i32,
    /// The digit of this pass.
    pub digit: usize,
    /// The material's permutation: which place of the number it shows.
    pub place: usize,
    /// `numeric countdown timer`: it reads a clock only scripts set, not the
    /// object. A preview has no script, so that stays at its zero.
    pub timer: bool,
}

impl CeNumeric {
    fn number(&self, outputs: &[f32; 4]) -> i32 {
        // Eight images mean a different output from the usual ten.
        let output = outputs[if self.count == 8 { 3 } else { 0 }];
        // A limit below zero (a definitions set reading the byte as signed)
        // counts nothing, rather than panicking `clamp`.
        let limit = self.limit.max(0);
        ((output * limit as f32 + 0.5).floor() as i32).clamp(0, limit)
    }

    /// The pass's numeric digits, if it is a numeric display's.
    pub fn of(
        numeric: Option<&std::sync::Arc<dyn crate::render::pass_animation_dx9::PassVisibility>>,
    ) -> Option<&Self> {
        numeric?.as_any().downcast_ref()
    }
}

impl crate::render::pass_animation_dx9::PassVisibility for CeNumeric {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn shows(&self, outputs: &[f32; 4]) -> bool {
        if self.timer {
            return self.digit == 0;
        }
        let base = self.count.max(1) as i32;
        let mut number = self.number(outputs);
        for _ in 0..self.place {
            number /= base;
        }
        (number % base) as usize == self.digit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_numeric_pass_shows_its_digit_of_its_place() {
        use crate::render::pass_animation_dx9::PassVisibility as _;
        let digit = |digit, place| CeNumeric {
            map: String::new(),
            count: 10,
            limit: 60,
            digit,
            place,
            timer: false,
        };
        let digit_at = |value| digit(value, 1);
        // Half of 60 is 30, read off the first output for ten images.
        let outputs = [0.5, 0.0, 0.0, 0.0];
        assert!(digit(0, 0).shows(&outputs));
        assert!(digit(3, 1).shows(&outputs));
        assert!(!digit(3, 0).shows(&outputs));
        assert!(digit(0, 2).shows(&outputs));
        // Eight images read the fourth output instead.
        let octal = CeNumeric {
            count: 8,
            ..digit(1, 0)
        };
        assert!(octal.shows(&[0.0, 0.0, 0.0, 1.0 / 60.0]));
        assert!(!octal.shows(&[1.0 / 60.0, 0.0, 0.0, 0.0]));
        // A countdown ignores the object, and with no script stays at zero.
        let timer = |digit| CeNumeric {
            timer: true,
            ..digit_at(digit)
        };
        assert!(timer(0).shows(&outputs));
        assert!(!timer(3).shows(&outputs));
        // The limit is a byte to 255: half of it rounds to 128.
        let wide = |value, place| CeNumeric {
            limit: 255,
            ..digit(value, place)
        };
        assert!(wide(8, 0).shows(&outputs) && wide(2, 1).shows(&outputs) && wide(1, 2).shows(&outputs));
        // One read as signed, 255 as -1, counts nothing rather than panicking.
        let signed = CeNumeric {
            limit: -1,
            ..digit(0, 0)
        };
        assert!(signed.shows(&outputs) && signed.shows(&[1.0, 0.0, 0.0, 0.0]));
    }
}
