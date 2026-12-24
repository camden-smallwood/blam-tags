//! What a Halo CE shader works out while it draws: its maps' transforms, its
//! colors, meters, plasma and digits. The shader's own numbers come finished
//! from [`Halo1Shader`](crate::render_methods::halo1_shader::Halo1Shader); an
//! effect's second map is read here, since no load step touches it.
//!
//! Time is the world's, in seconds, as an `f64` that never wraps.

pub use crate::render_methods::render_method_options_halo1::color_channel;
pub use crate::render_methods::render_method_options_halo1::function_source;
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::PeriodicFunction;
use crate::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use crate::render::parameter_animation::{PassAnimation, PassVisibility};
use blam_tags::TagStruct;

/// `function` at `time`, `phase` seconds ahead, over `period`.
fn wave_at(function: PeriodicFunction, time: f64, phase: f32, period: f32) -> f32 {
    periodic_evaluate(function, (f64::from(phase) + time) / f64::from(period))
}

/// One axis of a `shader_texture_animation`.
#[derive(Debug, Clone, PartialEq)]
pub struct TextureWave {
    pub function: PeriodicFunction,
    pub period: f32,
    pub phase: f32,
    pub scale: f32,
}

impl TextureWave {
    /// The `axis` as the tag holds it, its zeros too.
    pub fn stored(root: TagStruct<'_>, axis: &str) -> Self {
        let name = |field: &str| format!("{axis}-animation {field}");
        Self {
            function: PeriodicFunction::read(root, &name("function")).unwrap_or_default(),
            period: root.real(&name("period")),
            phase: root.real(&name("phase")),
            scale: root.real(&name("scale")),
        }
    }

    /// With the object output a wave reads, or 1 with none.
    pub fn value(&self, source: Option<usize>, time: f64, outputs: &[f32; 4]) -> f32 {
        let input = source.map_or(1.0, |source| outputs[source]);
        wave_at(self.function, time, self.phase, self.period) * self.scale * input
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
        time: f64,
        outputs: &[f32; 4],
    ) {
        [rows[self.row], rows[self.row + 1]] = self.rows(time, outputs);
    }

    /// The two rows of its transform at `time`, for an object's outputs.
    pub fn rows(&self, time: f64, outputs: &[f32; 4]) -> [[f32; 4]; 2] {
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

/// The base map's scroll along one axis of an environment shader
/// (`shader_environment_get_base_map_animation`, 0x8753A0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeScroll {
    pub function: PeriodicFunction,
    pub period: f32,
    pub scale: f32,
}

impl CeScroll {
    pub fn offset(&self, time: f64) -> f32 {
        wave_at(self.function, time, 0.0, self.period) * self.scale
    }

    pub fn moves(&self) -> bool {
        !self.function.is_constant()
    }
}

/// One of an environment shader's three self-illumination colors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeGlow {
    pub on: [f32; 3],
    pub off: [f32; 3],
    pub function: PeriodicFunction,
    pub period: f32,
    pub phase: f32,
}

impl CeGlow {
    /// How far it is on: what the plasma's threshold takes by itself.
    pub fn value(&self, time: f64) -> f32 {
        wave_at(self.function, time, self.phase, self.period)
    }

    pub fn color(&self, time: f64) -> [f32; 3] {
        let on = self.value(time);
        std::array::from_fn(|axis| self.off[axis] + (self.on[axis] - self.off[axis]) * on)
    }

    pub fn moves(&self) -> bool {
        !self.function.is_constant()
    }
}

/// The way a water's ripples run over it (0x623200): the map's scale and its
/// scroll in a direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeWaterScroll {
    pub scale: f32,
    /// Radians.
    pub angle: f32,
    /// Repeats a second.
    pub velocity: f32,
}

impl CeWaterScroll {
    /// Rows 0 and 2 of the bumped vertex stage: the coordinates times the
    /// scale, then the scroll.
    pub fn apply(&self, rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS], time: f64) {
        let moved = f64::from(self.velocity) * time;
        let (sin, cos) = f64::from(self.angle).sin_cos();
        // Whole repeats of a wrapped map look the same, and without them the
        // rest keeps its digits however long the world has run.
        let part = |along: f64| (along * moved).rem_euclid(1.0) as f32;
        rows[0] = [1.0, 1.0, 0.0, 0.0];
        rows[2] = [self.scale, self.scale, part(cos), part(sin)];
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
    /// Each object runs it ahead of the clock by a part of a second of its own,
    /// so a row of door lights does not pulse in step (0x61EEF0): the caller
    /// adds that to the time. A model shader's color without `no random phase`.
    pub random_phase: bool,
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
        time: f64,
        change_colors: &[[f32; 3]; 4],
        outputs: &[f32; 4],
    ) {
        let wave = if self.follows_output {
            outputs[0]
        } else {
            wave_at(self.function, time, 0.0, self.period)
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
    /// The scroll of the ripple picture over a water's reflection.
    pub water: Option<CeWaterScroll>,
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

    pub fn apply(&self, rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS], time: f64, outputs: &[f32; 4]) {
        const LEAST_OFFSET: f32 = 0.0005;
        let offset = self.offset_source.map_or(0.0, |source| {
            outputs[source].powf(self.offset_exponent) * self.offset_amount
        });
        let offset = if offset < LEAST_OFFSET { 0.0 } else { offset };
        for (first, noise) in [(0, &self.primary), (3, &self.secondary)] {
            // A volume that wraps: whole repeats look the same.
            let moved = time / f64::from(noise.period);
            for axis in 0..3 {
                let mut row = [0.0; 4];
                row[axis] = noise.scale;
                row[3] = (f64::from(noise.direction[axis]) * moved).rem_euclid(1.0) as f32;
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

    fn apply_rows(&self, rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS], time: f64, outputs: &[f32; 4]) {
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
            water.apply(rows, time);
        }
    }

    /// The color `register` holds, if it is one of these.
    fn constant(
        &self,
        register: u32,
        value: &mut [f32; 4],
        time: f64,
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
    }

    fn eye_register(&self) -> Option<u32> {
        self.eye_register
    }
}

/// An effect shader's second map's animation. No load step fills in its
/// zeros, so a scale of 0 stands still. One departure: a period of 0, which
/// the game divides by, is 1.
pub fn read_effect_map_animation(root: TagStruct<'_>) -> CeMapAnimation {
    let center = root.read_point2d("rotation-animation center");
    let wave = |axis: &str| {
        let mut wave = TextureWave::stored(root, axis);
        if wave.period == 0.0 {
            wave.period = 1.0;
        }
        wave
    };
    CeMapAnimation {
        row: 0,
        sources: [
            function_source(root, "u-animation source"),
            function_source(root, "v-animation source"),
            function_source(root, "rotation-animation source"),
        ],
        waves: [wave("u"), wave("v"), wave("rotation")],
        center: [center.x, center.y],
        scale: [1.0; 2],
        offset: [0.0; 2],
        rotation: 0.0,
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
    /// How many images the first map holds: the digits, and the base of the
    /// count.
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
        numeric: Option<&std::sync::Arc<dyn PassVisibility>>,
    ) -> Option<&Self> {
        numeric?.as_any().downcast_ref()
    }
}

impl PassVisibility for CeNumeric {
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
        let digit = |digit, place| CeNumeric {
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

    fn wave(function: PeriodicFunction, period: f32, scale: f32) -> TextureWave {
        TextureWave {
            function,
            period,
            phase: 0.0,
            scale,
        }
    }

    fn map(waves: [TextureWave; 3], sources: [Option<usize>; 3]) -> CeMapAnimation {
        CeMapAnimation {
            row: 0,
            sources,
            waves,
            center: [0.5, 0.5],
            scale: [2.0, 3.0],
            offset: [0.0; 2],
            rotation: 0.0,
        }
    }

    #[test]
    fn a_full_turn_of_rotation_leaves_the_rows_square() {
        let still = wave(PeriodicFunction::One, 1.0, 360.0);
        let idle = wave(PeriodicFunction::Zero, 1.0, 1.0);
        let animation = map([idle.clone(), idle, still], [None; 3]);
        let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
        animation.apply(&mut rows, 1.0, &[0.0; 4]);
        assert_eq!(rows[0], [2.0, 0.0, 0.0, 0.0]);
        assert_eq!(rows[1], [0.0, 3.0, 0.0, 0.0]);
        assert!(!animation.moves(&[0.0; 4]));
    }

    #[test]
    fn scrolling_moves_and_an_input_that_rests_does_not() {
        let scroll = wave(PeriodicFunction::Slide, 2.0, 1.0);
        let idle = wave(PeriodicFunction::One, 1.0, 1.0);
        let mut animation = map([scroll, idle.clone(), idle], [None; 3]);
        assert!(animation.moves(&[0.0; 4]));
        animation.sources[0] = Some(0);
        assert!(!animation.moves(&[0.0; 4]));
        assert!(animation.moves(&[1.0, 0.0, 0.0, 0.0]));

        // A pass asks with the outputs as they stand, so an output resting
        // away from 0 keeps its map scrolling.
        let pass = CeModelAnimation {
            maps: vec![animation],
            ..Default::default()
        };
        assert!(!PassAnimation::moves(&pass));
        assert!(pass.moves_with(&[0.5, 0.0, 0.0, 0.0]));
        assert!(!pass.moves_with(&[0.0; 4]));
    }

    #[test]
    fn a_meter_follows_its_sources_and_an_unset_one_reads_one() {
        let meter = CeMeter {
            sources: [Some(0), None, Some(1), None],
            flash: [1.0, 0.5, 0.0],
            maximum: [0.0; 3],
            minimum: [0.0; 3],
            background: [0.0; 3],
            tint: [1.0; 3],
            transparency: None,
            negative: true,
        };
        let constants = meter.constants(&[0.25, 0.75, 0.0, 0.0]);
        assert_eq!(constants[0], [1.0, 0.5, 0.0, 0.25]);
        assert_eq!(constants[2][3], 0.75);
        assert_eq!(constants[1][3], 1.0 / 8.0);
        assert_eq!(constants[5], [-1.0, -0.5, -0.0, -1.0]);
    }

    #[test]
    fn plasma_rests_unseen_and_its_output_brings_it_up() {
        let noise = CePlasmaNoise {
            period: 2.0,
            direction: [1.0, 0.0, 0.0],
            scale: 3.0,
        };
        let plasma = CePlasma {
            intensity_source: Some(1),
            intensity_exponent: 1.0,
            offset_source: Some(1),
            offset_exponent: 2.0,
            offset_amount: 0.03,
            perpendicular: [1.0; 4],
            parallel: [1.0; 4],
            primary: noise.clone(),
            secondary: noise,
        };
        let animation = CeModelAnimation {
            plasma: Some(plasma),
            ..Default::default()
        };
        // Half a period along: the noise volume wraps, so whole repeats drop.
        let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
        animation.apply_rows(&mut rows, 1.0, &[0.0; 4]);
        assert_eq!(rows[7][3], 0.0);
        assert_eq!(rows[0], [3.0, 0.0, 0.0, 0.5]);
        assert!(!animation.moves_with(&[0.0; 4]));

        animation.apply_rows(&mut rows, 1.0, &[0.0, 0.5, 0.0, 0.0]);
        assert_eq!(rows[7][3], 0.5);
        assert!((rows[0][2] - 0.0075).abs() < 1e-6);
        assert!(animation.moves_with(&[0.0, 0.5, 0.0, 0.0]));
    }

    #[test]
    fn a_pass_says_which_outputs_it_reads() {
        let idle = wave(PeriodicFunction::One, 1.0, 1.0);
        let map = map([idle.clone(), idle.clone(), idle], [None, Some(2), None]);
        let animation = CeModelAnimation {
            maps: vec![map],
            fade_source: Some(1),
            ..Default::default()
        };
        assert_eq!(animation.outputs_read(), [false, true, true, false]);
        assert_eq!(CeModelAnimation::default().outputs_read(), [false; 4]);
    }
}
