//! The session's output layout: stereo, quad, 5.1 or 7.1, in the
//! WAVEFORMATEXTENSIBLE channel order the titles' sinks use (research
//! `surround.md` "Routing and gain": front left, front right, center, LFE,
//! back left, back right, then side left and side right for 7.1;
//! `device-output.md`: stereo mask `0x03`, 5.1 `0x3f`, 7.1 `0x63f`).
//!
//! The layout is a runtime value of the session ([`crate::session::SessionConfig::output_layout`]):
//! the mix, every bus, the room returns, the transport ring and an offline
//! render all follow it. Stereo is the default and the reference (spec §0),
//! so an offline render or a test that names nothing renders as before.

/// One loudspeaker position (WAVEFORMATEXTENSIBLE names).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Speaker {
    FrontLeft,
    FrontRight,
    FrontCenter,
    LowFrequency,
    BackLeft,
    BackRight,
    SideLeft,
    SideRight,
    /// A 6.1 source's back center (never an output speaker here).
    BackCenter,
}

/// The output layouts the session renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OutputLayout {
    /// Front left, front right (`0x03`): the reference.
    #[default]
    Stereo,
    /// Front left, front right, back left, back right (`0x33`).
    Quad,
    /// Front left, front right, center, LFE, back left, back right (`0x3f`).
    Surround51,
    /// 5.1 plus side left and side right (`0x63f`).
    Surround71,
}

impl OutputLayout {
    /// Every layout, smallest first.
    pub const ALL: [OutputLayout; 4] = [OutputLayout::Stereo, OutputLayout::Quad, OutputLayout::Surround51, OutputLayout::Surround71];

    /// Interleaved channels per frame.
    pub const fn channels(self) -> usize {
        match self {
            OutputLayout::Stereo => 2,
            OutputLayout::Quad => 4,
            OutputLayout::Surround51 => 6,
            OutputLayout::Surround71 => 8,
        }
    }

    /// The WAVEFORMATEXTENSIBLE channel mask.
    pub const fn mask(self) -> u32 {
        match self {
            OutputLayout::Stereo => 0x3,
            OutputLayout::Quad => 0x33,
            OutputLayout::Surround51 => 0x3f,
            OutputLayout::Surround71 => 0x63f,
        }
    }

    /// The speakers in interleaved order.
    pub const fn speakers(self) -> &'static [Speaker] {
        use Speaker::*;
        match self {
            OutputLayout::Stereo => &[FrontLeft, FrontRight],
            OutputLayout::Quad => &[FrontLeft, FrontRight, BackLeft, BackRight],
            OutputLayout::Surround51 => &[FrontLeft, FrontRight, FrontCenter, LowFrequency, BackLeft, BackRight],
            OutputLayout::Surround71 => &[FrontLeft, FrontRight, FrontCenter, LowFrequency, BackLeft, BackRight, SideLeft, SideRight],
        }
    }

    /// The interleaved index of `speaker`, when the layout has it.
    pub fn index(self, speaker: Speaker) -> Option<usize> {
        self.speakers().iter().position(|&s| s == speaker)
    }

    /// The LFE channel's index (5.1 and 7.1).
    pub fn lfe(self) -> Option<usize> {
        self.index(Speaker::LowFrequency)
    }

    /// The layout of exactly `channels` interleaved channels.
    pub const fn from_channels(channels: usize) -> Option<Self> {
        match channels {
            2 => Some(OutputLayout::Stereo),
            4 => Some(OutputLayout::Quad),
            6 => Some(OutputLayout::Surround51),
            8 => Some(OutputLayout::Surround71),
            _ => None,
        }
    }

    /// The layout to render for an endpoint whose stream has `channels`
    /// channels: the largest layout that fits, stereo below four. A
    /// four- or five-channel endpoint gets quad, six or seven 5.1, eight or
    /// more 7.1.
    ///
    /// The Wwise titles' own sink picks by ranges (endpoint counts 1–3
    /// stereo, 4–6 5.1, 7–8 7.1: `device-output.md`, H4 `0x1413D5418`) and
    /// leaves the adaptation of a 5.1 master to a four-channel endpoint to
    /// Windows. The preview writes its stream itself, in the endpoint's own
    /// channel count, so it never renders more channels than the endpoint
    /// has: a quad endpoint gets the quad layout rather than a 5.1 mix
    /// whose center and LFE would land on its rear pair.
    pub const fn for_endpoint_channels(channels: u16) -> Self {
        match channels {
            0..=3 => OutputLayout::Stereo,
            4..=5 => OutputLayout::Quad,
            6..=7 => OutputLayout::Surround51,
            _ => OutputLayout::Surround71,
        }
    }

    /// A short name for traces and status lines.
    pub const fn label(self) -> &'static str {
        match self {
            OutputLayout::Stereo => "stereo",
            OutputLayout::Quad => "quad",
            OutputLayout::Surround51 => "5.1",
            OutputLayout::Surround71 => "7.1",
        }
    }

    /// The layout a label names (`stereo`, `quad`, `5.1`, `7.1`).
    pub fn parse(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.label().eq_ignore_ascii_case(label.trim()))
    }

    /// Whether the layout has speakers behind the listener.
    pub const fn has_rear(self) -> bool {
        !matches!(self, OutputLayout::Stereo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_follow_the_extensible_order() {
        assert_eq!(OutputLayout::Surround51.index(Speaker::LowFrequency), Some(3));
        assert_eq!(OutputLayout::Surround51.index(Speaker::BackLeft), Some(4));
        assert_eq!(OutputLayout::Surround71.index(Speaker::SideRight), Some(7));
        assert_eq!(OutputLayout::Quad.index(Speaker::BackRight), Some(3));
        assert_eq!(OutputLayout::Quad.lfe(), None);
        for layout in OutputLayout::ALL {
            assert_eq!(layout.speakers().len(), layout.channels());
            assert_eq!(layout.mask().count_ones() as usize, layout.channels());
            assert_eq!(OutputLayout::from_channels(layout.channels()), Some(layout));
            assert_eq!(OutputLayout::parse(layout.label()), Some(layout));
        }
    }

    #[test]
    fn the_endpoint_count_picks_the_largest_layout_that_fits() {
        let picks: Vec<OutputLayout> = (0..=9).map(OutputLayout::for_endpoint_channels).collect();
        use OutputLayout::*;
        assert_eq!(picks, vec![Stereo, Stereo, Stereo, Stereo, Quad, Quad, Surround51, Surround51, Surround71, Surround71]);
    }
}
