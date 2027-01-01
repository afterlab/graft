//! The compare modes and the media a compare view shows.

/// How two items are laid over each other. The contract's `mode` input holds the `input_value` strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareMode {
    Wipe,
    SideBySide,
    Difference,
    Onion,
}

impl CompareMode {
    /// Every mode of an image compare, in switcher order.
    pub const IMAGE: [CompareMode; 4] = [
        CompareMode::Wipe,
        CompareMode::SideBySide,
        CompareMode::Difference,
        CompareMode::Onion,
    ];
    /// Video compare has no pixel-level modes.
    pub const VIDEO: [CompareMode; 2] = [CompareMode::Wipe, CompareMode::SideBySide];
    /// Audio compare stacks the two waveforms and toggles which one plays: no picture modes.
    pub const AUDIO: [CompareMode; 0] = [];

    pub fn label(self) -> &'static str {
        match self {
            CompareMode::Wipe => "Wipe",
            CompareMode::SideBySide => "Side",
            CompareMode::Difference => "Diff",
            CompareMode::Onion => "Onion",
        }
    }

    /// The longer name for a switcher with room.
    pub fn long_label(self) -> &'static str {
        match self {
            CompareMode::Wipe => "Wipe",
            CompareMode::SideBySide => "Side by side",
            CompareMode::Difference => "Difference",
            CompareMode::Onion => "Onion skin",
        }
    }

    /// The value of the node's `mode` input.
    pub fn input_value(self) -> &'static str {
        match self {
            CompareMode::Wipe => "wipe",
            CompareMode::SideBySide => "side_by_side",
            CompareMode::Difference => "difference",
            CompareMode::Onion => "onion",
        }
    }

    pub fn from_input(value: &str) -> Option<Self> {
        Self::IMAGE.into_iter().find(|m| m.input_value() == value)
    }
}

/// Whether two sizes have the same shape, but for the pixel or two an upscaler rounds: such pictures are compared at one
/// size.
pub fn same_shape(a: (u32, u32), b: (u32, u32)) -> bool {
    let (one, other) = (f64::from(a.0) * f64::from(b.1), f64::from(a.1) * f64::from(b.0));
    one > 0.0 && other > 0.0 && (one / other - 1.0).abs() < 0.01
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareMedia {
    Image,
    Video,
    /// Two sounds on one clock: stacked waveforms, an instant A/B toggle at the same position.
    Audio,
}

impl CompareMedia {
    pub fn modes(self) -> &'static [CompareMode] {
        match self {
            CompareMedia::Image => &CompareMode::IMAGE,
            CompareMedia::Video => &CompareMode::VIDEO,
            CompareMedia::Audio => &CompareMode::AUDIO,
        }
    }
}
