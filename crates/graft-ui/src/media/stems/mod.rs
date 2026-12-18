//! The stems view (`NodeView::Stems`): the sounds of a node's audio outputs as lanes on one clock, each with
//! solo, mute and gain, played as one mix (the audio output sums the lanes), and "Apply", which writes the
//! mix as nodes (a Gain per changed stem, a MakeList, a MixList). The lanes and their rows are drawn by the
//! audio player (`audio/stems.rs`); this module holds what is not drawing: the lane state, which lanes are
//! heard, the mix the user asked for, the read-only placed clips, and the edit that applies the mix.

mod apply;
mod placed;

pub use apply::{apply_ops, clear_origin, mix_types};
pub use placed::placed_clips;

/// Lowest and highest lane gain (dB); the Gain node's own range is wider.
pub const GAIN_MIN_DB: f64 = -60.0;
pub const GAIN_MAX_DB: f64 = 24.0;
/// One click on the gain buttons.
pub const GAIN_STEP_DB: f64 = 1.0;
/// Below this a gain is left out of the applied graph (no Gain node).
pub const UNITY_DB: f64 = 0.05;

/// One lane: the output port it shows, its label and its mix state.
#[derive(Clone, Debug, PartialEq)]
pub struct StemLane {
    pub port: String,
    pub label: String,
    pub solo: bool,
    pub mute: bool,
    pub gain_db: f64,
}

impl StemLane {
    pub fn new(port: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            port: port.into(),
            label: label.into(),
            solo: false,
            mute: false,
            gain_db: 0.0,
        }
    }
}

/// Whether lane `i` is heard: not muted and, when any lane is soloed, soloed itself.
pub fn audible(lanes: &[StemLane], i: usize) -> bool {
    let any_solo = lanes.iter().any(|l| l.solo);
    lanes
        .get(i)
        .is_some_and(|l| !l.mute && (!any_solo || l.solo))
}

/// Linear gain of a lane in the mix (0 when it is not heard).
pub fn linear_gain(lanes: &[StemLane], i: usize) -> f32 {
    if !audible(lanes, i) {
        return 0.0;
    }
    10f64.powf(lanes[i].gain_db / 20.0) as f32
}

/// A heard lane of the mix the user asked to apply: the output port and its gain.
#[derive(Clone, Debug, PartialEq)]
pub struct StemMix {
    pub port: String,
    pub gain_db: f64,
}

/// The mix of the lanes that are heard, in lane order.
pub fn mix_of(lanes: &[StemLane]) -> Vec<StemMix> {
    lanes
        .iter()
        .enumerate()
        .filter(|(i, _)| audible(lanes, *i))
        .map(|(_, l)| StemMix {
            port: l.port.clone(),
            gain_db: l.gain_db,
        })
        .collect()
}

/// A clip a `PlaceAt` node puts on a stem (read-only lane): the stem's port, the offset and the length
/// (seconds; 0: to the end of the stem).
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedClip {
    pub port: String,
    pub offset: f64,
    pub length: f64,
}

/// Where a placed clip lies (start, end) given the length of its stem.
pub fn clip_span(clip: &PlacedClip, stem_len: f64) -> (f64, f64) {
    let len = if clip.length > 0.0 {
        clip.length.min(stem_len)
    } else {
        stem_len
    };
    (clip.offset.max(0.0), clip.offset.max(0.0) + len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lanes() -> Vec<StemLane> {
        ["drums", "bass", "other", "vocals"]
            .iter()
            .map(|p| StemLane::new(*p, *p))
            .collect()
    }

    #[test]
    fn solo_wins_over_everything_else() {
        let mut l = lanes();
        assert!((0..4).all(|i| audible(&l, i)));
        l[3].solo = true;
        assert_eq!((0..4).filter(|i| audible(&l, *i)).count(), 1);
        l[3].mute = true;
        assert!(!(0..4).any(|i| audible(&l, i)));
    }

    #[test]
    fn gain_is_linear_and_zero_when_silent() {
        let mut l = lanes();
        l[0].gain_db = -6.0;
        assert!((linear_gain(&l, 0) - 0.501).abs() < 0.001);
        l[1].mute = true;
        assert_eq!(linear_gain(&l, 1), 0.0);
    }

    #[test]
    fn clips_are_cut_by_their_length() {
        let c = PlacedClip {
            port: "a".into(),
            offset: 2.0,
            length: 1.5,
        };
        assert_eq!(clip_span(&c, 10.0), (2.0, 3.5));
        let c = PlacedClip { length: 0.0, ..c };
        assert_eq!(clip_span(&c, 10.0), (2.0, 12.0));
    }
}
