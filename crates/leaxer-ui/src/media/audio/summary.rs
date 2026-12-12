//! Peak and RMS summary of a decode, computed once on the worker as a fixed-size base and then
//! re-bucketed to any width: the waveform asks for one column per device pixel.

use super::pcm::Pcm;

/// Columns of the base summary (fewer for a very short clip).
pub const BASE_COLUMNS: usize = 8192;

/// One column of a waveform: extremes and root-mean-square of the mono mix, in -1..1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Peak {
    pub min: f32,
    pub max: f32,
    pub rms: f32,
}

#[derive(Clone, Copy, Debug)]
struct Cell {
    min: f32,
    max: f32,
    squares: f64,
    frames: u32,
}

impl Cell {
    const EMPTY: Cell = Cell {
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
        squares: 0.0,
        frames: 0,
    };

    fn add(&mut self, v: f32) {
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        self.squares += f64::from(v) * f64::from(v);
        self.frames += 1;
    }

    fn merge(&mut self, other: &Cell) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.squares += other.squares;
        self.frames += other.frames;
    }
}

#[derive(Clone, Debug)]
pub struct Summary {
    cells: Vec<Cell>,
    pub duration_s: f64,
}

impl Summary {
    pub fn build(pcm: &Pcm) -> Self {
        let frames = pcm.frames();
        let columns = BASE_COLUMNS.min(frames.max(1));
        let mut cells = vec![Cell::EMPTY; columns];
        let channels = usize::from(pcm.channels.max(1));
        for (n, frame) in pcm.samples.chunks_exact(channels).enumerate() {
            let mono = frame.iter().map(|&s| f32::from(s)).sum::<f32>() / channels as f32 / 32768.0;
            cells[(n as u64 * columns as u64 / frames as u64) as usize].add(mono);
        }
        Self {
            cells,
            duration_s: pcm.duration_s(),
        }
    }

    /// The summary at `columns` columns (at least one).
    pub fn peaks(&self, columns: usize) -> Vec<Peak> {
        let (len, columns) = (self.cells.len(), columns.max(1));
        (0..columns)
            .map(|i| {
                let lo = (i * len / columns).min(len - 1);
                let hi = ((i + 1) * len / columns).clamp(lo + 1, len);
                let mut merged = Cell::EMPTY;
                self.cells[lo..hi].iter().for_each(|c| merged.merge(c));
                if merged.frames == 0 {
                    return Peak::default();
                }
                Peak {
                    min: merged.min,
                    max: merged.max,
                    rms: (merged.squares / f64::from(merged.frames)).sqrt() as f32,
                }
            })
            .collect()
    }
}
