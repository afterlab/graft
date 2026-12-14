//! Peak and RMS summary of a decode as a pyramid: the finest level has one cell per
//! [`CELL_FRAMES`] frames, each level above merges two cells of the one below. It is built on a media
//! worker, grows in place when a streamed preview gets more samples ([`Summary::extend`] touches only
//! the new cells and their parents), and answers any visible range at any width: the waveform asks for
//! one column per device pixel and reads the coarsest level that still has a cell per column, or the
//! samples themselves when zoomed in past a cell per column.

use std::ops::Range;

use super::pcm::Pcm;

/// Frames per cell of the finest level.
pub const CELL_FRAMES: usize = 64;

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

    fn peak(&self) -> Peak {
        if self.frames == 0 {
            return Peak::default();
        }
        Peak {
            min: self.min,
            max: self.max,
            rms: (self.squares / f64::from(self.frames)).sqrt() as f32,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Summary {
    /// `levels[k]` has one cell per `CELL_FRAMES << k` frames.
    levels: Vec<Vec<Cell>>,
    frames: usize,
}

impl Default for Summary {
    fn default() -> Self {
        Self::new()
    }
}

impl Summary {
    /// The summary of no samples (a stream before its first chunk).
    pub fn new() -> Self {
        Self {
            levels: vec![Vec::new()],
            frames: 0,
        }
    }

    pub fn build(pcm: &Pcm) -> Self {
        let mut summary = Self::new();
        summary.extend(pcm);
        summary
    }

    /// Summarise the frames of `pcm` past those already summarised (`pcm` grew), then rebuild the
    /// parents of the cells that changed, adding levels as the base grows.
    pub fn extend(&mut self, pcm: &Pcm) {
        let total = pcm.frames();
        if total <= self.frames {
            return;
        }
        let mut changed = self.frames / CELL_FRAMES;
        let base = &mut self.levels[0];
        for n in self.frames..total {
            let cell = n / CELL_FRAMES;
            if cell >= base.len() {
                base.push(Cell::EMPTY);
            }
            base[cell].add(pcm.mono(n));
        }
        self.frames = total;
        let mut k = 0;
        while self.levels[k].len() > 1 {
            if self.levels.len() == k + 1 {
                self.levels.push(Vec::new());
            }
            let (lower, upper) = self.levels.split_at_mut(k + 1);
            let (below, above) = (&lower[k], &mut upper[0]);
            let len = below.len().div_ceil(2);
            above.resize(len, Cell::EMPTY);
            let start = changed / 2;
            for (i, cell) in above.iter_mut().enumerate().skip(start) {
                let mut merged = below[2 * i];
                if let Some(next) = below.get(2 * i + 1) {
                    merged.merge(next);
                }
                *cell = merged;
            }
            changed = start;
            k += 1;
        }
    }

    /// `columns` columns over the frames `range` (fractional frames; parts outside the summary are
    /// empty). `pcm` lets a column narrower than a cell read the samples themselves.
    pub fn peaks(&self, range: Range<f64>, columns: usize, pcm: Option<&Pcm>) -> Vec<Peak> {
        let columns = columns.max(1);
        let per = (range.end - range.start).max(f64::EPSILON) / columns as f64;
        let total = self.frames as f64;
        if per < CELL_FRAMES as f64
            && let Some(pcm) = pcm
        {
            let frames = pcm.frames().min(self.frames);
            return (0..columns)
                .map(|i| {
                    let a = range.start + i as f64 * per;
                    let lo = a.floor().max(0.0) as usize;
                    let hi = ((a + per).ceil().max(0.0) as usize).max(lo + 1).min(frames);
                    let mut cell = Cell::EMPTY;
                    (lo..hi).for_each(|n| cell.add(pcm.mono(n)));
                    cell.peak()
                })
                .collect();
        }
        let level = ((per / CELL_FRAMES as f64).log2().floor().max(0.0) as usize)
            .min(self.levels.len() - 1);
        let width = (CELL_FRAMES << level) as f64;
        let cells = &self.levels[level];
        (0..columns)
            .map(|i| {
                let a = range.start + i as f64 * per;
                let b = a + per;
                if b <= 0.0 || a >= total || cells.is_empty() {
                    return Peak::default();
                }
                let lo = ((a.max(0.0) / width).floor() as usize).min(cells.len() - 1);
                let hi = ((b.min(total) / width).ceil() as usize).clamp(lo + 1, cells.len());
                let mut merged = Cell::EMPTY;
                cells[lo..hi].iter().for_each(|c| merged.merge(c));
                merged.peak()
            })
            .collect()
    }

    /// Peak and RMS of the mono mix over the frames `range` (to within a few cells at its edges).
    pub fn stats(&self, range: Range<f64>) -> Peak {
        let level = (((range.end - range.start) / 256.0 / CELL_FRAMES as f64)
            .log2()
            .floor()
            .max(0.0) as usize)
            .min(self.levels.len() - 1);
        let width = (CELL_FRAMES << level) as f64;
        let cells = &self.levels[level];
        if cells.is_empty() {
            return Peak::default();
        }
        let lo = ((range.start.max(0.0) / width).floor() as usize).min(cells.len() - 1);
        let hi = ((range.end.min(self.frames as f64) / width).ceil() as usize)
            .clamp(lo + 1, cells.len());
        let mut merged = Cell::EMPTY;
        cells[lo..hi].iter().for_each(|c| merged.merge(c));
        merged.peak()
    }
}
