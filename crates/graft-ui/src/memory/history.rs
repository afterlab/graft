//! The last ten minutes of GPU and memory readings, one sample a second from app start, so the card's charts
//! are full the moment it opens. A fixed ring: the oldest sample goes when a new one arrives. Nothing is drawn
//! while the card is closed; keeping a sample costs a few dozen bytes.

use std::collections::VecDeque;

use super::gpu::Gpu;

/// Samples kept: ten minutes at one a second.
pub const CAPACITY: usize = 600;

/// One device at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuSample {
    pub util: u32,
    pub vram_used: u64,
}

/// Everything read in one second. RAM is none while the engine has not reported it yet.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    pub gpus: Vec<GpuSample>,
    pub ram_used: Option<u64>,
}

impl Sample {
    pub fn new(gpus: &[Gpu], ram_used: Option<u64>) -> Self {
        Self {
            gpus: gpus
                .iter()
                .map(|g| GpuSample {
                    util: g.util,
                    vram_used: g.vram_used,
                })
                .collect(),
            ram_used,
        }
    }
}

#[derive(Default)]
pub struct History {
    samples: VecDeque<Sample>,
}

impl History {
    pub fn push(&mut self, s: Sample) {
        if self.samples.len() == CAPACITY {
            self.samples.pop_front();
        }
        self.samples.push_back(s);
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// One series, oldest first: `pick` reads a value from a sample, and a sample without one is left out.
    pub fn series(&self, pick: impl Fn(&Sample) -> Option<f64>) -> Vec<f64> {
        self.samples.iter().filter_map(pick).collect()
    }

    pub fn gpu_util(&self, device: usize) -> Vec<f64> {
        self.series(|s| s.gpus.get(device).map(|g| f64::from(g.util)))
    }

    pub fn vram_used(&self, device: usize) -> Vec<f64> {
        self.series(|s| s.gpus.get(device).map(|g| g.vram_used as f64))
    }

    pub fn ram_used(&self) -> Vec<f64> {
        self.series(|s| s.ram_used.map(|b| b as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    fn sample(util: u32, ram: Option<u64>) -> Sample {
        Sample {
            gpus: vec![GpuSample {
                util,
                vram_used: 10,
            }],
            ram_used: ram,
        }
    }

    #[test]
    fn keeps_the_last_ten_minutes() {
        let mut h = History::default();
        for i in 0..(CAPACITY as u32 + 25) {
            h.push(sample(i, None));
        }
        assert_eq!(h.len(), CAPACITY);
        let util = h.gpu_util(0);
        assert_eq!(util.first(), Some(&25.0));
        assert_eq!(util.last(), Some(&(CAPACITY as f64 + 24.0)));
    }

    #[test]
    fn ram_is_recorded_without_a_gpu() {
        let mut h = History::default();
        h.push(Sample {
            gpus: Vec::new(),
            ram_used: Some(8),
        });
        h.push(Sample {
            gpus: Vec::new(),
            ram_used: None,
        });
        h.push(Sample {
            gpus: Vec::new(),
            ram_used: Some(9),
        });
        assert_eq!(h.ram_used(), vec![8.0, 9.0]);
        assert!(h.gpu_util(0).is_empty());
        assert!(h.vram_used(0).is_empty());
    }

    #[test]
    fn a_second_device_has_its_own_series() {
        let mut h = History::default();
        let mut s = sample(5, Some(1));
        s.gpus.push(GpuSample {
            util: 70,
            vram_used: 99,
        });
        h.push(s);
        assert_eq!(h.gpu_util(1), vec![70.0]);
        assert_eq!(h.vram_used(1), vec![99.0]);
    }
}
