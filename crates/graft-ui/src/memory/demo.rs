//! A demo of the resource card for screenshots: with `GRAFT_UI_DEMO_RESOURCES` set (debug builds only) the
//! poll feeds made-up readings instead of reading the machine. `curve`: one GPU, a few models; `multi`: two
//! GPUs, several models; `nogpu`: no GPU, one model. Not reachable from any menu.

use graft_core::{Residency, Tier};
use graft_engine::{MemUse, MemoryState, ResidentModel};

use super::gpu::Gpu;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Demo {
    Curve,
    Multi,
    NoGpu,
}

pub fn mode() -> Option<Demo> {
    if !cfg!(debug_assertions) {
        return None;
    }
    parse(&std::env::var("GRAFT_UI_DEMO_RESOURCES").ok()?)
}

fn parse(s: &str) -> Option<Demo> {
    match s {
        "curve" => Some(Demo::Curve),
        "multi" => Some(Demo::Multi),
        "nogpu" => Some(Demo::NoGpu),
        _ => None,
    }
}

const GB: u64 = 1_000_000_000;

fn wave(t: usize, period: f64, phase: f64) -> f64 {
    ((t as f64 / period + phase).sin() + 1.0) / 2.0
}

/// The devices at second `t` of the demo.
pub fn gpus(d: Demo, t: usize) -> Vec<Gpu> {
    let one = |i: usize, name: &str, total: u64| {
        let busy = t % 170 > 110 || t % 330 > 250;
        let util = if busy {
            (70.0 + 28.0 * wave(t, 7.0 + i as f64, i as f64)) as u32
        } else {
            (4.0 + 10.0 * wave(t, 11.0, i as f64)) as u32
        };
        let loaded = if t % 330 > 40 { 0.62 } else { 0.08 };
        let vram = (total as f64 * (loaded + 0.12 * wave(t, 90.0, i as f64))) as u64;
        Gpu {
            name: name.into(),
            util,
            temp_c: 41 + util / 3,
            power_w: Some(60 + util * 2),
            vram_used: vram,
            vram_total: total,
        }
    };
    match d {
        Demo::Curve => vec![one(0, "NVIDIA GeForce RTX 4090", 24 * GB)],
        Demo::Multi => vec![
            one(0, "NVIDIA GeForce RTX 4090", 24 * GB),
            one(1, "NVIDIA RTX A4000", 16 * GB),
        ],
        Demo::NoGpu => Vec::new(),
    }
}

pub fn ram_used(t: usize) -> u64 {
    (18.0 * GB as f64 + 9.0 * GB as f64 * wave(t, 140.0, 1.0)) as u64
}

/// What the engine would report: RAM, and the models held.
pub fn state(d: Demo, t: usize) -> MemoryState {
    let model = |label: &str, arch: &str, tier: Tier, gb: f64, in_use: bool| ResidentModel {
        env: "demo".into(),
        key: label.into(),
        label: label.into(),
        arch: Some(arch.into()),
        tier,
        bytes: (gb * GB as f64) as u64,
        in_use,
        residency: Residency::Auto,
    };
    let models = match d {
        Demo::Curve => vec![
            model("flux-dev.safetensors (UNet)", "flux", Tier::Gpu, 11.9, true),
            model("t5xxl.safetensors", "t5", Tier::Cpu, 9.8, false),
            model("ae.safetensors (VAE)", "flux", Tier::Gpu, 0.3, false),
        ],
        Demo::Multi => vec![
            model("flux-dev.safetensors (UNet)", "flux", Tier::Gpu, 11.9, true),
            model(
                "sdxl-base.safetensors (UNet)",
                "sdxl",
                Tier::Gpu,
                5.1,
                false,
            ),
            model("t5xxl.safetensors", "t5", Tier::Cpu, 9.8, false),
            model("clip-l.safetensors", "clip", Tier::Cpu, 0.5, false),
            model("ae.safetensors (VAE)", "flux", Tier::Gpu, 0.3, false),
            model("upscaler-4x.safetensors", "esrgan", Tier::Mmap, 0.07, false),
        ],
        Demo::NoGpu => vec![model("whisper-small.bin", "whisper", Tier::Cpu, 0.5, false)],
    };
    let g = gpus(d, t);
    MemoryState {
        vram: (!g.is_empty()).then(|| MemUse {
            used: g.iter().map(|g| g.vram_used).sum(),
            total: g.iter().map(|g| g.vram_total).sum(),
        }),
        ram: Some(MemUse {
            used: ram_used(t),
            total: 64 * GB,
        }),
        models,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn only_known_names_turn_it_on() {
        assert_eq!(parse("multi"), Some(Demo::Multi));
        assert_eq!(parse("1"), None);
    }

    #[test]
    fn devices_follow_the_mode() {
        assert_eq!(gpus(Demo::Multi, 3).len(), 2);
        assert!(gpus(Demo::NoGpu, 3).is_empty());
        let g = &gpus(Demo::Curve, 200)[0];
        assert!(g.util <= 100 && g.vram_used <= g.vram_total);
    }
}
