//! GPU use, temperature, power and VRAM per device from NVML (`nvml-wrapper`; the library is loaded at run
//! time, so a machine without an NVIDIA driver just has no readings and the segment stays hidden). Polled at
//! 1 Hz on the background executor, never on the UI thread; reading NVML needs no GPU lock.

use gpui_kit::*;
use nvml_wrapper::{Nvml, enum_wrappers::device::TemperatureSensor};
use std::{sync::Arc, time::Duration};

use super::{demo, history};
use crate::shell::Shell;

#[derive(Clone, Debug, PartialEq)]
pub struct Gpu {
    pub name: String,
    /// Percent of the last sample period the GPU was busy.
    pub util: u32,
    pub temp_c: u32,
    pub power_w: Option<u32>,
    pub vram_used: u64,
    pub vram_total: u64,
}

fn read(nvml: &Nvml) -> Vec<Gpu> {
    let count = nvml.device_count().unwrap_or(0);
    (0..count)
        .filter_map(|i| {
            let d = nvml.device_by_index(i).ok()?;
            let mem = d.memory_info().ok()?;
            Some(Gpu {
                name: d.name().unwrap_or_else(|_| format!("GPU {i}")),
                util: d.utilization_rates().map_or(0, |u| u.gpu),
                temp_c: d.temperature(TemperatureSensor::Gpu).unwrap_or(0),
                power_w: d.power_usage().ok().map(|mw| mw / 1000),
                vram_used: mem.used,
                vram_total: mem.total,
            })
        })
        .collect()
}

impl Shell {
    /// Starts the 1 Hz poll once (called while the status bar draws).
    pub(crate) fn start_gpu_poll(&self, cx: &mut Context<Self>) {
        if self.memory.gpu_polling.replace(true) {
            return;
        }
        cx.spawn(async move |this, cx| {
            let bg = cx.background_executor().clone();
            let demo = demo::mode();
            let nvml = match demo {
                Some(_) => None,
                None => bg.spawn(async { Nvml::init().ok().map(Arc::new) }).await,
            };
            if let Some(d) = demo {
                // Fill the ring with a believable ten minutes, so the first look has curves.
                this.update(cx, |this, _| {
                    for t in 0..history::CAPACITY {
                        let s = history::Sample::new(&demo::gpus(d, t), Some(demo::ram_used(t)));
                        this.memory.history.push(s);
                    }
                    this.memory.demo_tick = history::CAPACITY;
                })
                .ok();
            }
            loop {
                let n = nvml.clone();
                let gpus = match (demo, n) {
                    (Some(_), _) => Vec::new(),
                    (None, Some(n)) => bg.spawn(async move { read(&n) }).await,
                    (None, None) => Vec::new(),
                };
                let alive = this
                    .update(cx, |this, cx| {
                        // RAM comes from the engine, so it is recorded with or without an NVIDIA card.
                        let gpus = match demo {
                            Some(d) => {
                                this.memory.demo_tick += 1;
                                demo::gpus(d, this.memory.demo_tick)
                            }
                            None => gpus,
                        };
                        let ram = this.memory_state(cx).ram.map(|m| m.used);
                        this.memory.history.push(history::Sample::new(&gpus, ram));
                        let changed = this.memory.gpu != gpus;
                        this.memory.gpu = gpus;
                        if changed || this.memory.open() {
                            cx.notify();
                        }
                    })
                    .is_ok();
                if !alive {
                    return;
                }
                bg.timer(Duration::from_secs(1)).await;
            }
        })
        .detach();
    }
}
