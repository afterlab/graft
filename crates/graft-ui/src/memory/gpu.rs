//! GPU use, temperature, power and VRAM per device from NVML (`nvml-wrapper`; the library is loaded at run
//! time, so a machine without an NVIDIA driver just has no readings and the segment stays hidden). Polled at
//! 1 Hz on the background executor, never on the UI thread; reading NVML needs no GPU lock.

use gpui_kit::*;
use nvml_wrapper::{Nvml, enum_wrappers::device::TemperatureSensor};
use std::{sync::Arc, time::Duration};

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
            let Some(nvml) = bg.spawn(async { Nvml::init().ok().map(Arc::new) }).await else {
                return;
            };
            loop {
                let n = nvml.clone();
                let gpus = bg.spawn(async move { read(&n) }).await;
                let alive = this
                    .update(cx, |this, cx| {
                        if this.memory.gpu != gpus {
                            this.memory.gpu = gpus;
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
