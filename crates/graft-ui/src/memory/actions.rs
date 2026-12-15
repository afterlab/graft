//! The memory commands: Free VRAM, Unload All Models and Clear Results (Run menu, the card) and one model's
//! Unload button. Each asks the engine off the UI thread, then says what happened in the notice line, the
//! Log and the card.

use gpui_kit::*;
use graft_core::{FreeMode, Tier};
use graft_engine::{ClearReport, MemoryState, ResidentModel, UnloadReport};
use graft_tokens as tk;

use super::{gib, size_text};
use crate::bridge::Severity;
use crate::rt;
use crate::shell::Shell;

fn counted(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// "6.1 GB of VRAM and 2.0 GB of RAM"; empty when both are zero.
fn amounts(vram: u64, ram: u64) -> String {
    [(vram, "VRAM"), (ram, "RAM")]
        .into_iter()
        .filter(|(bytes, _)| *bytes > 0)
        .map(|(bytes, name)| format!("{} of {name}", size_text(bytes)))
        .collect::<Vec<_>>()
        .join(" and ")
}

/// What models hold on the accelerator and in RAM (one in the `mmap` tier holds neither).
fn model_bytes(models: &[ResidentModel]) -> (u64, u64) {
    let of = |tier| {
        let held = models.iter().filter(|m| m.tier == tier);
        held.map(|m| m.bytes).sum()
    };
    (of(Tier::Gpu), of(Tier::Cpu))
}

/// What still takes memory after a command: models in use and cached results.
fn remains(after: &MemoryState) -> String {
    let mut left = Vec::new();
    let (vram, ram) = model_bytes(&after.models);
    if vram + ram > 0 {
        left.push(format!(
            "{} ({})",
            counted(after.models.len(), "model"),
            amounts(vram, ram)
        ));
    }
    let r = after.results;
    if r.ram_bytes + r.vram_bytes > 0 {
        left.push(format!(
            "{} ({})",
            counted(r.entries, "cached result"),
            amounts(r.vram_bytes, r.ram_bytes)
        ));
    }
    if left.is_empty() {
        String::new()
    } else {
        format!(". Still held: {}", left.join(", "))
    }
}

fn unloaded_text(r: &UnloadReport) -> String {
    let rest = remains(&r.after);
    if r.unloaded.is_empty() {
        return format!("Unload All Models: no idle model was loaded{rest}");
    }
    let (vram, ram) = model_bytes(&r.unloaded);
    let freed = match amounts(vram, ram) {
        a if a.is_empty() => a,
        a => format!(", freed {a}"),
    };
    format!(
        "Unloaded {}{freed}{rest}",
        counted(r.unloaded.len(), "model")
    )
}

fn cleared_text(r: &ClearReport) -> String {
    let kept = r.after.results.entries;
    let rest = if kept > 0 {
        format!(". {} a running job needs stay", counted(kept, "result"))
    } else {
        String::new()
    };
    if r.entries == 0 {
        return format!("Clear Results: there was nothing to clear{rest}");
    }
    let freed = match amounts(r.vram_bytes, r.ram_bytes) {
        a if a.is_empty() => a,
        a => format!(", freed {a}"),
    };
    format!(
        "Cleared {}{freed}. The next run computes its steps again{rest}",
        counted(r.entries, "cached result")
    )
}

impl Shell {
    /// Says what a memory command did: the notice line, the Log, the card.
    fn memory_said(&mut self, text: String, ink: tk::ColorRole, cx: &mut Context<Self>) {
        let severity = if ink == tk::ColorRole::Error {
            Severity::Error
        } else {
            Severity::Info
        };
        self.bridge
            .update(cx, |b, cx| b.note(severity, "memory", text.clone(), cx));
        self.memory.note = Some((text.clone(), ink));
        self.tell(text, cx);
    }

    /// The memory picture right now, without waiting for the next engine change.
    fn memory_refresh(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        rt::call(
            cx,
            async move { engine.model_state().await },
            |this, state, cx| {
                if let Ok(state) = state {
                    this.bridge.update(cx, |b, cx| b.set_memory(state, cx));
                }
            },
        );
    }

    /// Run > Free VRAM: models not in use leave the accelerator for RAM; the pinned ones stay.
    pub(crate) fn free_vram(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        rt::call(
            cx,
            async move { engine.free_vram(FreeMode::Offload, None).await },
            |this, result, cx| {
                match result {
                    Ok(report) if report.before.is_none() => this.memory_said(
                        "Free VRAM: no model worker is running, nothing is on the accelerator"
                            .into(),
                        tk::ColorRole::Muted,
                        cx,
                    ),
                    Ok(report) if report.moved.is_empty() => this.memory_said(
                        "Free VRAM: no model was on the accelerator that could move".into(),
                        tk::ColorRole::Muted,
                        cx,
                    ),
                    Ok(report) => {
                        let after = report
                            .after
                            .map(|a| format!("; {} free of {}", gib(a.free()), gib(a.total)))
                            .unwrap_or_default();
                        // Labels are model file names with their folder; the message names the files only.
                        let moved: Vec<&str> = report
                            .moved
                            .iter()
                            .map(|m| m.rsplit('/').next().unwrap_or(m))
                            .collect();
                        this.memory_said(
                            format!(
                                "Freed {} of VRAM: {} moved to RAM{after}",
                                gib(report.freed_bytes),
                                moved.join(", ")
                            ),
                            tk::ColorRole::Foreground,
                            cx,
                        );
                    }
                    Err(e) => {
                        this.memory_said(format!("Free VRAM failed: {e}"), tk::ColorRole::Error, cx)
                    }
                }
                this.memory_refresh(cx);
            },
        );
    }

    /// Run > Unload All Models: every model not in use leaves the workers, kept-loaded ones included.
    pub(crate) fn unload_all_models(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        rt::call(
            cx,
            async move { engine.unload_all().await },
            |this, result, cx| {
                match result {
                    Ok(report) => {
                        let ink = if report.unloaded.is_empty() {
                            tk::ColorRole::Muted
                        } else {
                            tk::ColorRole::Foreground
                        };
                        this.memory_said(unloaded_text(&report), ink, cx);
                    }
                    Err(e) => this.memory_said(
                        format!("Unload All Models failed: {e}"),
                        tk::ColorRole::Error,
                        cx,
                    ),
                }
                this.memory_refresh(cx);
            },
        );
    }

    /// Run > Clear Results: the results kept for the next run go; those a running job needs stay.
    pub(crate) fn clear_results(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        rt::call(
            cx,
            async move { engine.clear_results().await },
            |this, result, cx| {
                match result {
                    Ok(report) => {
                        let ink = if report.entries == 0 {
                            tk::ColorRole::Muted
                        } else {
                            tk::ColorRole::Foreground
                        };
                        this.memory_said(cleared_text(&report), ink, cx);
                    }
                    Err(e) => this.memory_said(
                        format!("Clear Results failed: {e}"),
                        tk::ColorRole::Error,
                        cx,
                    ),
                }
                this.memory_refresh(cx);
            },
        );
    }

    /// The Unload button of one resident model.
    pub(crate) fn unload_resident(
        &mut self,
        env: String,
        key: String,
        label: String,
        cx: &mut Context<Self>,
    ) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        self.memory.unloading.insert((env.clone(), key.clone()));
        cx.notify();
        let ids = (env.clone(), key.clone());
        rt::call(
            cx,
            async move { engine.unload_model(env, key).await },
            move |this, result, cx| {
                this.memory.unloading.remove(&ids);
                match result {
                    Ok(()) => {
                        this.memory_said(format!("Unloaded {label}"), tk::ColorRole::Foreground, cx)
                    }
                    Err(e) => this.memory_said(
                        format!("Could not unload {label}: {e}"),
                        tk::ColorRole::Error,
                        cx,
                    ),
                }
                this.memory_refresh(cx);
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;
    use graft_core::Residency;
    use graft_engine::ResultsUse;

    fn model(tier: Tier, gb: u64) -> ResidentModel {
        ResidentModel {
            env: "e".into(),
            key: gb.to_string(),
            label: "m".into(),
            arch: None,
            tier,
            bytes: gb * 1_000_000_000,
            in_use: false,
            residency: Residency::Auto,
        }
    }

    fn after(models: Vec<ResidentModel>, entries: usize, mb: u64) -> MemoryState {
        MemoryState {
            models,
            results: ResultsUse {
                entries,
                ram_bytes: mb * 1_000_000,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn unload_says_what_went_and_what_stays() {
        let mut r = UnloadReport {
            unloaded: vec![
                model(Tier::Gpu, 6),
                model(Tier::Cpu, 2),
                model(Tier::Mmap, 9),
            ],
            after: after(vec![model(Tier::Gpu, 1)], 120, 5300),
        };
        assert_eq!(
            unloaded_text(&r),
            "Unloaded 3 models, freed 6.0 GB of VRAM and 2.0 GB of RAM. Still held: 1 model (1.0 GB of VRAM), 120 cached results (5.3 GB of RAM)"
        );
        r.unloaded.clear();
        r.after = after(Vec::new(), 0, 0);
        assert_eq!(
            unloaded_text(&r),
            "Unload All Models: no idle model was loaded"
        );
    }

    #[test]
    fn clear_says_what_went_and_what_stays() {
        let mut r = ClearReport {
            entries: 1,
            ram_bytes: 47_000_000,
            vram_bytes: 0,
            after: after(Vec::new(), 0, 0),
        };
        assert_eq!(
            cleared_text(&r),
            "Cleared 1 cached result, freed 47 MB of RAM. The next run computes its steps again"
        );
        r.entries = 0;
        r.after = after(Vec::new(), 2, 90);
        assert_eq!(
            cleared_text(&r),
            "Clear Results: there was nothing to clear. 2 results a running job needs stay"
        );
    }
}
