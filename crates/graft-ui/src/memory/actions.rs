//! The memory commands: Free VRAM and Unload All Models (Run menu, the card's footer) and one model's
//! Unload button. Each asks the engine off the UI thread, then says what happened in the notice line, the
//! Log and the card.

use gpui_kit::*;
use graft_core::FreeMode;
use graft_tokens as tk;

use super::{gib, size_text};
use crate::bridge::Severity;
use crate::rt;
use crate::shell::Shell;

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
                            tk::ColorRole::Ok,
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
        let (count, bytes) = self
            .bridge
            .read(cx)
            .memory()
            .map(|m| {
                (
                    m.models.len(),
                    m.models.iter().map(|r| r.bytes).sum::<u64>(),
                )
            })
            .unwrap_or((0, 0));
        rt::call(
            cx,
            async move { engine.unload_all().await },
            move |this, result, cx| {
                match result {
                    Ok(()) if count == 0 => this.memory_said(
                        "Unload All Models: no model was loaded".into(),
                        tk::ColorRole::Muted,
                        cx,
                    ),
                    Ok(()) => this.memory_said(
                        format!(
                            "Unloaded all models that were not in use ({count} model{}, {})",
                            if count == 1 { "" } else { "s" },
                            size_text(bytes)
                        ),
                        tk::ColorRole::Ok,
                        cx,
                    ),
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
                    Ok(()) => this.memory_said(format!("Unloaded {label}"), tk::ColorRole::Ok, cx),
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
