//! Preferences > Performance: the attention backend and torch.compile mode workers start with
//! (`[workers] attention` / `compile`, handed to the next worker as `GRAFT_ATTENTION` / `GRAFT_COMPILE`) and
//! the step previews (`[preview]` method, interval and size, used by the next node that samples).

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::*;
use graft_core::config::{PreviewSection, WorkersSection};
use graft_tokens as tk;

use super::rows::{Row, choice, section};
use super::{PrefsWindow, store};

const ATTENTION: [(&str, &str); 5] = [("auto", "Automatic"), ("sdpa", "PyTorch"), ("sdpa_flash", "PyTorch, flash only"), ("sage", "SageAttention"), ("flash", "FlashAttention")];
const COMPILE: [(&str, &str); 3] = [("off", "Off"), ("blocks", "Repeated blocks"), ("full", "Whole network")];
const METHOD: [(&str, &str); 3] = [("latent_rgb", "Fast"), ("taesd", "TAESD"), ("none", "Off")];
const INTERVAL: [(u32, &str); 4] = [(100, "100 ms"), (250, "250 ms"), (500, "500 ms"), (1000, "1 s")];
const SIZE: [(u32, &str); 4] = [(192, "192 px"), (320, "320 px"), (512, "512 px"), (768, "768 px")];

/// What the page shows: the values in the file, updated as the user picks.
pub(super) struct Performance {
    workers: WorkersSection,
    preview: PreviewSection,
    /// The worker row changed last, while a worker may still run with the setting before.
    changed: Option<&'static str>,
}

impl Performance {
    pub fn of(config: Option<&graft_core::Config>) -> Self {
        let (workers, preview) = config.map(|c| (c.workers.clone(), c.preview.clone())).unwrap_or_default();
        Self { workers, preview, changed: None }
    }
}

/// A dropdown over (value, label) pairs; a value of the file that is not among them shows as it is.
fn pick<T: PartialEq + Copy + ToString + 'static>(row: Row, all: &'static [(T, &'static str)], now: T, set: impl Fn(&mut PrefsWindow, T, &mut Context<PrefsWindow>) + 'static) -> Row {
    let mut choices: Vec<_> = all.iter().map(|(v, label)| choice(*label, *v == now)).collect();
    if !choices.iter().any(|c| c.on) {
        choices.push(choice(now.to_string(), true));
    }
    row.dropdown(choices, move |this, i, cx| {
        if let Some((v, _)) = all.get(i) {
            set(this, *v, cx);
        }
    })
}

impl PrefsWindow {
    pub(super) fn performance_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let (w, p) = (&self.perf.workers, &self.perf.preview);
        // A name of the file outside the list is shown through a static slice of the list's own type.
        let known = |all: &'static [(&'static str, &'static str)], now: &str| all.iter().map(|(v, _)| *v).find(|v| *v == now).unwrap_or("custom");
        let speed = [
            pick(
                self.worker_row("attention", "Attention", "Automatic uses SageAttention when it is installed and the call supports it, else PyTorch's own.", cx).words("sdpa flash sage xformers speed backend"),
                &ATTENTION,
                known(&ATTENTION, &w.attention),
                |this, name, cx| this.set_worker("attention", name, cx),
            ),
            pick(
                self.worker_row("compile", "Compile models", "torch.compile, for repeated blocks or the whole network. The first run after a change is slower.", cx).words("torch.compile speed jit"),
                &COMPILE,
                known(&COMPILE, &w.compile),
                |this, name, cx| this.set_worker("compile", name, cx),
            ),
        ];
        let previews = [
            pick(
                self.row("preview-method", "Step previews", "TAESD is sharper and needs its decoder file in a model folder; without it the fast preview is shown.", cx).words("live preview sampling latent taesd"),
                &METHOD,
                known(&METHOD, &p.method),
                |this, name, cx| this.set_preview("preview-method", "method", name, |p| p.method = name.into(), cx),
            ),
            pick(self.row("preview-interval", "Preview interval", "The least time between two previews of a node.", cx).words("live preview speed"), &INTERVAL, p.interval_ms, |this, ms, cx| {
                this.set_preview("preview-interval", "interval_ms", i64::from(ms), |p| p.interval_ms = ms, cx)
            }),
            pick(self.row("preview-size", "Preview size", "The long side of a preview.", cx).words("live preview resolution"), &SIZE, p.size, |this, px, cx| this.set_preview("preview-size", "size", i64::from(px), |p| p.size = px, cx)),
        ];
        vec![section("Speed", speed), section("Previews while sampling", previews)]
    }

    /// A setting a worker reads at its start: while one runs with the setting before, the row says so and
    /// offers the restart.
    fn worker_row(&self, id: &'static str, title: &'static str, about: &'static str, cx: &Context<Self>) -> Row {
        let row = self.row(id, title, about, cx);
        if self.perf.changed != Some(id) || !self.engine(cx).is_some_and(|e| e.workers_running()) {
            return row;
        }
        row.note("Restart to apply: Python still runs with the setting before. Its models are loaded again.", tk::ColorRole::Warn).button("Restart Python", !self.busy, move |this, _, cx| this.restart_workers(id, cx))
    }

    fn set_worker(&mut self, row: &'static str, name: &'static str, cx: &mut Context<Self>) {
        match row {
            "attention" => self.perf.workers.attention = name.into(),
            _ => self.perf.workers.compile = name.into(),
        }
        self.perf.changed = Some(row);
        self.save_config(row, cx, |doc| store::set(doc, "workers", row, toml_edit::value(name)));
        if let Some(engine) = self.engine(cx) {
            engine.set_worker_env(&self.perf.workers);
        }
    }

    fn set_preview(&mut self, row: &'static str, key: &'static str, value: impl Into<toml_edit::Value>, change: impl FnOnce(&mut PreviewSection), cx: &mut Context<Self>) {
        change(&mut self.perf.preview);
        self.save_config(row, cx, |doc| store::set(doc, "preview", key, toml_edit::value(value)));
        if let Some(engine) = self.engine(cx) {
            engine.set_preview(&self.perf.preview);
        }
    }

    fn restart_workers(&mut self, row: &'static str, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        self.busy = true;
        cx.notify();
        crate::rt::call(cx, async move { engine.restart_workers().await }, move |this, done, cx| {
            this.busy = false;
            match done {
                Ok(()) => {
                    this.perf.changed = None;
                    this.said.remove(row);
                    cx.notify();
                }
                Err(e) => this.say(row, e, tk::ColorRole::Warn, cx),
            }
        });
    }
}
