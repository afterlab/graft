//! Preferences > Performance: the memory (`memory`), the attention backend and torch.compile mode workers start with
//! (`[workers] attention` / `compile`, handed to the next worker as `GRAFT_ATTENTION` / `GRAFT_COMPILE`) and
//! the step previews (`[preview]` method, interval and size, used by the next node that samples).

use gpui_kit::*;
use graft_core::config::{CacheSection, PreviewSection, WorkersSection};
use graft_tokens as tk;
use std::collections::BTreeSet;

use super::rows::{Row, Section, choice, section};
use super::{PrefsWindow, store};

const ATTENTION: [(&str, &str); 5] = [("auto", "Automatic"), ("sdpa", "PyTorch"), ("sdpa_flash", "PyTorch, flash only"), ("sage", "SageAttention"), ("flash", "FlashAttention")];
const COMPILE: [(&str, &str); 3] = [("off", "Off"), ("blocks", "Repeated blocks"), ("full", "Whole network")];
const METHOD: [(&str, &str); 3] = [("latent_rgb", "Fast"), ("taesd", "TAESD"), ("none", "Off")];
const INTERVAL: [(u32, &str); 4] = [(100, "100 ms"), (250, "250 ms"), (500, "500 ms"), (1000, "1 s")];
const SIZE: [(u32, &str); 4] = [(192, "192 px"), (320, "320 px"), (512, "512 px"), (768, "768 px")];

/// What the page shows: the values in the file, updated as the user picks.
pub(super) struct Performance {
    pub workers: WorkersSection,
    pub cache: CacheSection,
    preview: PreviewSection,
    /// The rows changed since Python started, while it may still run with the settings before.
    pub changed: BTreeSet<&'static str>,
}

impl Performance {
    pub fn of(config: Option<&graft_core::Config>) -> Self {
        let (workers, cache, preview) = config.map(|c| (c.workers.clone(), c.cache.clone(), c.preview.clone())).unwrap_or_default();
        Self { workers, cache, preview, changed: BTreeSet::new() }
    }
}

/// A dropdown over (value, label) pairs; a value of the file that is not among them shows as it is.
pub(super) fn pick<T: PartialEq + Copy + ToString + 'static>(row: Row, all: &'static [(T, &'static str)], now: T, set: impl Fn(&mut PrefsWindow, T, &mut Context<PrefsWindow>) + 'static) -> Row {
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
    pub(super) fn performance_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let (w, p) = (&self.perf.workers, &self.perf.preview);
        // A name of the file outside the list is shown through a static slice of the list's own type.
        let known = |all: &'static [(&'static str, &'static str)], now: &str| all.iter().map(|(v, _)| *v).find(|v| *v == now).unwrap_or("custom");
        let (dw, dp) = (WorkersSection::default(), PreviewSection::default());
        let speed = [
            pick(
                self.worker_row("attention", "Attention", "How a model compares the parts of a picture. Automatic takes the fastest that is installed.", cx).words("sdpa flash sage xformers speed backend"),
                &ATTENTION,
                known(&ATTENTION, &w.attention),
                |this, name, cx| this.set_worker("attention", name, cx),
            )
            .reset(w.attention != dw.attention, |this, _, cx| this.set_worker("attention", "auto", cx)),
            pick(
                self.worker_row("compile", "Compile models", "Faster steps with some models. The first run after a change is slower.", cx).words("torch.compile speed jit"),
                &COMPILE,
                known(&COMPILE, &w.compile),
                |this, name, cx| this.set_worker("compile", name, cx),
            )
            .reset(w.compile != dw.compile, |this, _, cx| this.set_worker("compile", "off", cx)),
        ];
        let previews = [
            pick(
                self.row("preview-method", "Step previews", "TAESD is sharper and needs its own small model; without it the fast preview shows.", cx).words("live preview sampling latent taesd"),
                &METHOD,
                known(&METHOD, &p.method),
                |this, name, cx| this.set_preview("preview-method", "method", name, |p| p.method = name.into(), cx),
            )
            .reset(p.method != dp.method, |this, _, cx| {
                let method = PreviewSection::default().method;
                this.set_preview("preview-method", "method", method.clone(), |p| p.method = method, cx)
            }),
            pick(self.row("preview-interval", "Time between previews", "The least time between two previews of a node.", cx).words("live preview speed"), &INTERVAL, p.interval_ms, |this, ms, cx| {
                this.set_preview("preview-interval", "interval_ms", i64::from(ms), |p| p.interval_ms = ms, cx)
            })
            .reset(p.interval_ms != dp.interval_ms, |this, _, cx| {
                let ms = PreviewSection::default().interval_ms;
                this.set_preview("preview-interval", "interval_ms", i64::from(ms), |p| p.interval_ms = ms, cx)
            }),
            pick(self.row("preview-size", "Preview size", "The long side of a preview.", cx).words("live preview resolution"), &SIZE, p.size, |this, px, cx| this.set_preview("preview-size", "size", i64::from(px), |p| p.size = px, cx))
                .reset(p.size != dp.size, |this, _, cx| {
                    let px = PreviewSection::default().size;
                    this.set_preview("preview-size", "size", i64::from(px), |p| p.size = px, cx)
                }),
        ];
        vec![section("Speed", speed), self.memory_section(cx), section("Previews while sampling", previews)]
    }

    /// A setting Python reads at its start: while it runs with the setting before, the row says so. The bar at the bottom
    /// of the window restarts it.
    pub(super) fn worker_row(&self, id: &'static str, title: &'static str, about: &'static str, cx: &Context<Self>) -> Row {
        let row = self.row(id, title, about, cx);
        match self.perf.changed.contains(id) && self.python_runs(cx) {
            true => row.note("Restart needed", tk::ColorRole::Warn),
            false => row,
        }
    }

    fn python_runs(&self, cx: &App) -> bool {
        #[cfg(test)]
        if self.python_on {
            return true;
        }
        self.engine(cx).is_some_and(|e| e.workers_running())
    }

    /// The changed settings Python has not read yet, by name.
    pub(super) fn waits_for_restart(&self, cx: &App) -> Option<String> {
        if self.perf.changed.is_empty() || !self.python_runs(cx) {
            return None;
        }
        let name = |row: &&str| match *row {
            "attention" => "Attention",
            "compile" => "Compile models",
            "memory_mode" => "Models on the graphics card",
            "memory-models" => "Models kept in RAM",
            _ => "RAM for other programs",
        };
        let names: Vec<_> = self.perf.changed.iter().map(name).collect();
        Some(match names.split_last() {
            Some((last, [])) => (*last).to_owned(),
            Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
            None => return None,
        })
    }

    pub(super) fn set_worker(&mut self, row: &'static str, name: &'static str, cx: &mut Context<Self>) {
        match row {
            "attention" => self.perf.workers.attention = name.into(),
            "memory_mode" => self.perf.workers.memory_mode = name.into(),
            _ => self.perf.workers.compile = name.into(),
        }
        self.perf.changed.insert(row);
        self.save_config(row, cx, |doc| store::set(doc, "workers", row, toml_edit::value(name)));
        if let Some(engine) = self.engine(cx) {
            engine.set_worker_env(&self.perf.workers);
            engine.set_memory(&self.perf.workers, &self.perf.cache);
        }
    }

    fn set_preview(&mut self, row: &'static str, key: &'static str, value: impl Into<toml_edit::Value>, change: impl FnOnce(&mut PreviewSection), cx: &mut Context<Self>) {
        change(&mut self.perf.preview);
        self.save_config(row, cx, |doc| store::set(doc, "preview", key, toml_edit::value(value)));
        if let Some(engine) = self.engine(cx) {
            engine.set_preview(&self.perf.preview);
        }
    }

    pub(super) fn restart_workers(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        self.busy = true;
        self.restart_said = None;
        cx.notify();
        crate::rt::call(cx, async move { engine.restart_workers().await }, |this, done, cx| {
            this.busy = false;
            match done {
                Ok(()) => this.perf.changed.clear(),
                Err(why) => this.restart_said = Some(why),
            }
            cx.notify();
        });
    }
}
