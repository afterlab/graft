//! Preferences > Performance: the attention backend and torch.compile mode workers start with
//! (`[workers] attention` / `compile`, handed to the next worker as `GRAFT_ATTENTION` / `GRAFT_COMPILE`) and
//! the step previews (`[preview]` method, interval and size, used from the next start).

use gpui_kit::*;
use graft_tokens as tk;

use super::ui::{group, heading, note, row, segment};
use super::{PrefsWindow, store};
use crate::theme;

const ATTENTION: [&str; 5] = ["auto", "sdpa", "sdpa_flash", "sage", "flash"];
const COMPILE: [&str; 3] = ["off", "blocks", "full"];
const METHOD: [(&str, &str); 3] = [("latent_rgb", "Fast"), ("taesd", "TAESD"), ("none", "Off")];
const INTERVAL: [(u32, &str); 4] = [
    (100, "100 ms"),
    (250, "250 ms"),
    (500, "500 ms"),
    (1000, "1 s"),
];
const SIZE: [(u32, &str); 4] = [
    (192, "192 px"),
    (320, "320 px"),
    (512, "512 px"),
    (768, "768 px"),
];

/// What the page shows: the values in the file, updated as the user picks.
#[derive(Clone, PartialEq)]
pub(crate) struct Performance {
    pub attention: String,
    pub compile: String,
    pub method: String,
    pub interval_ms: u32,
    pub size: u32,
}

impl Performance {
    pub fn read(config: Option<&graft_core::Config>) -> Self {
        let (w, p) = config
            .map(|c| (c.workers.clone(), c.preview.clone()))
            .unwrap_or_else(|| (Default::default(), Default::default()));
        Self {
            attention: w.attention,
            compile: w.compile,
            method: p.method,
            interval_ms: p.interval_ms,
            size: p.size,
        }
    }
}

impl PrefsWindow {
    fn choose(
        &mut self,
        what: &'static str,
        table: &'static str,
        key: &'static str,
        item: toml_edit::Item,
        change: impl FnOnce(&mut Performance),
        cx: &mut Context<Self>,
    ) {
        change(&mut self.perf);
        self.save_config(cx, what, |doc| store::set(doc, table, key, item));
        // Workers started from now on get the attention and compile settings at once.
        if let Some(engine) = self.engine(cx) {
            let mut workers = engine.config.workers.clone();
            workers.attention = self.perf.attention.clone();
            workers.compile = self.perf.compile.clone();
            engine.set_worker_env(&workers);
        }
    }

    pub(super) fn performance_page(&mut self, cx: &mut Context<Self>) -> Div {
        let p = self.perf.clone();
        let gap = theme::px_space(tk::Space::Xxs);
        let mut attention = div().flex().flex_wrap().gap(gap);
        for (i, name) in ATTENTION.into_iter().enumerate() {
            attention = attention.child(
                segment(("prefs-attention", i), name, p.attention == name).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.choose(
                            "attention backend (new workers)",
                            "workers",
                            "attention",
                            toml_edit::value(name),
                            |s| s.attention = name.into(),
                            cx,
                        )
                    },
                )),
            );
        }
        let mut compile = div().flex().gap(gap);
        for (i, name) in COMPILE.into_iter().enumerate() {
            compile = compile.child(
                segment(("prefs-compile", i), name, p.compile == name).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.choose(
                            "torch.compile (new workers)",
                            "workers",
                            "compile",
                            toml_edit::value(name),
                            |s| s.compile = name.into(),
                            cx,
                        )
                    },
                )),
            );
        }
        let mut method = div().flex().gap(gap);
        for (i, (name, label)) in METHOD.into_iter().enumerate() {
            method = method.child(
                segment(("prefs-preview-method", i), label, p.method == name).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.choose(
                            "preview method (used from the next start)",
                            "preview",
                            "method",
                            toml_edit::value(name),
                            |s| s.method = name.into(),
                            cx,
                        )
                    }),
                ),
            );
        }
        let mut interval = div().flex().gap(gap);
        for (i, (ms, label)) in INTERVAL.into_iter().enumerate() {
            interval = interval.child(
                segment(("prefs-preview-interval", i), label, p.interval_ms == ms).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.choose(
                            "preview interval (used from the next start)",
                            "preview",
                            "interval_ms",
                            toml_edit::value(i64::from(ms)),
                            |s| s.interval_ms = ms,
                            cx,
                        )
                    }),
                ),
            );
        }
        let mut size = div().flex().gap(gap);
        for (i, (px, label)) in SIZE.into_iter().enumerate() {
            size = size.child(
                segment(("prefs-preview-size", i), label, p.size == px).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.choose(
                            "preview size (used from the next start)",
                            "preview",
                            "size",
                            toml_edit::value(i64::from(px)),
                            |s| s.size = px,
                            cx,
                        )
                    },
                )),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Performance", "Worker settings. A running worker keeps what it started with."))
            .child(
                group("Speed")
                    .child(row("Attention", attention))
                    .child(note("auto uses SageAttention when it is installed and the call supports it, else PyTorch's own.", tk::ColorRole::Faint))
                    .child(row("torch.compile", compile))
                    .child(note("blocks compiles one instance per repeated block; full the whole network. The first run after a change is slower.", tk::ColorRole::Faint)),
            )
            .child(
                group("Previews while sampling")
                    .child(row("Method", method))
                    .child(note("TAESD needs its decoder file in a models folder; without it the fast preview is shown.", tk::ColorRole::Faint))
                    .child(row("Interval", interval))
                    .child(row("Size", size)),
            )
    }
}
