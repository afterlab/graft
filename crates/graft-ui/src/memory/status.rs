//! The status bar's memory segment: VRAM and RAM as a label, a thin bar and "used / total". Hovering it opens
//! the resident-model card (`card`); a click pins the card open.

use gpui_kit::*;
use graft_engine::MemUse;
use graft_tokens::{self as tk, breakpoints::Breakpoint};

use super::{Over, gib, pressure};
use crate::chrome;
use crate::shell::Shell;
use crate::theme;
use crate::widgets::progress_bar;

/// One reading: its name, a bar and the numbers; "—" while the engine has no figure for it.
fn meter(name: &'static str, reading: Option<MemUse>, compact: bool) -> Div {
    let row = div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xs))
        .child(chrome::status_text(name));
    let Some(m) = reading else {
        return row.child(chrome::status_value("—").text_color(theme::color(tk::ColorRole::Faint)));
    };
    let bar = div()
        .w(theme::px_size(tk::Size::MemoryBarWidth))
        .child(progress_bar(
            m.used as f32 / m.total.max(1) as f32,
            pressure(m.used, m.total),
        ));
    let text = if compact {
        format!("{:.1}/{:.0}", m.used as f64 / 1e9, m.total as f64 / 1e9)
    } else {
        format!("{} / {}", gib(m.used), gib(m.total))
    };
    row.children((!compact).then_some(bar))
        .child(chrome::status_value(text).text_color(theme::color(tk::ColorRole::Foreground)))
}

impl Shell {
    pub(crate) fn memory_segment(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let (vram, ram) = self
            .bridge
            .read(cx)
            .memory()
            .map(|m| (m.vram, m.ram))
            .unwrap_or_default();
        self.start_gpu_poll(cx);
        let compact = self.breakpoint != Breakpoint::Wide;
        // The first device; the card has a row for each.
        let gpu = self.memory.gpu.first().map(|g| {
            let power = g
                .power_w
                .filter(|_| !compact)
                .map(|w| format!(" {w} W"))
                .unwrap_or_default();
            let text = format!("{}% {}°C{power}", g.util, g.temp_c);
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(chrome::status_text("GPU"))
                .child(
                    chrome::status_value(text).text_color(theme::color(tk::ColorRole::Foreground)),
                )
        });
        let anchor = self.memory.anchor.clone();
        div()
            .id("memory-segment")
            .relative()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::M))
            .cursor_pointer()
            .child(meter("VRAM", vram, compact))
            .child(meter("RAM", ram, compact))
            .children(gpu)
            .child(
                canvas(move |bounds, _, _| anchor.set(bounds), |_, _, _, _| {})
                    .absolute()
                    .inset_0(),
            )
            .on_hover(
                cx.listener(|this, over: &bool, _, cx| this.memory_hover(Over::Segment, *over, cx)),
            )
            .on_click(cx.listener(|this, _, _, cx| this.memory_toggle_pin(cx)))
    }
}
