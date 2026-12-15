//! The status bar's readings: VRAM and RAM as a label, a thin neutral bar and "used / total", and the GPU's
//! use, temperature and power. The digits keep their width, so nothing moves as values change; a memory
//! that is nearly full turns bright. Hovering opens the resident-model card (`card`); a click pins it open.

use gpui_kit::*;
use graft_engine::MemUse;
use graft_tokens::{self as tk, breakpoints};

use super::{Over, nearly_full};
use crate::chrome;
use crate::shell::Shell;
use crate::theme;

/// "21.1 / 25.8 GB", the used part padded to the width of the total.
fn reading(m: MemUse) -> String {
    let total = format!("{:.1}", m.total as f64 / 1e9);
    let used = format!("{:.1}", m.used as f64 / 1e9);
    format!("{used:>width$} / {total} GB", width = total.len())
}

/// One memory: its name, a bar (when there is room) and the numbers; "—" while the engine has no figure.
fn meter(name: &'static str, m: Option<MemUse>, bar: bool) -> Div {
    let row = div()
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .child(chrome::status_text(name));
    let Some(m) = m else {
        return row.child(chrome::status_value("—"));
    };
    let ink = if nearly_full(m.used, m.total) {
        tk::ColorRole::Foreground
    } else {
        tk::ColorRole::Muted
    };
    let fraction = (m.used as f32 / m.total.max(1) as f32).clamp(0.0, 1.0);
    let text = reading(m);
    let chars = text.chars().count();
    row.children(bar.then(|| {
        div()
            .w(theme::px_size(tk::Size::MemoryBarWidth))
            .h(theme::px_size(tk::Size::StatusProgressHeight))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::ChromeLit))
            .overflow_hidden()
            .child(div().h_full().w(relative(fraction)).bg(theme::color(ink)))
    }))
    .child(chrome::status_reading(text, chars, ink))
}

impl Shell {
    pub(crate) fn memory_segment(
        &self,
        width: f32,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let (vram, ram) = self
            .bridge
            .read(cx)
            .memory()
            .map(|m| (m.vram, m.ram))
            .unwrap_or_default();
        self.start_gpu_poll(cx);
        let bars = width >= breakpoints::STATUS_BARS;
        // The first device; the card has a row for each.
        let gpu = self.memory.gpu.first().map(|g| {
            let mut text = format!("{:>3}%", g.util);
            if width >= breakpoints::STATUS_TEMPERATURE {
                text.push_str(&format!(" {:>2}°C", g.temp_c));
            }
            if let Some(w) = g.power_w.filter(|_| width >= breakpoints::STATUS_POWER) {
                text.push_str(&format!(" {w:>3} W"));
            }
            let chars = text.chars().count();
            div()
                .flex_none()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(chrome::status_text("GPU"))
                .child(chrome::status_reading(text, chars, tk::ColorRole::Muted))
        });
        let anchor = self.memory.anchor.clone();
        div()
            .id("memory-segment")
            .relative()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::L))
            .cursor_pointer()
            .child(meter("VRAM", vram, bars))
            .children((width >= breakpoints::STATUS_RAM).then(|| meter("RAM", ram, bars)))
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
