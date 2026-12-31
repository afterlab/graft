//! The status bar's readings: VRAM and RAM as a label, a thin neutral bar and "used / total", and the GPU's
//! use (temperature and power are in the card). The digits keep their width, so nothing moves as values change; a memory
//! that is nearly full turns bright. Hovering opens the resident-model card (`card`); a click pins it open.

use gpui_kit::*;
use graft_engine::MemUse;
use graft_tokens::{self as tk, breakpoints};

use super::{Over, card_label, gib, nearly_full};
use crate::chrome;
use crate::shell::Shell;
use crate::theme;

/// "21.1 / 24 GB", the used part padded to the width it has when the memory is full. A graphics card has the size it is
/// sold with, RAM what the system counts.
fn reading(m: MemUse, card: bool) -> String {
    let (used, full) = (gib(m.used), gib(m.total));
    let used = used.trim_end_matches(" GB");
    let total = if card {
        card_label(m.total)
    } else {
        full.clone()
    };
    format!("{used:>width$} / {total}", width = full.len() - " GB".len())
}

/// One memory: its name, a bar (when there is room) and the numbers; "—" while the engine has no figure.
fn meter(name: &'static str, m: Option<MemUse>, card: bool, bar: bool) -> Div {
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
    let text = reading(m, card);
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
        let state = self.memory_state(cx);
        let (vram, ram) = (state.vram, state.ram);
        self.start_gpu_poll(cx);
        let bars = width >= breakpoints::STATUS_BARS;
        // The first device; the card has a row for each.
        let gpu = self.memory.gpu.first().map(|g| {
            let text = format!("{:>3}%", g.util);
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
            .child(meter("VRAM", vram, true, bars))
            .children((width >= breakpoints::STATUS_RAM).then(|| meter("RAM", ram, false, bars)))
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

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn a_card_reads_as_it_is_sold() {
        let of = |used: u64, total: u64| MemUse { used, total };
        assert_eq!(reading(of(3 << 29, 24_564 << 20), true), " 1.5 / 24 GB");
        assert_eq!(reading(of(15 << 30, 16_311 << 20), true), "15.0 / 16 GB");
        assert_eq!(reading(of(21 << 30, 64_120 << 20), false), "21.0 / 62.6 GB");
    }
}
