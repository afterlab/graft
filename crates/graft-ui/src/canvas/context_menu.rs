//! The canvas context menu's levels, on the shared menu kit (`menu`): a submenu opens BESIDE its
//! parent and never replaces it, hovering opens it after a short delay, a safe triangle keeps it
//! open, Right and Left move between levels, every row reserves the icon column. This file maps
//! the canvas `Command`s onto the kit's rows and draws the node card of the "Add Node" cascade.

use std::ops::{Deref, DerefMut};

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{ColorRole, Elevation, Radius, Size, Space, TypeRole};

use super::context::Command;
use super::menu_tree::CatTree;
use super::view::CanvasView;
use crate::menu::{self, Entry, Hover, Level, Spec, Stack, margin, overlap};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// The open context menu: its levels, the category tree behind "Add Node" (built when the
/// canvas menu opens) and whether Paste has something to paste.
pub struct ContextMenu {
    pub stack: Stack<Command>,
    pub tree: CatTree,
    pub paste: bool,
    /// The assets "Add to Asset" names, as they were when the menu opened.
    pub assets: Vec<(graft_types::AssetId, String)>,
}

impl Deref for ContextMenu {
    type Target = Stack<Command>;
    fn deref(&self) -> &Self::Target {
        &self.stack
    }
}

impl DerefMut for ContextMenu {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.stack
    }
}

impl Entry for Command {
    fn separator() -> Self {
        Command::Separator
    }
    fn opens_submenu(self) -> bool {
        Command::opens_submenu(self)
    }
}

impl CanvasView {
    /// What a row shows for `cmd`.
    pub(super) fn spec(&self, cmd: Command, tree: &CatTree) -> Spec {
        if cmd == Command::Separator {
            return Spec::separator();
        }
        Spec { label: self.command_label(cmd, tree), shortcut: cmd.shortcut(), mark: self.mark(cmd), submenu: cmd.opens_submenu(), separator: false, enabled: self.command_enabled(cmd) }
    }

    /// A level for `items`: the root at `at`, or beside `parent`'s row `row`.
    pub(super) fn layout_level(&self, items: Vec<Command>, at: Point<Pixels>, parent: Option<(&Level<Command>, usize)>, prefer_left: bool, window: menu::Size2, tree: &CatTree) -> Level<Command> {
        let specs: Vec<Spec> = items.iter().map(|c| self.spec(*c, tree)).collect();
        menu::layout(items, &specs, at, parent, prefer_left, window)
    }

    /// Opens the submenu of row `row` of level `depth` beside it (replacing deeper levels).
    pub(super) fn open_submenu(&mut self, depth: usize, row: usize, first: bool, cx: &mut Context<Self>) {
        let Some(menu) = self.context.as_ref() else { return };
        let Some(cmd) = menu.levels.get(depth).and_then(|l| l.items.get(row)).copied().filter(|c| c.opens_submenu()) else { return };
        let items = self.submenu_items(cmd);
        if items.is_empty() {
            return;
        }
        let menu = self.context.as_ref().expect("checked above");
        let child = self.layout_level(items, menu.at, Some((&menu.levels[depth], row)), menu.prefer_left(depth), menu.window, &menu.tree);
        self.context.as_mut().expect("checked above").stack.push_child(depth, row, child, first);
        self.log_menu();
        cx.notify();
    }

    /// The pointer moved over row `row` of level `depth`.
    fn menu_hover(&mut self, depth: usize, row: usize, pos: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(menu) = self.context.as_mut() else { return };
        match menu.stack.hover(depth, row, pos) {
            Hover::Same => {}
            Hover::Moved => cx.notify(),
            Hover::Opens(seq) => {
                menu::after_delay(cx, seq, |view, seq, cx| {
                    if let Some((depth, row)) = view.context.as_ref().and_then(|m| m.due(seq)) {
                        view.open_submenu(depth, row, false, cx);
                    }
                });
                cx.notify();
            }
        }
    }

    fn menu_row(&self, depth: usize, i: usize, cmd: Command, lit: bool, cx: &mut Context<Self>) -> AnyElement {
        let Some(menu) = self.context.as_ref() else { return menu::separator() };
        let spec = self.spec(cmd, &menu.tree);
        if spec.separator {
            return menu::separator();
        }
        menu::row(ElementId::NamedInteger("context-item".into(), (depth as u64) << 16 | i as u64), &spec, lit)
            .on_mouse_move(cx.listener(move |this, e: &MouseMoveEvent, _, cx| this.menu_hover(depth, i, e.position, cx)))
            .on_click(cx.listener(move |this, _, window, cx| this.run_row(depth, i, window, cx)))
            .into_any_element()
    }

    fn level_element(&self, depth: usize, level: &Level<Command>, cx: &mut Context<Self>) -> AnyElement {
        let menu = self.context.as_ref().expect("a level exists only inside a menu");
        let rows: Vec<AnyElement> = level.items.iter().enumerate().map(|(i, &cmd)| self.menu_row(depth, i, cmd, level.highlight == Some(i), cx)).collect();
        let body = menu::body(ElementId::NamedInteger("canvas-context".into(), depth as u64), level).children(rows).on_mouse_down_out(cx.listener(|this, e: &MouseDownEvent, window, cx| {
            if !this.context.as_ref().is_some_and(|m| m.contains(e.position)) {
                this.close_context(window, cx);
            }
        }));
        let body = if depth == 0 {
            body.key_context("CanvasMenu").track_focus(&menu.focus).on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| this.context_key(e, window, cx)))
        } else {
            body
        };
        menu::place(depth, level, body)
    }

    /// The hover card of a node in the "Add Node" cascade: its description and ports.
    fn entry_card(&self, level: &Level<Command>, entry: usize) -> Option<AnyElement> {
        let menu = self.context.as_ref()?;
        let entries = self.editor.catalog().entries();
        let spec = &entries.get(entry)?.spec;
        let w = px_size(Size::PanelMinWidth);
        let right = level.origin.x + level.size.width + overlap();
        let x = if right + w <= menu.window.width - margin() { right } else { (level.origin.x - w - overlap()).max(margin()) };
        let ports = |list: &mut dyn Iterator<Item = String>| list.collect::<Vec<_>>().join(", ");
        // Each port by its label, with its type in plain words only when the label does not already say it.
        let shown = |label: String, ty: String| if label == ty { label } else { format!("{label} ({ty})") };
        let ins = ports(&mut spec.inputs.iter().filter(|p| !p.advanced).map(|p| shown(crate::display::port(p.name.as_str(), p.label.as_deref()), crate::display::type_name(&p.ty, !p.constraints.choices.is_empty()))));
        let outs = ports(&mut spec.outputs.iter().map(|p| shown(crate::display::port(p.name.as_str(), p.label.as_deref()), crate::display::type_name(&p.ty, false))));
        let line = |label: &'static str, text: String| {
            div().flex().gap(px_space(Space::S)).type_role(TypeRole::UiSmall).child(div().w(px_size(Size::ContextLabelColumn)).flex_none().text_color(theme::color(ColorRole::Muted)).child(label)).child(div().flex_1().min_w_0().child(text))
        };
        let body = div()
            .id("canvas-entry-card")
            .occlude()
            .w(w)
            .p(px_space(Space::S))
            .flex()
            .flex_col()
            .gap(px_space(Space::Xs))
            .rounded(px_radius(Radius::Medium))
            .bg(theme::color(ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(ColorRole::Border))
            .elevation(Elevation::Popup)
            .text_color(theme::color(ColorRole::Foreground))
            .child(div().type_role(TypeRole::UiSmallStrong).child(crate::display::title(&spec.title)))
            .child(div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(crate::display::prose(&spec.description, &super::project::port_ids(spec))))
            .when(!ins.is_empty(), |d| d.child(line("Inputs", ins)))
            .when(!outs.is_empty(), |d| d.child(line("Outputs", outs)));
        Some(deferred(anchored().position(point(x, level.origin.y)).snap_to_window_with_margin(margin()).child(body)).with_priority(9).into_any_element())
    }

    pub(super) fn context_element(&self, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let Some(menu) = self.context.as_ref() else { return Vec::new() };
        let mut out: Vec<AnyElement> = menu.levels.iter().enumerate().map(|(d, l)| self.level_element(d, l, cx)).collect();
        if let Some(level) = menu.levels.last()
            && let Some(Command::Entry(ix)) = level.highlight.map(|h| level.items[h])
            && let Some(card) = self.entry_card(level, ix)
        {
            out.push(card);
        }
        out
    }
}
