//! The context menu's levels. A submenu opens BESIDE its parent (right, or left near the window
//! edge) and never replaces it: the parent stays open with its row lit. Hovering a row with a
//! submenu opens it after a short delay; a "safe triangle" from the pointer to the submenu's near
//! edge keeps it open while the pointer travels across the parent's other rows. Right and Left move
//! between levels. Every row reserves the same icon column, so labels align across all rows;
//! shortcuts sit right-aligned and the submenu chevron at the right edge.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};

use super::context::Command;
use super::menu_tree::CatTree;
use super::view::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// One open menu: the root or a submenu beside its parent.
pub struct Level {
    pub items: Vec<Command>,
    /// The lit row (the pointer's or the keyboard's); a parent keeps the row that opened its child.
    pub highlight: Option<usize>,
    /// Top-left in window px, and the size it was laid out at.
    pub origin: Point<Pixels>,
    pub size: Size2,
    /// The row of the level before this one that opened it.
    pub parent_row: usize,
    pub scroll: ScrollHandle,
}

pub type Size2 = gpui_kit::Size<Pixels>;

pub struct ContextMenu {
    pub at: Point<Pixels>,
    pub levels: Vec<Level>,
    /// The category tree behind "Add Node" (built when the canvas menu opens).
    pub tree: CatTree,
    pub focus: FocusHandle,
    pub window: Size2,
    /// The pointer position before the latest move (the safe triangle's tip).
    pub last: Point<Pixels>,
    /// A submenu row the pointer rests on: (level, row), opened after the delay.
    pub pending: Option<(usize, usize)>,
    pub seq: u64,
}

/// What a menu row shows left of its label: a check, a colour swatch, or nothing.
pub enum Mark {
    None,
    Check(bool),
    Swatch(Option<u8>),
}

/// The space between a menu and the window edge it must not cross.
fn margin() -> Pixels {
    px_space(Space::S)
}

/// The menu border (its hairline).
fn border() -> Pixels {
    px_size(Size::Hairline)
}

/// How far a submenu tucks under its parent's edge.
fn overlap() -> Pixels {
    px_space(Space::Xxs)
}

fn row_height(cmd: Command) -> Pixels {
    if cmd == Command::Separator { px_size(Size::Hairline) + px_space(Space::Xxs) * 2.0 } else { px_size(Size::Control) }
}

/// Top of row `row` relative to the level's origin.
fn row_top(items: &[Command], row: usize) -> Pixels {
    border() + px_space(Space::Xxs) + items[..row].iter().fold(Pixels::ZERO, |y, c| y + row_height(*c))
}

fn content_height(items: &[Command]) -> Pixels {
    row_top(items, items.len()) + px_space(Space::Xxs) + border()
}

/// A level's width: its widest label, shortcut and chevron, never below the menu minimum.
fn level_width(rows: &[(String, Option<String>, bool)]) -> Pixels {
    let font = tk::font(TypeRole::Ui).size * tk::canvas::PROSE_ADVANCE;
    let small = tk::font(TypeRole::UiSmall).size * tk::canvas::PROSE_ADVANCE;
    let widest = rows
        .iter()
        .map(|(label, shortcut, chevron)| {
            let trail = shortcut.as_ref().map_or(0.0, |s| s.chars().count() as f32 * small + tk::space(Space::M)) + if *chevron { tk::size(Size::IconSmall) } else { 0.0 };
            label.chars().count() as f32 * font + trail
        })
        .fold(0.0_f32, f32::max);
    let fixed = 2.0 * tk::space(Space::MenuItemX) + tk::size(Size::Icon) + tk::space(Space::S) + 2.0 * tk::space(Space::Xxs) + 2.0;
    px((widest + fixed).max(tk::size(Size::MenuMinWidth)))
}

impl Level {
    pub fn step(&mut self, d: isize) {
        let n = self.items.len() as isize;
        let mut at = self.highlight.map_or(if d > 0 { -1 } else { 0 }, |h| h as isize);
        for _ in 0..n {
            at = (at + d).rem_euclid(n);
            if self.items[at as usize] != Command::Separator {
                self.highlight = Some(at as usize);
                self.scroll.scroll_to_item(at as usize);
                return;
            }
        }
    }

    pub fn rect(&self) -> Bounds<Pixels> {
        Bounds::new(self.origin, self.size)
    }
}

/// Whether `p` is inside the triangle `a`, `b`, `c`.
fn in_triangle(p: Point<Pixels>, a: Point<Pixels>, b: Point<Pixels>, c: Point<Pixels>) -> bool {
    let f = |q: Point<Pixels>| (f32::from(q.x), f32::from(q.y));
    let (p, a, b, c) = (f(p), f(a), f(b), f(c));
    let side = |u: (f32, f32), v: (f32, f32)| (p.0 - v.0) * (u.1 - v.1) - (u.0 - v.0) * (p.1 - v.1);
    let (d1, d2, d3) = (side(a, b), side(b, c), side(c, a));
    !((d1 < 0.0 || d2 < 0.0 || d3 < 0.0) && (d1 > 0.0 || d2 > 0.0 || d3 > 0.0))
}

impl CanvasView {
    /// A level for `items`: the root at `at`, or beside `parent`'s row `row`.
    pub(super) fn layout_level(&self, items: Vec<Command>, at: Point<Pixels>, parent: Option<(&Level, usize)>, prefer_left: bool, window: Size2, tree: &CatTree) -> Level {
        let rows: Vec<(String, Option<String>, bool)> = items
            .iter()
            .filter(|c| **c != Command::Separator)
            .map(|c| (self.command_label(*c, tree), c.shortcut(), c.opens_submenu()))
            .collect();
        let width = level_width(&rows);
        let limit = window.height - margin() * 2.0;
        let height = content_height(&items).min(limit);
        let size = gpui_kit::size(width, height);
        let max_x = (window.width - width - margin()).max(margin());
        let max_y = (window.height - height - margin()).max(margin());
        let origin = match parent {
            None => point(at.x.clamp(margin(), max_x), at.y.clamp(margin(), max_y)),
            Some((p, row)) => {
                let right = p.origin.x + p.size.width - overlap();
                let left = p.origin.x - width + overlap();
                let fits_right = right + width <= window.width - margin();
                let fits_left = left >= margin();
                // A cascade keeps its direction (a flipped parent opens its child leftwards too).
                let x = if (prefer_left && fits_left) || !fits_right { left.max(margin()) } else { right };
                let top = p.origin.y + row_top(&p.items, row) - px_space(Space::Xxs) - border();
                point(x, top.clamp(margin(), max_y))
            }
        };
        Level { items, highlight: None, origin, size, parent_row: parent.map_or(0, |(_, r)| r), scroll: ScrollHandle::new() }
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
        let prefer_left = depth > 0 && menu.levels[depth].origin.x < menu.levels[depth - 1].origin.x;
        let child = self.layout_level(items, menu.at, Some((&menu.levels[depth], row)), prefer_left, menu.window, &menu.tree);
        let menu = self.context.as_mut().expect("checked above");
        menu.levels.truncate(depth + 1);
        menu.levels[depth].highlight = Some(row);
        menu.pending = None;
        menu.levels.push(child);
        if first && let Some(l) = menu.levels.last_mut() {
            l.step(1);
        }
        self.log_menu();
        cx.notify();
    }

    /// The pointer moved over row `row` of level `depth`.
    fn menu_hover(&mut self, depth: usize, row: usize, pos: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(menu) = self.context.as_mut() else { return };
        let last = std::mem::replace(&mut menu.last, pos);
        let Some(level) = menu.levels.get(depth) else { return };
        if level.items[row] == Command::Separator {
            return;
        }
        if let Some(child) = menu.levels.get(depth + 1) {
            if child.parent_row == row {
                return;
            }
            // Travelling towards the submenu: keep it while the pointer stays in the triangle.
            let r = child.rect();
            let edge = if r.origin.x >= level.origin.x { r.origin.x } else { r.right() };
            if in_triangle(pos, last, point(edge, r.origin.y), point(edge, r.bottom())) {
                return;
            }
            menu.levels.truncate(depth + 1);
        }
        let lit = menu.levels[depth].highlight != Some(row);
        menu.levels[depth].highlight = Some(row);
        let opens = menu.levels[depth].items[row].opens_submenu();
        menu.pending = opens.then_some((depth, row));
        menu.seq += 1;
        let seq = menu.seq;
        if opens {
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(tk::timing::SUBMENU_DELAY).await;
                this.update(cx, |view, cx| {
                    let due = view.context.as_ref().and_then(|m| (m.seq == seq).then_some(m.pending)).flatten();
                    if let Some((depth, row)) = due {
                        view.open_submenu(depth, row, false, cx);
                    }
                })
                .ok();
            })
            .detach();
        }
        if lit || !opens {
            cx.notify();
        }
    }

    /// Whether a window point is inside any open level (a press elsewhere closes the menu).
    fn menu_contains(&self, p: Point<Pixels>) -> bool {
        self.context.as_ref().is_some_and(|m| m.levels.iter().any(|l| l.rect().contains(&p)))
    }

    fn menu_row(&self, depth: usize, i: usize, cmd: Command, lit: bool, cx: &mut Context<Self>) -> AnyElement {
        if cmd == Command::Separator {
            let line = div().h(px_size(Size::Hairline)).bg(theme::color(ColorRole::Border));
            return div().py(px_space(Space::Xxs)).child(line).into_any_element();
        }
        let side = px_size(Size::Icon);
        let lead = div().size(side).flex_none().flex().items_center().justify_center();
        let lead = match self.mark(cmd) {
            Mark::None => lead,
            Mark::Check(on) => lead.when(on, |d| d.child(icon(Icon::Check, Size::Icon, ColorRole::Foreground))),
            Mark::Swatch(label) => {
                let swatch = div().size(px_size(Size::IconSmall)).rounded(px_radius(Radius::Full));
                lead.child(match label {
                    Some(n) => swatch.bg(theme::color(ColorRole::Label(n))),
                    None => swatch.border_1().border_color(theme::color(ColorRole::Muted)),
                })
            }
        };
        let tree = self.context.as_ref().map(|m| &m.tree);
        let label = tree.map(|t| self.command_label(cmd, t)).unwrap_or_default();
        let trail = if cmd.opens_submenu() {
            Some(icon(Icon::CaretRight, Size::IconSmall, ColorRole::Muted).into_any_element())
        } else {
            cmd.shortcut().map(|s| div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(s).into_any_element())
        };
        div()
            .id(ElementId::NamedInteger("context-item".into(), (depth as u64) << 16 | i as u64))
            .h(px_size(Size::Control))
            .px(px_space(Space::MenuItemX))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .rounded(px_radius(Radius::Small))
            .cursor_pointer()
            .when(lit, |d| d.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .child(lead)
            .child(div().flex_1().min_w_0().truncate().type_role(TypeRole::Ui).child(label))
            .children(trail)
            .on_mouse_move(cx.listener(move |this, e: &MouseMoveEvent, _, cx| this.menu_hover(depth, i, e.position, cx)))
            .on_click(cx.listener(move |this, _, window, cx| this.run_row(depth, i, window, cx)))
            .into_any_element()
    }

    fn level_element(&self, depth: usize, level: &Level, cx: &mut Context<Self>) -> AnyElement {
        let menu = self.context.as_ref().expect("a level exists only inside a menu");
        let rows: Vec<AnyElement> = level.items.iter().enumerate().map(|(i, &cmd)| self.menu_row(depth, i, cmd, level.highlight == Some(i), cx)).collect();
        let body = div()
            .id(ElementId::NamedInteger("canvas-context".into(), depth as u64))
            .occlude()
            .w(level.size.width)
            .max_h(level.size.height)
            .overflow_y_scroll()
            .track_scroll(&level.scroll)
            .p(px_space(Space::Xxs))
            .flex()
            .flex_col()
            .rounded(px_radius(Radius::Medium))
            .bg(theme::color(ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(ColorRole::Border))
            .elevation(Elevation::Popup)
            .text_color(theme::color(ColorRole::Foreground))
            .children(rows)
            .on_mouse_down_out(cx.listener(|this, e: &MouseDownEvent, window, cx| {
                if !this.menu_contains(e.position) {
                    this.close_context(window, cx);
                }
            }));
        let body = if depth == 0 {
            body.key_context("CanvasMenu").track_focus(&menu.focus).on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| this.context_key(e, window, cx)))
        } else {
            body
        };
        deferred(anchored().position(level.origin).snap_to_window_with_margin(margin()).child(body)).with_priority(1 + depth).into_any_element()
    }

    /// The hover card of a node in the "Add Node" cascade: its description and ports.
    fn entry_card(&self, level: &Level, entry: usize, cx: &mut Context<Self>) -> Option<AnyElement> {
        let menu = self.context.as_ref()?;
        let spec = &self.editor.catalog().entries().get(entry)?.spec;
        let w = px_size(Size::PanelMinWidth);
        let right = level.origin.x + level.size.width + overlap();
        let x = if right + w <= menu.window.width - margin() { right } else { (level.origin.x - w - overlap()).max(margin()) };
        let ports = |list: &mut dyn Iterator<Item = String>| list.collect::<Vec<_>>().join(", ");
        let ins = ports(&mut spec.inputs.iter().map(|p| format!("{}: {}", p.name, p.ty)));
        let outs = ports(&mut spec.outputs.iter().map(|p| format!("{}: {}", p.name, p.ty)));
        let line = |label: &'static str, text: String| {
            div().flex().gap(px_space(Space::S)).type_role(TypeRole::UiSmall).child(div().w(px_size(Size::PanelMinWidth) * 0.15).flex_none().text_color(theme::color(ColorRole::Muted)).child(label)).child(div().flex_1().min_w_0().child(text))
        };
        let _ = cx;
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
            .child(div().type_role(TypeRole::UiSmallStrong).child(spec.title.clone()))
            .child(div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(spec.description.clone()))
            .when(!ins.is_empty(), |d| d.child(line("Inputs", ins)))
            .when(!outs.is_empty(), |d| d.child(line("Outputs", outs)));
        Some(deferred(anchored().position(point(x, level.origin.y)).snap_to_window_with_margin(margin()).child(body)).with_priority(9).into_any_element())
    }

    pub(super) fn context_element(&self, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let Some(menu) = self.context.as_ref() else { return Vec::new() };
        let mut out: Vec<AnyElement> = menu.levels.iter().enumerate().map(|(d, l)| self.level_element(d, l, cx)).collect();
        if let Some(level) = menu.levels.last()
            && let Some(Command::Entry(ix)) = level.highlight.map(|h| level.items[h])
            && let Some(card) = self.entry_card(level, ix, cx)
        {
            out.push(card);
        }
        out
    }
}
