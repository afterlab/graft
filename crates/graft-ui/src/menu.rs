//! The menu kit shared by the canvas context menus and the menu bar's dropdowns, so both look and
//! behave alike. A submenu opens BESIDE its parent (right, or left near the window edge) and never
//! replaces it: the parent stays open with its row lit. Hovering a submenu row opens it after a
//! short delay; a "safe triangle" from the pointer to the submenu's near edge keeps it open while
//! the pointer travels across the parent's other rows. Every row reserves the same icon column (a
//! check, a swatch or nothing), so labels align across all rows; shortcuts sit right-aligned and the
//! submenu chevron at the right edge. The hosts (`canvas::context`, `menubar`) own the commands.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// A menu entry: copyable, comparable, and able to be a separator or to open a submenu.
pub trait Entry: Copy + PartialEq {
    fn separator() -> Self;
    fn opens_submenu(self) -> bool;
    fn is_separator(self) -> bool {
        self == Self::separator()
    }
}

/// What a row shows left of its label: a check, a colour swatch, an icon, or nothing.
pub enum Mark {
    None,
    /// The icon a panel, a page or an act has everywhere.
    Icon(Icon),
    Check(bool),
    Swatch(Option<u8>),
}

/// Everything a row shows. A disabled row is drawn muted, never lights up, and its host ignores
/// clicks and Enter on it.
pub struct Spec {
    pub label: String,
    pub shortcut: Option<String>,
    pub mark: Mark,
    pub submenu: bool,
    pub separator: bool,
    pub enabled: bool,
}

impl Spec {
    pub fn separator() -> Self {
        Self {
            label: String::new(),
            shortcut: None,
            mark: Mark::None,
            submenu: false,
            separator: true,
            enabled: false,
        }
    }
}

pub type Size2 = gpui_kit::Size<Pixels>;

/// One open menu: the root or a submenu beside its parent.
pub struct Level<T> {
    pub items: Vec<T>,
    /// The lit row (the pointer's or the keyboard's); a parent keeps the row that opened its child.
    pub highlight: Option<usize>,
    /// Top-left in window px, and the size it was laid out at.
    pub origin: Point<Pixels>,
    pub size: Size2,
    /// The row of the level before this one that opened it.
    pub parent_row: usize,
    pub scroll: ScrollHandle,
}

impl<T: Entry> Level<T> {
    pub fn step(&mut self, d: isize) {
        let n = self.items.len() as isize;
        let mut at = self
            .highlight
            .map_or(if d > 0 { -1 } else { 0 }, |h| h as isize);
        for _ in 0..n {
            at = (at + d).rem_euclid(n);
            if !self.items[at as usize].is_separator() {
                self.highlight = Some(at as usize);
                self.scroll.scroll_to_item(at as usize);
                return;
            }
        }
    }

    /// Moves the highlight to the first (or last) row in `rows` that can take it, and shows it.
    fn light_within(&mut self, rows: impl Iterator<Item = usize>) {
        for at in rows {
            if self.items.get(at).is_some_and(|i| !i.is_separator()) {
                self.highlight = Some(at);
                self.scroll.scroll_to_item(at);
                return;
            }
        }
    }

    /// Page Up and Page Down, Home and End: they stop at the ends.
    fn jump(&mut self, key: &str) {
        let n = self.items.len();
        let page = ((f32::from(self.size.height) / f32::from(px_size(Size::Control))) as usize)
            .saturating_sub(1)
            .max(1);
        let at = self.highlight.unwrap_or(0);
        match key {
            "home" => self.light_within(0..n),
            "end" => self.light_within((0..n).rev()),
            "pageup" => {
                let to = at.saturating_sub(page);
                self.light_within((0..=to).rev().chain(to..n));
            }
            _ => {
                let to = (at + page).min(n.saturating_sub(1));
                self.light_within((to..n).chain((0..to).rev()));
            }
        }
    }

    pub fn rect(&self) -> Bounds<Pixels> {
        Bounds::new(self.origin, self.size)
    }
}

/// The space between a menu and the window edge it must not cross.
pub fn margin() -> Pixels {
    px_space(Space::S)
}

/// The space between a menu's frame and its rows: the row highlight is inset by it.
fn pad() -> Pixels {
    px_space(Space::Xs)
}

fn border() -> Pixels {
    px_size(Size::Hairline)
}

/// How far a submenu tucks under its parent's edge.
pub fn overlap() -> Pixels {
    px_space(Space::Xxs)
}

fn row_height<T: Entry>(item: T) -> Pixels {
    if item.is_separator() {
        px_size(Size::Hairline) + px_space(Space::Xxs) * 2.0
    } else {
        px_size(Size::Control)
    }
}

/// Top of row `row` relative to the level's origin.
fn row_top<T: Entry>(items: &[T], row: usize) -> Pixels {
    border()
        + pad()
        + items[..row]
            .iter()
            .fold(Pixels::ZERO, |y, c| y + row_height(*c))
}

fn content_height<T: Entry>(items: &[T]) -> Pixels {
    row_top(items, items.len()) + pad() + border()
}

/// A level's width: its widest label, shortcut and chevron, never below the menu minimum.
fn level_width(specs: &[Spec]) -> Pixels {
    let font = tk::font(TypeRole::Ui).size * tk::canvas::MENU_ADVANCE;
    let small = tk::font(TypeRole::UiSmall).size * tk::canvas::MENU_ADVANCE;
    let widest = specs
        .iter()
        .filter(|s| !s.separator)
        .map(|s| {
            let trail = s.shortcut.as_ref().map_or(0.0, |k| {
                k.chars().count() as f32 * small + tk::space(Space::L)
            }) + if s.submenu {
                tk::size(Size::IconSmall)
            } else {
                0.0
            };
            s.label.chars().count() as f32 * font + trail
        })
        .fold(0.0_f32, f32::max);
    let fixed = 2.0 * tk::space(Space::MenuItemX)
        + tk::size(Size::Icon)
        + tk::space(Space::S)
        + 2.0 * tk::space(Space::Xs)
        + 2.0;
    theme::scaled((widest + fixed).max(tk::size(Size::MenuMinWidth)))
}

/// A level for `items` (one `Spec` each): the root at `at`, or beside `parent`'s row.
pub fn layout<T: Entry>(
    items: Vec<T>,
    specs: &[Spec],
    at: Point<Pixels>,
    parent: Option<(&Level<T>, usize)>,
    prefer_left: bool,
    window: Size2,
) -> Level<T> {
    let width = level_width(specs);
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
            let x = if (prefer_left && fits_left) || !fits_right {
                left.max(margin())
            } else {
                right
            };
            // Where the row is on screen: a long parent may be scrolled.
            let top = p.origin.y + row_top(&p.items, row) + p.scroll.offset().y - pad() - border();
            point(x, top.clamp(margin(), max_y))
        }
    };
    Level {
        items,
        highlight: None,
        origin,
        size,
        parent_row: parent.map_or(0, |(_, r)| r),
        scroll: ScrollHandle::new(),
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

/// What a pointer move over a row did.
pub enum Hover {
    /// Nothing changed (the pointer is still heading for the open submenu).
    Same,
    /// The lit row changed; no submenu is due.
    Moved,
    /// The lit row has a submenu, due when `seq` still matches after the delay.
    Opens(u64),
}

/// What a key did to the open stack.
pub enum Nav {
    /// The stack changed (rows moved, a level closed).
    Moved,
    /// Right on a submenu row: open it.
    Open(usize),
    /// Enter on a row: run it.
    Run(usize),
    /// Escape on the root.
    Close,
    /// Left on the root, or Right on a row without a submenu: the host may step sideways.
    Side(isize),
    Pass,
}

/// The open levels of one menu and the pointer state that opens and closes them.
pub struct Stack<T> {
    pub at: Point<Pixels>,
    pub levels: Vec<Level<T>>,
    pub focus: FocusHandle,
    pub window: Size2,
    /// The pointer position before the latest move (the safe triangle's tip).
    pub last: Point<Pixels>,
    /// A submenu row the pointer rests on: (level, row), opened after the delay.
    pub pending: Option<(usize, usize)>,
    pub seq: u64,
}

impl<T: Entry> Stack<T> {
    pub fn new(at: Point<Pixels>, focus: FocusHandle, window: Size2) -> Self {
        Self {
            at,
            levels: Vec::new(),
            focus,
            window,
            last: at,
            pending: None,
            seq: 0,
        }
    }

    /// Whether a window point is inside any open level.
    pub fn contains(&self, p: Point<Pixels>) -> bool {
        self.levels.iter().any(|l| l.rect().contains(&p))
    }

    /// Whether the level beside `depth` should open leftwards (its parent already flipped).
    pub fn prefer_left(&self, depth: usize) -> bool {
        depth > 0 && self.levels[depth].origin.x < self.levels[depth - 1].origin.x
    }

    /// The pointer moved over row `row` of level `depth`.
    pub fn hover(&mut self, depth: usize, row: usize, pos: Point<Pixels>) -> Hover {
        let last = std::mem::replace(&mut self.last, pos);
        // GPUI repeats the last pointer position after a layout change; only a real move counts.
        if last == pos {
            return Hover::Same;
        }
        let Some(level) = self.levels.get(depth) else {
            return Hover::Same;
        };
        if level.items[row].is_separator() {
            return Hover::Same;
        }
        if let Some(child) = self.levels.get(depth + 1) {
            if child.parent_row == row {
                return Hover::Same;
            }
            // Travelling towards the submenu: keep it while the pointer stays in the triangle.
            let r = child.rect();
            let edge = if r.origin.x >= level.origin.x {
                r.origin.x
            } else {
                r.right()
            };
            if in_triangle(pos, last, point(edge, r.origin.y), point(edge, r.bottom())) {
                return Hover::Same;
            }
            self.levels.truncate(depth + 1);
        }
        self.levels[depth].highlight = Some(row);
        let opens = self.levels[depth].items[row].opens_submenu();
        self.pending = opens.then_some((depth, row));
        self.seq += 1;
        if opens {
            Hover::Opens(self.seq)
        } else {
            Hover::Moved
        }
    }

    /// The row whose submenu is due, if `seq` is still the latest hover.
    pub fn due(&self, seq: u64) -> Option<(usize, usize)> {
        (self.seq == seq).then_some(self.pending).flatten()
    }

    /// Puts `child` beside row `row` of level `depth`, replacing deeper levels; `first` lights its first row.
    pub fn push_child(&mut self, depth: usize, row: usize, child: Level<T>, first: bool) {
        self.levels.truncate(depth + 1);
        self.levels[depth].highlight = Some(row);
        self.pending = None;
        self.levels.push(child);
        if first && let Some(l) = self.levels.last_mut() {
            l.step(1);
        }
    }

    /// Arrow, Enter and Escape keys: the innermost level takes them.
    pub fn nav(&mut self, key: &str) -> Nav {
        let depth = self.levels.len() - 1;
        let level = &mut self.levels[depth];
        match key {
            "up" => level.step(-1),
            "down" => level.step(1),
            "home" | "end" | "pageup" | "pagedown" => level.jump(key),
            "right" => {
                return match level.highlight.filter(|r| level.items[*r].opens_submenu()) {
                    Some(row) => Nav::Open(row),
                    None => Nav::Side(1),
                };
            }
            "left" if depth > 0 => {
                self.levels.truncate(depth);
                self.pending = None;
            }
            "left" => return Nav::Side(-1),
            "enter" | "space" => return level.highlight.map_or(Nav::Pass, Nav::Run),
            "escape" if depth > 0 => self.levels.truncate(depth),
            "escape" => return Nav::Close,
            _ => return Nav::Pass,
        }
        Nav::Moved
    }
}

/// Runs `due` on the view after the submenu delay (for the hover `seq` that asked).
pub fn after_delay<V: 'static>(
    cx: &mut Context<V>,
    seq: u64,
    due: impl Fn(&mut V, u64, &mut Context<V>) + 'static,
) {
    cx.spawn(async move |this, cx| {
        cx.background_executor()
            .timer(tk::timing::SUBMENU_DELAY)
            .await;
        this.update(cx, |view, cx| due(view, seq, cx)).ok();
    })
    .detach();
}

/// A separator row.
pub fn separator() -> AnyElement {
    let line = div()
        .h(px_size(Size::Hairline))
        .bg(theme::color(ColorRole::Border));
    div()
        .flex_none()
        .py(px_space(Space::Xxs))
        .child(line)
        .into_any_element()
}

/// A row: the reserved icon column, the label, then the shortcut or the submenu chevron. The host
/// adds the pointer listeners.
pub fn row(id: ElementId, spec: &Spec, lit: bool) -> Stateful<Div> {
    let lit = lit && spec.enabled;
    let (ink, faint) = if spec.enabled {
        (ColorRole::Foreground, tk::row_detail(lit))
    } else {
        (ColorRole::Muted, tk::color(ColorRole::Faint))
    };
    let side = px_size(Size::Icon);
    let lead = div()
        .size(side)
        .flex_none()
        .flex()
        .items_center()
        .justify_center();
    let lead = match spec.mark {
        Mark::None => lead,
        Mark::Icon(glyph) => lead.child(icon(glyph, Size::Icon, ink)),
        Mark::Check(on) => lead.when(on, |d| {
            d.child(icon(Icon::Check, Size::Icon, ColorRole::Foreground))
        }),
        Mark::Swatch(label) => {
            let swatch = div()
                .size(px_size(Size::IconSmall))
                .rounded(px_radius(Radius::Full));
            lead.child(match label {
                Some(n) => swatch.bg(theme::color(ColorRole::Label(n))),
                None => swatch
                    .border_1()
                    .border_color(theme::color(ColorRole::Muted)),
            })
        }
    };
    let trail = if spec.submenu {
        Some(icon(Icon::CaretRight, Size::IconSmall, ColorRole::Muted).into_any_element())
    } else {
        spec.shortcut.clone().map(|s| {
            div()
                .type_role(TypeRole::UiSmall)
                .text_color(theme::hsla(faint))
                .child(s)
                .into_any_element()
        })
    };
    let role = match spec.mark {
        Mark::Check(_) => Role::MenuItemCheckBox,
        _ => Role::MenuItem,
    };
    div()
        .id(id)
        .debug_selector(|| format!("menu-row-{}", spec.label))
        .role(role)
        .aria_label(spec.label.clone())
        .when_some(spec.shortcut.clone(), |d, s| d.aria_keyshortcuts(s))
        .when_some(
            match spec.mark {
                Mark::Check(on) => Some(on),
                _ => None,
            },
            |d, on| d.aria_toggled(if on { Toggled::True } else { Toggled::False }),
        )
        .when(spec.submenu, |d| d.aria_expanded(false))
        .h(px_size(Size::Control))
        // A menu taller than the window scrolls; its rows keep their height.
        .flex_none()
        .px(px_space(Space::MenuItemX))
        .flex()
        .items_center()
        .gap(px_space(Space::S))
        .rounded(px_radius(Radius::Small))
        .when(spec.enabled, |d| d.cursor_pointer())
        .when(lit, |d| d.bg(theme::hsla(tk::menu_highlight(false))))
        .child(lead)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .type_role(TypeRole::Ui)
                .text_color(theme::color(ink))
                .child(spec.label.clone()),
        )
        .children(trail)
}

/// A level's frame (the host adds its rows and listeners).
pub fn body<T>(id: ElementId, level: &Level<T>) -> Stateful<Div> {
    div()
        .id(id)
        .role(Role::Menu)
        .occlude()
        .w(level.size.width)
        .max_h(level.size.height)
        .overflow_y_scroll()
        .track_scroll(&level.scroll)
        .p(pad())
        .flex()
        .flex_col()
        .rounded(px_radius(Radius::Medium))
        .bg(theme::color(ColorRole::SurfaceRaised))
        .border_1()
        .border_color(theme::color(ColorRole::Border))
        .elevation(Elevation::Popup)
        .text_color(theme::color(ColorRole::Foreground))
}

/// A level's frame placed at its origin above the rest of the window; deeper levels draw over it.
pub fn place<T>(depth: usize, level: &Level<T>, body: impl IntoElement + 'static) -> AnyElement {
    deferred(
        anchored()
            .position(level.origin)
            .snap_to_window_with_margin(margin())
            .child(
                div()
                    .relative()
                    .child(body)
                    .child(crate::pick_list::scrollbar(&level.scroll))
                    .child(crate::tip::modal(("menu-mark", depth))),
            ),
    )
    .with_priority(1 + depth)
    .into_any_element()
}
