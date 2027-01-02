//! The one list to pick from: every dropdown and completion list of the app. It opens against a trigger, below it
//! or above it where there is more room, and never leaves the window: a list that does not fit scrolls (wheel,
//! touchpad, scrollbar, keys). Only the rows in view are built, so thousands of rows open at once.
//!
//! Rows are [`Item`]s: a label, a detail at the right, a picture or an icon in front, a group title above. From
//! [`FILTER_FROM`] rows on a filter field is shown; in a shorter list letters jump to the next match. Up and Down,
//! Page Up and Page Down, Home and End move, Enter picks, Escape and Tab close.
//!
//! Three ways to use it:
//! * [`dropdown`]: a button that shows the value in use and opens the list. Nothing to keep.
//! * [`PickList::open`]: a view keeps the returned entity and draws it as a child while it is open; `done` is
//!   called once, with the row picked or `None`, and the view lets go of it there.
//! * [`PickList::beside_text`]: for what is typed in a field ("@", completions). The field keeps the keyboard; the
//!   host passes the typed text to [`PickList::set_query`] and each key to [`PickList::key`] first.

use gpui_kit::component::input::{
    Enter, Escape, IndentInline, Input, InputEvent, InputState, MoveDown, MoveEnd, MoveHome,
    MovePageDown, MovePageUp, MoveUp,
};
use gpui_kit::component::scroll::{Scrollbar, ScrollbarHandle, ScrollbarMode};
use gpui_kit::component::{Sizable as _, button::Button};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};
use std::cell::Cell;
use std::ops::Range;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// A list this long has a filter field.
pub const FILTER_FROM: usize = 12;
/// Letters typed closer together than this are one word to jump to.
const TYPE_AHEAD: Duration = Duration::from_millis(900);

type Lead = Rc<dyn Fn(&mut Window, &mut App) -> AnyElement>;
type Done = Rc<dyn Fn(Option<usize>, &mut Window, &mut App)>;
type Act = Rc<dyn Fn(&mut Window, &mut App)>;
type More = Rc<dyn Fn(usize, &mut Window, &mut App)>;
type Aside = Rc<dyn Fn(usize, &mut Window, &mut App) -> Option<AnyElement>>;

/// One row to pick.
#[derive(Clone)]
pub struct Item {
    label: SharedString,
    detail: SharedString,
    group: SharedString,
    words: SharedString,
    /// A second line under the label.
    sub: SharedString,
    /// What the Right arrow opens at this row, as the row's end says it ("files").
    more: SharedString,
    /// The icon a page has everywhere, in the column of the checks.
    icon: Option<Icon>,
    lead: Option<Lead>,
    pictured: bool,
    on: bool,
    enabled: bool,
}

impl Item {
    pub fn new(label: impl Into<SharedString>) -> Self {
        Self {
            label: label.into(),
            detail: SharedString::default(),
            group: SharedString::default(),
            words: SharedString::default(),
            sub: SharedString::default(),
            more: SharedString::default(),
            icon: None,
            lead: None,
            pictured: false,
            on: false,
            enabled: true,
        }
    }

    /// The icon of the page it opens, where a check would stand.
    pub fn page(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }

    /// The one in use: it is checked, and the list opens on it.
    pub fn on(mut self, on: bool) -> Self {
        self.on = on;
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// What callers of lists still to come use (Assets); the tests cover it until then.
#[allow(dead_code)]
impl Item {
    /// A quiet text at the right end of the row (a kind, a size). The filter finds it too.
    pub fn detail(mut self, text: impl Into<SharedString>) -> Self {
        self.detail = text.into();
        self
    }

    /// The title the row stands under. Rows of one group come one after the other.
    pub fn group(mut self, title: impl Into<SharedString>) -> Self {
        self.group = title.into();
        self
    }

    /// Other words the filter finds the row by (tags).
    pub fn words(mut self, words: impl Into<SharedString>) -> Self {
        self.words = words.into();
        self
    }

    /// A quiet second line under the label (what it is). The filter finds it too.
    pub fn sub(mut self, text: impl Into<SharedString>) -> Self {
        self.sub = text.into();
        self
    }

    /// There is more behind the row: the Right arrow, or a click on this word at its end, opens it
    /// ([`PickList::on_more`]).
    pub fn more(mut self, text: impl Into<SharedString>) -> Self {
        self.more = text.into();
        self
    }

    /// A small picture in front; pass a thumbnail, not the full file. It is read when its row is in view.
    pub fn picture(self, path: PathBuf) -> Self {
        self.lead(move |_, _| {
            img(path.clone())
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        })
    }

    /// An icon in front, in the place of a picture.
    pub fn icon(self, glyph: Icon) -> Self {
        self.lead(move |_, _| icon(glyph, Size::Icon, ColorRole::Muted).into_any_element())
    }

    /// Anything else in the place of a picture, drawn only while its row is in view.
    pub fn lead(mut self, draw: impl Fn(&mut Window, &mut App) -> AnyElement + 'static) -> Self {
        self.lead = Some(Rc::new(draw));
        self.pictured = true;
        self
    }
}

/// How well a row answers the filter: every word is in it somewhere; the label itself comes first, then one that starts
/// with it.
fn rank(item: &Item, words: &[String]) -> Option<u32> {
    if words.is_empty() {
        return Some(0);
    }
    let label = item.label.to_lowercase();
    if label == words.join(" ") {
        return Some(0);
    }
    let rest = [&item.detail, &item.sub, &item.group, &item.words].map(|t| t.to_lowercase());
    let rest = rest.join(" ");
    words.iter().try_fold(1, |sum, word| {
        Some(
            sum + match label.find(word.as_str()) {
                Some(0) => 0,
                Some(at) if !label[..at].ends_with(char::is_alphanumeric) => 1,
                Some(_) => 2,
                None if rest.contains(word.as_str()) => 3,
                None => return None,
            },
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Line {
    /// The title of the group of this row.
    Title(usize),
    Row(usize),
}

/// The lines to show for a filter, and the line of the best match.
fn lines(items: &[Item], query: &str) -> (Vec<Line>, Option<usize>) {
    let words: Vec<String> = query
        .to_lowercase()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let mut found: Vec<(u32, usize)> = items
        .iter()
        .enumerate()
        .filter_map(|(i, item)| Some((rank(item, &words)?, i)))
        .collect();
    let grouped = items.iter().any(|i| !i.group.is_empty());
    if !grouped {
        found.sort_by_key(|(rank, _)| *rank);
    }
    let best = found
        .iter()
        .filter(|(_, i)| items[*i].enabled)
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, i)| *i);
    let mut out = Vec::with_capacity(found.len());
    let mut group: &str = "";
    for (_, i) in found {
        if items[i].group != group {
            group = &items[i].group;
            out.push(Line::Title(i));
        }
        out.push(Line::Row(i));
    }
    let at = best.and_then(|b| out.iter().position(|l| *l == Line::Row(b)));
    (out, at)
}

/// Something to do that stays under the rows, whatever is typed ("Open Assets").
#[derive(Clone)]
pub struct Foot {
    label: SharedString,
    glyph: Icon,
    act: Act,
}

impl Foot {
    pub fn new(
        glyph: Icon,
        label: impl Into<SharedString>,
        act: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Self {
        Self {
            label: label.into(),
            glyph,
            act: Rc::new(act),
        }
    }
}

/// Where the frame goes and how tall its rows may get.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    up: bool,
    rows: Pixels,
}

/// `content`: the height of all rows; `frame`: what is around them. Below the trigger when it fits there or when
/// there is more room than above.
fn place(trigger: Bounds<Pixels>, window: Pixels, content: Pixels, frame: Pixels) -> Place {
    let edge = gap() + px_space(Space::S);
    let below = window - trigger.bottom() - edge;
    let above = trigger.top() - edge;
    let want = content.min(px_size(Size::PickListMax)) + frame;
    let up = want > below && above > below;
    let room = if up { above } else { below };
    Place {
        up,
        rows: (want.min(room) - frame).max(Pixels::ZERO),
    }
}

fn gap() -> Pixels {
    px_space(Space::Xxs)
}

/// The open list. The view that opened it draws it as a child.
pub struct PickList {
    title: SharedString,
    empty: SharedString,
    note: Option<SharedString>,
    items: Rc<[Item]>,
    lines: Vec<Line>,
    /// The highlighted line: the keyboard's or the pointer's.
    lit: Option<usize>,
    foot: Vec<Foot>,
    /// The highlighted one of `foot`; no line is then.
    lit_foot: Option<usize>,
    /// Nothing is highlighted until an arrow is pressed, so Enter stays with the text.
    quiet: bool,
    query: String,
    filter: Option<(Entity<InputState>, Subscription)>,
    trigger: Bounds<Pixels>,
    right: bool,
    width: Pixels,
    row: Pixels,
    /// Rows in view, for Page Up and Page Down.
    page: usize,
    scroll: UniformListScrollHandle,
    focus: FocusHandle,
    /// What had the keyboard before; it gets it back.
    before: Option<FocusHandle>,
    /// The keyboard stays with a text field that passes its keys on.
    beside_text: bool,
    typed: (String, Option<Instant>),
    aside: Option<Aside>,
    more: Option<More>,
    done: Option<Done>,
    /// Where it was drawn last.
    drawn: Rc<Cell<Bounds<Pixels>>>,
}

impl PickList {
    /// Whether it lies there, as it was drawn last.
    pub fn covers(&self, at: Point<Pixels>) -> bool {
        self.drawn.get().contains(&at)
    }

    /// Opens under (or over) `trigger`, in window coordinates, and takes the keyboard. `title` names it for screen
    /// readers.
    pub fn open(
        title: impl Into<SharedString>,
        items: Vec<Item>,
        trigger: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut App,
        done: impl Fn(Option<usize>, &mut Window, &mut App) + 'static,
    ) -> Entity<Self> {
        let before = window.focused(cx);
        let list = cx.new(|cx| {
            let mut list = Self::new(title.into(), items, trigger, Rc::new(done), cx);
            list.before = before;
            if list.items.len() >= FILTER_FROM {
                let field = cx.new(|cx| InputState::new(window, cx).placeholder("Filter"));
                let edits = cx.subscribe(&field, |this: &mut Self, field, e: &InputEvent, cx| {
                    if matches!(e, InputEvent::Change) {
                        let query = field.read(cx).value();
                        this.set_query(&query, cx);
                    }
                });
                list.filter = Some((field, edits));
            }
            list
        });
        let focus = list
            .read(cx)
            .filter
            .as_ref()
            .map(|(f, _)| f.read(cx).focus_handle(cx))
            .unwrap_or_else(|| list.read(cx).focus.clone());
        window.focus(&focus, cx);
        list
    }

    /// Opens at the text being typed (`at`: the caret or the word) without taking the keyboard.
    pub fn beside_text(
        title: impl Into<SharedString>,
        items: Vec<Item>,
        at: Bounds<Pixels>,
        cx: &mut App,
        done: impl Fn(Option<usize>, &mut Window, &mut App) + 'static,
    ) -> Entity<Self> {
        cx.new(|cx| {
            let mut list = Self::new(title.into(), items, at, Rc::new(done), cx);
            list.beside_text = true;
            list
        })
    }

    fn new(
        title: SharedString,
        items: Vec<Item>,
        trigger: Bounds<Pixels>,
        done: Done,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut list = Self {
            title,
            empty: "Nothing matches".into(),
            note: None,
            items: Rc::from([]),
            lines: Vec::new(),
            lit: None,
            foot: Vec::new(),
            lit_foot: None,
            quiet: false,
            query: String::new(),
            filter: None,
            trigger,
            right: false,
            width: Pixels::ZERO,
            row: Pixels::ZERO,
            page: 1,
            scroll: UniformListScrollHandle::new(),
            focus: cx.focus_handle(),
            before: None,
            drawn: Rc::default(),
            beside_text: false,
            typed: (String::new(), None),
            aside: None,
            more: None,
            done: Some(done),
        };
        list.take(items);
        list
    }

    /// Lines its right edge up with the trigger's, for a button at the right of a row.
    pub fn align_right(&mut self) {
        self.right = true;
    }

    /// What the empty filter field says, where "Filter" is too little.
    pub fn set_hint(
        &mut self,
        hint: impl Into<SharedString>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some((field, _)) = &self.filter {
            let hint = hint.into();
            field.update(cx, |f, cx| f.set_placeholder(hint, window, cx));
        }
    }

    /// A quiet line over the rows (what a pick does).
    pub fn set_note(&mut self, text: impl Into<SharedString>) {
        self.note = Some(text.into());
    }

    /// Where the text it stands at is now.
    pub fn set_trigger(&mut self, trigger: Bounds<Pixels>, cx: &mut Context<Self>) {
        if self.trigger != trigger {
            self.trigger = trigger;
            cx.notify();
        }
    }

    /// What it says when there is no row.
    pub fn set_empty(&mut self, text: impl Into<SharedString>) {
        self.empty = text.into();
    }

    /// What stays under the rows. The arrows reach it after the last row.
    pub fn set_foot(&mut self, foot: Vec<Foot>) {
        self.foot = foot;
    }

    /// Opens what is behind a row that has [`Item::more`]; the list stays as it is.
    pub fn on_more(&mut self, open: impl Fn(usize, &mut Window, &mut App) + 'static) {
        self.more = Some(Rc::new(open));
    }

    /// With `on` no row is highlighted until an arrow is pressed: Enter and Tab stay with the text.
    pub fn set_quiet(&mut self, on: bool) {
        if on && !self.quiet {
            self.lit = None;
        }
        self.quiet = on;
    }

    /// Something beside the list about the highlighted row (a card with its picture and words).
    pub fn set_aside(
        &mut self,
        draw: impl Fn(usize, &mut Window, &mut App) -> Option<AnyElement> + 'static,
    ) {
        self.aside = Some(Rc::new(draw));
    }

    /// Other rows (a search that came back). The highlight stays on the same label when it is still there.
    pub fn set_items(&mut self, items: Vec<Item>, cx: &mut Context<Self>) {
        let kept = self.lit_item().map(|i| self.items[i].label.clone());
        self.take(items);
        if let Some(at) = kept.and_then(|label| {
            self.lines
                .iter()
                .position(|l| matches!(l, Line::Row(i) if self.items[*i].label == label))
        }) {
            self.light(at, ScrollStrategy::Nearest);
        }
        cx.notify();
    }

    /// Other rows for other words: the best of them is highlighted.
    pub fn renew(&mut self, items: Vec<Item>) {
        self.take(items);
    }

    fn take(&mut self, items: Vec<Item>) {
        let pictured = items.iter().any(|i| i.pictured);
        self.row = px_size(if pictured {
            Size::PickListPictureRow
        } else {
            Size::Control
        });
        // The widest row decides, within bounds; measured by its letters, so thousands cost nothing.
        let advance = tk::font(TypeRole::Ui).size * tk::canvas::MENU_ADVANCE;
        let chars = items
            .iter()
            .map(|i| {
                let one = i.label.chars().count() + i.detail.chars().count();
                let more = i.more.chars().count();
                one.max(i.sub.chars().count()) + if more > 0 { more + 4 } else { 0 }
            })
            .max()
            .unwrap_or(0);
        let fixed = px_space(Space::S) * 4.0
            + px_size(Size::IconSmall)
            + px_size(Size::ScrollBarTrack)
            + if pictured { self.row } else { Pixels::ZERO };
        self.width = (theme::scaled(chars as f32 * advance) + fixed)
            .min(px_size(Size::PickListMaxWidth))
            .max(px_size(Size::MenuMinWidth))
            .max(self.trigger.size.width);
        self.items = items.into();
        self.relist();
    }

    fn relist(&mut self) {
        let (lines, best) = lines(&self.items, &self.query);
        self.lines = lines;
        let on = self
            .query
            .trim()
            .is_empty()
            .then(|| {
                self.lines
                    .iter()
                    .position(|l| matches!(l, Line::Row(i) if self.items[*i].on))
            })
            .flatten();
        (self.lit, self.lit_foot) = (None, None);
        match on.or(best).filter(|_| !self.quiet) {
            Some(at) => self.light(at, ScrollStrategy::Center),
            None => self.scroll.scroll_to_item(0, ScrollStrategy::Top),
        }
    }

    /// What is typed so far, for a list beside a text field.
    pub fn set_query(&mut self, query: &str, cx: &mut Context<Self>) {
        if self.query != query {
            self.query = query.to_owned();
            self.relist();
            cx.notify();
        }
    }

    /// The highlighted row.
    pub fn lit_item(&self) -> Option<usize> {
        match self.lines.get(self.lit?)? {
            Line::Row(i) => Some(*i),
            Line::Title(_) => None,
        }
    }

    /// Whether the list belongs to this trigger.
    pub fn trigger(&self) -> Bounds<Pixels> {
        self.trigger
    }

    /// Whether the keyboard is in it.
    pub fn has_focus(&self, window: &Window, cx: &App) -> bool {
        self.focus.contains_focused(window, cx)
    }

    /// Whether nothing matches what is typed.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    fn can_light(&self, line: usize) -> bool {
        matches!(self.lines.get(line), Some(Line::Row(i)) if self.items[*i].enabled)
    }

    fn light(&mut self, line: usize, strategy: ScrollStrategy) {
        let up = self.lit.is_some_and(|l| line < l);
        (self.lit, self.lit_foot) = (Some(line), None);
        // Going up, the title over the first row of a group comes into view with it.
        let title = line
            .checked_sub(1)
            .filter(|l| up && self.page > 1 && matches!(self.lines[*l], Line::Title(_)));
        self.scroll.scroll_to_item(title.unwrap_or(line), strategy);
    }

    /// Lights the row `by` rows further; past an end it goes on at the other one when `wrap`.
    fn step(&mut self, by: isize, wrap: bool) {
        let rows: Vec<usize> = (0..self.lines.len())
            .filter(|l| self.can_light(*l))
            .collect();
        // What stays under the rows comes after the last one; a jump by a page or to the end stops at it.
        let all = rows.len() + if wrap { self.foot.len() } else { 0 };
        let Some(last) = all.checked_sub(1) else {
            return;
        };
        let foot = self.lit_foot.map(|f| rows.len() + f);
        let now = foot.or_else(|| self.lit.and_then(|l| rows.iter().position(|r| *r == l)));
        let to = match now {
            None => {
                if by < 0 {
                    last
                } else {
                    0
                }
            }
            Some(at) => {
                let to = at as isize + by;
                match wrap {
                    true => to.rem_euclid(all as isize) as usize,
                    false => to.clamp(0, last as isize) as usize,
                }
            }
        };
        match rows.get(to) {
            Some(row) => self.light(*row, ScrollStrategy::Nearest),
            None => (self.lit, self.lit_foot) = (None, Some(to - rows.len())),
        }
    }

    /// Does what a line under the rows says: the list closes first.
    fn press_foot(&mut self, n: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(foot) = self.foot.get(n).cloned() else {
            return;
        };
        self.finish(None, window, cx);
        window.defer(cx, move |window, cx| (foot.act)(window, cx));
    }

    /// The highlighted row, or line under them, is taken; false when there is none.
    fn press(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        match (self.lit_foot, self.lit_item()) {
            (Some(n), _) => self.press_foot(n, window, cx),
            (None, Some(i)) => self.finish(Some(i), window, cx),
            (None, None) => return false,
        }
        true
    }

    fn open_more(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(more) = self.more.clone().filter(|_| !self.items[i].more.is_empty()) else {
            return false;
        };
        window.defer(cx, move |window, cx| more(i, window, cx));
        true
    }

    /// Jumps to the next row that starts with what was typed in the last moment.
    fn type_ahead(&mut self, text: &str) {
        let now = Instant::now();
        if self
            .typed
            .1
            .is_none_or(|t| now.duration_since(t) > TYPE_AHEAD)
        {
            self.typed.0.clear();
        }
        self.typed.0.push_str(&text.to_lowercase());
        self.typed.1 = Some(now);
        let word = self.typed.0.clone();
        // The same letter again goes to the next row with it.
        let repeated = word.chars().count() > 1 && word.chars().all(|c| word.starts_with(c));
        let word = if repeated {
            word.chars().take(1).collect()
        } else {
            word
        };
        let fresh = repeated || word.chars().count() == 1;
        let from = self.lit.map_or(0, |l| if fresh { l + 1 } else { l });
        let n = self.lines.len();
        let hit = (0..n).map(|i| (from + i) % n).find(|l| self.can_light(*l) && matches!(self.lines[*l], Line::Row(i) if self.items[i].label.to_lowercase().starts_with(&word)));
        if let Some(line) = hit {
            self.light(line, ScrollStrategy::Nearest);
        }
    }

    /// Takes a key of the open list; false when it means nothing here (a field that keeps the keyboard then has it).
    pub fn key(&mut self, stroke: &Keystroke, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let m = &stroke.modifiers;
        if m.control || m.alt || m.platform || m.function {
            return false;
        }
        let page = self.page.saturating_sub(1).max(1) as isize;
        let typing = self.filter.is_some() || self.beside_text;
        match stroke.key.as_str() {
            "up" if !m.shift => self.step(-1, true),
            "down" if !m.shift => self.step(1, true),
            "pageup" => self.step(-page, false),
            "pagedown" => self.step(page, false),
            // In a text the caret keeps Home and End.
            "home" if !self.beside_text => self.step(isize::MIN / 2, false),
            "end" if !self.beside_text => self.step(isize::MAX / 2, false),
            "enter" if !self.press(window, cx) => return false,
            "tab" if self.beside_text && !m.shift && !self.press(window, cx) => return false,
            "enter" => {}
            "tab" if self.beside_text && !m.shift => {}
            "right" if !m.shift => match self.lit_item() {
                Some(i) if self.open_more(i, window, cx) => {}
                _ => return false,
            },
            "escape" | "tab" => self.finish(None, window, cx),
            "space" if !typing && self.typed.1.is_none_or(|t| t.elapsed() > TYPE_AHEAD) => {
                match self.lit_item() {
                    Some(i) => self.finish(Some(i), window, cx),
                    None => return true,
                }
            }
            _ if !typing => match &stroke.key_char {
                Some(text) if !text.chars().any(char::is_control) => self.type_ahead(text),
                _ => return false,
            },
            _ => return false,
        }
        cx.notify();
        true
    }

    /// Closes it: the keyboard goes back and `done` hears of the row, once.
    fn finish(&mut self, row: Option<usize>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(done) = self.done.take() else { return };
        if let Some(before) = self.before.take() {
            window.focus(&before, cx);
        }
        // After this update, so `done` may read the list, open another or change anything.
        window.defer(cx, move |window, cx| done(row, window, cx));
    }

    /// Closes it from outside, as Escape does.
    pub fn close(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.finish(None, window, cx);
    }

    fn line(&self, at: usize, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let i = match self.lines[at] {
            Line::Row(i) => i,
            Line::Title(i) => {
                return div()
                    .h(self.row)
                    .px(px_space(Space::S))
                    .pb(px_space(Space::Xxs))
                    .flex()
                    .items_end()
                    .type_role(TypeRole::UiSmall)
                    .text_color(theme::color(ColorRole::Muted))
                    .child(div().truncate().child(self.items[i].group.clone()))
                    .into_any_element();
            }
        };
        let item = self.items[i].clone();
        let lit = self.lit == Some(at);
        let ink = if item.enabled {
            ColorRole::Foreground
        } else {
            ColorRole::Faint
        };
        let rows_before = self.lines[..at]
            .iter()
            .filter(|l| matches!(l, Line::Row(_)))
            .count();
        let rows = self
            .lines
            .iter()
            .filter(|l| matches!(l, Line::Row(_)))
            .count();
        let check = div()
            .w(px_size(Size::IconSmall))
            .flex_none()
            .when(item.on, |d| {
                d.child(icon(Icon::Check, Size::IconSmall, ColorRole::Foreground))
            })
            .children((item.icon.filter(|_| !item.on)).map(|i| icon(i, Size::IconSmall, ink)));
        // Beside a text nothing is in use: no room for the check.
        let plain = self.beside_text && !self.items.iter().any(|i| i.on);
        let side = self.row - px_space(Space::Xs) * 2.0;
        let lead = item.lead.as_ref().map(|draw| draw(window, cx));
        div()
            .id(("pick-row", at))
            .debug_selector(|| format!("pick-row-{i}"))
            .role(Role::ListBoxOption)
            .aria_label(
                [&item.label, &item.sub, &item.detail]
                    .into_iter()
                    .filter(|t| !t.is_empty())
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
            )
            .aria_selected(item.on)
            .aria_position_in_set(rows_before + 1)
            .aria_size_of_set(rows)
            .when(lit, |d| d.aria_active_descendant())
            .w_full()
            .h(self.row)
            .pl(px_space(Space::S))
            .pr(px_space(Space::S) + px_size(Size::ScrollBarTrack))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .rounded(px_radius(Radius::Small))
            .when(lit, |d| d.bg(theme::hsla(tk::menu_highlight(false))))
            .when(!plain, |d| d.child(check))
            .children(self.items.iter().any(|i| i.pictured).then(|| {
                div()
                    .size(side)
                    .flex_none()
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px_radius(Radius::Small))
                    .overflow_hidden()
                    .when(lead.is_some(), |d| d.bg(theme::color(ColorRole::Field)))
                    .children(lead)
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_color(theme::color(ink))
                    .child(div().truncate().child(item.label.clone()))
                    .when(!item.sub.is_empty(), |d| {
                        d.child(
                            div()
                                .truncate()
                                .type_role(TypeRole::UiSmall)
                                .text_color(theme::hsla(tk::row_detail(lit)))
                                .child(item.sub.clone()),
                        )
                    }),
            )
            .when(!item.detail.is_empty(), |d| {
                d.child(
                    div()
                        .flex_none()
                        .type_role(TypeRole::UiSmall)
                        .text_color(theme::hsla(tk::row_detail(lit)))
                        .child(item.detail.clone()),
                )
            })
            .when(!item.more.is_empty(), |d| {
                d.child(
                    div()
                        .id(("pick-more", at))
                        .debug_selector(|| format!("pick-more-{i}"))
                        .role(Role::Button)
                        .aria_label(format!("{} of {}", item.more, item.label))
                        .flex_none()
                        .min_h(px_size(Size::Control))
                        .px(px_space(Space::Xs))
                        .flex()
                        .items_center()
                        .gap(px_space(Space::Xs))
                        .rounded(px_radius(Radius::Small))
                        .type_role(TypeRole::UiSmall)
                        .text_color(theme::hsla(tk::row_detail(lit)))
                        .hover(|s| s.bg(theme::color(ColorRole::Field)))
                        .child(item.more.clone())
                        .child(icon(Icon::CaretRight, Size::IconSmall, ColorRole::Muted))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            cx.stop_propagation();
                            this.open_more(i, window, cx);
                        })),
                )
            })
            .when(item.enabled, |d| {
                d.cursor_pointer()
                    .on_mouse_move(cx.listener(move |this, _: &MouseMoveEvent, _, cx| {
                        if this.lit != Some(at) {
                            (this.lit, this.lit_foot) = (Some(at), None);
                            cx.notify();
                        }
                    }))
                    .on_click(
                        cx.listener(move |this, _, window, cx| this.finish(Some(i), window, cx)),
                    )
            })
            .into_any_element()
    }
}

impl PickList {
    /// Line `n` of what stays under the rows.
    fn foot_line(&self, n: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let foot = &self.foot[n];
        let lit = self.lit_foot == Some(n);
        div()
            .id(("pick-foot", n))
            .debug_selector(|| format!("pick-foot-{n}"))
            .role(Role::Button)
            .aria_label(foot.label.clone())
            .when(lit, |d| d.aria_active_descendant())
            .h(px_size(Size::Control))
            .px(px_space(Space::S))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .rounded(px_radius(Radius::Small))
            .cursor_pointer()
            .when(lit, |d| d.bg(theme::hsla(tk::menu_highlight(false))))
            .child(icon(foot.glyph, Size::IconSmall, ColorRole::Muted))
            .child(div().truncate().child(foot.label.clone()))
            .on_mouse_move(cx.listener(move |this, _: &MouseMoveEvent, _, cx| {
                if this.lit_foot != Some(n) {
                    (this.lit, this.lit_foot) = (None, Some(n));
                    cx.notify();
                }
            }))
            .on_click(cx.listener(move |this, _, window, cx| this.press_foot(n, window, cx)))
    }
}

impl Render for PickList {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = window.viewport_size();
        let (pad, edge) = (px_space(Space::Xxs), px_size(Size::Hairline));
        let filter_height = if self.filter.is_some() {
            px_size(Size::ControlRoomy) + pad
        } else {
            Pixels::ZERO
        };
        let note_height = if self.note.is_some() {
            px_size(Size::Control)
        } else {
            Pixels::ZERO
        };
        let foot_height = match self.foot.len() {
            0 => Pixels::ZERO,
            n => px_size(Size::Control) * n as f32 + pad * 2.0 + edge,
        };
        let frame = (pad + edge) * 2.0 + filter_height + note_height + foot_height;
        // The side is chosen for the whole list, so it does not jump while the filter shortens it.
        let titles = self
            .items
            .iter()
            .zip([None].into_iter().chain(self.items.iter().map(Some)))
            .filter(|(i, last)| !i.group.is_empty() && last.is_none_or(|l| l.group != i.group))
            .count();
        let whole = place(
            self.trigger,
            view.height,
            self.row * (self.items.len() + titles) as f32,
            frame,
        );
        let height = (self.row * self.lines.len().max(1) as f32).min(whole.rows);
        self.page = ((height / self.row) as usize).max(1);
        let width = self.width.min(view.width - px_space(Space::S) * 2.0);
        let y = if whole.up {
            self.trigger.top() - gap()
        } else {
            self.trigger.bottom() + gap()
        };
        let x = if self.right {
            self.trigger.right()
        } else {
            self.trigger.left()
        };
        let corner = match (whole.up, self.right) {
            (false, false) => Anchor::TopLeft,
            (false, true) => Anchor::TopRight,
            (true, false) => Anchor::BottomLeft,
            (true, true) => Anchor::BottomRight,
        };
        let entity = cx.entity();
        let rows = uniform_list(
            "pick-rows",
            self.lines.len(),
            move |range: Range<usize>, window, cx| {
                entity.update(cx, |this, cx| {
                    range
                        .filter(|at| *at < this.lines.len())
                        .map(|at| this.line(at, window, cx))
                        .collect::<Vec<_>>()
                })
            },
        )
        .track_scroll(&self.scroll)
        .size_full();
        let body = match self.lines.is_empty() {
            true => div()
                .h(self.row)
                .px(px_space(Space::S))
                .flex()
                .items_center()
                .text_color(theme::color(ColorRole::Muted))
                .child(self.empty.clone())
                .into_any_element(),
            false => div()
                .id("pick-rows-frame")
                .role(Role::ListBox)
                .aria_label(self.title.clone())
                .relative()
                .h(height)
                .child(rows)
                .child(scrollbar(&self.scroll))
                .into_any_element(),
        };
        let aside = self
            .aside
            .clone()
            .and_then(|draw| draw(self.lit_item()?, window, cx));
        let field = self.filter.as_ref().map(|(f, _)| {
            div()
                .pb(pad)
                .child(Input::new(f).aria_label(format!("Filter {}", self.title)))
        });
        let note = self.note.clone().map(|text| {
            div()
                .h(note_height)
                .px(px_space(Space::S))
                .flex()
                .items_center()
                .type_role(TypeRole::UiSmall)
                .text_color(theme::color(ColorRole::Muted))
                .id("pick-note")
                .role(Role::Status)
                .aria_label(text.clone())
                .child(div().truncate().child(text))
        });
        let foot = (!self.foot.is_empty()).then(|| {
            let rows = (0..self.foot.len()).map(|n| self.foot_line(n, cx));
            div()
                .mt(pad)
                .pt(pad)
                .border_t_1()
                .border_color(theme::color(ColorRole::Border))
                .children(rows.collect::<Vec<_>>())
        });
        let trigger = self.trigger;
        let beside_text = self.beside_text;
        // The filter stays next to the trigger, so it does not move while the list gets shorter.
        let drawn = self.drawn.clone();
        let measure = canvas(move |b, _, _| drawn.set(b), |_, _, _, _| ());
        let column = div().relative().child(measure.absolute().inset_0());
        let column = column.w(width).flex().flex_col().children(note).map(|d| {
            if whole.up {
                d.child(body)
                    .children(foot)
                    .children(field.map(|f| f.pt(pad).pb_0()))
            } else {
                d.children(field).child(body).children(foot)
            }
        });
        deferred(
            anchored()
                .position(point(x, y))
                .anchor(corner)
                .snap_to_window_with_margin(px_space(Space::S))
                .child(
                    div()
                        .id("pick-list")
                        .debug_selector(|| "pick-list".into())
                        // Keeps the canvas' own keys away while it is open.
                        .key_context("CanvasMenu")
                        .track_focus(&self.focus)
                        .occlude()
                        .capture_action(
                            cx.listener(|this, _: &MoveUp, window, cx| this.act("up", window, cx)),
                        )
                        .capture_action(cx.listener(|this, _: &MoveDown, window, cx| {
                            this.act("down", window, cx)
                        }))
                        .capture_action(cx.listener(|this, _: &MovePageUp, window, cx| {
                            this.act("pageup", window, cx)
                        }))
                        .capture_action(cx.listener(|this, _: &MovePageDown, window, cx| {
                            this.act("pagedown", window, cx)
                        }))
                        .capture_action(cx.listener(|this, _: &MoveHome, window, cx| {
                            this.act("home", window, cx)
                        }))
                        .capture_action(
                            cx.listener(|this, _: &MoveEnd, window, cx| {
                                this.act("end", window, cx)
                            }),
                        )
                        .capture_action(
                            cx.listener(|this, _: &Enter, window, cx| {
                                this.act("enter", window, cx)
                            }),
                        )
                        .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                            this.act("escape", window, cx)
                        }))
                        .capture_action(cx.listener(|this, _: &IndentInline, window, cx| {
                            this.act("tab", window, cx)
                        }))
                        .capture_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                            if this.key(&e.keystroke, window, cx) {
                                cx.stop_propagation();
                            }
                        }))
                        .when(beside_text, |d| {
                            // A press on it must not take the keyboard from the field.
                            d.on_mouse_down(MouseButton::Left, |_, window, cx| {
                                window.prevent_default();
                                cx.stop_propagation();
                            })
                        })
                        .when(!beside_text, |d| {
                            d.on_mouse_down_out(cx.listener(
                                move |this, e: &MouseDownEvent, window, cx| {
                                    // The trigger's own click closes it.
                                    if !trigger.contains(&e.position) {
                                        this.finish(None, window, cx);
                                    }
                                },
                            ))
                        })
                        .p(pad)
                        .flex()
                        .rounded(px_radius(Radius::Medium))
                        .bg(theme::color(ColorRole::SurfaceRaised))
                        .border_1()
                        .border_color(theme::color(ColorRole::Border))
                        .elevation(Elevation::Popup)
                        .type_role(TypeRole::Ui)
                        .text_color(theme::color(ColorRole::Foreground))
                        .child(crate::tip::modal("pick-list-mark"))
                        .child(column)
                        .children(aside),
                ),
        )
        .with_priority(1)
    }
}

impl PickList {
    /// The filter field's own keys come as actions.
    fn act(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        let stroke = Keystroke {
            key: key.into(),
            ..Keystroke::default()
        };
        if self.key(&stroke, window, cx) {
            cx.stop_propagation();
        }
    }
}

/// The scrollbar over the right edge of a scrolling list; it is always there while the list is longer than its frame.
/// The parent is `relative` and as tall as the list.
pub fn scrollbar<H: ScrollbarHandle + Clone>(scroll: &H) -> impl IntoElement + use<H> {
    div().absolute().inset_0().child(
        Scrollbar::vertical(scroll)
            .mode(ScrollbarMode::Always)
            .viewport_from_layout(),
    )
}

/// A list that takes the height that is left, with its scrollbar.
pub fn scrolling<H: ScrollbarHandle + Clone>(list: impl IntoElement, scroll: &H) -> Div {
    div()
        .relative()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .child(list)
        .child(scrollbar(scroll))
}

/// A button that shows the row in use and opens the list under it. `title` names both.
pub fn dropdown(
    id: impl Into<ElementId>,
    title: impl Into<SharedString>,
    items: Vec<Item>,
    pick: impl Fn(usize, &mut Window, &mut App) + 'static,
) -> Dropdown {
    Dropdown {
        id: id.into(),
        title: title.into(),
        items,
        pick: Rc::new(pick),
        tall: false,
        wide: false,
    }
}

impl Dropdown {
    /// As high as a list row: beside the search field of a page.
    pub fn tall(mut self) -> Self {
        self.tall = true;
        self
    }

    /// As wide as its place and as high as the fields of a dialog.
    pub fn wide(mut self) -> Self {
        self.wide = true;
        self
    }
}

#[derive(IntoElement)]
pub struct Dropdown {
    tall: bool,
    wide: bool,
    id: ElementId,
    title: SharedString,
    items: Vec<Item>,
    pick: Rc<dyn Fn(usize, &mut Window, &mut App)>,
}

impl RenderOnce for Dropdown {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let open = window.use_keyed_state(self.id.clone(), cx, |_, _| None::<Entity<PickList>>);
        let shown = open.read(cx).clone();
        let now = self
            .items
            .iter()
            .find(|i| i.on)
            .map(|i| i.label.clone())
            .unwrap_or_default();
        let bounds = Rc::new(Cell::new(Bounds::default()));
        let measured = bounds.clone();
        let (title, items, pick) = (self.title.clone(), self.items, self.pick);
        div()
            .relative()
            .child(
                Button::new(self.id)
                    .accessibility_label(format!("{}: {now}", self.title))
                    .child(div().type_role(TypeRole::Ui).child(now))
                    .dropdown_caret(true)
                    .outline()
                    .small()
                    // As tall as the buttons it stands beside.
                    .h(theme::px_size(Size::Control))
                    .rounded(theme::px_radius(Radius::Medium))
                    .bg(theme::color(ColorRole::Field))
                    .when(self.tall, |b| {
                        b.h(theme::px_size(Size::ListRow))
                            .px(theme::px_space(Space::M))
                            .type_role(TypeRole::Ui)
                    })
                    .when(self.wide, |b| {
                        b.w_full()
                            .h(theme::scaled(tk::assets::FIELD))
                            .px(theme::px_space(Space::M))
                            .type_role(TypeRole::Ui)
                    })
                    .on_click(move |_, window, cx| {
                        if let Some(list) = open.read(cx).clone() {
                            return list.update(cx, |list, cx| list.close(window, cx));
                        }
                        let (slot, pick) = (open.clone(), pick.clone());
                        let list = PickList::open(
                            title.clone(),
                            items.clone(),
                            bounds.get(),
                            window,
                            cx,
                            move |row, window, cx| {
                                slot.update(cx, |slot, cx| {
                                    *slot = None;
                                    cx.notify();
                                });
                                if let Some(row) = row {
                                    pick(row, window, cx);
                                }
                            },
                        );
                        list.update(cx, |list, _| list.align_right());
                        open.update(cx, |slot, cx| {
                            *slot = Some(list);
                            cx.notify();
                        });
                    }),
            )
            .child(
                canvas(move |b, _, _| measured.set(b), |_, _, _, _| ())
                    .absolute()
                    .inset_0(),
            )
            .children(shown)
    }
}

#[cfg(test)]
#[path = "pick_list_tests.rs"]
mod tests;
