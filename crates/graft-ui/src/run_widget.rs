//! The floating Run widget: where the user commits to a run. One card of two decks inside the canvas. The Run row
//! commits: Run, then how many (minus halves, the number, plus doubles) and the Run menu. It never moves and never
//! does anything else: while runs go its word is Add, and a press queues that many more. The deck beyond it, away from
//! the canvas edge, says what goes on and holds everything that pauses or stops ([`deck`], drawn in `deck`). On the left
//! and right edges the row is a column and the deck stands beside it.
//!
//! The widget knows only its own state ([`RunState`]), which `feed` reads from the app at most four times a second,
//! and hands what is pressed to its [`RunActions`]. The canvas places it in one of eight places (`canvas::run_dock`);
//! dragging it shows the places it may take and it snaps to the nearest on release.

mod act;
mod count;
mod deck;
#[cfg(any(test, feature = "dev"))]
pub(crate) mod demo;
mod feed;
mod row;
mod state;
mod tally;
#[cfg(test)]
mod tests;

use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{ColorRole, Elevation, Radius, TypeRole, activity, canvas::run_pill as pill};
use std::rc::Rc;
use std::time::Instant;

use crate::bridge::EngineBridge;
use crate::canvas::run_dock::{RunExtent, narrow, pill_size};
use crate::canvas::widgets::{Press, tracker};
use crate::canvas::{CanvasView, RunDock};
use crate::icons::Icon;
use crate::shell::Shell;
use crate::theme::{self, StyledExt, scaled};
use act::{RunActions, ShellActions};
use count::Typed;
use feed::RunFeed;
pub(crate) use state::left;
use state::{Act, Deck, Phase, RunState};

/// The keys a field needs for itself with Ctrl held; every other shortcut is the app's.
const FIELD_KEYS: [&str; 14] = [
    "a",
    "c",
    "v",
    "x",
    "y",
    "z",
    "left",
    "right",
    "up",
    "down",
    "home",
    "end",
    "backspace",
    "delete",
];

/// What a button without a word says when the pointer rests on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hint {
    Minus,
    Count,
    Plus,
    Menu,
    /// A button of the deck.
    Deck(&'static str),
}

impl Hint {
    fn text(self) -> SharedString {
        match self {
            Hint::Minus => "Half as many".into(),
            Hint::Plus => "Twice as many".into(),
            Hint::Count => format!(
                "1 to {}: type, scroll, or press Up and Down",
                graft_graph::MAX_RUN_COUNT
            )
            .into(),
            Hint::Menu => "More ways to run".into(),
            Hint::Deck("Stop") => crate::frame::hint("Stop", &crate::actions::CancelRun).into(),
            Hint::Deck(text) => text.into(),
        }
    }
}

/// How the deck opens: from one height to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Opening {
    turn: u64,
    from: f32,
    to: f32,
}

pub struct RunWidget {
    canvas: Entity<CanvasView>,
    shell: WeakEntity<Shell>,
    actions: Rc<dyn RunActions>,
    /// Reads the app; none while a made-up state is shown.
    feed: Option<Entity<RunFeed>>,
    state: RunState,
    /// The deck for the state, kept so that the canvas knows its height before anything is drawn.
    deck: Option<Deck>,
    opening: Opening,
    extent: Rc<RunExtent>,
    /// The count field, and whether it holds more runs than one press may queue.
    input: Entity<InputState>,
    too_many: bool,
    /// Something was typed that is not applied yet: a panel that takes the keyboard draws the window before the field
    /// hears that it lost it.
    unkept: bool,
    /// The list of counts is open.
    list: bool,
    /// "Until stopped" was chosen in place of a number.
    endless: bool,
    /// Stop asked which runs; each time it asks has its number, so an old timer closes nothing.
    asking: bool,
    asked: u64,
    /// The time so far is shown in place of the time left.
    so_far: bool,
    /// The button without a word under the pointer, and its hint once the pointer rested there.
    pointed: Option<Hint>,
    hint: Option<Hint>,
    hints: u64,
    drag: Option<Press>,
    /// The drag that just ended ate the click its release would make.
    eaten: bool,
    /// Counts the presses of minus and plus; a held press repeats until the count moves on.
    hold: u64,
    pressed: Option<Instant>,
    sweeping: bool,
    drawn: Option<Instant>,
    /// The keyboard's places: Run, minus, plus, menu; then the deck's buttons.
    row_focus: [FocusHandle; 4],
    deck_focus: [FocusHandle; 5],
    _watch: Vec<Subscription>,
}

impl RunWidget {
    pub fn new(
        shell: &Entity<Shell>,
        canvas: Entity<CanvasView>,
        bridge: Entity<EngineBridge>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let input = cx.new(|cx| InputState::new(window, cx));
        let me = cx.weak_entity();
        // Enter and leaving the field apply what was typed.
        let on_input = window.subscribe(&input, cx, move |_, e: &InputEvent, window, cx| {
            let e = e.clone();
            me.update(cx, |this, cx| match e {
                InputEvent::PressEnter { .. } => {
                    this.commit(true, window, cx);
                }
                InputEvent::Blur => {
                    this.list = false;
                    this.commit(false, window, cx);
                }
                InputEvent::Change => {
                    this.unkept = this.typing(window, cx);
                    this.typed(cx)
                }
                InputEvent::Focus => {}
            })
            .ok();
        });
        // Before the field's own keys and the app's shortcuts: Up and Down step, Escape drops what was typed, and
        // Run (Ctrl+Enter) must find the typed count kept.
        let me = cx.weak_entity();
        let keys = cx.intercept_keystrokes(move |e, window, cx| {
            let handled = me
                .update(cx, |this, cx| {
                    this.key(e.keystroke.key.as_str(), e.keystroke.modifiers, window, cx)
                })
                .unwrap_or(false);
            if handled {
                cx.stop_propagation();
            }
        });
        let feed = {
            let (canvas, widget) = (canvas.clone(), cx.weak_entity());
            cx.new(|cx| RunFeed::new(shell, canvas, bridge, widget, cx))
        };
        let stop = |cx: &mut Context<Self>| cx.focus_handle().tab_stop(true);
        Self {
            canvas,
            shell: shell.downgrade(),
            actions: Rc::new(ShellActions {
                shell: shell.downgrade(),
                feed: feed.clone(),
            }),
            feed: Some(feed),
            state: RunState::default(),
            deck: None,
            opening: Opening::default(),
            extent: Rc::default(),
            input,
            too_many: false,
            unkept: false,
            list: false,
            endless: false,
            asking: false,
            asked: 0,
            so_far: false,
            pointed: None,
            hint: None,
            hints: 0,
            drag: None,
            eaten: false,
            hold: 0,
            pressed: None,
            sweeping: false,
            drawn: None,
            row_focus: std::array::from_fn(|_| stop(cx)),
            deck_focus: std::array::from_fn(|_| stop(cx)),
            _watch: vec![on_input, keys],
        }
    }

    /// Cancelled runs were queued again: they go on in their count.
    pub(crate) fn came_back(
        &mut self,
        jobs: Vec<(graft_engine::JobId, graft_engine::JobId)>,
        cx: &mut Context<Self>,
    ) {
        if let Some(feed) = &self.feed {
            feed.update(cx, |f, _| f.came_back(jobs));
        }
    }

    /// What the deck says, its second line and its words, for a test.
    #[cfg(test)]
    pub(crate) fn said(&self) -> String {
        let Some(deck) = &self.deck else {
            return String::new();
        };
        let line = deck.line.iter().map(|p| match p {
            state::Piece::Plain(t) | state::Piece::Failed(t) | state::Piece::Bright(t) => t,
            state::Piece::Link(_, t) => t,
        });
        let words = deck.words.iter().map(|w| &w.label);
        let all: Vec<&str> = (std::iter::once(&deck.title).chain(line).chain(words))
            .map(|t| t.as_ref())
            .collect();
        all.join(" | ")
    }

    /// Whether another run of the workflow in this tab makes something new; none when that is not known.
    pub(crate) fn varies(&mut self, uid: u64, cx: &mut Context<Self>) -> Option<bool> {
        let feed = self.feed.clone()?;
        feed.update(cx, |f, cx| f.varies(uid, cx))
    }

    /// Run until stopped ended because of that.
    pub(crate) fn repeated(&mut self, uid: u64, cx: &mut Context<Self>) {
        if let Some(feed) = &self.feed {
            feed.update(cx, |f, cx| {
                f.repeated(uid);
                f.tell_now(cx);
            });
        }
    }

    /// What the canvas needs to know to place it.
    pub fn extent(&self) -> Rc<RunExtent> {
        self.extent.clone()
    }

    /// The app has something new to show; false when it is what is shown already.
    fn set_state(&mut self, state: RunState, cx: &mut Context<Self>) -> bool {
        if self.state == state {
            return false;
        }
        if self.state.count != state.count {
            self.endless = false;
        }
        self.state = state;
        if self.asking && !state::stop_asks(&self.state.phase) {
            self.asking = false;
        }
        self.changed(cx);
        true
    }

    /// The state, or what was chosen in the widget, is different: the deck follows.
    fn changed(&mut self, cx: &mut Context<Self>) {
        self.deck = state::deck(&self.state.phase, self.asking, self.so_far);
        let height = self.deck.as_ref().map_or(0.0, Deck::height);
        if height != self.opening.to {
            self.opening = Opening {
                turn: self.opening.turn + 1,
                from: self.opening.to,
                to: height,
            };
            self.extent.deck.set(scaled(height));
        }
        let sweeps = (self.deck.as_ref())
            .and_then(|d| d.bar)
            .is_some_and(|b| b.share.part().is_none() && !b.held);
        self.extent.sweeps.set(sweeps && !cx.reduce_motion());
        self.sweep(cx);
        cx.notify();
    }

    /// While the bar has no share to show it moves with the canvas, which draws while a node works. Only when the
    /// canvas stands still does the widget ask for pictures of its own.
    fn sweep(&mut self, cx: &mut Context<Self>) {
        if self.sweeping || !self.extent.sweeps.get() {
            return;
        }
        self.sweeping = true;
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(activity::REDRAW_INTERVAL)
                    .await;
                let goes = this.update(cx, |this, cx| {
                    this.sweeping = this.extent.sweeps.get();
                    let rested = (this.drawn)
                        .is_none_or(|d| d.elapsed() * 3 > activity::REDRAW_INTERVAL * 2);
                    if this.sweeping && rested {
                        cx.notify();
                    }
                    this.sweeping
                });
                if !goes.unwrap_or(false) {
                    break;
                }
            }
        })
        .detach();
    }

    fn typing(&self, window: &Window, cx: &App) -> bool {
        self.input.read(cx).focus_handle(cx).is_focused(window)
    }

    /// Run > Run Count…: the keyboard goes to the field with its number selected, and the list opens.
    pub fn focus_count(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.list = true;
        self.hush();
        crate::numeric::focus_all(&self.input, window, cx);
        cx.notify();
    }

    fn show(&self, count: u32, window: &mut Window, cx: &mut Context<Self>) {
        self.input
            .update(cx, |s, cx| s.set_value(count.to_string(), window, cx));
    }

    fn to_canvas(&self, window: &mut Window, cx: &mut Context<Self>) {
        let focus = self.canvas.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
    }

    fn typed(&mut self, cx: &mut Context<Self>) {
        let over = count::typed(&self.input.read(cx).value()) == Typed::TooMany;
        if self.too_many != over {
            self.too_many = over;
            cx.notify();
        }
    }

    fn set_count(&mut self, count: u32, cx: &mut Context<Self>) {
        self.endless = false;
        if count == self.state.count {
            return;
        }
        self.state.count = count;
        if self.feed.is_some()
            && let Some(shell) = self.shell.upgrade()
        {
            shell.update(cx, |s, cx| s.set_run_count(count, cx));
        }
    }

    /// Applies what is typed (an unreadable text goes back to the count, a number past the limit stays and is not
    /// used), and gives the keyboard back to the canvas when asked to. False when there is no number to use.
    fn commit(&mut self, refocus: bool, window: &mut Window, cx: &mut Context<Self>) -> bool {
        self.unkept = false;
        let text = self.input.read(cx).value();
        let now = match count::typed(&text) {
            Typed::TooMany => {
                self.too_many = true;
                cx.notify();
                return false;
            }
            Typed::Count(n) if !(self.endless && n == self.state.count) => n,
            _ => self.state.count,
        };
        self.too_many = false;
        if now != self.state.count {
            self.set_count(now, cx);
        }
        if text.as_ref() != now.to_string() {
            self.show(now, window, cx);
        }
        if refocus {
            self.list = false;
            self.to_canvas(window, cx);
        }
        cx.notify();
        true
    }

    /// Changes the typed number (or the count); the field shows the result.
    fn change(
        &mut self,
        how: impl FnOnce(u32) -> u32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let from = match count::typed(&self.input.read(cx).value()) {
            Typed::Count(n) if self.typing(window, cx) => n,
            Typed::TooMany => graft_graph::MAX_RUN_COUNT,
            _ => self.state.count,
        };
        let to = how(from);
        self.too_many = false;
        self.set_count(to, cx);
        self.show(to, window, cx);
        if self.typing(window, cx) {
            crate::numeric::focus_all(&self.input, window, cx);
        }
        cx.notify();
    }

    /// The widget's keys: the field's while it has the keyboard, the arrows between buttons, Escape. True when
    /// handled here.
    fn key(
        &mut self,
        key: &str,
        m: Modifiers,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.typing(window, cx) {
            return !m.modified() && self.arrow(key, window, cx);
        }
        if m.control || m.platform {
            // A shortcut of the app (Run, Save, Undo...): it finds the typed count kept. The field's own editing
            // keys stay the field's.
            if !FIELD_KEYS.contains(&key) {
                self.commit(false, window, cx);
            }
            return false;
        }
        let by = if m.shift { 10 } else { 1 };
        match key {
            "up" if !m.alt => self.change(|n| count::stepped(n, by), window, cx),
            "down" if !m.alt => self.change(|n| count::stepped(n, -by), window, cx),
            "escape" => {
                self.too_many = false;
                self.list = false;
                self.show(self.state.count, window, cx);
                self.to_canvas(window, cx);
                cx.notify();
            }
            _ => return false,
        }
        true
    }

    /// The arrows go from button to button while one has the keyboard, Escape goes back to the canvas.
    fn arrow(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let at = |list: &[FocusHandle]| list.iter().position(|f| f.is_focused(window));
        let (row, deck) = (at(&self.row_focus), at(&self.deck_focus));
        if key == "escape" {
            if self.asking {
                self.stop_asking(window, cx);
                return true;
            }
            if row.is_none() && deck.is_none() {
                return false;
            }
            self.to_canvas(window, cx);
            return true;
        }
        let step = |at: usize, len: usize| match key {
            "left" | "up" => at.checked_sub(1),
            "right" | "down" => Some(at + 1).filter(|n| *n < len),
            _ => None,
        };
        let buttons = self.deck.as_ref().map_or(0, Deck::buttons);
        let next = match (row, deck) {
            (Some(at), _) => step(at, self.row_focus.len()).map(|n| &self.row_focus[n]),
            (_, Some(at)) => step(at, buttons).map(|n| &self.deck_focus[n]),
            _ => return false,
        };
        if !["left", "right", "up", "down"].contains(&key) {
            return false;
        }
        if let Some(next) = next.cloned() {
            window.focus(&next, cx);
            cx.notify();
        }
        true
    }

    /// A press of minus or plus: one step now, and more while it is held.
    fn press_step(&mut self, up: bool, window: &mut Window, cx: &mut Context<Self>) {
        let step = if up { count::more } else { count::fewer };
        self.change(step, window, cx);
        self.hold += 1;
        let token = self.hold;
        cx.spawn_in(window, async move |this, cx| {
            cx.background_executor().timer(pill::HOLD_DELAY).await;
            loop {
                let again = this.update_in(cx, |this, window, cx| {
                    let go = this.hold == token;
                    if go {
                        this.change(step, window, cx);
                    }
                    go
                });
                if !again.unwrap_or(false) {
                    break;
                }
                cx.background_executor().timer(pill::HOLD_REPEAT).await;
            }
        })
        .detach();
    }

    fn release_step(&mut self) {
        self.hold += 1;
    }

    /// Whether Run queues anything now: the workflow is not known to be unable to run.
    fn runs_now(&self) -> bool {
        !matches!(
            self.state.phase,
            Phase::Blocked { .. } | Phase::NoEngine { .. }
        )
    }

    /// Runs wait or go (or are kept): one more press adds to them.
    fn adds(&self) -> bool {
        matches!(
            self.state.phase,
            Phase::Live(_) | Phase::Waiting { .. } | Phase::Stopping { .. } | Phase::Paused { .. }
        )
    }

    /// Run, by the button or by its shortcut. A second press right after the first is the same press, so a double
    /// click never queues twice as many.
    pub fn press_run(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.commit(self.typing(window, cx), window, cx) {
            crate::numeric::focus_all(&self.input, window, cx);
            return;
        }
        let now = cx.background_executor().now();
        if (self.pressed).is_some_and(|p| now.saturating_duration_since(p) < pill::DOUBLE_PRESS) {
            return;
        }
        self.pressed = Some(now);
        self.list = false;
        let act = match std::mem::take(&mut self.endless) {
            true => Act::RunUntilStopped,
            false => Act::Run,
        };
        if act == Act::Run
            && let Some(feed) = &self.feed
        {
            let runs = self.state.count;
            feed.update(cx, |f, _| f.used(runs));
        }
        self.act(act, window, cx);
        cx.notify();
    }

    fn act(&mut self, act: Act, window: &mut Window, cx: &mut Context<Self>) {
        self.hush();
        self.actions.clone().act(act, window, cx);
    }

    /// Stop, by the button or by its shortcut: one run stops at once, more than one asks which. False when the
    /// workflow on screen has nothing to stop.
    pub fn press_stop(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        // The shortcut may come before the widget was told of runs just queued.
        if let Some(feed) = self.feed.clone() {
            let state = feed.update(cx, |f, cx| f.state(cx));
            self.set_state(state, cx);
        }
        match &self.state.phase {
            phase if state::stop_asks(phase) => self.ask_stop(window, cx),
            Phase::Live(_) | Phase::Waiting { .. } | Phase::Paused { .. } => {
                self.act(Act::StopAll, window, cx)
            }
            Phase::Stopping { .. } => {}
            _ => return false,
        }
        true
    }

    fn ask_stop(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hush();
        self.asking = true;
        self.asked += 1;
        let asked = self.asked;
        self.changed(cx);
        // The milder answer has the keyboard.
        window.focus(&self.deck_focus[0], cx);
        cx.spawn_in(window, async move |this, cx| {
            cx.background_executor().timer(pill::CHOICE).await;
            this.update_in(cx, |this, window, cx| {
                if this.asking && this.asked == asked {
                    this.stop_asking(window, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn stop_asking(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.asking = false;
        self.changed(cx);
        if self.deck_focus.iter().any(|f| f.is_focused(window)) {
            self.to_canvas(window, cx);
        }
    }

    fn drag_move(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        if self.drag.as_mut().is_some_and(|d| d.follow(at)) {
            self.hush();
            cx.notify();
        }
    }

    /// Let go: a drag snaps to the nearest place it may take and keeps it; the click it would make is eaten.
    fn drag_end(&mut self, _at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(d) = self.drag.take() else { return };
        self.eaten = d.moved;
        if d.moved {
            self.canvas.update(cx, |c, cx| {
                let wide = c.canvas_bounds().map_or(Pixels::MAX, |b| b.size.width);
                let center = d.center(pill_size(c.run_dock().vertical(), wide));
                let dock = c.nearest_run_dock(center);
                c.set_run_dock(dock, cx);
            });
        }
        cx.notify();
    }

    /// The more button's Run menu, beside the widget.
    fn open_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hush();
        let canvas = self.canvas.read(cx);
        let dock = canvas.run_dock();
        let Some((mut anchor, vertical)) = canvas.run_widget_rect(dock) else {
            return;
        };
        // The menu leaves the deck in sight.
        if !vertical {
            let deck = self.extent.deck.get();
            anchor.size.height += deck;
            if dock.grows_up() {
                anchor.origin.y -= deck;
            }
        }
        let Some(bar) = self.shell.upgrade().map(|s| s.read(cx).menu_bar.clone()) else {
            return;
        };
        // After this click is handled (the menu bar reads the shell to grey its rows).
        window.defer(cx, move |window, cx| {
            bar.update(cx, |bar, cx| bar.open_run_menu(anchor, window, cx))
        });
    }

    /// The pointer came to a button without a word, or left it.
    fn hover(&mut self, hint: Hint, over: bool, cx: &mut Context<Self>) {
        // The next button hears of the pointer before the last one loses it: only its own hint goes with it.
        if !over && self.pointed != Some(hint) {
            return;
        }
        if self.hint.is_some() {
            cx.notify();
        }
        self.hush();
        if !over {
            return;
        }
        self.pointed = Some(hint);
        let turn = self.hints;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(pill::HINT_DELAY).await;
            this.update(cx, |this, cx| {
                if this.hints == turn {
                    this.hint = Some(hint);
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    fn hush(&mut self) {
        self.hints += 1;
        (self.pointed, self.hint) = (None, None);
    }

    /// A button of the widget: pressed by the mouse without taking the keyboard from where it is, reached with Tab
    /// and the arrows, with the Accent border while it has the keyboard.
    fn button(
        &self,
        id: &'static str,
        name: impl Into<SharedString>,
        focus: &FocusHandle,
    ) -> Stateful<Div> {
        div()
            .id(id)
            .debug_selector(move || id.to_owned())
            .track_focus(focus)
            .aria_label(name)
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(Radius::Small))
            .border_1()
            .border_color(theme::color(ColorRole::Accent).opacity(0.0))
            .focus_visible(|s| s.border_color(theme::color(ColorRole::Accent)))
            .cursor_pointer()
            .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
    }
}

/// Where the widget is drawn and which way it grows.
struct Frame {
    /// The Run row's size, hairlines included.
    size: gpui_kit::Size<Pixels>,
    vertical: bool,
    short: bool,
    /// The deck is above the row (else below it).
    up: bool,
    /// The deck is right of the column (else left of it).
    rightwards: bool,
    /// The deck beside the column.
    deck_length: Pixels,
}

/// The surface of the widget's cards.
fn card() -> Div {
    div()
        .bg(theme::color(ColorRole::SurfaceRaised))
        .border_1()
        .border_color(theme::color(ColorRole::Border))
        .rounded(theme::px_radius(Radius::Medium))
        .elevation(Elevation::Popup)
}

fn glyph(icon: Icon, size: f32, ink: Hsla) -> Svg {
    svg()
        .path(icon.path())
        .size(scaled(size))
        .flex_none()
        .text_color(ink)
}

impl Render for RunWidget {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.drawn = Some(Instant::now());
        let canvas = self.canvas.read(cx);
        let dock = canvas.run_dock();
        let (Some((rect, vertical)), Some(bounds)) =
            (canvas.run_widget_rect(dock), canvas.canvas_bounds())
        else {
            return div().into_any_element();
        };
        let wide = bounds.size.width;
        let beside = rect.size.width + scaled(pill::BESIDE + 2.0 * pill::INSET);
        let frame = Frame {
            size: rect.size,
            vertical,
            short: narrow(wide),
            up: dock.grows_up(),
            rightwards: dock == RunDock::Left,
            deck_length: scaled(pill::DECK_LENGTH).min(wide - beside),
        };
        let dragging = self.drag.filter(|d| d.moved);
        // Offsets from the dock's place (the canvas puts this view there).
        let offset = dragging.map_or(point(Pixels::ZERO, Pixels::ZERO), |d| {
            d.at - d.grab - rect.origin
        });
        let targets: Vec<(bool, Bounds<Pixels>)> = match dragging {
            Some(d) => {
                let near = canvas.nearest_run_dock(d.center(rect.size));
                RunDock::ALL
                    .into_iter()
                    .filter(|p| canvas.run_dock_offered(*p))
                    .filter_map(|p| canvas.run_widget_rect(p).map(|(r, _)| (p == near, r)))
                    .collect()
            }
            None => Vec::new(),
        };
        // The field shows the count unless somebody is typing in it, or left a number there that is too large.
        let shown = self.input.read(cx).value();
        if !self.typing(window, cx)
            && !self.too_many
            && shown.as_ref() != self.state.count.to_string()
        {
            if self.unkept {
                cx.defer_in(window, |this, window, cx| {
                    this.commit(false, window, cx);
                });
            } else {
                self.show(self.state.count, window, cx);
            }
        }
        let row = self.row(vertical, frame.short, window, cx);
        let deck = self.deck_element(&frame, cx);
        let (up, long) = (frame.up, rect.size.width);
        let origin = rect.origin;
        let press = cx.listener(move |this, e: &MouseDownEvent, _, cx| {
            this.eaten = false;
            this.drag = Some(Press::new(e.position, origin));
            cx.notify();
        });
        let body = card()
            .id("run-widget")
            .debug_selector(|| "run-widget".to_owned())
            .occlude()
            .absolute()
            .w(long)
            .on_mouse_down(MouseButton::Left, press);
        let list = (self.list || self.too_many).then(|| self.count_list(cx));
        let (list_gap, deck_high) = (scaled(pill::LIST_GAP), self.extent.deck.get());
        let place = div()
            .absolute()
            .left(offset.x)
            .top(offset.y)
            .w(rect.size.width)
            .h(rect.size.height);
        let place =
            if vertical {
                let beyond = rect.size.width + scaled(pill::BESIDE);
                let side = |d: Div| match frame.rightwards {
                    true => d.left(beyond),
                    false => d.right(beyond),
                };
                let below = match deck.is_some() {
                    true => deck_high + scaled(2.0 * pill::HAIRLINE) + list_gap,
                    false => Pixels::ZERO,
                };
                place
                    .child(body.top_0().left_0().h(rect.size.height).child(row))
                    .children(deck.map(|deck| {
                        side(div().absolute().top_0().w(frame.deck_length))
                            .child(card().id("run-widget-deck-card").occlude().child(deck))
                    }))
                    .children(list.map(|list| {
                        side(div().absolute().top(below).w(frame.deck_length)).child(list)
                    }))
            } else {
                let beyond = rect.size.height + deck_high + list_gap;
                place
                    .child(
                        body.left_0()
                            .map(|d| if up { d.bottom_0() } else { d.top_0() })
                            .flex()
                            .flex_col()
                            .map(|d| match up {
                                true => d.children(deck).child(row),
                                false => d.child(row).children(deck),
                            }),
                    )
                    .children(list.map(|list| {
                        div()
                            .absolute()
                            .left_0()
                            .w(long)
                            .map(|d| if up { d.bottom(beyond) } else { d.top(beyond) })
                            .child(list)
                    }))
            };
        let place = place.children(self.hint.map(|h| self.hint_element(h, &frame)));
        let mut root = div()
            .size_full()
            .relative()
            .text_color(theme::color(ColorRole::Foreground))
            .type_role(TypeRole::Ui);
        for (lit, r) in targets {
            let at = r.origin - rect.origin;
            let accent = theme::color(ColorRole::Accent);
            root = root.child(
                div()
                    .absolute()
                    .left(at.x)
                    .top(at.y)
                    .w(r.size.width)
                    .h(r.size.height)
                    .rounded(theme::px_radius(Radius::Medium))
                    .border_2()
                    .border_color(if lit {
                        accent
                    } else {
                        theme::color(ColorRole::Border).opacity(pill::TARGET_ALPHA * 2.0)
                    })
                    .bg(accent.opacity(if lit { pill::TARGET_ALPHA } else { 0.0 })),
            );
        }
        root.child(place)
            .children(
                self.drag
                    .is_some()
                    .then(|| tracker(cx.weak_entity(), RunWidget::drag_move, RunWidget::drag_end)),
            )
            .into_any_element()
    }
}
