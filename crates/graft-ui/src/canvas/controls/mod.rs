//! Node-row controls at the full level of detail, in two interchangeable sets:
//!
//! - `Kit`: gpui-kit's own Slider, NumberInput, Switch, Select and Input, as they come.
//! - `Rem`: Graft-owned rem-only slider, number, toggle, select trigger and seed controls (for
//!   gpui-kit controls whose px paddings and heights do not follow the canvas zoom);
//!   text entry stays gpui-kit's `Input`, restyled in rems.
//!
//! Widget entities (input, slider and select states) live in [`WidgetCache`], keyed by node and
//! input, created only for nodes drawn as live cards (every visible node at the full level of
//! detail, the live ones at the compact level) and evicted least recently used.
//!
//! What a widget shows may differ from the value it stands for (a one-line field drops line breaks,
//! a number is rounded for reading), so it is read back only after the widget reports an edit by the
//! user. A difference alone is never an edit. The numbers of sliders and rows are typed in a field of their own
//! (`number`), which follows the same rule.

pub mod abc;
pub(crate) mod asset;
pub mod bbox;
pub mod caption;
pub(crate) mod chips;
pub mod crop;
pub mod kit;
pub mod lyrics;
pub(crate) mod number;
pub mod pose;
pub mod publish;
pub mod rem;
pub mod repeat_rows;
pub mod rich;
pub mod text_field;

use gpui_kit::component::input::{InputEvent, InputState, TextareaState};
use gpui_kit::component::select::{SelectEvent, SelectState};
use gpui_kit::component::slider::{SliderEvent, SliderState, SliderValue};
use gpui_kit::component::IndexPath;
use gpui_kit::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use crate::numeric;

use super::model::{CanvasGraph, InputRow, SEED_MAX, Socket, Value, WidgetKind, float_range};

/// Which control set node rows use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidgetSet {
    Kit,
    Rem,
}

impl WidgetSet {
    #[cfg(feature = "dev")]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "kit" => Some(WidgetSet::Kit),
            "rem" => Some(WidgetSet::Rem),
            _ => None,
        }
    }

    #[cfg(feature = "dev")]
    pub fn name(self) -> &'static str {
        match self {
            WidgetSet::Kit => "gpui-kit",
            WidgetSet::Rem => "rem",
        }
    }
}

/// (node index, input index).
pub type Key = (u32, u16);

/// The element id of one row's control part (`prefix` names the part: "slider", "step-up", …).
fn id(prefix: &'static str, key: Key) -> ElementId {
    ElementId::NamedInteger(prefix.into(), u64::from(key.0) << 16 | u64::from(key.1))
}

#[derive(Clone)]
pub enum WidgetState {
    Input(Entity<InputState>),
    /// A field that keeps every character of its text: a prompt, or a text with line breaks or tabs.
    Area(Entity<TextareaState>),
    Slider(Entity<SliderState>),
    Select(Entity<SelectState<Vec<SharedString>>>),
    /// Several fields composing one text value (the structured caption form).
    Form(Entity<caption::Form>),
}

/// What is pressed under a text that names assets (`names`).
#[derive(Clone, Debug, PartialEq)]
pub enum NameAct {
    /// The details of chip `n`.
    Details(usize),
    /// What helps with chip `n`.
    Way(usize, super::names::Way),
    /// The same for the asset of an Asset node, or of a socket that takes one.
    Own(super::names::Way),
    /// The name that was meant goes into the text.
    Meant,
    /// The text and the files as they are sent.
    Gets,
}

/// Things a card asks the canvas view to do besides setting a value.
#[derive(Clone, Debug)]
pub enum RowAct {
    /// Open or close a node's "Advanced" fold.
    Fold(u32),
    /// Collapse a node to its header, or expand it (the header's chevron).
    Collapse(u32),
    /// Reset an input to its default (the hover action on a changed row).
    Reset(Key),
    /// Locate the file or model a node's issue is about (node, issue index).
    Locate(u32, usize),
    /// Download the declared model a node's issue is about (node, issue index).
    Download(u32, usize),
    /// Open the model picker for a model input (it opens under the input's field).
    PickModel(Key),
    /// Open the file dialog for a file input, the folder dialog for a folder input.
    PickFile(Key),
    /// "From Assets…" beside a file field.
    FromAssets(Key),
    /// Launch the mask painter for a mask input.
    PaintMask(Key),
    /// A press on a curve plot (window position, click count).
    CurveDown(Key, Point<Pixels>, usize),
    /// Choose the channel a curve edits.
    CurveChannel(Key, usize),
    /// Put the keyboard cursor in a prompt or file field.
    EditPrompt(Key),
    /// The same at this byte of its text, or with the word there selected.
    EditText(Key, usize, bool),
    /// Open the larger editor on this prompt's node.
    LargePrompt(Key),
    /// The pose editor of a pose input.
    Pose(Key, pose::PoseAct),
    /// The box, point or crop editor of a `bbox`, `points` or `crop` input.
    Region(Key, bbox::RegionAct),
    /// Open the model picker for row `n` of a repeat-rows input (`n` = the row count adds a row).
    PickRow(Key, usize),
    /// A press on a "+" row: adds the next part, or opens what a new subgraph socket can be.
    Add(Socket),
    /// The remove button of a part or a subgraph socket.
    Remove(Socket),
    /// The menu button of a subgraph socket.
    SocketMenu(Socket),
    /// Type the number of a slider or of a repeat-rows cell.
    EditNumber(number::Spot),
    /// Open the rows editor of an HTTP request's fields.
    EditFields(Key),
    /// A press on what stands under a text that names assets.
    Name(Key, NameAct),
    /// Draw the canvas again (a control shows a live value it has not set yet: a scrub).
    Refresh,
}

/// Callbacks a control uses to change its value; the canvas view supplies them.
#[derive(Clone)]
pub struct RowActions {
    pub act: Rc<dyn Fn(RowAct, &mut Window, &mut App)>,
    /// The channel each curve input edits (0 = master).
    pub curve_channel: Rc<RefCell<HashMap<Key, usize>>>,
    pub set: Rc<dyn Fn(Key, Value, &mut Window, &mut App)>,
    pub slider_down: Rc<dyn Fn(Key, Point<Pixels>, &mut Window, &mut App)>,
    /// Slider track bounds from the last prepaint, for drags handled by the canvas.
    pub tracks: Rc<RefCell<HashMap<Key, Bounds<Pixels>>>>,
    /// Open (or close) the option list of a select trigger.
    pub open_menu: Rc<dyn Fn(Key, &mut Window, &mut App)>,
    /// The row whose option list is open (its trigger shows the Accent border).
    pub menu_open: Rc<Cell<Option<Key>>>,
    /// What prompt completions draw from (embeddings, LoRAs, wildcard banks) and their Settings toggle.
    pub prompt: Rc<crate::canvas::prompt::Sources>,
    /// The zoom the cards are drawn at.
    pub zoom: Rc<Cell<f32>>,
    /// Raised when the next change to a text is an undo step of its own (a paste, a cut, a completion).
    pub step: Rc<Cell<bool>>,
    /// The number being typed, and where Tab stops.
    pub(crate) numbers: Rc<number::Numbers>,
    /// The variables saved in Preferences > Variables (names, whether secret, whether set), as last read: what the
    /// Variable node's list and chip show.
    pub variables: Rc<RefCell<Vec<graft_core::VariableName>>>,
}

/// Everything one row's control needs.
pub struct RowCtx<'a> {
    pub row: &'a InputRow,
    /// The card's width (graph units), for controls taller than a row.
    pub width: f32,
    pub key: Key,
    pub kind: &'a WidgetKind,
    pub value: &'a Value,
    pub state: Option<WidgetState>,
    /// The issue of the node that a Download button here answers: this row's model is missing and Graft knows its file.
    pub download: Option<usize>,
    pub actions: &'a RowActions,
}

fn needs_state(set: WidgetSet, kind: &WidgetKind) -> bool {
    match kind {
        WidgetKind::Text { .. }
        | WidgetKind::Prompt
        | WidgetKind::Abc
        | WidgetKind::Lyrics { .. }
        | WidgetKind::Caption
        | WidgetKind::Color
        | WidgetKind::Bbox { .. }
        | WidgetKind::Points { .. }
        | WidgetKind::File { .. }
        | WidgetKind::Variable
        | WidgetKind::Folder { .. } => true,
        WidgetKind::Slider { .. } | WidgetKind::Select { .. } | WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Crop { .. } => set == WidgetSet::Kit,
        WidgetKind::Toggle | WidgetKind::Mask { .. } | WidgetKind::Curve { .. } | WidgetKind::Pose { .. } | WidgetKind::Model { .. } | WidgetKind::Rows { .. } | WidgetKind::Fields | WidgetKind::Asset { .. } => false,
    }
}

fn input_text(value: &Value, kind: &WidgetKind) -> SharedString {
    value.display(Some(kind))
}

/// Whether a text holds characters a one-line field drops or cannot show: line breaks and tabs.
pub fn has_breaks(text: &str) -> bool {
    text.contains(['\n', '\r', '\t', '\u{2028}', '\u{2029}'])
}

/// Whether a String input shows a field several lines tall: one declared multiline, or one whose
/// text has line breaks or tabs.
pub fn tall_text(kind: &WidgetKind, value: &Value) -> bool {
    match (kind, value) {
        (WidgetKind::Prompt, _) => true,
        (WidgetKind::Text { multiline }, Value::Text(t)) => *multiline || has_breaks(t),
        _ => false,
    }
}

/// Whether a row's text needs the field that keeps every character.
fn wants_area(kind: &WidgetKind, value: &Value) -> bool {
    let one_line = matches!(kind, WidgetKind::Color | WidgetKind::File { .. } | WidgetKind::Folder { .. } | WidgetKind::Bbox { .. } | WidgetKind::Points { .. } | WidgetKind::Variable);
    tall_text(kind, value) || (one_line && matches!(value, Value::Text(t) if has_breaks(t)))
}

/// Raises `edited` when the user changes an entity. The entities stay silent when their value is
/// set from code, so creating, refilling or drawing one never raises it.
fn watch(state: &WidgetState, edited: Rc<Cell<bool>>, cx: &mut App) -> Subscription {
    match state {
        WidgetState::Input(s) => cx.subscribe(s, move |_, e: &InputEvent, _| edited.set(edited.get() || matches!(e, InputEvent::Change))),
        WidgetState::Area(s) => cx.subscribe(s, move |_, e: &InputEvent, _| edited.set(edited.get() || matches!(e, InputEvent::Change))),
        WidgetState::Slider(s) => cx.subscribe(s, move |_, _: &SliderEvent, _| edited.set(true)),
        WidgetState::Select(s) => cx.subscribe(s, move |_, _: &SelectEvent<Vec<SharedString>>, _| edited.set(true)),
        WidgetState::Form(f) => cx.subscribe(f, move |_, _: &caption::FormChanged, _| edited.set(true)),
    }
}

fn create(set: WidgetSet, kind: &WidgetKind, value: &Value, window: &mut Window, cx: &mut App) -> Option<WidgetState> {
    if !needs_state(set, kind) {
        return None;
    }
    Some(match kind {
        WidgetKind::Slider { min, max, step, .. } => {
            let v = value.as_f64() as f32;
            let (lo, hi) = float_range(*min, *max);
            WidgetState::Slider(cx.new(|_| SliderState::new().min(lo as f32).max(hi as f32).step(*step as f32).default_value(v)))
        }
        WidgetKind::Select { options } => {
            let items: Vec<SharedString> = options.to_vec();
            let selected = match value {
                Value::Choice(i) => Some(IndexPath::new(*i)),
                _ => None,
            };
            WidgetState::Select(cx.new(|cx| SelectState::new(items, selected, window, cx)))
        }
        WidgetKind::Caption => {
            let text = input_text(value, kind);
            WidgetState::Form(cx.new(|cx| caption::Form::new(&text, window, cx)))
        }
        WidgetKind::Abc | WidgetKind::Lyrics { .. } => {
            let text = input_text(value, kind);
            WidgetState::Area(cx.new(|cx| TextareaState::new(window, cx).default_value(text)))
        }
        _ if wants_area(kind, value) => {
            let text = input_text(value, kind);
            WidgetState::Area(cx.new(|cx| TextareaState::new(window, cx).default_value(text)))
        }
        _ => {
            let text = input_text(value, kind);
            let hint = if let WidgetKind::Folder { usual } = kind { usual.clone() } else { SharedString::default() };
            WidgetState::Input(cx.new(|cx| InputState::new(window, cx).placeholder(hint).default_value(text)))
        }
    })
}

/// The value a widget entity currently holds (what an edit by the user made of it).
fn read(state: &WidgetState, kind: &WidgetKind, current: &Value, cx: &App) -> Value {
    match (state, kind) {
        (WidgetState::Slider(s), _) => match s.read(cx).value() {
            SliderValue::Single(v) => Value::Float(f64::from(v)),
            SliderValue::Range(_, v) => Value::Float(f64::from(v)),
        },
        (WidgetState::Select(s), _) => s.read(cx).selected_index(cx).map_or(current.clone(), |ix| Value::Choice(ix.row)),
        (WidgetState::Area(s), _) => Value::Text(s.read(cx).value()),
        (WidgetState::Form(f), _) => Value::Text(f.read(cx).text(cx)),
        (WidgetState::Input(s), WidgetKind::Text { .. } | WidgetKind::Color | WidgetKind::File { .. } | WidgetKind::Folder { .. } | WidgetKind::Bbox { .. } | WidgetKind::Points { .. } | WidgetKind::Variable) => {
            Value::Text(s.read(cx).value())
        }
        (WidgetState::Input(s), WidgetKind::Number { integer: false, min, max, .. }) => {
            // A field showing the text the value prints as holds that value: a value finer than the
            // step (a region set to the millisecond on a 0.01 step) is not re-sent rounded.
            let text = s.read(cx).value();
            if text.trim() == current.display(Some(kind)).as_ref() {
                return current.clone();
            }
            let (lo, hi) = float_range(*min, *max);
            numeric::parse(&text).map_or(current.clone(), |v| Value::Float(v.clamp(lo, hi)))
        }
        (WidgetState::Input(s), _) => {
            let (lo, hi) = int_range(kind);
            numeric::parse_whole(&s.read(cx).value()).map_or(current.clone(), |v| Value::Int(v.clamp(lo, hi)))
        }
    }
}

/// Whether a one-line field stands for a text it cannot hold: `ensure` replaces it, and until then it
/// is neither read nor refilled.
fn outgrown(state: &WidgetState, kind: &WidgetKind, value: &Value) -> bool {
    matches!(state, WidgetState::Input(_)) && wants_area(kind, value)
}

struct Entry {
    kind_set: WidgetSet,
    state: WidgetState,
    used: u64,
    /// The user changed the entity since it was read last.
    edited: Rc<Cell<bool>>,
    /// The model's value when the entity last followed it.
    model: Value,
    _edits: Subscription,
}

impl Entry {
    fn new(kind_set: WidgetSet, state: WidgetState, model: Value, used: u64, cx: &mut App) -> Self {
        let edited = Rc::new(Cell::new(false));
        let _edits = watch(&state, edited.clone(), cx);
        Self { kind_set, state, used, edited, model, _edits }
    }
}

#[derive(Default)]
pub struct WidgetCache {
    entries: HashMap<Key, Entry>,
    /// Rows a gesture just wrote (a region dragged on a waveform): the next rebind shows the
    /// model's value in them even while one holds focus, so a stale draft is never committed.
    resync: Vec<Key>,
    frame: u64,
    evicted: u64,
}

impl WidgetCache {
    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }

    #[cfg(feature = "dev")]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Entities evicted since the cache was made.
    #[cfg(feature = "dev")]
    pub fn evicted(&self) -> u64 {
        self.evicted
    }

    /// The widget entity for a row, created on first use. A one-line field whose text got line breaks
    /// (a paste, an edit elsewhere) is replaced by one that keeps them, with the cursor where it was;
    /// the other way round waits until the field loses focus.
    pub fn ensure(&mut self, key: Key, set: WidgetSet, kind: &WidgetKind, value: &Value, window: &mut Window, cx: &mut App) -> Option<WidgetState> {
        let area = wants_area(kind, value);
        let mut cursor = None;
        if let Some(e) = self.entries.get_mut(&key).filter(|e| e.kind_set == set) {
            let fits = match &e.state {
                WidgetState::Input(_) => !outgrown(&e.state, kind, value),
                WidgetState::Area(_) => area || focused(&e.state, window, cx),
                _ => true,
            };
            if fits {
                e.used = self.frame;
                return Some(e.state.clone());
            }
            if let WidgetState::Input(s) = &e.state
                && focused(&e.state, window, cx)
            {
                let s = s.read(cx);
                cursor = Some(s.value().len().saturating_sub(s.selected_range().end));
            }
        }
        let state = create(set, kind, value, window, cx)?;
        if let (Some(tail), WidgetState::Area(s)) = (cursor, &state) {
            s.update(cx, |s, cx| {
                let text = s.value();
                let at = (0..=text.len().saturating_sub(tail)).rev().find(|i| text.is_char_boundary(*i)).unwrap_or(0);
                s.set_selected_range(at..at, cx);
                s.focus(window, cx);
            });
        }
        self.entries.insert(key, Entry::new(set, state.clone(), value.clone(), self.frame, cx));
        Some(state)
    }

    /// Puts the cursor in a row's text control (the prompt field a click on its text reveals).
    pub fn focus(&self, key: Key, window: &mut Window, cx: &mut App) {
        let handle = match self.entries.get(&key).map(|e| &e.state) {
            Some(WidgetState::Area(s)) => s.read(cx).focus_handle(cx),
            Some(WidgetState::Input(s)) => s.read(cx).focus_handle(cx),
            Some(WidgetState::Form(f)) => f.read(cx).first_focus(cx),
            _ => return,
        };
        window.focus(&handle, cx);
    }

    /// Puts the cursor at byte `at` of a row's text, or selects the word there.
    pub fn focus_text(&self, key: Key, at: usize, word: bool, window: &mut Window, cx: &mut App) {
        self.focus(key, window, cx);
        match self.entries.get(&key).map(|e| &e.state) {
            // The resting text showed its beginning: so does the field.
            Some(WidgetState::Area(s)) => s.update(cx, |s, cx| {
                s.set_scroll_offset(Point::default(), cx);
                s.set_selected_range(spot(&s.value(), at, word), cx);
            }),
            Some(WidgetState::Input(s)) => s.update(cx, |s, cx| s.set_selected_range(spot(&s.value(), at, word), cx)),
            _ => {}
        }
    }

    /// The next field inside a form of several; false at its end, or when the row is no form.
    pub fn step_in_form(&self, key: Key, back: bool, window: &mut Window, cx: &mut App) -> bool {
        let Some(WidgetState::Form(f)) = self.entries.get(&key).map(|e| &e.state) else { return false };
        let next = f.read(cx).beside(back, window, cx);
        if let Some(next) = &next {
            window.focus(next, cx);
        }
        next.is_some()
    }

    /// The bounds of the text being edited when it is longer than its field, so the wheel scrolls it.
    pub fn scrolls(&self, window: &Window, cx: &App) -> Option<Bounds<Pixels>> {
        self.entries.values().filter(|e| focused(&e.state, window, cx)).find_map(|e| match &e.state {
            WidgetState::Area(s) => overflowing(s.read(cx)),
            _ => None,
        })
    }

    /// Whether a row still has its widget entity.
    #[cfg(feature = "dev")]
    pub fn contains(&self, key: Key) -> bool {
        self.entries.contains_key(&key)
    }

    #[cfg(test)]
    pub fn state(&self, key: Key) -> Option<WidgetState> {
        self.entries.get(&key).map(|e| e.state.clone())
    }

    /// The row whose widget entity holds focus, if any.
    pub fn focused_key(&self, window: &Window, cx: &App) -> Option<Key> {
        self.entries.iter().find(|(_, e)| focused(&e.state, window, cx)).map(|(k, _)| *k)
    }

    /// Rows whose widget entity the user changed (typed, pasted, picked) since the last call, with
    /// the new value: the canvas turns them into `SetInput` edits.
    pub fn changes(&self, graph: &CanvasGraph, cx: &App) -> Vec<(Key, Value)> {
        let mut changed = Vec::new();
        for (key, e) in &self.entries {
            if !e.edited.replace(false) {
                continue;
            }
            let Some(row) = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)) else { continue };
            let Some(kind) = row.widget.as_ref() else { continue };
            let v = read(&e.state, kind, &row.value, cx);
            if v != row.value && !outgrown(&e.state, kind, &row.value) {
                changed.push((*key, v));
            }
        }
        changed.sort_by_key(|(k, _)| *k);
        changed
    }

    /// Marks rows (keys of the projection before the edit) to show the model's value at the next
    /// rebind, focused or not.
    pub fn resync(&mut self, keys: impl IntoIterator<Item = Key>) {
        self.resync.extend(keys);
    }

    /// After the model was rebuilt from the document (an edit, undo, redo): keys follow their
    /// rows through `remap` (rows that are gone lose their entity), and every entity shows the model's
    /// value again. A field being typed into keeps its text unless the value changed elsewhere.
    pub fn rebind(&mut self, remap: impl Fn(Key) -> Option<Key>, graph: &CanvasGraph, window: &mut Window, cx: &mut App) {
        let forced: Vec<Key> = std::mem::take(&mut self.resync).into_iter().filter_map(&remap).collect();
        let old = std::mem::take(&mut self.entries);
        for (key, e) in old {
            match remap(key) {
                Some(k) => {
                    self.entries.insert(k, e);
                }
                None => self.evicted += 1,
            }
        }
        for (key, e) in &mut self.entries {
            let Some(row) = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)) else { continue };
            let Some(kind) = row.widget.as_ref() else { continue };
            let same = e.model == row.value;
            e.model = row.value.clone();
            // Typed text not read yet becomes an edit in `changes`; a row a gesture just wrote shows the model.
            let keep = !forced.contains(key) && (e.edited.get() || outgrown(&e.state, kind, &row.value) || (same && focused(&e.state, window, cx)));
            if keep || read(&e.state, kind, &row.value, cx) == row.value {
                continue;
            }
            match &e.state {
                WidgetState::Input(s) => s.update(cx, |s, cx| {
                    let (old, new) = (s.value(), row.value.display(Some(kind)));
                    let end = change_end(&old, &new);
                    s.set_value(new, window, cx);
                    s.set_selected_range(end..end, cx);
                }),
                WidgetState::Area(s) => s.update(cx, |s, cx| {
                    let (old, new) = (s.value(), row.value.display(Some(kind)));
                    let end = escaped(&old, &new, s.selected_range().end).unwrap_or_else(|| change_end(&old, &new));
                    s.set_value(new, window, cx);
                    s.set_selected_range(end..end, cx);
                }),
                WidgetState::Form(f) => f.update(cx, |f, cx| f.set_text(&row.value.display(Some(kind)), window, cx)),
                WidgetState::Slider(s) => s.update(cx, |s, cx| s.set_value(row.value.as_f64() as f32, window, cx)),
                WidgetState::Select(s) => {
                    if let Value::Choice(i) = row.value {
                        s.update(cx, |s, cx| s.set_selected_index(Some(IndexPath::new(i)), window, cx));
                    }
                }
            }
        }
    }

    /// Drop the least recently used entities beyond the cache size, never one that holds focus.
    pub fn evict(&mut self, window: &Window, cx: &App) {
        let max = graft_tokens::canvas::WIDGET_CACHE_MAX;
        if self.entries.len() <= max {
            return;
        }
        let mut old: Vec<(u64, Key)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.used < self.frame && !focused(&e.state, window, cx))
            .map(|(k, e)| (e.used, *k))
            .collect();
        old.sort_unstable();
        for (_, key) in old.into_iter().take(self.entries.len() - max) {
            self.entries.remove(&key);
            self.evicted += 1;
        }
    }
}

/// Where a text longer than its field is on screen.
pub fn overflowing(text: &TextareaState) -> Option<Bounds<Pixels>> {
    let at = text.input_bounds();
    (text.content_height_f64() > f64::from(at.size.height)).then_some(at)
}

/// Where the cursor is in `new` when that is `old` with a backslash before some names: a name that is given a meaning
/// here leaves the same words further up as they were. None for any other change.
fn escaped(old: &str, new: &str, cursor: usize) -> Option<usize> {
    let (mut before, mut added, mut at) = (old.chars(), 0, 0);
    let mut next = before.next();
    let mut chars = new.chars().peekable();
    while let Some(c) = chars.next() {
        if next == Some(c) {
            at += c.len_utf8();
            next = before.next();
        } else if c == '\\' && chars.peek() == Some(&'@') && next == Some('@') {
            added += usize::from(at < cursor);
        } else {
            return None;
        }
    }
    next.is_none().then_some(cursor + added)
}

/// Where the part of `new` ends that `old` does not have: the cursor goes there when a text changes under it.
fn change_end(old: &str, new: &str) -> usize {
    let start = new.char_indices().zip(old.chars()).find(|((_, a), b)| a != b).map_or(new.len().min(old.len()), |((i, _), _)| i);
    let same = new[start..].chars().rev().zip(old.get(start..).unwrap_or("").chars().rev()).take_while(|(a, b)| a == b).map(|(a, _)| a.len_utf8()).sum::<usize>();
    new.len() - same
}

/// The place of byte `at` in `text`, or the word around it.
pub(crate) fn spot(text: &str, at: usize, word: bool) -> std::ops::Range<usize> {
    let at = (0..=at.min(text.len())).rev().find(|i| text.is_char_boundary(*i)).unwrap_or(0);
    if !word {
        return at..at;
    }
    let part = |c: char| c.is_alphanumeric() || c == '_';
    let start = text[..at].char_indices().rev().take_while(|(_, c)| part(*c)).last().map_or(at, |(i, _)| i);
    let end = text[at..].char_indices().find(|(_, c)| !part(*c)).map_or(text.len(), |(i, _)| at + i);
    start..end
}

pub fn focused(state: &WidgetState, window: &Window, cx: &App) -> bool {
    match state {
        WidgetState::Input(s) => s.read(cx).focus_handle(cx).is_focused(window),
        WidgetState::Area(s) => s.read(cx).focus_handle(cx).is_focused(window),
        WidgetState::Form(f) => f.read(cx).focused(window, cx),
        _ => false,
    }
}

/// Build the control for one row in the chosen set.
pub fn control(set: WidgetSet, row: RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    if let WidgetKind::Pose { .. } = row.kind {
        return pose::control(&row, window, cx);
    }
    if let WidgetKind::Bbox { .. } | WidgetKind::Points { .. } | WidgetKind::Crop { .. } = row.kind {
        return bbox::control(set, row, window, cx);
    }
    if matches!(row.kind, WidgetKind::Rows { .. }) {
        return repeat_rows::control(&row, window, cx);
    }
    let stop = crate::canvas::field_keys::pressed(row.kind).then(|| (row.actions.numbers.clone(), number::Spot::slider(row.key)));
    let control = match set {
        WidgetSet::Kit => kit::control(row, window, cx),
        WidgetSet::Rem => rem::control(row, window, cx),
    };
    let Some((numbers, spot)) = stop else { return control };
    // The keyboard's stop on a control without a text of its own, and its ring.
    let stop = numbers.stop(spot, cx);
    let ring = stop.is_focused(window).then(|| numeric::outline(TextAlign::Center).border_color(crate::theme::color(graft_tokens::ColorRole::Accent)));
    div().relative().flex().flex_1().min_w_0().child(control).children(ring).child(div().absolute().size_0().track_focus(&stop)).into_any_element()
}

/// A value held where its widget's bounds pin it (what the control would read back), so a
/// document constant outside them shows as the control keeps it; the document keeps its own.
pub fn pin(kind: &WidgetKind, value: Value) -> Value {
    match (kind, value) {
        (WidgetKind::Slider { limits: (min, max), .. } | WidgetKind::Number { min, max, integer: false, .. }, Value::Float(v)) => {
            let (lo, hi) = float_range(*min, *max);
            Value::Float(v.clamp(lo, hi))
        }
        (WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Crop { .. }, Value::Int(v)) => {
            let (lo, hi) = int_range(kind);
            Value::Int(v.clamp(lo, hi))
        }
        (_, v) => v,
    }
}

/// The whole numbers an integer number or seed accepts (typed or stepped).
fn int_range(kind: &WidgetKind) -> (i64, i64) {
    match kind {
        WidgetKind::Number { min, max, .. } | WidgetKind::Crop { min, max, .. } => {
            // Fractional bounds may hold no whole number (min 0.5, max 0.7) and bounds may come
            // unordered; keep lo <= hi so the clamps below never panic: such a widget pins to the
            // first whole number above its minimum.
            let (min, max) = float_range(*min, *max);
            let lo = min.ceil() as i64;
            (lo, (max.floor() as i64).max(lo))
        }
        WidgetKind::Seed => (0, SEED_MAX),
        _ => (i64::MIN, i64::MAX),
    }
}

/// The limits and the step of a number that is typed.
pub fn number_range(kind: &WidgetKind) -> (f64, f64, f64) {
    match kind {
        WidgetKind::Slider { step, limits, .. } => (limits.0, limits.1, *step),
        WidgetKind::Number { min, max, step, integer: false } => {
            let (lo, hi) = float_range(*min, *max);
            (lo, hi, *step)
        }
        _ => {
            let (lo, hi) = int_range(kind);
            let step = if let WidgetKind::Number { step, .. } | WidgetKind::Crop { step, .. } = kind { step.round().max(1.0) } else { 1.0 };
            (lo as f64, hi as f64, step)
        }
    }
}

/// Step a number by `dir` steps within its bounds.
pub fn stepped(kind: &WidgetKind, value: &Value, dir: f64) -> Value {
    match kind {
        WidgetKind::Number { min, max, step, integer: false } => {
            let (lo, hi) = float_range(*min, *max);
            let v = numeric::add(value.as_f64(), dir * step);
            Value::Float(if v.is_finite() { v.clamp(lo, hi) } else { lo.max(0.0).min(hi) })
        }
        WidgetKind::Number { step, .. } => {
            let (lo, hi) = int_range(kind);
            Value::Int(((value.as_f64() + dir * step).round() as i64).clamp(lo, hi))
        }
        WidgetKind::Seed => {
            let (lo, hi) = int_range(kind);
            let v = match value {
                Value::Int(v) => *v,
                other => other.as_f64() as i64,
            };
            Value::Int(v.saturating_add(dir as i64).clamp(lo, hi))
        }
        _ => value.clone(),
    }
}
