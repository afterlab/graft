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

pub mod abc;
pub mod bbox;
pub mod caption;
pub mod crop;
pub mod kit;
pub mod lyrics;
pub mod pose;
pub mod rem;
pub mod repeat_rows;
pub mod rich;

use gpui_kit::component::input::{InputState, TextareaState};
use gpui_kit::component::select::SelectState;
use gpui_kit::component::slider::{SliderState, SliderValue};
use gpui_kit::component::IndexPath;
use gpui_kit::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use super::model::{CanvasGraph, InputRow, SEED_MAX, Value, WidgetKind, float_range};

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
    /// A multi-line prompt field.
    Area(Entity<TextareaState>),
    Slider(Entity<SliderState>),
    Select(Entity<SelectState<Vec<SharedString>>>),
    /// Several fields composing one text value (the structured caption form).
    Form(Entity<caption::Form>),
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
    /// Open the file dialog for a file input.
    PickFile(Key),
    /// Launch the mask painter for a mask input.
    PaintMask(Key),
    /// A press on a curve plot (window position, click count).
    CurveDown(Key, Point<Pixels>, usize),
    /// Choose the channel a curve edits.
    CurveChannel(Key, usize),
    /// Put the keyboard cursor in a prompt or file field.
    EditPrompt(Key),
    /// The pose editor of a pose input.
    Pose(Key, pose::PoseAct),
    /// The box, point or crop editor of a `bbox`, `points` or `crop` input.
    Region(Key, bbox::RegionAct),
    /// Open the model picker for row `n` of a repeat-rows input (`n` = the row count adds a row).
    PickRow(Key, usize),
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
    pub actions: &'a RowActions,
}

fn needs_state(set: WidgetSet, kind: &WidgetKind) -> bool {
    match kind {
        WidgetKind::Text
        | WidgetKind::Number { .. }
        | WidgetKind::Seed
        | WidgetKind::Prompt
        | WidgetKind::Abc
        | WidgetKind::Lyrics { .. }
        | WidgetKind::Caption
        | WidgetKind::Color
        | WidgetKind::Bbox { .. }
        | WidgetKind::Points { .. }
        | WidgetKind::Crop { .. }
        | WidgetKind::File { .. } => true,
        WidgetKind::Slider { .. } | WidgetKind::Select { .. } => set == WidgetSet::Kit,
        WidgetKind::Toggle | WidgetKind::Mask { .. } | WidgetKind::Curve { .. } | WidgetKind::Pose { .. } | WidgetKind::Model { .. } | WidgetKind::Rows { .. } => false,
    }
}

fn input_text(value: &Value, kind: &WidgetKind) -> SharedString {
    value.display(Some(kind))
}

fn create(set: WidgetSet, kind: &WidgetKind, value: &Value, window: &mut Window, cx: &mut App) -> Option<WidgetState> {
    if !needs_state(set, kind) {
        return None;
    }
    Some(match kind {
        WidgetKind::Slider { min, max, step } => {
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
        WidgetKind::Prompt | WidgetKind::Abc | WidgetKind::Lyrics { .. } => {
            let text = input_text(value, kind);
            WidgetState::Area(cx.new(|cx| TextareaState::new(window, cx).default_value(text)))
        }
        _ => {
            let text = input_text(value, kind);
            WidgetState::Input(cx.new(|cx| InputState::new(window, cx).default_value(text)))
        }
    })
}

/// The value a widget entity currently holds, read back into the canvas model.
fn read(state: &WidgetState, kind: &WidgetKind, current: &Value, cx: &App) -> Value {
    match (state, kind) {
        (WidgetState::Slider(s), _) => match s.read(cx).value() {
            SliderValue::Single(v) => Value::Float(f64::from(v)),
            SliderValue::Range(_, v) => Value::Float(f64::from(v)),
        },
        (WidgetState::Select(s), _) => s.read(cx).selected_index(cx).map_or(current.clone(), |ix| Value::Choice(ix.row)),
        (WidgetState::Area(s), _) => Value::Text(s.read(cx).value()),
        (WidgetState::Form(f), _) => Value::Text(f.read(cx).text(cx)),
        (WidgetState::Input(s), WidgetKind::Text | WidgetKind::Color | WidgetKind::File { .. } | WidgetKind::Bbox { .. } | WidgetKind::Points { .. }) => {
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
            text.trim().parse::<f64>().ok().filter(|v| v.is_finite()).map_or(current.clone(), |v| Value::Float(v.clamp(lo, hi)))
        }
        (WidgetState::Input(s), _) => {
            let (lo, hi) = int_range(kind);
            s.read(cx).value().trim().parse::<i64>().map_or(current.clone(), |v| Value::Int(v.clamp(lo, hi)))
        }
    }
}

struct Entry {
    kind_set: WidgetSet,
    state: WidgetState,
    used: u64,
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

    /// The widget entity for a row, created on first use.
    pub fn ensure(&mut self, key: Key, set: WidgetSet, kind: &WidgetKind, value: &Value, window: &mut Window, cx: &mut App) -> Option<WidgetState> {
        if let Some(e) = self.entries.get_mut(&key).filter(|e| e.kind_set == set) {
            e.used = self.frame;
            return Some(e.state.clone());
        }
        let state = create(set, kind, value, window, cx)?;
        self.entries.insert(key, Entry { kind_set: set, state: state.clone(), used: self.frame });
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

    /// Whether a row still has its widget entity.
    #[cfg(feature = "dev")]
    pub fn contains(&self, key: Key) -> bool {
        self.entries.contains_key(&key)
    }

    /// The row whose widget entity holds focus, if any.
    pub fn focused_key(&self, window: &Window, cx: &App) -> Option<Key> {
        self.entries.iter().find(|(_, e)| focused(&e.state, window, cx)).map(|(k, _)| *k)
    }

    /// Rows whose widget entity holds a value other than the model's (typed, picked), with that
    /// value: the canvas turns them into `SetInput` edits.
    pub fn changes(&self, graph: &CanvasGraph, cx: &App) -> Vec<(Key, Value)> {
        let mut changed = Vec::new();
        for (key, e) in &self.entries {
            let Some(row) = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)) else { continue };
            let Some(kind) = row.widget.as_ref() else { continue };
            let v = read(&e.state, kind, &row.value, cx);
            if v != row.value {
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
    /// rows through `remap` (rows that are gone lose their entity), and every entity that is not
    /// being typed into shows the model's value again.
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
        for (key, e) in &self.entries {
            let Some(row) = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)) else { continue };
            let Some(kind) = row.widget.as_ref() else { continue };
            if (focused(&e.state, window, cx) && !forced.contains(key)) || read(&e.state, kind, &row.value, cx) == row.value {
                continue;
            }
            match &e.state {
                WidgetState::Input(s) => s.update(cx, |s, cx| s.set_value(row.value.display(Some(kind)), window, cx)),
                WidgetState::Area(s) => s.update(cx, |s, cx| s.set_value(row.value.display(Some(kind)), window, cx)),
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

    /// Number and seed fields that are not focused but show text other than their value (typed out
    /// of range or unreadable), with the text the value prints as, so the field shows what is kept.
    pub fn stale_fields(&self, graph: &CanvasGraph, window: &Window, cx: &App) -> Vec<(Entity<InputState>, SharedString)> {
        self.entries
            .iter()
            .filter_map(|(key, e)| {
                let WidgetState::Input(s) = &e.state else { return None };
                let row = &graph.nodes[key.0 as usize].inputs[key.1 as usize];
                let kind = row.widget.as_ref().filter(|k| matches!(k, WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Crop { .. }))?;
                let text = row.value.display(Some(kind));
                (s.read(cx).value() != text && !focused(&e.state, window, cx)).then(|| (s.clone(), text))
            })
            .collect()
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
        return repeat_rows::control(&row);
    }
    match set {
        WidgetSet::Kit => kit::control(row, window, cx),
        WidgetSet::Rem => rem::control(row, window, cx),
    }
}

/// A value held where its widget's bounds pin it (what the control would read back), so a
/// document constant outside them shows as the control keeps it and is not re-sent as an edit.
pub fn pin(kind: &WidgetKind, value: Value) -> Value {
    match (kind, value) {
        (WidgetKind::Slider { min, max, .. } | WidgetKind::Number { min, max, integer: false, .. }, Value::Float(v)) => {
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

/// Step a number by `dir` steps within its bounds.
pub fn stepped(kind: &WidgetKind, value: &Value, dir: f64) -> Value {
    match kind {
        WidgetKind::Number { min, max, step, integer: false } => {
            let (lo, hi) = float_range(*min, *max);
            let v = value.as_f64() + dir * step;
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
