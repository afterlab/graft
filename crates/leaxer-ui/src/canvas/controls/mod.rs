//! Node-row controls at the full level of detail, in two interchangeable sets:
//!
//! - `Kit`: gpui-kit's own Slider, NumberInput, Switch, Select and Input, as they come.
//! - `Rem`: Leaxer-owned rem-only slider, number, toggle, select trigger and seed controls (the A2
//!   fallback for gpui-kit controls whose px paddings and heights do not follow the canvas zoom);
//!   text entry stays gpui-kit's `Input`, restyled in rems.
//!
//! Widget entities (input, slider and select states) live in [`WidgetCache`], keyed by node and
//! input, created only for nodes drawn as live cards (every visible node at the full level of
//! detail, the live ones at the compact level) and evicted least recently used.

pub mod kit;
pub mod rem;

use gpui_kit::component::input::InputState;
use gpui_kit::component::select::SelectState;
use gpui_kit::component::slider::{SliderState, SliderValue};
use gpui_kit::component::IndexPath;
use gpui_kit::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use super::model::{CanvasGraph, SEED_MAX, Value, WidgetKind, float_range};

/// Which control set node rows use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidgetSet {
    Kit,
    Rem,
}

impl WidgetSet {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "kit" => Some(WidgetSet::Kit),
            "rem" => Some(WidgetSet::Rem),
            _ => None,
        }
    }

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
    Slider(Entity<SliderState>),
    Select(Entity<SelectState<Vec<SharedString>>>),
}

/// Callbacks a control uses to change its value; the canvas view supplies them.
#[derive(Clone)]
pub struct RowActions {
    pub set: Rc<dyn Fn(Key, Value, &mut Window, &mut App)>,
    pub slider_down: Rc<dyn Fn(Key, Point<Pixels>, &mut Window, &mut App)>,
    /// Slider track bounds from the last prepaint, for drags handled by the canvas.
    pub tracks: Rc<RefCell<HashMap<Key, Bounds<Pixels>>>>,
    /// Open (or close) the option list of a select trigger.
    pub open_menu: Rc<dyn Fn(Key, &mut Window, &mut App)>,
    /// The row whose option list is open (its trigger shows the Accent border).
    pub menu_open: Rc<Cell<Option<Key>>>,
}

/// Everything one row's control needs.
pub struct RowCtx<'a> {
    pub key: Key,
    pub kind: &'a WidgetKind,
    pub value: &'a Value,
    pub state: Option<WidgetState>,
    pub actions: &'a RowActions,
}

fn needs_state(set: WidgetSet, kind: &WidgetKind) -> bool {
    match kind {
        WidgetKind::Text | WidgetKind::Number { .. } | WidgetKind::Seed => true,
        WidgetKind::Slider { .. } | WidgetKind::Select { .. } => set == WidgetSet::Kit,
        WidgetKind::Toggle => false,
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
        (WidgetState::Input(s), WidgetKind::Text) => Value::Text(s.read(cx).value()),
        (WidgetState::Input(s), WidgetKind::Number { integer: false, min, max, .. }) => {
            let (lo, hi) = float_range(*min, *max);
            s.read(cx).value().trim().parse::<f64>().ok().filter(|v| v.is_finite()).map_or(current.clone(), |v| Value::Float(v.clamp(lo, hi)))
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
    frame: u64,
    evicted: u64,
}

impl WidgetCache {
    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Entities evicted since the cache was made.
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

    pub fn get(&self, key: Key) -> Option<&WidgetState> {
        self.entries.get(&key).map(|e| &e.state)
    }

    /// Whether a row still has its widget entity.
    pub fn contains(&self, key: Key) -> bool {
        self.entries.contains_key(&key)
    }

    /// The row whose widget entity holds focus, if any.
    pub fn focused_key(&self, window: &Window, cx: &App) -> Option<Key> {
        self.entries.iter().find(|(_, e)| focused(&e.state, window, cx)).map(|(k, _)| *k)
    }

    /// Copy every widget's value into the model; returns the rows that changed.
    pub fn sync(&self, graph: &mut CanvasGraph, cx: &App) -> Vec<Key> {
        let mut changed = Vec::new();
        for (key, e) in &self.entries {
            let row = &mut graph.nodes[key.0 as usize].inputs[key.1 as usize];
            let Some(kind) = row.widget.as_ref() else { continue };
            let v = read(&e.state, kind, &row.value, cx);
            if v != row.value {
                row.value = v;
                changed.push(*key);
            }
        }
        changed
    }

    /// Number and seed fields that are not focused but show text other than their value (typed out
    /// of range or unreadable), with the text the value prints as, so the field shows what is kept.
    pub fn stale_fields(&self, graph: &CanvasGraph, window: &Window, cx: &App) -> Vec<(Entity<InputState>, SharedString)> {
        self.entries
            .iter()
            .filter_map(|(key, e)| {
                let WidgetState::Input(s) = &e.state else { return None };
                let row = &graph.nodes[key.0 as usize].inputs[key.1 as usize];
                let kind = row.widget.as_ref().filter(|k| matches!(k, WidgetKind::Number { .. } | WidgetKind::Seed))?;
                let text = row.value.display(Some(kind));
                (s.read(cx).value() != text && !focused(&e.state, window, cx)).then(|| (s.clone(), text))
            })
            .collect()
    }

    /// Drop the least recently used entities beyond the cache size, never one that holds focus.
    pub fn evict(&mut self, window: &Window, cx: &App) {
        let max = leaxer_tokens::canvas::WIDGET_CACHE_MAX;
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
        _ => false,
    }
}

/// Build the control for one row in the chosen set.
pub fn control(set: WidgetSet, row: RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    match set {
        WidgetSet::Kit => kit::control(row, window, cx),
        WidgetSet::Rem => rem::control(row, window, cx),
    }
}

/// The whole numbers an integer number or seed accepts (typed or stepped).
fn int_range(kind: &WidgetKind) -> (i64, i64) {
    match kind {
        WidgetKind::Number { min, max, .. } => {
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
