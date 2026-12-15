//! The repeat-rows control (`WidgetHint::RepeatRows`): rows the user adds, removes and reorders,
//! each with one cell per column (an on toggle, a model picker cell, number scrubbers). Every edit
//! is one value set (one undo entry); a scrub follows the pointer on the card and sets its value
//! once, on release. The value is the JSON array the port holds (`decode` / `encode`): row objects
//! on a `String` port, model references on a `List<ModelFile<kind>>` port.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use graft_types::{RowCell, RowColumn};
use serde_json::{Map, Value as Json};
use std::cell::RefCell;
use std::rc::Rc;

use super::{Key, RowAct, RowCtx};

type Commit = Rc<dyn Fn(Vec<Row>, &mut Window, &mut App)>;
use super::number::{self, Look, Spot};
use crate::canvas::geometry;
use crate::canvas::model::{Value, WidgetKind};
use crate::icons::{Icon, icon_rem};
use crate::numeric::{self, Range};
use crate::theme::{self, StyledExt, rem_radius, rem_size, rem_space};

/// What a cell edits.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell {
    Model {
        kind: SharedString,
    },
    Toggle {
        default: bool,
    },
    Number {
        min: f64,
        max: f64,
        step: f64,
        default: f64,
    },
}

/// One column: the key of its cell in a row object, its label and its control.
#[derive(Clone, Debug, PartialEq)]
pub struct Col {
    pub name: SharedString,
    pub label: SharedString,
    pub cell: Cell,
}

/// One row: its cells by column name.
pub type Row = Map<String, Json>;

pub fn columns(cols: &[RowColumn]) -> Rc<[Col]> {
    cols.iter()
        .map(|c| Col {
            name: c.name.clone().into(),
            label: c
                .label
                .clone()
                .unwrap_or_else(|| crate::display::words(&c.name))
                .into(),
            cell: match &c.cell {
                RowCell::Model { kind } => Cell::Model {
                    kind: kind.to_string().into(),
                },
                RowCell::Toggle { default } => Cell::Toggle { default: *default },
                RowCell::Number {
                    min,
                    max,
                    step,
                    default,
                } => Cell::Number {
                    min: *min,
                    max: *max,
                    step: *step,
                    default: *default,
                },
            },
        })
        .collect()
}

/// The model column (the first one), if the rows have one.
pub fn model_column(cols: &[Col]) -> Option<&Col> {
    cols.iter().find(|c| matches!(c.cell, Cell::Model { .. }))
}

/// The rows of a value. `list`: the port is a list of model references (one per row).
pub fn decode(text: &str, list: bool, cols: &[Col]) -> Vec<Row> {
    let Ok(Json::Array(items)) = serde_json::from_str::<Json>(text) else {
        return Vec::new();
    };
    if list {
        let Some(name) = model_column(cols).map(|c| c.name.to_string()) else {
            return Vec::new();
        };
        return items
            .into_iter()
            .filter(Json::is_object)
            .map(|i| Row::from_iter([(name.clone(), i)]))
            .collect();
    }
    items
        .into_iter()
        .filter_map(|i| match i {
            Json::Object(o) => Some(o),
            _ => None,
        })
        .collect()
}

/// The value text for `rows` (a list port keeps only rows that name a model).
pub fn encode(rows: &[Row], list: bool, cols: &[Col]) -> String {
    let items: Vec<Json> = if list {
        let name = model_column(cols)
            .map(|c| c.name.to_string())
            .unwrap_or_default();
        rows.iter()
            .filter_map(|r| r.get(&name).filter(|v| v.is_object()).cloned())
            .collect()
    } else {
        rows.iter().cloned().map(Json::Object).collect()
    };
    serde_json::to_string(&items).unwrap_or_else(|_| "[]".into())
}

/// A new row with every cell at its default (no model picked yet).
pub fn new_row(cols: &[Col]) -> Row {
    cols.iter()
        .map(|c| {
            let v = match c.cell {
                Cell::Model { .. } => Json::Null,
                Cell::Toggle { default } => Json::from(default),
                Cell::Number { default, .. } => Json::from(default),
            };
            (c.name.to_string(), v)
        })
        .collect()
}

/// The model references of the rows that have one, in row order (the hint's `files` port).
pub fn files_of(rows: &[Row], cols: &[Col]) -> Json {
    let name = model_column(cols)
        .map(|c| c.name.to_string())
        .unwrap_or_default();
    Json::Array(
        rows.iter()
            .filter_map(|r| r.get(&name).filter(|v| v.is_object()).cloned())
            .collect(),
    )
}

/// The model name a row holds (`""` when none is picked).
pub fn model_name<'a>(row: &'a Row, cols: &[Col]) -> &'a str {
    model_column(cols)
        .and_then(|c| row.get(c.name.as_ref()))
        .and_then(|m| m.get("name"))
        .and_then(Json::as_str)
        .unwrap_or_default()
}

/// A model name as rows show it: the file name without folders and extension.
pub fn short(name: &str) -> &str {
    let leaf = name.rsplit(['/', '\\']).next().unwrap_or(name);
    leaf.rsplit_once('.').map_or(leaf, |(stem, _)| stem)
}

/// "2 LoRAs: detail, style" (the painted level of detail and the edit log).
pub fn summary(text: &str, list: bool, cols: &[Col]) -> SharedString {
    let rows = decode(text, list, cols);
    let what = model_column(cols).map_or_else(|| "row".to_owned(), |c| c.label.to_string());
    let names: Vec<&str> = rows
        .iter()
        .map(|r| short(model_name(r, cols)))
        .filter(|n| !n.is_empty())
        .collect();
    match rows.len() {
        0 => format!("No {what}s").into(),
        n => format!(
            "{n} {what}{}: {}",
            if n == 1 { "" } else { "s" },
            names.join(", ")
        )
        .into(),
    }
}

fn line() -> f32 {
    tk::size(Size::NodeControl) + tk::space(Space::Xxs)
}

/// Whether the rows get a header line naming their columns (rows with more than a model cell).
fn has_header(rows: usize, cols: &[Col]) -> bool {
    rows > 0 && cols.len() > 1
}

/// The control's height: the header, one line per row and the add line.
pub fn height(text: &str, list: bool, cols: &[Col]) -> f32 {
    let n = decode(text, list, cols).len();
    (n + usize::from(has_header(n, cols))) as f32 * line() + tk::size(Size::NodeControl)
}

/// The column labels, laid out like a row so each sits over its cells.
fn header(cols: &[Col], rows: &[Row], span: f32) -> Div {
    let caption = |text: SharedString| {
        div()
            .type_role_rem(TypeRole::UiSmall)
            .text_color(theme::color(ColorRole::Faint))
            .child(text)
    };
    let mut line = div()
        .h(rem_size(Size::NodeControl))
        .flex()
        .items_center()
        .gap(rem_space(Space::Xxs));
    for col in cols {
        line = match col.cell {
            Cell::Toggle { .. } => line.child(div().w(rem_size(Size::NodeStepButton)).flex_none()),
            Cell::Model { .. } => line.child(
                caption(col.label.clone())
                    .flex_1()
                    .min_w_0()
                    .px(rem_space(Space::Xs)),
            ),
            Cell::Number { .. } => line.child(
                caption(col.label.clone())
                    .w(theme::rem_of(number_width(col, rows, span)))
                    .flex_none()
                    .flex()
                    .justify_center(),
            ),
        };
    }
    line.child(div().w(rem_size(Size::NodeStepButton)).flex_none())
        .child(div().w(rem_size(Size::NodeStepButton)).flex_none())
}

/// The width of a number column: room for the ends of its range and for every row's value, so none is cut.
fn number_width(col: &Col, rows: &[Row], span: f32) -> f32 {
    let Cell::Number { min, max, step, default } = col.cell else { return 0.0 };
    let values = rows.iter().map(|r| numeric::shown(number_of(r.get(col.name.as_ref()), default), step));
    let chars = values.chain([numeric::fixed(min, step), numeric::fixed(max, step)]).map(|t| t.chars().count()).max().unwrap_or(0);
    let room = numeric::text_width(chars) + 2.0 * tk::space(Space::Xxs);
    room.max(tk::size(Size::NodeSliderValue)).min(span / 3.0)
}

/// The number in a cell, for its field: the value it holds now, what it may be and what it is called. `None` when
/// the row or the column is gone.
pub(crate) fn number_at(text: &str, kind: &WidgetKind, (row, col): (u16, u16)) -> Option<(f64, Range, SharedString)> {
    let WidgetKind::Rows { columns, list, .. } = kind else { return None };
    let col = columns.get(col as usize)?;
    let Cell::Number { min, max, step, default } = col.cell else { return None };
    let rows = decode(text, *list, columns);
    let value = number_of(rows.get(row as usize)?.get(col.name.as_ref()), default);
    Some((value, Range { min: min.min(max), max: max.max(min), step }, col.label.clone()))
}

/// The rows' text with the number of one cell replaced.
pub(crate) fn with_number(text: &str, kind: &WidgetKind, (row, col): (u16, u16), v: f64) -> Option<String> {
    let WidgetKind::Rows { columns, list, .. } = kind else { return None };
    let mut rows = decode(text, *list, columns);
    let name = columns.get(col as usize)?.name.to_string();
    rows.get_mut(row as usize)?.insert(name, Json::from(v));
    Some(encode(&rows, *list, columns))
}

/// A scrub in progress: which number cell, where the press was, and the value it shows now.
#[derive(Clone, Debug)]
struct Scrub {
    key: Key,
    row: usize,
    col: usize,
    x: Pixels,
    start: f64,
    live: f64,
}

thread_local! {
    static SCRUB: RefCell<Option<Scrub>> = const { RefCell::new(None) };
    /// The last press on a number moved it (its release is no click).
    static SCRUBBED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn cell_id(part: &'static str, key: Key, row: usize, col: usize) -> ElementId {
    ElementId::NamedInteger(
        part.into(),
        (u64::from(key.0) << 32)
            | (u64::from(key.1) << 16)
            | ((row as u64 & 0xfff) << 4)
            | (col as u64 & 0xf),
    )
}

fn number_of(v: Option<&Json>, default: f64) -> f64 {
    v.and_then(Json::as_f64)
        .filter(|x| x.is_finite())
        .unwrap_or(default)
}

fn snap(v: f64, min: f64, max: f64, step: f64) -> f64 {
    let (lo, hi) = (min.min(max), max.max(min));
    numeric::snap(v, step).clamp(lo, hi)
}

pub fn control(row: &RowCtx, window: &Window, cx: &mut App) -> AnyElement {
    let WidgetKind::Rows { columns, list, .. } = row.kind else {
        return div().into_any_element();
    };
    let text = match row.value {
        Value::Text(t) => t.to_string(),
        _ => String::new(),
    };
    let rows = decode(&text, *list, columns);
    let key = row.key;
    let set = row.actions.set.clone();
    let commit: Commit = {
        let (columns, list) = (columns.clone(), *list);
        Rc::new(move |rows, window, cx| {
            set(
                key,
                Value::Text(encode(&rows, list, &columns).into()),
                window,
                cx,
            )
        })
    };
    let span = row.width - 2.0 * geometry::row_inset();
    let live = SCRUB.with(|s| s.borrow().clone()).filter(|s| s.key == key);
    let lines = rows
        .iter()
        .enumerate()
        .map(|(i, r)| row_line(row, columns, &rows, i, r, live.as_ref(), span, &commit, window, cx))
        .collect::<Vec<_>>();
    let what = model_column(columns).map_or_else(|| "row".to_owned(), |c| c.label.to_string());
    let add = {
        let (rows, columns, commit, act, list) = (
            rows.clone(),
            columns.clone(),
            commit.clone(),
            row.actions.act.clone(),
            *list,
        );
        div()
            .id(cell_id("rows-add", key, 0, 0))
            .h(rem_size(Size::NodeControl))
            .flex()
            .items_center()
            .gap(rem_space(Space::Xxs))
            .px(rem_space(Space::Xs))
            .rounded(theme::rem_of(tk::canvas::NODE_CONTROL_RADIUS))
            .cursor_pointer()
            .type_role_rem(TypeRole::Ui)
            .text_color(theme::color(ColorRole::Muted))
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .child(icon_rem(Icon::Plus, Size::IconSmall, ColorRole::Muted))
            .child(format!("Add {what}"))
            .on_click(move |_, window, cx| {
                // A list holds only picked models: the new row starts in the picker.
                if list {
                    act(RowAct::PickRow(key, rows.len()), window, cx);
                } else {
                    let mut next = rows.clone();
                    next.push(new_row(&columns));
                    commit(next, window, cx);
                }
            })
    };
    let refresh = row.actions.act.clone();
    let tracker = {
        let (rows, columns, commit) = (rows.clone(), columns.clone(), commit.clone());
        canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                if SCRUB.with(|s| s.borrow().as_ref().is_none_or(|s| s.key != key)) {
                    return;
                }
                let (columns2, refresh2) = (columns.clone(), refresh.clone());
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, window, cx| {
                    if phase != DispatchPhase::Bubble {
                        return;
                    }
                    let moved = SCRUB.with(|s| {
                        let mut s = s.borrow_mut();
                        let Some(sc) = s.as_mut().filter(|sc| sc.key == key) else {
                            return false;
                        };
                        let Some(Cell::Number { min, max, step, .. }) =
                            columns2.get(sc.col).map(|c| c.cell.clone())
                        else {
                            return false;
                        };
                        // One step per extra-small space of pointer travel.
                        let steps = f64::from(
                            f32::from(e.position.x - sc.x) / f32::from(theme::px_space(Space::Xs)),
                        )
                        .round();
                        let next = snap(sc.start + steps * step, min, max, step);
                        let changed = next != sc.live;
                        sc.live = next;
                        if changed {
                            SCRUBBED.with(|s| s.set(true));
                        }
                        changed
                    });
                    if moved {
                        refresh2(RowAct::Refresh, window, cx);
                    }
                });
                let (rows, columns, commit) = (rows.clone(), columns.clone(), commit.clone());
                window.on_mouse_event(move |_: &MouseUpEvent, phase, window, cx| {
                    if phase != DispatchPhase::Bubble {
                        return;
                    }
                    let Some(sc) = SCRUB
                        .with(|s| s.borrow_mut().take())
                        .filter(|sc| sc.key == key)
                    else {
                        return;
                    };
                    let mut next = rows.clone();
                    if sc.live != sc.start
                        && let (Some(r), Some(c)) = (next.get_mut(sc.row), columns.get(sc.col))
                    {
                        r.insert(c.name.to_string(), Json::from(sc.live));
                        commit(next, window, cx);
                    }
                });
            },
        )
        .absolute()
        .size_full()
    };
    let head = has_header(rows.len(), columns).then(|| header(columns, &rows, span));
    div()
        .relative()
        .w_full()
        .flex()
        .flex_col()
        .gap(rem_space(Space::Xxs))
        .children(head)
        .children(lines)
        .child(add)
        .child(tracker)
        .into_any_element()
}

fn icon_button(id: ElementId, glyph: Icon, tip: &'static str, enabled: bool) -> Stateful<Div> {
    div()
        .id(id)
        .size(rem_size(Size::NodeStepButton))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(rem_radius(Radius::Small))
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        })
        .child(icon_rem(
            glyph,
            Size::IconSmall,
            if enabled {
                ColorRole::Muted
            } else {
                ColorRole::Faint
            },
        ))
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(tip).build(window, cx)
        })
}

#[allow(clippy::too_many_arguments)]
fn row_line(
    row: &RowCtx,
    columns: &Rc<[Col]>,
    rows: &[Row],
    i: usize,
    r: &Row,
    live: Option<&Scrub>,
    span: f32,
    commit: &Commit,
    window: &Window,
    cx: &mut App,
) -> AnyElement {
    let key = row.key;
    let mut line = div()
        .h(rem_size(Size::NodeControl))
        .flex()
        .items_center()
        .gap(rem_space(Space::Xxs));
    for (c, col) in columns.iter().enumerate() {
        let value = r.get(col.name.as_ref());
        let edit = |f: Box<dyn Fn(&mut Row)>| {
            let (rows, commit) = (rows.to_vec(), commit.clone());
            move |_: &ClickEvent, window: &mut Window, cx: &mut App| {
                let mut next = rows.clone();
                if let Some(r) = next.get_mut(i) {
                    f(r);
                }
                commit(next, window, cx);
            }
        };
        line = match &col.cell {
            Cell::Toggle { default } => {
                let on = value.and_then(Json::as_bool).unwrap_or(*default);
                let name = col.name.to_string();
                line.child(
                    div()
                        .id(cell_id("rows-on", key, i, c))
                        .size(rem_size(Size::NodeStepButton))
                        .flex_none()
                        .flex()
                        .items_center()
                        .justify_center()
                        .rounded(rem_radius(Radius::Small))
                        .border_1()
                        .border_color(theme::color(if on {
                            ColorRole::Accent
                        } else {
                            ColorRole::Border
                        }))
                        .when(on, |d| d.bg(theme::color(ColorRole::Accent)))
                        .cursor_pointer()
                        .when(on, |d| {
                            d.child(icon_rem(
                                Icon::Check,
                                Size::IconSmall,
                                ColorRole::Foreground,
                            ))
                        })
                        .tooltip(move |window, cx| {
                            gpui_kit::component::tooltip::Tooltip::new(if on {
                                "On (click to switch off)"
                            } else {
                                "Off (click to switch on)"
                            })
                            .build(window, cx)
                        })
                        .on_click(edit(Box::new(move |r| {
                            r.insert(name.clone(), Json::from(!on));
                        }))),
                )
            }
            Cell::Model { .. } => {
                let name = model_name(r, columns);
                let act = row.actions.act.clone();
                let off = columns.iter().any(|k| {
                    matches!(k.cell, Cell::Toggle { .. })
                        && r.get(k.name.as_ref()).and_then(Json::as_bool) == Some(false)
                });
                let label = if name.is_empty() {
                    div()
                        .text_color(theme::color(ColorRole::Faint))
                        .child(format!("Choose {}", col.label.to_lowercase()))
                } else {
                    div()
                        .text_color(theme::color(if off {
                            ColorRole::Faint
                        } else {
                            ColorRole::Foreground
                        }))
                        .child(SharedString::from(short(name).to_owned()))
                };
                line.child(
                    super::rem::field(false)
                        .id(cell_id("rows-model", key, i, c))
                        .px(rem_space(Space::Xs))
                        .gap(rem_space(Space::Xxs))
                        .cursor_pointer()
                        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
                        .type_role_rem(TypeRole::Value)
                        .child(label.flex_1().min_w_0().truncate())
                        .child(icon_rem(Icon::CaretDown, Size::IconSmall, ColorRole::Muted))
                        .on_click(move |_, window, cx| act(RowAct::PickRow(key, i), window, cx)),
                )
            }
            Cell::Number {
                min,
                max,
                step,
                default,
            } => {
                let stored = number_of(value, *default);
                let shown = live
                    .filter(|s| s.row == i && s.col == c)
                    .map_or(stored, |s| s.live);
                let spot = Spot { key, cell: Some((i as u16, c as u16)) };
                let text: SharedString = numeric::shown(shown, *step).into();
                let range = Range { min: min.min(*max), max: max.max(*min), step: *step };
                let what = format!("{}: drag sideways, or click to type a number", col.label);
                let tip = number::tip(&what, shown, &text, range);
                let width = number_width(col, rows, span);
                let look = Look {
                    width,
                    most: span,
                    align: TextAlign::Center,
                    text,
                    label: col.label.clone(),
                };
                let cell = number::place(spot, look, row.actions, window, cx);
                if row.actions.numbers.is_open(spot) {
                    line = line.child(cell);
                    continue;
                }
                let act = row.actions.act.clone();
                line.child(
                    cell.id(cell_id("rows-num", key, i, c))
                        .rounded(theme::rem_of(tk::canvas::NODE_CONTROL_RADIUS))
                        .bg(theme::color(ColorRole::Field))
                        .cursor(CursorStyle::ResizeLeftRight)
                        .tooltip(move |window, cx| {
                            gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx)
                        })
                        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
                            window.prevent_default();
                            cx.stop_propagation();
                            SCRUBBED.with(|s| s.set(false));
                            SCRUB.with(|s| {
                                *s.borrow_mut() = Some(Scrub {
                                    key,
                                    row: i,
                                    col: c,
                                    x: e.position.x,
                                    start: stored,
                                    live: stored,
                                })
                            });
                            window.refresh();
                        })
                        .on_click(move |_, window, cx| {
                            if SCRUBBED.with(|s| s.replace(false)) {
                                return;
                            }
                            SCRUB.with(|s| s.borrow_mut().take());
                            act(RowAct::EditNumber(spot), window, cx);
                        }),
                )
            }
        };
    }
    let (up, remove) = (rows.to_vec(), rows.to_vec());
    let (commit_up, commit_rm) = (commit.clone(), commit.clone());
    line.child(
        icon_button(
            cell_id("rows-up", key, i, 0),
            Icon::SortUp,
            "Move up",
            i > 0,
        )
        .on_click(move |_, window, cx| {
            if i > 0 {
                let mut next = up.clone();
                next.swap(i, i - 1);
                commit_up(next, window, cx);
            }
        }),
    )
    .child(
        icon_button(
            cell_id("rows-remove", key, i, 0),
            Icon::Close,
            "Remove",
            true,
        )
        .on_click(move |_, window, cx| {
            let mut next = remove.clone();
            next.remove(i);
            commit_rm(next, window, cx);
        }),
    )
    .into_any_element()
}
