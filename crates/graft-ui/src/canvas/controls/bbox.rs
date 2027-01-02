//! Box, point and crop inputs drawn over an image (the `bbox`, `points` and `crop` widget hints). The row keeps
//! its field (the coordinates as text, or the crop's x) with a draw button beside it; the button opens
//! a floating editor beside the card over the image the node's `image_port` input holds (a constant
//! file, the file of the node wired into it, or that node's last run output; a blank square without
//! one). Boxes and points are fractions of the image (`x0, y0, x1, y1; …` and `x, y; …`); a crop
//! writes the node's x, y, width and height in pixels. A drag edits a working copy and commits one
//! edit on release; every button is one edit, so undo takes back one gesture.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::{Key, RowAct, RowCtx, WidgetSet, id};
use crate::canvas::events::InputTarget;
use crate::canvas::model::{CanvasGraph, CanvasNode, FileKind, Value, WidgetKind};
use crate::canvas::runpaths;
use crate::canvas::view::CanvasView;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, px_radius, px_space, rem_size, rem_space};

/// What the region editor asks the canvas view for.
#[derive(Clone, Debug)]
pub enum RegionAct {
    /// Open the editor (or close it when it is open for this input); the panel opens near `at`.
    Open(Point<Pixels>),
    Close,
    /// A press in the editing frame (window position); `remove`: take away the box or point under it.
    Press {
        at: Point<Pixels>,
        remove: bool,
    },
    Drag(Point<Pixels>),
    Release,
    /// Remove the selected box or point.
    RemoveSelected,
    /// Remove every box or point.
    Clear,
    /// Crop: the whole image.
    Full,
}

/// x0, y0, x1, y1 as fractions of the frame.
pub(super) type Rect = [f32; 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Boxes { single: bool },
    Points,
    Crop,
}

impl Mode {
    fn of(kind: &WidgetKind) -> Option<Mode> {
        match kind {
            WidgetKind::Bbox { single, .. } => Some(Mode::Boxes { single: *single }),
            WidgetKind::Points { .. } => Some(Mode::Points),
            WidgetKind::Crop { .. } => Some(Mode::Crop),
            _ => None,
        }
    }

    fn image_port(kind: &WidgetKind) -> Option<&SharedString> {
        match kind {
            WidgetKind::Bbox { image_port, .. } | WidgetKind::Points { image_port } | WidgetKind::Crop { image_port, .. } => image_port.as_ref(),
            _ => None,
        }
    }
}

/// What one input holds, in frame fractions: boxes (a crop is one box) or points.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Shapes {
    pub boxes: Vec<Rect>,
    pub points: Vec<[f32; 2]>,
}

/// Numbers per item, items separated by `;` or new lines, numbers by commas or spaces; items of
/// another length are skipped (the node reports them when it runs).
fn parse_items(text: &str, per_item: usize) -> Vec<Vec<f32>> {
    text.replace('\n', ";")
        .split(';')
        .filter_map(|chunk| {
            let clean = chunk.replace(['[', ']', '(', ')'], " ");
            let nums: Vec<f32> = clean
                .split([',', ' ', '\t'])
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<f32>().ok())
                .collect::<Option<_>>()?;
            (nums.len() == per_item && nums.iter().all(|v| v.is_finite())).then_some(nums)
        })
        .collect()
}

/// Items in fractions: numbers all within 0..1 are fractions already, anything larger is pixels of
/// `dims` (decided over the whole list, as the nodes read it).
fn to_fractions(mut items: Vec<Vec<f32>>, dims: (f32, f32)) -> Vec<Vec<f32>> {
    if !items.iter().flatten().all(|v| (0.0..=1.0).contains(v)) {
        for it in &mut items {
            for (i, v) in it.iter_mut().enumerate() {
                *v /= if i % 2 == 0 { dims.0.max(1.0) } else { dims.1.max(1.0) };
            }
        }
    }
    items
}

fn ordered(r: Rect) -> Rect {
    [
        r[0].min(r[2]).clamp(0.0, 1.0),
        r[1].min(r[3]).clamp(0.0, 1.0),
        r[0].max(r[2]).clamp(0.0, 1.0),
        r[1].max(r[3]).clamp(0.0, 1.0),
    ]
}

impl Shapes {
    pub(super) fn parse(mode: Mode, text: &str, dims: (f32, f32)) -> Shapes {
        match mode {
            Mode::Points => Shapes {
                points: to_fractions(parse_items(text, 2), dims).into_iter().map(|p| [p[0], p[1]]).collect(),
                ..Shapes::default()
            },
            _ => Shapes {
                boxes: to_fractions(parse_items(text, 4), dims)
                    .into_iter()
                    .map(|b| ordered([b[0], b[1], b[2], b[3]]))
                    .collect(),
                ..Shapes::default()
            },
        }
    }

    /// The text the input stores (4 decimals, the empty string for nothing).
    pub(super) fn to_text(&self, mode: Mode) -> String {
        let n = |v: f32| {
            let s = format!("{:.4}", v.clamp(0.0, 1.0));
            let s = s.trim_end_matches('0').trim_end_matches('.');
            if s.is_empty() { "0".to_owned() } else { s.to_owned() }
        };
        match mode {
            Mode::Points => self.points.iter().map(|p| format!("{}, {}", n(p[0]), n(p[1]))).collect::<Vec<_>>().join("; "),
            _ => self
                .boxes
                .iter()
                .map(|b| format!("{}, {}, {}, {}", n(b[0]), n(b[1]), n(b[2]), n(b[3])))
                .collect::<Vec<_>>()
                .join("; "),
        }
    }
}

/// What a box or point value reads as on a compact card ("2 boxes", "1 point").
pub fn summary(kind: &WidgetKind, text: &str) -> SharedString {
    let (n, one, many) = match Mode::of(kind) {
        Some(Mode::Points) => (parse_items(text, 2).len(), "point", "points"),
        _ => (parse_items(text, 4).len(), "box", "boxes"),
    };
    match n {
        0 => format!("No {many}").into(),
        1 => format!("1 {one}").into(),
        n => format!("{n} {many}").into(),
    }
}

#[derive(Clone, Copy, Debug)]
enum Grab {
    /// A new box from this corner (a crop replaces its box).
    New([f32; 2]),
    /// Move box i by the pointer's travel since `from`.
    Move(usize, [f32; 2]),
    /// Corner c (0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left) of box i.
    Corner(usize, u8),
    Point(usize),
}

struct Drag {
    grab: Grab,
    /// The shapes when the press began (a click alone is no edit).
    start: Shapes,
    working: Shapes,
}

/// The one open editor.
struct Session {
    key: Key,
    target: InputTarget,
    mode: Mode,
    image: Option<PathBuf>,
    /// The frame's size in pixels: the image's, or (no image) a square, or for a crop one that holds it.
    dims: (f32, f32),
    /// The image size was read (a crop's pixels are the image's).
    known: bool,
    selected: Option<usize>,
    drag: Option<Drag>,
    /// The other box and point inputs of the node over the same image, drawn faint.
    others: Vec<Shapes>,
    at: Point<Pixels>,
    frame: Option<Bounds<Pixels>>,
    /// The view-model, so a crop reads its y, width and height while the card draws.
    graph: Rc<RefCell<CanvasGraph>>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// What the editor draws.
pub(super) struct View {
    pub key: Key,
    pub mode: Mode,
    pub shapes: Shapes,
    pub others: Vec<Shapes>,
    pub image: Option<PathBuf>,
    pub dims: (f32, f32),
    pub known: bool,
    pub selected: Option<usize>,
    pub dragging: bool,
    pub at: Point<Pixels>,
}

fn text_of(value: &Value) -> String {
    match value {
        Value::Text(t) => t.to_string(),
        _ => String::new(),
    }
}

/// The row's control: the field (coordinates as text, or the crop's x) and the draw button, and the
/// editor while it is open for this input.
pub fn control(set: WidgetSet, row: RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(mode) = Mode::of(row.kind) else { return div().into_any_element() };
    let (key, act) = (row.key, row.actions.act.clone());
    let view = SESSION.with(|s| {
        let s = s.borrow();
        let s = s.as_ref().filter(|s| s.key == key && s.target.port == row.row.port.name)?;
        let shapes = match &s.drag {
            Some(d) => d.working.clone(),
            None if mode == Mode::Crop => {
                let graph = s.graph.try_borrow().ok();
                let node = graph.as_ref().and_then(|g| g.nodes.get(key.0 as usize));
                Shapes {
                    boxes: node.and_then(|n| super::crop::rect_of(row.value, n, s.dims)).into_iter().collect(),
                    ..Shapes::default()
                }
            }
            None => Shapes::parse(mode, &text_of(row.value), s.dims),
        };
        Some(View {
            key,
            mode,
            shapes,
            others: s.others.clone(),
            image: s.image.clone(),
            dims: s.dims,
            known: s.known,
            selected: s.selected,
            dragging: s.drag.is_some(),
            at: s.at,
        })
    });
    let open = view.is_some();
    // The field is the plain control of the value's type: text for boxes and points, a number for x.
    let inner_kind = match row.kind {
        WidgetKind::Crop { min, max, step, .. } => WidgetKind::Number {
            min: *min,
            max: *max,
            step: *step,
            integer: true,
        },
        _ => WidgetKind::Text { multiline: false },
    };
    let inner = RowCtx {
        row: row.row,
        width: row.width,
        key,
        kind: &inner_kind,
        value: row.value,
        state: row.state.clone(),
        download: None,
        actions: row.actions,
    };
    let field = match set {
        WidgetSet::Kit => super::kit::control(inner, window, cx),
        WidgetSet::Rem => super::rem::control(inner, window, cx),
    };
    let tip: &'static str = match mode {
        Mode::Boxes { .. } => "Draw boxes on the image",
        Mode::Points => "Click points on the image",
        Mode::Crop => "Draw the crop on the image",
    };
    let button = super::rem::field(open)
        .id(id("region", key))
        .flex_1()
        .flex_none()
        .w(rem_size(Size::NodeControl))
        .justify_center()
        .cursor_pointer()
        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
        .child(icon_rem(Icon::Edit, Size::IconSmall, if open { ColorRole::Accent } else { ColorRole::Muted }))
        .tooltip(move |window, cx| crate::tip::Tooltip::new(tip).build(window, cx))
        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
            act(RowAct::Region(key, RegionAct::Open(e.position)), window, cx);
            cx.stop_propagation();
        });
    let cell = div()
        .flex_1()
        .min_w_0()
        .flex()
        .items_center()
        .gap(rem_space(Space::Xxs))
        .child(field)
        .child(button);
    match view {
        Some(view) => cell.child(deferred(panel(view, row.actions.act.clone())).with_priority(8)).into_any_element(),
        None => cell.into_any_element(),
    }
}

fn set_frame(bounds: Bounds<Pixels>) {
    SESSION.with(|s| {
        if let Some(s) = s.borrow_mut().as_mut() {
            s.frame = Some(bounds);
        }
    });
}

fn with_session<R>(f: impl FnOnce(&mut Session) -> R) -> Option<R> {
    SESSION.with(|s| s.borrow_mut().as_mut().map(f))
}

/// A window position as frame fractions (clamped to the frame).
fn frac_point(frame: Bounds<Pixels>, at: Point<Pixels>) -> [f32; 2] {
    let w = f32::from(frame.size.width).max(1.0);
    let h = f32::from(frame.size.height).max(1.0);
    [
        (f32::from(at.x - frame.origin.x) / w).clamp(0.0, 1.0),
        (f32::from(at.y - frame.origin.y) / h).clamp(0.0, 1.0),
    ]
}

/// Grab reach around a corner or point, in window px.
const REACH: f32 = 8.0;
/// A new box smaller than this on either side (window px) was a click, not a box.
const MIN_DRAG: f32 = 4.0;

fn corners(b: &Rect) -> [[f32; 2]; 4] {
    [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
}

/// What a press at `p` (fractions) takes hold of; `reach` is in fractions per axis.
fn hit(mode: Mode, shapes: &Shapes, selected: Option<usize>, p: [f32; 2], reach: [f32; 2]) -> Option<Grab> {
    let near = |q: [f32; 2]| (q[0] - p[0]).abs() <= reach[0] && (q[1] - p[1]).abs() <= reach[1];
    if mode == Mode::Points {
        return shapes.points.iter().rposition(|q| near(*q)).map(Grab::Point);
    }
    // The selected box first, then the topmost (last drawn).
    let order: Vec<usize> = selected
        .filter(|i| *i < shapes.boxes.len())
        .into_iter()
        .chain((0..shapes.boxes.len()).rev())
        .collect();
    for &i in &order {
        if let Some(c) = corners(&shapes.boxes[i]).iter().position(|q| near(*q)) {
            return Some(Grab::Corner(i, c as u8));
        }
    }
    order
        .into_iter()
        .find(|&i| {
            let b = shapes.boxes[i];
            (b[0]..=b[2]).contains(&p[0]) && (b[1]..=b[3]).contains(&p[1])
        })
        .map(|i| Grab::Move(i, p))
}

/// The image file of the input `port` of `node`: its own constant, else the image file of the node wired
/// into it.
fn file_input(node: &CanvasNode, port: Option<&SharedString>) -> Option<String> {
    let row = match port {
        Some(port) => node.inputs.iter().find(|r| r.port.name == *port)?,
        None => node
            .inputs
            .iter()
            .find(|r| matches!(r.widget, Some(WidgetKind::File { kind: FileKind::Image, .. })) && !r.linked)?,
    };
    match &row.value {
        Value::Text(p) if !p.is_empty() && !row.linked => Some(p.to_string()),
        _ => None,
    }
}

/// Width and height of an image file: PNG through the image crate, JPEG and WebP from their headers.
pub(super) fn image_size(path: &Path) -> Option<(f32, f32)> {
    if let Ok((w, h)) = image::image_dimensions(path) {
        return Some((w as f32, h as f32));
    }
    let bytes = std::fs::read(path).ok()?;
    let be16 = |i: usize| Some(u16::from_be_bytes([*bytes.get(i)?, *bytes.get(i + 1)?]) as u32);
    let le = |i: usize, n: usize| -> Option<u32> { (0..n).try_fold(0u32, |acc, k| Some(acc | (u32::from(*bytes.get(i + k)?) << (8 * k)))) };
    let size = if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut i = 2;
        loop {
            while bytes.get(i) == Some(&0xFF) {
                i += 1;
            }
            let m = *bytes.get(i)?;
            i += 1;
            if matches!(m, 0xD8 | 0x01 | 0xD0..=0xD7) {
                continue;
            }
            let len = be16(i)? as usize;
            if matches!(m, 0xC0..=0xCF) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
                break (be16(i + 5)?, be16(i + 3)?);
            }
            i += len;
        }
    } else if bytes.len() > 30 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        match &bytes[12..16] {
            b"VP8 " => (le(26, 2)? & 0x3FFF, le(28, 2)? & 0x3FFF),
            b"VP8L" => {
                let b = le(21, 4)?;
                ((b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1)
            }
            b"VP8X" => (le(24, 3)? + 1, le(27, 3)? + 1),
            _ => return None,
        }
    } else {
        return None;
    };
    (size.0 > 0 && size.1 > 0).then_some((size.0 as f32, size.1 as f32))
}

/// The side of the blank frame used without an image (boxes and points are fractions anyway).
const BLANK: f32 = 1024.0;

impl CanvasView {
    /// The image an input is drawn over: the `image_port` input's file constant, the image file of the node
    /// wired into it, or that node's last run output for the wired port.
    fn region_image(&self, key: Key) -> Option<PathBuf> {
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(key.0 as usize)?;
        let port = Mode::image_port(node.inputs.get(key.1 as usize)?.widget.as_ref()?)?;
        let row_ix = node.inputs.iter().position(|r| r.port.name == *port)?;
        let path = match file_input(node, Some(port)) {
            Some(p) => p,
            None => {
                let wire = &graph.wires[graph.input_link(key.0, row_ix as u16)? as usize];
                let source = graph.nodes.get(wire.from.0 as usize)?;
                match file_input(source, None) {
                    Some(p) => p,
                    None => {
                        let out = source.outputs.get(wire.from.1 as usize)?.name.clone();
                        let prefixes = runpaths::scope_prefixes(&self.editor.doc(), self.editor.scope());
                        let paths: Vec<String> = prefixes
                            .iter()
                            .map(|p| if p.is_empty() { source.id.to_string() } else { format!("{p}/{}", source.id) })
                            .collect();
                        let files = self.runs.files_any(&paths)?;
                        let rec = files
                            .records
                            .iter()
                            .filter(|r| r.mime.starts_with("image/"))
                            .find(|r| r.port == out.as_ref())
                            .or_else(|| files.records.iter().find(|r| r.mime.starts_with("image/")))?;
                        return Some(rec.path.clone());
                    }
                }
            }
        };
        let path = PathBuf::from(path);
        // A path kept relative (a located or bundled input) is relative to the document's folder.
        let base = self.editor.path().and_then(|p| p.parent().map(Path::to_path_buf));
        self.editor.readable(match base {
            Some(dir) if path.is_relative() => dir.join(path),
            _ => path,
        })
    }

    fn region_row(&self, key: Key) -> Option<(Mode, Value)> {
        let graph = self.shared.graph.borrow();
        let row = graph.nodes.get(key.0 as usize)?.inputs.get(key.1 as usize)?;
        Some((Mode::of(row.widget.as_ref()?)?, row.value.clone()))
    }

    /// The input's shapes as the document holds them.
    fn region_shapes(&self, key: Key, dims: (f32, f32)) -> Option<Shapes> {
        let (mode, value) = self.region_row(key)?;
        Some(match mode {
            Mode::Crop => {
                let graph = self.shared.graph.borrow();
                let node = graph.nodes.get(key.0 as usize)?;
                Shapes {
                    boxes: super::crop::rect_of(&value, node, dims).into_iter().collect(),
                    ..Shapes::default()
                }
            }
            _ => Shapes::parse(mode, &text_of(&value), dims),
        })
    }

    fn region_commit(&mut self, key: Key, mode: Mode, shapes: &Shapes, dims: (f32, f32), cx: &mut Context<Self>) {
        if mode == Mode::Crop {
            if let Some(r) = shapes.boxes.first() {
                self.crop_commit(key, *r, dims, cx);
            }
            return;
        }
        let text = shapes.to_text(mode);
        if self.region_row(key).map(|(_, v)| text_of(&v)).as_deref() != Some(text.as_str()) {
            self.commit_value(key, Value::Text(text.into()), false, cx);
        }
    }

    pub(in crate::canvas) fn region_act(&mut self, key: Key, act: RegionAct, _window: &mut Window, cx: &mut Context<Self>) {
        // The session names its input, so it follows the node when the projection re-indexes it.
        let key = match act {
            RegionAct::Open(_) => key,
            _ => SESSION.with(|s| s.borrow().as_ref().and_then(|s| self.key_of(&s.target))).unwrap_or(key),
        };
        let Some((mode, dims)) = (match act {
            RegionAct::Open(_) => self.region_row(key).map(|(m, _)| (m, (BLANK, BLANK))),
            _ => with_session(|s| (s.mode, s.dims)),
        }) else {
            return;
        };
        match act {
            RegionAct::Open(at) => {
                let same = SESSION.with(|s| s.borrow().as_ref().is_some_and(|s| s.key == key));
                if same {
                    SESSION.with(|s| *s.borrow_mut() = None);
                } else if let Some(target) = self.target_of(key) {
                    let image = self.region_image(key);
                    let size = image.as_deref().and_then(image_size);
                    let dims = match (size, mode) {
                        (Some(d), _) => d,
                        // A crop without a known image size: a frame that holds the current rectangle.
                        (None, Mode::Crop) => self
                            .shared
                            .graph
                            .borrow()
                            .nodes
                            .get(key.0 as usize)
                            .map_or((BLANK, BLANK), super::crop::fallback_dims),
                        (None, _) => (BLANK, BLANK),
                    };
                    let others = self.region_others(key, dims);
                    self.log(format_args!("region editor {}.{}", target.node, target.port));
                    let at = point(at.x, at.y + px(12.0));
                    SESSION.with(|s| {
                        *s.borrow_mut() = Some(Session {
                            key,
                            target,
                            mode,
                            image,
                            dims,
                            known: size.is_some(),
                            selected: None,
                            drag: None,
                            others,
                            at,
                            frame: None,
                            graph: self.shared.graph.clone(),
                        })
                    });
                }
            }
            RegionAct::Close => SESSION.with(|s| *s.borrow_mut() = None),
            RegionAct::Press { at, remove } => {
                let Some(shapes) = self.region_shapes(key, dims) else { return };
                let pressed = with_session(|s| {
                    let frame = s.frame?;
                    let p = frac_point(frame, at);
                    let reach = [REACH / f32::from(frame.size.width).max(1.0), REACH / f32::from(frame.size.height).max(1.0)];
                    let grab = hit(mode, &shapes, s.selected, p, reach);
                    if remove {
                        let mut next = shapes.clone();
                        match grab {
                            Some(Grab::Point(i)) => drop(next.points.remove(i)),
                            Some(Grab::Corner(i, _) | Grab::Move(i, _)) if mode != Mode::Crop => drop(next.boxes.remove(i)),
                            _ => return None,
                        }
                        s.selected = None;
                        return Some(next);
                    }
                    let mut working = shapes.clone();
                    let grab = match grab {
                        Some(g) => g,
                        None if mode == Mode::Points => {
                            working.points.push(p);
                            Grab::Point(working.points.len() - 1)
                        }
                        None => Grab::New(p),
                    };
                    s.selected = match grab {
                        Grab::Point(i) | Grab::Move(i, _) | Grab::Corner(i, _) => Some(i),
                        Grab::New(_) => None,
                    };
                    s.drag = Some(Drag {
                        grab,
                        start: shapes.clone(),
                        working,
                    });
                    None
                })
                .flatten();
                if let Some(next) = pressed {
                    self.region_commit(key, mode, &next, dims, cx);
                }
            }
            RegionAct::Drag(at) => {
                with_session(|s| {
                    let (Some(frame), Some(d)) = (s.frame, s.drag.as_mut()) else { return };
                    let p = frac_point(frame, at);
                    match &mut d.grab {
                        Grab::New(from) => {
                            let r = ordered([from[0], from[1], p[0], p[1]]);
                            let w = (r[2] - r[0]) * f32::from(frame.size.width);
                            let h = (r[3] - r[1]) * f32::from(frame.size.height);
                            let mut next = d.start.clone();
                            if w >= MIN_DRAG || h >= MIN_DRAG {
                                if matches!(s.mode, Mode::Crop | Mode::Boxes { single: true }) {
                                    next.boxes.clear();
                                }
                                next.boxes.push(r);
                                s.selected = Some(next.boxes.len() - 1);
                            }
                            d.working = next;
                        }
                        Grab::Move(i, from) => {
                            if let Some(b) = d.working.boxes.get_mut(*i) {
                                let (w, h) = (b[2] - b[0], b[3] - b[1]);
                                let x0 = (b[0] + p[0] - from[0]).clamp(0.0, 1.0 - w);
                                let y0 = (b[1] + p[1] - from[1]).clamp(0.0, 1.0 - h);
                                *b = [x0, y0, x0 + w, y0 + h];
                            }
                            *from = p;
                        }
                        Grab::Corner(i, c) => {
                            if let Some(b) = d.working.boxes.get_mut(*i) {
                                match c {
                                    0 => (b[0], b[1]) = (p[0], p[1]),
                                    1 => (b[2], b[1]) = (p[0], p[1]),
                                    2 => (b[2], b[3]) = (p[0], p[1]),
                                    _ => (b[0], b[3]) = (p[0], p[1]),
                                }
                            }
                        }
                        Grab::Point(i) => {
                            if let Some(q) = d.working.points.get_mut(*i) {
                                *q = p;
                            }
                        }
                    }
                });
            }
            RegionAct::Release => {
                let Some(drag) = with_session(|s| s.drag.take()).flatten() else { return };
                let mut working = drag.working;
                for b in &mut working.boxes {
                    *b = ordered(*b);
                }
                // A box squeezed to nothing by a corner drag is dropped.
                working.boxes.retain(|b| b[2] - b[0] > 1e-4 && b[3] - b[1] > 1e-4);
                if working != drag.start {
                    self.region_commit(key, mode, &working, dims, cx);
                }
            }
            RegionAct::RemoveSelected => {
                let (Some(mut shapes), Some(Some(i))) = (self.region_shapes(key, dims), with_session(|s| s.selected.take())) else {
                    return;
                };
                let list_len = if mode == Mode::Points { shapes.points.len() } else { shapes.boxes.len() };
                if i < list_len && mode != Mode::Crop {
                    if mode == Mode::Points {
                        shapes.points.remove(i);
                    } else {
                        shapes.boxes.remove(i);
                    }
                    self.region_commit(key, mode, &shapes, dims, cx);
                }
            }
            RegionAct::Clear => {
                with_session(|s| s.selected = None);
                if mode != Mode::Crop {
                    self.region_commit(key, mode, &Shapes::default(), dims, cx);
                }
            }
            RegionAct::Full => {
                if mode == Mode::Crop {
                    self.region_commit(
                        key,
                        mode,
                        &Shapes {
                            boxes: vec![[0.0, 0.0, 1.0, 1.0]],
                            ..Shapes::default()
                        },
                        dims,
                        cx,
                    );
                }
            }
        }
        cx.notify();
    }

    /// The node's other box and point inputs over the same image (or both without one), for the faint overlay.
    fn region_others(&self, key: Key, dims: (f32, f32)) -> Vec<Shapes> {
        let graph = self.shared.graph.borrow();
        let Some(node) = graph.nodes.get(key.0 as usize) else { return Vec::new() };
        let port = node
            .inputs
            .get(key.1 as usize)
            .and_then(|r| r.widget.as_ref())
            .and_then(Mode::image_port)
            .cloned();
        node.inputs
            .iter()
            .enumerate()
            .filter(|(i, r)| *i != key.1 as usize && !r.linked)
            .filter_map(|(_, r)| {
                let kind = r.widget.as_ref()?;
                let mode = Mode::of(kind).filter(|m| *m != Mode::Crop)?;
                (Mode::image_port(kind).cloned() == port).then(|| Shapes::parse(mode, &text_of(&r.value), dims))
            })
            .collect()
    }
}

// ----- the floating editor (window pixels: the panel does not follow the canvas zoom) -----

type Act = Rc<dyn Fn(RowAct, &mut Window, &mut App)>;

/// The largest side of the editing frame.
const FRAME: f32 = 480.0;

fn button(name: &'static str, key: Key, label: impl Into<SharedString>, enabled: bool, act: &Act, what: RegionAct) -> Stateful<Div> {
    let ink = if enabled { ColorRole::Foreground } else { ColorRole::Faint };
    let b = div()
        .id(ElementId::NamedInteger(name.into(), u64::from(key.0) << 16 | u64::from(key.1)))
        .h(theme::px_size(Size::Control))
        .flex_none()
        .flex()
        .items_center()
        .px(px_space(Space::S))
        .rounded(px_radius(Radius::Small))
        .bg(theme::color(ColorRole::Field))
        .text_color(theme::color(ink))
        .type_role(TypeRole::Ui)
        .whitespace_nowrap()
        .child(label.into());
    if !enabled {
        return b;
    }
    let act = act.clone();
    b.cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        .on_click(move |_, window, cx| act(RowAct::Region(key, what.clone()), window, cx))
}

fn handle(window: &mut Window, at: Point<Pixels>, color: Hsla) {
    window.paint_quad(
        fill(Bounds::centered_at(at, size(px(9.0), px(9.0))), theme::color(ColorRole::Foreground))
            .border_widths(px(1.5))
            .border_color(color),
    );
}

fn outline(window: &mut Window, b: Bounds<Pixels>, width: f32, color: Hsla, tint: Option<Hsla>) {
    window.paint_quad(fill(b, tint.unwrap_or(transparent_black())).border_widths(px(width)).border_color(color));
}

fn dot(window: &mut Window, at: Point<Pixels>, r: f32, color: Hsla) {
    window.paint_quad(fill(Bounds::centered_at(at, size(px(2.0 * r), px(2.0 * r))), color).corner_radii(px(r)));
}

/// The shapes over the frame: the other inputs faint, this input's boxes (handles on the selected
/// one) or points (the selected one ringed); a crop darkens what it leaves out.
fn paint_shapes(window: &mut Window, bounds: Bounds<Pixels>, view: &View) {
    let (w, h) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
    let at = |p: [f32; 2]| point(bounds.origin.x + px(p[0] * w), bounds.origin.y + px(p[1] * h));
    let rect = |r: &Rect| {
        let r = ordered(*r);
        Bounds::from_corners(at([r[0], r[1]]), at([r[2], r[3]]))
    };
    let faint = theme::color(ColorRole::Muted);
    for other in &view.others {
        for r in &other.boxes {
            outline(window, rect(r), 1.0, faint, None);
        }
        for p in &other.points {
            dot(window, at(*p), 3.5, faint);
        }
    }
    let accent = theme::color(ColorRole::Accent);
    let tint = Hsla { a: 0.12, ..accent };
    if view.mode == Mode::Crop {
        if let Some(r) = view.shapes.boxes.first() {
            let shade = hsla(0.0, 0.0, 0.0, 0.55);
            let c = rect(r);
            for piece in [
                Bounds::from_corners(bounds.origin, point(bounds.right(), c.top())),
                Bounds::from_corners(point(bounds.left(), c.bottom()), point(bounds.right(), bounds.bottom())),
                Bounds::from_corners(point(bounds.left(), c.top()), point(c.left(), c.bottom())),
                Bounds::from_corners(point(c.right(), c.top()), point(bounds.right(), c.bottom())),
            ] {
                window.paint_quad(fill(piece, shade));
            }
            outline(window, c, 2.0, accent, None);
            for q in corners(r) {
                handle(window, at(q), accent);
            }
        }
        return;
    }
    for (i, r) in view.shapes.boxes.iter().enumerate() {
        let selected = view.selected == Some(i);
        outline(window, rect(r), if selected { 2.5 } else { 1.5 }, accent, Some(tint));
        if selected {
            for q in corners(r) {
                handle(window, at(q), accent);
            }
        }
    }
    for (i, p) in view.shapes.points.iter().enumerate() {
        if view.selected == Some(i) {
            dot(window, at(*p), 7.5, theme::color(ColorRole::Foreground));
        }
        dot(window, at(*p), 5.5, accent);
    }
}

/// The editing frame: the image (black without one) and the shapes. A press starts a gesture;
/// while one is on, moves and the release anywhere in the window go to the editor.
fn frame(view: View, act: &Act) -> AnyElement {
    let (w, h) = (view.dims.0.max(1.0), view.dims.1.max(1.0));
    let k = (FRAME / w).min(FRAME / h);
    let (fw, fh) = (w * k, h * k);
    let key = view.key;
    let image = view.image.clone();
    let dragging = view.dragging;
    let (on_move, on_up, on_down, on_right) = (act.clone(), act.clone(), act.clone(), act.clone());
    let overlay = canvas(
        move |bounds, _, _| {
            set_frame(bounds);
            bounds
        },
        move |_, bounds, window, _| {
            paint_shapes(window, bounds, &view);
            if dragging {
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble {
                        // A release the editor missed (before the drag's first frame) ends the drag.
                        let what = if e.pressed_button == Some(MouseButton::Left) {
                            RegionAct::Drag(e.position)
                        } else {
                            RegionAct::Release
                        };
                        on_move(RowAct::Region(key, what), window, cx);
                        cx.stop_propagation();
                    }
                });
                window.on_mouse_event(move |e: &MouseUpEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble && e.button == MouseButton::Left {
                        on_up(RowAct::Region(key, RegionAct::Release), window, cx);
                        cx.stop_propagation();
                    }
                });
            }
        },
    )
    .absolute()
    .size_full();
    div()
        .id(ElementId::NamedInteger("region-frame".into(), u64::from(key.0) << 16 | u64::from(key.1)))
        .relative()
        .w(px(fw))
        .h(px(fh))
        .flex_none()
        .bg(theme::color(ColorRole::CanvasBlack))
        .overflow_hidden()
        .cursor_crosshair()
        .when_some(image, |d, path| {
            d.child(img(path).absolute().size_full().object_fit(ObjectFit::Fill).opacity(0.85))
        })
        .child(overlay)
        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
            on_down(
                RowAct::Region(
                    key,
                    RegionAct::Press {
                        at: e.position,
                        remove: e.modifiers.alt,
                    },
                ),
                window,
                cx,
            );
            cx.stop_propagation();
        })
        .on_mouse_down(MouseButton::Right, move |e, window, cx| {
            on_right(RowAct::Region(key, RegionAct::Press { at: e.position, remove: true }), window, cx);
            cx.stop_propagation();
        })
        .into_any_element()
}

/// The floating panel, placed at `view.at` and kept on the window.
fn panel(view: View, act: Act) -> AnyElement {
    let key = view.key;
    let mode = view.mode;
    let at = view.at;
    let (title, summary, hint) = match mode {
        Mode::Boxes { single } => {
            let n = view.shapes.boxes.len();
            let summary = if n == 1 { "1 box".to_owned() } else { format!("{n} boxes") };
            let hint = if single {
                "Drag to draw the box; drag inside it to move it, a corner to resize. Right-click or Alt-click removes it."
            } else {
                "Drag to draw a box; drag inside one to move it, a corner to resize. Right-click or Alt-click removes a box."
            };
            ("Boxes", summary, hint)
        }
        Mode::Points => {
            let n = view.shapes.points.len();
            (
                "Points",
                if n == 1 { "1 point".to_owned() } else { format!("{n} points") },
                "Click to add a point; drag one to move it. Right-click or Alt-click removes a point.",
            )
        }
        Mode::Crop => {
            let summary = match view.shapes.boxes.first() {
                Some(r) => {
                    let (w, h) = view.dims;
                    format!(
                        "{}×{} at {}, {}",
                        ((r[2] - r[0]) * w).round(),
                        ((r[3] - r[1]) * h).round(),
                        (r[0] * w).round(),
                        (r[1] * h).round()
                    )
                }
                None => "no crop".to_owned(),
            };
            ("Crop", summary, "Drag to draw the crop; drag inside it to move it, a corner to resize.")
        }
    };
    let size_note = if view.known || view.image.is_none() && mode != Mode::Crop {
        None
    } else if view.image.is_none() {
        Some("No image to read the size from: the frame holds the current crop.")
    } else {
        Some("The image size could not be read: the frame is stretched.")
    };
    let n = match mode {
        Mode::Points => view.shapes.points.len(),
        _ => view.shapes.boxes.len(),
    };
    let selected = view.selected.filter(|i| *i < n);
    let header = div()
        .flex()
        .items_center()
        .gap(px_space(Space::S))
        .child(div().type_role(TypeRole::Title).text_color(theme::color(ColorRole::Foreground)).child(title))
        .child(
            div()
                .flex_1()
                .type_role(TypeRole::UiSmall)
                .text_color(theme::color(ColorRole::Muted))
                .child(summary),
        )
        .child(button("region-close", key, "Done", true, &act, RegionAct::Close));
    let tools = div().flex().flex_wrap().gap(px_space(Space::Xs));
    let tools = match mode {
        Mode::Crop => tools.child(button("region-full", key, "Whole image", true, &act, RegionAct::Full)),
        Mode::Points => tools
            .child(button(
                "region-remove",
                key,
                "Remove point",
                selected.is_some(),
                &act,
                RegionAct::RemoveSelected,
            ))
            .child(button("region-clear", key, "Clear", n > 0, &act, RegionAct::Clear)),
        Mode::Boxes { .. } => tools
            .child(button("region-remove", key, "Remove box", selected.is_some(), &act, RegionAct::RemoveSelected))
            .child(button("region-clear", key, "Clear", n > 0, &act, RegionAct::Clear)),
    };
    let note = |text: &'static str| {
        div()
            .max_w(px(FRAME))
            .type_role(TypeRole::UiSmall)
            .text_color(theme::color(ColorRole::Faint))
            .child(text)
    };
    let body = div()
        .id(ElementId::NamedInteger("region-panel".into(), u64::from(key.0) << 16 | u64::from(key.1)))
        .occlude()
        .flex()
        .flex_col()
        .gap(px_space(Space::S))
        .w(px(FRAME) + px_space(Space::M) * 2.0)
        .p(px_space(Space::M))
        .rounded(px_radius(Radius::Large))
        .bg(theme::color(ColorRole::SurfaceRaised))
        .border_1()
        .border_color(theme::color(ColorRole::Border))
        .shadow_lg()
        .child(crate::tip::popover("bbox-mark"))
        .child(header)
        .child(frame(view, &act))
        .child(tools)
        .child(note(hint))
        .when_some(size_note, |d, t| d.child(note(t)))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .on_scroll(|_, _, cx| cx.stop_propagation());
    anchored()
        .position(at)
        .snap_to_window_with_margin(px_space(Space::S))
        .child(body)
        .into_any_element()
}
