//! The pose editor of a \`pose\` input (OpenPose keypoint JSON, \`data\`): the row shows a trigger,
//! and the open editor floats beside the card over the image the node's \`image_port\` input holds.
//! Dragging a joint moves it (Shift drags the whole person); people can be added, removed and
//! mirrored, the canvas matched to the image, and OpenPose JSON loaded from a file. A drag edits a
//! working copy and commits one edit on release; every button is one edit. While the value is empty the
//! editor shows the keypoints the node passed through in its last run (a linked OpenPose (DWPose)
//! detection, read from the node's `file` output), and the first edit commits them as the starting pose.

pub mod data;
mod editor;

use gpui_kit::*;
use graft_tokens::{ColorRole, Size, Space, TypeRole};
use std::cell::RefCell;
use std::path::PathBuf;

use super::rem::field;
use super::{Key, RowAct, RowCtx, id};
use crate::canvas::events::InputTarget;
use crate::canvas::model::{Value, WidgetKind};
use crate::canvas::runpaths;
use crate::canvas::view::CanvasView;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_space};
use data::{DEFAULT_SIZE, Part, Pose};

/// What the pose editor asks the canvas view for.
#[derive(Clone, Debug)]
pub enum PoseAct {
    /// Open the editor (or close it when it is open for this input); the panel opens near \`at\`.
    Open(Point<Pixels>),
    Close,
    /// A press in the editing frame (window position); \`whole\`: drag the whole person.
    Press {
        at: Point<Pixels>,
        whole: bool,
    },
    Drag(Point<Pixels>),
    Release,
    AddPerson,
    RemovePerson,
    Mirror,
    /// Scale the pose to the image's size.
    MatchImage,
    /// Read OpenPose JSON from a file.
    LoadFile,
}

#[derive(Clone, Copy, Debug)]
enum Grab {
    Point(usize, Part, usize),
    Person(usize),
}

struct Drag {
    grab: Grab,
    /// The canvas point of the last move (whole-person drags move by the difference).
    from: [f32; 2],
    /// The pose's text when the press began (as the editor writes it, so a click alone is no edit).
    start: String,
    /// The pose being dragged (shown instead of the document's until release).
    working: Pose,
}

/// The one open editor.
struct Session {
    key: Key,
    target: InputTarget,
    image: Option<PathBuf>,
    image_size: Option<(f32, f32)>,
    selected: Option<usize>,
    drag: Option<Drag>,
    /// Where the panel opens (window px).
    at: Point<Pixels>,
    /// The editing frame's bounds in the last frame drawn.
    frame: Option<Bounds<Pixels>>,
    /// The keypoints the node passed through in its last run (shown while the value is empty).
    detected: Option<String>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

fn text_of(value: &Value) -> String {
    match value {
        Value::Text(t) => t.to_string(),
        _ => String::new(),
    }
}

/// What the editor draws: the pose (the working copy while dragging), the image and the selection.
pub(super) struct View {
    pub key: Key,
    pub pose: Pose,
    pub image: Option<PathBuf>,
    pub image_size: Option<(f32, f32)>,
    pub selected: Option<usize>,
    pub dragging: bool,
    pub at: Point<Pixels>,
}

fn label_for(people: usize) -> SharedString {
    match people {
        0 => "Edit pose".into(),
        1 => "Pose · 1 person".into(),
        n => format!("Pose · {n} people").into(),
    }
}

/// What a pose value reads as on a card ("Pose · 2 people"; "Edit pose" when it has nobody).
pub fn summary(text: &str) -> SharedString {
    label_for(Pose::parse(text, DEFAULT_SIZE).people.len())
}

/// The row's control: the trigger, and the editor while it is open for this input.
pub fn control(row: &RowCtx, _window: &mut Window, _cx: &mut App) -> AnyElement {
    let text = text_of(row.value);
    let (key, act) = (row.key, row.actions.act.clone());
    let view = SESSION.with(|s| {
        let s = s.borrow();
        let s = s.as_ref().filter(|s| s.key == key && s.target.port == row.row.port.name)?;
        let size = s.image_size.unwrap_or(DEFAULT_SIZE);
        let shown = if text.trim().is_empty() { s.detected.as_deref().unwrap_or("") } else { text.as_str() };
        let pose = s.drag.as_ref().map_or_else(|| Pose::parse(shown, size), |d| d.working.clone());
        Some(View { key, pose, image: s.image.clone(), image_size: s.image_size, selected: s.selected, dragging: s.drag.is_some(), at: s.at })
    });
    let label = label_for(view.as_ref().map_or_else(|| Pose::parse(&text, DEFAULT_SIZE).people.len(), |v| v.pose.people.len()));
    let open = view.is_some();
    let trigger = field(open)
        .id(id("pose", key))
        .px(rem_space(Space::Xs))
        .gap(rem_space(Space::Xs))
        .cursor_pointer()
        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
        .child(icon_rem(Icon::Edit, Size::IconSmall, ColorRole::Muted))
        .child(div().flex_1().min_w_0().truncate().type_role_rem(TypeRole::Value).child(label))
        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
            act(RowAct::Pose(key, PoseAct::Open(e.position)), window, cx);
            cx.stop_propagation();
        });
    match view {
        Some(view) => {
            let panel = editor::panel(view, row.actions.act.clone());
            div().flex_1().min_w_0().flex().child(trigger).child(deferred(panel).with_priority(8)).into_any_element()
        }
        None => trigger.into_any_element(),
    }
}

/// Stores the editing frame's bounds (the editor's prepaint).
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

/// A window position in the pose's canvas pixels (through the last frame drawn).
fn canvas_point(frame: Bounds<Pixels>, pose: &Pose, at: Point<Pixels>) -> [f32; 2] {
    let s = pose.width / f32::from(frame.size.width).max(1.0);
    [f32::from(at.x - frame.origin.x) * s, f32::from(at.y - frame.origin.y) * s]
}

/// Grab reach around a joint, in window px.
const REACH: f32 = 9.0;

impl CanvasView {
    fn pose_text(&self, key: Key) -> Option<String> {
        let graph = self.shared.graph.borrow();
        graph.nodes.get(key.0 as usize)?.inputs.get(key.1 as usize).map(|r| text_of(&r.value))
    }

    /// The keypoints the pose node passed through in its last run: its `file` output (OpenPose JSON).
    fn pose_detected(&self, key: Key) -> Option<String> {
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(key.0 as usize)?;
        let prefixes = runpaths::scope_prefixes(&self.editor.doc(), self.editor.scope());
        let paths: Vec<String> = prefixes.iter().map(|p| if p.is_empty() { node.id.to_string() } else { format!("{p}/{}", node.id) }).collect();
        let files = self.runs.files_any(&paths)?;
        let rec = files.records.iter().find(|r| r.mime == "application/json")?;
        std::fs::read_to_string(&rec.path).ok().filter(|t| serde_json::from_str::<serde_json::Value>(t).is_ok())
    }

    fn pose_commit(&mut self, key: Key, pose: &Pose, cx: &mut Context<Self>) {
        let text = pose.to_text();
        if self.pose_text(key).as_deref() != Some(text.as_str()) {
            self.commit_value(key, Value::Text(text.into()), false, cx);
        }
    }

    /// The image the pose input's \`image_port\` names (a file constant on the same node) and its size.
    fn pose_image(&self, key: Key) -> (Option<PathBuf>, Option<(f32, f32)>) {
        let graph = self.shared.graph.borrow();
        let Some(node) = graph.nodes.get(key.0 as usize) else { return (None, None) };
        let Some(WidgetKind::Pose { image_port: Some(port) }) = node.inputs.get(key.1 as usize).and_then(|r| r.widget.as_ref()) else {
            return (None, None);
        };
        let path = node.inputs.iter().find(|r| r.port.name == *port).and_then(|r| match &r.value {
            Value::Text(p) if !p.is_empty() && !r.linked => Some(PathBuf::from(p.as_ref())),
            _ => None,
        });
        // A path kept relative (a located or bundled input) is relative to the document's folder.
        let base = self.editor.path().and_then(|p| p.parent().map(std::path::Path::to_path_buf));
        let path = path.map(|p| match &base {
            Some(dir) if p.is_relative() => dir.join(p),
            _ => p,
        });
        let path = path.and_then(|p| self.editor.readable(p));
        let size = path.as_ref().and_then(|p| image::image_dimensions(p).ok()).map(|(w, h)| (w as f32, h as f32));
        (path, size)
    }

    pub(in crate::canvas) fn pose_act(&mut self, key: Key, act: PoseAct, _window: &mut Window, cx: &mut Context<Self>) {
        // The session names its input, so it follows the node when the projection re-indexes it.
        let key = match act {
            PoseAct::Open(_) => key,
            _ => SESSION.with(|s| s.borrow().as_ref().and_then(|s| self.key_of(&s.target))).unwrap_or(key),
        };
        let size = SESSION.with(|s| s.borrow().as_ref().and_then(|s| s.image_size)).unwrap_or(DEFAULT_SIZE);
        // An empty value edits the detected pose: the first edit commits it as the starting pose.
        let detected = SESSION.with(|s| s.borrow().as_ref().and_then(|s| s.detected.clone()));
        let current = || {
            self.pose_text(key).map(|t| match &detected {
                Some(d) if t.trim().is_empty() => Pose::parse(d, size),
                _ => Pose::parse(&t, size),
            })
        };
        match act {
            PoseAct::Open(at) => {
                let same = SESSION.with(|s| s.borrow().as_ref().is_some_and(|s| s.key == key));
                if same {
                    SESSION.with(|s| *s.borrow_mut() = None);
                } else if let Some(target) = self.target_of(key) {
                    let (image, image_size) = self.pose_image(key);
                    let detected = self.pose_detected(key);
                    self.log(format_args!("pose editor {}.{}{}", target.node, target.port, if detected.is_some() { " (detected pose)" } else { "" }));
                    let at = point(at.x, at.y + px(12.0));
                    SESSION.with(|s| *s.borrow_mut() = Some(Session { key, target, image, image_size, selected: None, drag: None, at, frame: None, detected }));
                }
            }
            PoseAct::Close => SESSION.with(|s| *s.borrow_mut() = None),
            PoseAct::Press { at, whole } => {
                let Some(pose) = current() else { return };
                with_session(|s| {
                    let Some(frame) = s.frame else { return };
                    let p = canvas_point(frame, &pose, at);
                    let reach = REACH * pose.width / f32::from(frame.size.width).max(1.0);
                    match pose.nearest(p, reach) {
                        Some((person, part, index)) => {
                            s.selected = Some(person);
                            let grab = if whole { Grab::Person(person) } else { Grab::Point(person, part, index) };
                            s.drag = Some(Drag { grab, from: p, start: pose.to_text(), working: pose });
                        }
                        None => s.selected = None,
                    }
                });
            }
            PoseAct::Drag(at) => {
                with_session(|s| {
                    let (Some(frame), Some(d)) = (s.frame, s.drag.as_mut()) else { return };
                    let p = canvas_point(frame, &d.working, at);
                    match d.grab {
                        Grab::Point(person, part, index) => d.working.move_point(person, part, index, p),
                        Grab::Person(person) => {
                            if let Some(who) = d.working.people.get_mut(person) {
                                who.translate([p[0] - d.from[0], p[1] - d.from[1]]);
                            }
                        }
                    }
                    d.from = p;
                });
            }
            PoseAct::Release => {
                let Some(drag) = with_session(|s| s.drag.take()).flatten() else { return };
                if drag.working.to_text() != drag.start {
                    self.pose_commit(key, &drag.working, cx);
                }
            }
            PoseAct::AddPerson => {
                let Some(mut pose) = current() else { return };
                let i = pose.add_person();
                with_session(|s| s.selected = Some(i));
                self.pose_commit(key, &pose, cx);
            }
            PoseAct::RemovePerson => {
                let (Some(mut pose), Some(Some(i))) = (current(), with_session(|s| s.selected.take())) else { return };
                if i < pose.people.len() {
                    pose.people.remove(i);
                    self.pose_commit(key, &pose, cx);
                }
            }
            PoseAct::Mirror => {
                let Some(mut pose) = current() else { return };
                pose.mirror(with_session(|s| s.selected).flatten());
                self.pose_commit(key, &pose, cx);
            }
            PoseAct::MatchImage => {
                let (Some(mut pose), Some(Some((w, h)))) = (current(), with_session(|s| s.image_size)) else { return };
                pose.resize(w, h);
                self.pose_commit(key, &pose, cx);
            }
            PoseAct::LoadFile => {
                let Some(target) = self.target_of(key) else { return };
                let options = PathPromptOptions { files: true, directories: false, multiple: false, prompt: Some("Load".into()) };
                let picked = cx.prompt_for_paths(options);
                cx.spawn(async move |this, cx| {
                    let Ok(Ok(Some(paths))) = picked.await else { return };
                    let Some(path) = paths.into_iter().next() else { return };
                    let read = std::fs::read_to_string(&path);
                    this.update(cx, |view, cx| {
                        let Some(key) = view.key_of(&target) else { return };
                        match read {
                            Ok(text) if serde_json::from_str::<serde_json::Value>(&text).is_ok() => {
                                let pose = Pose::parse(&text, size);
                                with_session(|s| s.selected = None);
                                view.pose_commit(key, &pose, cx);
                            }
                            Ok(_) => view.notice(format!("{} is not OpenPose JSON", path.display())),
                            Err(e) => view.notice(format!("Cannot read {}: {e}", path.display())),
                        }
                        cx.notify();
                    })
                    .ok();
                })
                .detach();
            }
        }
        cx.notify();
    }
}
