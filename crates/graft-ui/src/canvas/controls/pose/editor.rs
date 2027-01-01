//! The floating pose editor: a header, the editing frame (the image, the skeletons in the OpenPose
//! colours, the selected person ringed) and the buttons. Sizes are window pixels: the panel does not
//! follow the canvas zoom.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Space, TypeRole};
use std::rc::Rc;

use super::data::{self, Pose, visible};
use super::{PoseAct, View, set_frame};
use crate::canvas::controls::{Key, RowAct};
use crate::theme::{self, StyledExt, px_radius, px_space};

type Act = Rc<dyn Fn(RowAct, &mut Window, &mut App)>;

/// The largest side of the editing frame.
const FRAME: f32 = 480.0;

fn button(name: &'static str, key: Key, label: impl Into<SharedString>, enabled: bool, act: &Act, what: PoseAct) -> Stateful<Div> {
    let ink = if enabled { ColorRole::Foreground } else { ColorRole::Faint };
    let b = div()
        .id(ElementId::NamedInteger(name.into(), u64::from(key.0) << 16 | u64::from(key.1)))
        .h(theme::px_size(tk::Size::Control))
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
        .on_click(move |_, window, cx| act(RowAct::Pose(key, what.clone()), window, cx))
}

fn rgb(c: [u8; 3], alpha: f32) -> Hsla {
    Hsla::from(Rgba { r: f32::from(c[0]) / 255.0, g: f32::from(c[1]) / 255.0, b: f32::from(c[2]) / 255.0, a: alpha })
}

fn dot(window: &mut Window, at: Point<Pixels>, r: f32, color: Hsla) {
    window.paint_quad(fill(Bounds::centered_at(at, size(px(2.0 * r), px(2.0 * r))), color).corner_radii(px(r)));
}

fn line(window: &mut Window, a: Point<Pixels>, b: Point<Pixels>, width: f32, color: Hsla) {
    let mut path = PathBuilder::stroke(px(width));
    path.move_to(a);
    path.line_to(b);
    if let Ok(path) = path.build() {
        window.paint_path(path, color);
    }
}

/// The skeletons over the frame: body limbs and joints, hand bones, face points; the selected
/// person's joints get a white ring.
fn paint_pose(window: &mut Window, bounds: Bounds<Pixels>, pose: &Pose, selected: Option<usize>) {
    let s = f32::from(bounds.size.width) / pose.width.max(1.0);
    let at = |p: &data::Point3| point(bounds.origin.x + px(p[0] * s), bounds.origin.y + px(p[1] * s));
    for (pi, person) in pose.people.iter().enumerate() {
        let body = &person.body;
        for (li, (a, b)) in data::LIMBS.iter().enumerate() {
            if let (Some(pa), Some(pb)) = (body.get(*a), body.get(*b))
                && visible(pa) && visible(pb) {
                    line(window, at(pa), at(pb), 4.0, rgb(data::COLORS[li], 0.7));
                }
        }
        for hand in [&person.left_hand, &person.right_hand] {
            for (bi, (a, b)) in data::HAND_BONES.iter().enumerate() {
                if let (Some(pa), Some(pb)) = (hand.get(*a), hand.get(*b))
                    && visible(pa) && visible(pb) {
                        line(window, at(pa), at(pb), 1.5, hsla(bi as f32 / data::HAND_BONES.len() as f32, 1.0, 0.5, 1.0));
                    }
            }
            for p in hand.iter().filter(|p| visible(p)) {
                dot(window, at(p), 2.0, rgb([0, 0, 255], 1.0));
            }
        }
        for p in person.face.iter().filter(|p| visible(p)) {
            dot(window, at(p), 1.5, rgb([255, 255, 255], 1.0));
        }
        let ring = selected == Some(pi);
        for (j, p) in body.iter().enumerate().filter(|(_, p)| visible(p)) {
            if ring {
                dot(window, at(p), 6.5, rgb([255, 255, 255], 1.0));
            }
            dot(window, at(p), 4.5, rgb(data::COLORS[j % data::COLORS.len()], 1.0));
        }
    }
}

/// The editing frame: the image (black without one) and the skeletons. A press picks a joint; while
/// a drag is on, moves and the release anywhere in the window go to the editor.
fn frame(view: &View, act: &Act) -> AnyElement {
    let (w, h) = (view.pose.width.max(1.0), view.pose.height.max(1.0));
    let k = (FRAME / w).min(FRAME / h);
    let (fw, fh) = (w * k, h * k);
    let key = view.key;
    let (pose, selected, dragging) = (view.pose.clone(), view.selected, view.dragging);
    let (on_move, on_up, on_down) = (act.clone(), act.clone(), act.clone());
    let overlay = canvas(
        move |bounds, _, _| {
            set_frame(bounds);
            bounds
        },
        move |_, bounds, window, _| {
            paint_pose(window, bounds, &pose, selected);
            if dragging {
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble {
                        // A release the editor missed (before the drag's first frame) ends the drag.
                        let what = if e.pressed_button == Some(MouseButton::Left) { PoseAct::Drag(e.position) } else { PoseAct::Release };
                        on_move(RowAct::Pose(key, what), window, cx);
                        cx.stop_propagation();
                    }
                });
                window.on_mouse_event(move |e: &MouseUpEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble && e.button == MouseButton::Left {
                        on_up(RowAct::Pose(key, PoseAct::Release), window, cx);
                        cx.stop_propagation();
                    }
                });
            }
        },
    )
    .absolute()
    .size_full();
    div()
        .id(ElementId::NamedInteger("pose-frame".into(), u64::from(key.0) << 16 | u64::from(key.1)))
        .relative()
        .w(px(fw))
        .h(px(fh))
        .flex_none()
        .bg(theme::color(ColorRole::CanvasBlack))
        .overflow_hidden()
        .cursor_crosshair()
        .when_some(view.image.clone(), |d, path| d.child(img(path).absolute().size_full().object_fit(ObjectFit::Fill).opacity(0.6)))
        .child(overlay)
        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
            on_down(RowAct::Pose(key, PoseAct::Press { at: e.position, whole: e.modifiers.shift }), window, cx);
            cx.stop_propagation();
        })
        .into_any_element()
}

/// The floating panel, placed at \`view.at\` and kept on the window.
pub(super) fn panel(view: View, act: Act) -> AnyElement {
    let key = view.key;
    let n = view.pose.people.len();
    let summary = format!("{} {} · {}×{}", n, if n == 1 { "person" } else { "people" }, view.pose.width.round(), view.pose.height.round());
    let selected = view.selected.filter(|i| *i < n);
    let differs = view.image_size.is_some_and(|(w, h)| (w - view.pose.width).abs() >= 1.0 || (h - view.pose.height).abs() >= 1.0);
    let header = div()
        .flex()
        .items_center()
        .gap(px_space(Space::S))
        .child(div().type_role(TypeRole::Title).text_color(theme::color(ColorRole::Foreground)).child("Pose"))
        .child(div().flex_1().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(summary))
        .child(button("pose-close", key, "Done", true, &act, PoseAct::Close));
    let tools = div()
        .flex()
        .flex_wrap()
        .gap(px_space(Space::Xs))
        .child(button("pose-add", key, "Add person", true, &act, PoseAct::AddPerson))
        .child(button("pose-remove", key, "Remove person", selected.is_some(), &act, PoseAct::RemovePerson))
        .child(button("pose-mirror", key, if selected.is_some() { "Mirror person" } else { "Mirror all" }, n > 0, &act, PoseAct::Mirror))
        .child(button("pose-match", key, "Match image size", differs, &act, PoseAct::MatchImage))
        .child(button("pose-load", key, "Load JSON…", true, &act, PoseAct::LoadFile));
    let hint = if n == 0 {
        "Add a person, or load OpenPose JSON."
    } else {
        "Drag a joint to move it; Shift-drag moves the whole person. Click a joint to select its person."
    };
    let body = div()
        .id(ElementId::NamedInteger("pose-panel".into(), u64::from(key.0) << 16 | u64::from(key.1)))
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
        .child(crate::tip::popover("pose-mark"))
        .child(header)
        .child(frame(&view, &act))
        .child(tools)
        .child(div().max_w(px(FRAME)).type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Faint)).child(hint))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .on_scroll(|_, _, cx| cx.stop_propagation());
    anchored().position(view.at).snap_to_window_with_margin(px_space(Space::S)).child(body).into_any_element()
}
