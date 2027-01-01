//! What stands under a prompt that names assets: a chip for each name (small picture, name, what is sent, a sign), the
//! buttons that help where something is wrong, and the way to what the model gets. `names::layout` places every part.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use graft_types::FileKind;

use super::number::Spot;
use super::{Key, NameAct, RowAct, RowActions};
use crate::assets_tab::{thumbs, words};
use crate::canvas::names::{self, Chip, Names, Part, Sign};
use crate::gallery::pictures;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_space};

/// Marks the stops of the keyboard on these parts among those of numbers and cells.
pub(crate) const STOPS: u16 = u16::MAX;

/// The stop of part `n` under the text `key`.
pub(crate) fn stop(key: Key, n: usize) -> Spot {
    Spot { key, cell: Some((STOPS, n as u16)) }
}

/// The parts under the text `key`, in `width` graph units.
pub(crate) fn chips(key: Key, names: &Names, width: f32, actions: &RowActions, window: &mut Window, cx: &mut App) -> AnyElement {
    let (parts, height) = names::layout(names, width);
    let mut drawn = Vec::new();
    for (n, (part, at)) in parts.into_iter().enumerate() {
        let base = div().absolute().left(rem_of(at.origin.x)).top(rem_of(at.origin.y)).w(rem_of(at.size.width)).h(rem_of(at.size.height));
        let (act, label): (NameAct, SharedString) = match part {
            Part::Count => {
                let count = names.count.clone().unwrap_or_default();
                let text = base
                    .id(("name-count", id(key, n)))
                    .role(Role::Paragraph)
                    .aria_label(count.clone())
                    .flex()
                    .items_center()
                    .type_role_rem(TypeRole::UiSmall)
                    .text_color(theme::color(ColorRole::Muted))
                    .child(div().truncate().child(count));
                drawn.push(text.into_any_element());
                continue;
            }
            Part::Chip(i) => (NameAct::Details(i), names.chips[i].spoken().into()),
            Part::Way(i, k) => {
                let label = names.chips[i].ways[k].label();
                (NameAct::Way(i, names.chips[i].ways[k].clone()), format!("{label}, @{}", names.chips[i].name).into())
            }
            Part::Meant => (NameAct::Meant, names.meant.as_ref().map(|m| m.label()).unwrap_or_default()),
            Part::Gets => (NameAct::Gets, names::GETS.into()),
        };
        let stop = actions.numbers.stop(stop(key, n), cx);
        let ringed = stop.is_focused(window);
        let does = actions.act.clone();
        let body = match part {
            Part::Chip(i) => chip(&names.chips[i], actions, window, cx),
            Part::Way(i, k) => press(None, names.chips[i].ways[k].label()),
            Part::Gets => press(Some(Icon::Eye), names::GETS.into()),
            _ => press(None, label.clone()),
        };
        let edge = match part {
            Part::Chip(i) if names.chips[i].sign.wrong() => names.chips[i].sign.ink(),
            _ => tk::canvas::CHIP_BORDER,
        };
        let shown = base
            .id(("name-part", id(key, n)))
            .debug_selector(move || format!("name-{part:?}"))
            .role(Role::Button)
            .aria_label(label)
            .rounded(rem_radius(Radius::Small))
            .border_1()
            .border_color(theme::color(if ringed { ColorRole::Accent } else { edge }))
            .bg(theme::color(ColorRole::SurfaceRaised))
            .hover(|s| s.bg(theme::color(ColorRole::Field)))
            .overflow_hidden()
            .cursor_pointer()
            .child(div().absolute().size_0().track_focus(&stop))
            .child(body)
            // A press must not take the cursor out of the text before the click is done.
            .on_mouse_down(MouseButton::Left, |_, window, cx| {
                window.prevent_default();
                cx.stop_propagation();
            })
            .on_click(move |_, window, cx| does(RowAct::Name(key, act.clone()), window, cx));
        let shown = match part {
            Part::Chip(i) => {
                let told: SharedString = tip(&names.chips[i]).into();
                // The press that opens the details leaves the pointer here: nothing is said above them.
                shown.tooltip(move |window, cx| match crate::dialog::is_open(window, cx) {
                    true => cx.new(|_| Empty).into(),
                    false => crate::popup::tooltip(told.clone(), window, cx),
                })
            }
            _ => shown,
        };
        drawn.push(shown.into_any_element());
    }
    div()
        .id(("names", id(key, 0)))
        .role(Role::Group)
        .aria_label("Assets in this text")
        .relative()
        .flex_none()
        .w_full()
        .mt(rem_space(Space::Xs) * 1.5)
        .h(rem_of(height))
        .children(drawn)
        .into_any_element()
}

fn id(key: Key, n: usize) -> usize {
    (key.0 as usize) << 24 | (key.1 as usize) << 8 | n
}

/// What a name says when the pointer rests on it.
pub(crate) fn tip(chip: &Chip) -> String {
    let kind = words::kind(chip.kind);
    let mut out = format!("@{}: {kind}, version {}\n{}", chip.name, chip.version, chip.line);
    let notes = chip.said.iter().flat_map(|s| &s.notes);
    for note in notes.filter(|n| !n.message.is_empty()) {
        out = format!("{out}\n{}", note.message);
    }
    out
}

fn press(glyph: Option<Icon>, label: SharedString) -> Div {
    div()
        .size_full()
        .flex()
        .items_center()
        .justify_center()
        .gap(rem_space(Space::Xs))
        .type_role_rem(tk::canvas::CHIP_BUTTON_TYPE)
        .text_color(theme::color(ColorRole::Foreground))
        .children(glyph.map(|g| icon_rem(g, Size::IconSmall, ColorRole::Muted)))
        .child(div().truncate().child(label))
}

fn chip(chip: &Chip, actions: &RowActions, window: &mut Window, cx: &mut App) -> Div {
    let sign = chip.sign.icon().map(|g| div().flex_none().child(icon_rem(g, Size::IconSmall, chip.sign.ink())));
    div()
        .size_full()
        .flex()
        .items_center()
        .gap(rem_space(Space::S))
        .pl(rem_space(Space::Xs))
        .pr(rem_space(Space::S))
        .child(face(chip, actions, window, cx))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(div().truncate().type_role_rem(TypeRole::UiSmallStrong).text_color(theme::color(ColorRole::Foreground)).child(format!("@{}", chip.name)))
                .child(div().truncate().type_role_rem(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(chip.line.clone())),
        )
        .children(sign)
}

/// The same picture for a card that is painted from afar.
pub(crate) fn picture(chip: &Chip, window: &mut Window, cx: &mut App) -> Option<std::sync::Arc<RenderImage>> {
    let face = chip.face.as_ref().filter(|_| chip.sign != Sign::Stops)?;
    let Some(thumbs::Small::Picture(path)) = thumbs::of(&chip.id, face, window, cx) else { return None };
    let whole = px(tk::canvas::CHIP_PICTURE * 2.0);
    pictures::part_of(&path, pictures::Part::Upper, size(whole, whole), window, cx)
}

/// The sign in place of a picture.
pub(crate) fn sign_of(chip: &Chip) -> Icon {
    if chip.sign == Sign::Stops { Icon::ErrorCircle } else { words::icon(chip.kind) }
}

/// The small picture of the asset; a sign where there is none.
fn face(chip: &Chip, actions: &RowActions, window: &mut Window, cx: &mut App) -> AnyElement {
    let zoom = actions.zoom.get();
    let side = px(tk::canvas::CHIP_PICTURE * zoom);
    let glyph = sign_of(chip);
    let small = chip.face.as_ref().filter(|_| chip.sign != Sign::Stops).and_then(|f| thumbs::of(&chip.id, f, window, cx));
    let corners = Corners::all(px(tk::radius(Radius::Small) * zoom));
    match &small {
        // One size for every zoom: it is not read again on the way.
        Some(thumbs::Small::Picture(path)) => {
            let whole = px(tk::canvas::CHIP_PICTURE * 2.0);
            let shown = pictures::part_of(path, pictures::Part::Upper, size(whole, whole), window, cx);
            let field = div().size(side).flex_none().rounded(rem_radius(Radius::Small)).bg(theme::color(ColorRole::Field));
            return field.children(shown.map(|p| img(p).size_full().object_fit(ObjectFit::Cover).rounded(rem_radius(Radius::Small)))).into_any_element();
        }
        Some(wave @ thumbs::Small::Wave(_)) => {
            return thumbs::face(Some(wave), FileKind::Sound, size(side, side), corners, false, window, cx).into_any_element();
        }
        _ => {}
    }
    div()
        .size(side)
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(ColorRole::Field))
        .child(icon_rem(glyph, Size::IconSmall, ColorRole::Muted))
        .into_any_element()
}
