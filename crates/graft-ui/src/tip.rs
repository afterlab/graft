//! Tooltips, and what lies over the window. Every tooltip of the app is built here (`tests::no_tooltip_is_built_past_tip`),
//! and every dialog, menu and popover puts a [`modal`] or [`popover`] mark on its box. A tooltip that was up when one
//! opened is gone, and none opens for what lies behind: behind a dialog or a menu that is everything else, beside a
//! popover only what it covers.

use gpui_kit::component::tooltip::Tooltip as Kit;
use gpui_kit::*;
use std::cell::Cell;
use std::rc::Rc;

/// The mark on the box of one surface; it goes when the surface is not drawn any more.
struct Spot {
    window: WindowId,
    /// The order in which they opened.
    seq: u64,
    modal: bool,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    /// The pointer moved over it: what it hovers now is on it, not under it.
    moved: Rc<Cell<bool>>,
}

#[derive(Default)]
struct Spots {
    next: u64,
    all: Vec<WeakEntity<Spot>>,
}

impl Global for Spots {}

/// For a dialog, a menu or a list that closes on a click beside it: nothing else is to be reached.
pub fn modal(key: impl Into<ElementId>) -> Mark {
    Mark {
        key: key.into(),
        modal: true,
    }
}

/// For a panel that lies over part of the window while the rest stays in use.
pub fn popover(key: impl Into<ElementId>) -> Mark {
    Mark {
        key: key.into(),
        modal: false,
    }
}

/// A child of the surface's box, which it fills.
#[derive(IntoElement)]
pub struct Mark {
    key: ElementId,
    modal: bool,
}

impl RenderOnce for Mark {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let modal = self.modal;
        let spot = window.use_keyed_state(self.key, cx, |window, cx| {
            let entity = cx.entity().downgrade();
            let spots = cx.default_global::<Spots>();
            spots.all.retain(|s| s.upgrade().is_some());
            spots.all.push(entity);
            spots.next += 1;
            Spot {
                window: window.window_handle().window_id(),
                seq: spots.next,
                modal,
                bounds: Rc::default(),
                moved: Rc::default(),
            }
        });
        let spot = spot.read(cx);
        let (bounds, moved) = (spot.bounds.clone(), spot.moved.clone());
        let drawn = bounds.clone();
        canvas(
            move |b, _, _| drawn.set(b),
            move |_, _, window, _| {
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, _| {
                    if phase == DispatchPhase::Capture && bounds.get().contains(&e.position) {
                        moved.set(true);
                    }
                });
            },
        )
        .absolute()
        .inset_0()
    }
}

fn spots<'a>(window: &Window, cx: &'a App) -> impl Iterator<Item = Entity<Spot>> + use<'a> {
    let id = window.window_handle().window_id();
    cx.try_global::<Spots>()
        .into_iter()
        .flat_map(|s| s.all.iter().filter_map(WeakEntity::upgrade))
        .filter(move |s| s.read(cx).window == id)
}

/// Whether a tooltip built when `born` surfaces had opened may not be seen.
fn hidden(born: u64, window: &Window, cx: &App) -> bool {
    let at = window.mouse_position();
    let (mut modal, mut under) = (0, None);
    for spot in spots(window, cx) {
        let spot = spot.read(cx);
        if spot.seq > born {
            return true;
        }
        if spot.modal {
            modal = modal.max(spot.seq);
        }
        if spot.bounds.get().contains(&at) && under.is_none_or(|(seq, _)| seq < spot.seq) {
            under = Some((spot.seq, spot.moved.get()));
        }
    }
    match under {
        Some((seq, moved)) => seq < modal || !moved,
        None => modal > 0,
    }
}

struct Tip {
    shown: AnyView,
    born: u64,
}

impl Render for Tip {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        match hidden(self.born, window, cx) {
            true => Empty.into_any_element(),
            false => self.shown.clone().into_any_element(),
        }
    }
}

/// The kit's tooltip, under the rule above.
pub struct Tooltip(Kit);

impl Tooltip {
    pub fn new(text: impl Into<SharedString>) -> Self {
        Self(Kit::new(text.into()))
    }

    pub fn element<E: IntoElement>(builder: impl Fn(&mut Window, &mut App) -> E + 'static) -> Self {
        Self(Kit::element(builder))
    }

    pub fn build(self, window: &mut Window, cx: &mut App) -> AnyView {
        let shown = self.0.build(window, cx);
        let born = cx.try_global::<Spots>().map_or(0, |s| s.next);
        cx.new(|_| Tip { shown, born }).into()
    }
}

#[cfg(test)]
mod tests;
