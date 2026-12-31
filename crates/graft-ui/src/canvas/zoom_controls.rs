//! What the canvas does for the minimap card (`map_card`): zoom steps, whether the map shows or is folded to its bar,
//! where the card stands, what the map shows (`minimap`), and when the card has to be drawn again.

use gpui_kit::*;
use graft_tokens::{self as tk, canvas::minimap as mm, canvas::run_pill, zoom};
use std::rc::Rc;

use super::minimap::{Look, Made, Plan};
use super::run_dock::RunDock;
use super::settings::CanvasSettings;
use super::view::CanvasView;
use super::viewport::Viewport;
use super::widgets;
use crate::theme::{px_space, scaled};

/// Everything the card shows: it is drawn again when a part of it changed.
#[derive(Clone, PartialEq)]
pub struct MapStamp {
    view: Viewport,
    canvas: Option<Bounds<Pixels>>,
    generation: u64,
    revision: u64,
    looks: Rc<Vec<Look>>,
    selected: Rc<Vec<u32>>,
    settings: CanvasSettings,
    peek: bool,
}

/// What the minimap card keeps in the canvas.
#[derive(Default)]
pub struct MapState {
    /// The folded map was asked for: the whole card shows until a click elsewhere.
    pub peek: bool,
    plan: Option<Rc<Plan>>,
    /// The looks for the run-log and graph they were read from.
    looks: Option<(Rc<super::activity::Activity>, u64, Rc<Vec<Look>>)>,
    told: Option<MapStamp>,
}

impl CanvasView {
    /// One zoom step in or out about the canvas centre (two wheel steps).
    pub(super) fn zoom_step(&mut self, zoom_in: bool, cx: &mut Context<Self>) {
        let Some(bounds) = self.shared.bounds.get() else { return };
        self.zoom_eased(bounds.center(), if zoom_in { zoom::NOTCH } else { 1.0 / zoom::NOTCH }, cx);
    }

    pub(super) fn zoom_reset(&mut self, cx: &mut Context<Self>) {
        let z = self.viewport.zoom;
        self.zoom_by(1.0 / z, cx);
    }

    /// The size of the map (design px) as it was chosen, or as much of it as this canvas has room for.
    pub(super) fn map_size(&self, canvas: Bounds<Pixels>) -> [f32; 2] {
        let one = f32::from(scaled(1.0));
        let [w, h] = self.settings.minimap_size;
        let wide = (f32::from(canvas.size.width) / one * mm::SHARE).max(mm::MIN[0]);
        let high = (f32::from(canvas.size.height) / one / mm::FOLD_HEIGHT - widgets::bar_height()).max(mm::MIN[1]);
        [w.min(wide), h.min(high)]
    }

    fn group_with(&self, canvas: Bounds<Pixels>, map: Option<[f32; 2]>) -> Option<widgets::Group> {
        widgets::group(canvas, self.settings.minimap_place, map, self.settings.controls_shown)
    }

    /// The card where it stands while nothing was asked for: the map too when it is on, the workflow has something to
    /// show, and there is room for it beside the Run widget; else the bar alone.
    pub(super) fn group_geometry(&self, canvas: Bounds<Pixels>) -> Option<widgets::Group> {
        let bar = || {
            let bar = self.group_with(canvas, None)?;
            Some(if self.bar_is_short(canvas) { bar.one_button(self.settings.minimap_place) } else { bar })
        };
        if !self.settings.minimap || self.is_empty() {
            return bar();
        }
        self.whole_card(canvas).or_else(bar)
    }

    /// A low canvas where the whole bar and the Run widget would stand one above the other, over the workflow: the button
    /// of the map stays, and opens the whole card.
    fn bar_is_short(&self, canvas: Bounds<Pixels>) -> bool {
        let (run, corner) = (self.run_dock(), self.settings.minimap_place);
        let both = super::run_dock::pill_size(false, canvas.size.width).width + scaled(mm::SIZE[0] + 2.0 * run_pill::INSET) + px_space(tk::Space::S);
        self.settings.run_widget_shown
            && !self.is_empty()
            && !run.vertical()
            && run.anchor().1 == corner.anchor().1
            && canvas.size.height < scaled(mm::LOW)
            && both > canvas.size.width
    }

    /// The card with its map; none when this canvas has no room for it.
    fn whole_card(&self, canvas: Bounds<Pixels>) -> Option<widgets::Group> {
        let one = scaled(1.0);
        if canvas.size.width < one * mm::MIN_CANVAS || canvas.size.height < one * ((mm::MIN[1] + widgets::bar_height()) * mm::FOLD_HEIGHT) {
            return None;
        }
        let whole = self.group_with(canvas, Some(self.map_size(canvas)))?;
        self.run_clears(canvas, whole.bounds).then_some(whole)
    }

    /// This canvas has no room for the map beside what else is on it.
    pub(super) fn map_folded(&self) -> bool {
        self.canvas_bounds().is_some_and(|c| self.whole_card(c).is_none())
    }

    /// The card as it is drawn: whole also when the folded map was asked for.
    pub(super) fn map_card_geometry(&self) -> Option<widgets::Group> {
        let canvas = self.canvas_bounds()?;
        if !self.map_peeks() {
            return self.group_geometry(canvas);
        }
        let [w, h] = self.settings.minimap_size;
        let room = f32::from(canvas.size.height - px_space(tk::Space::M) * 2.0) / f32::from(scaled(1.0));
        self.group_with(canvas, Some([w, h.min(room - widgets::bar_height())]))
    }

    pub(super) fn map_peeks(&self) -> bool {
        self.map.peek && !self.is_empty() && self.map_folded()
    }

    /// Whether the map is on screen, as the button and the menus say it.
    pub(super) fn map_shown(&self) -> bool {
        match self.canvas_bounds() {
            Some(_) if !self.is_empty() && self.map_folded() => self.map.peek,
            _ => self.settings.minimap,
        }
    }

    /// Shows or hides the minimap. Where it is folded for want of room it opens over the canvas until a click elsewhere.
    pub(super) fn toggle_minimap(&mut self, cx: &mut Context<Self>) {
        if self.map_folded() && !self.is_empty() {
            self.map.peek = !self.map.peek;
            cx.notify();
            return;
        }
        let on = !self.settings.minimap;
        self.log(format_args!("minimap {}", if on { "shown" } else { "hidden" }));
        self.set_minimap_enabled(on, cx);
    }

    /// A click elsewhere, or Escape: a map that was asked for goes.
    pub(super) fn end_peek(&mut self, cx: &mut Context<Self>) -> bool {
        // The zoom menu belongs to the card.
        let ends = self.context.is_none() && self.map.peek;
        if ends {
            self.map.peek = false;
            cx.notify();
        }
        ends
    }

    /// The card's corner was dragged (design px); kept once it is let go.
    pub(super) fn set_map_size(&mut self, size: [f32; 2], keep: bool, cx: &mut Context<Self>) {
        self.settings.minimap_size = size;
        self.settings.settle();
        if keep {
            self.save_settings();
        }
        cx.notify();
    }

    fn looks(&mut self) -> Rc<Vec<Look>> {
        let (activity, generation) = (self.activity(), self.shared.generation.get());
        if let Some((a, g, looks)) = &self.map.looks
            && Rc::ptr_eq(a, &activity)
            && *g == generation
        {
            return looks.clone();
        }
        let looks = Rc::new(Look::of_all(&self.shared.graph.borrow(), &activity));
        self.map.looks = Some((activity, generation, looks.clone()));
        looks
    }

    /// What the map of this size shows now; none for an empty workflow.
    pub(super) fn map_plan(&mut self, size: gpui_kit::Size<Pixels>) -> Option<Rc<Plan>> {
        let made = Made { generation: self.shared.generation.get(), size, looks: self.looks() };
        if let Some(plan) = self.map.plan.as_ref().filter(|p| p.made == made) {
            return Some(plan.clone());
        }
        let content = self.content_bounds()?;
        let notes = self.notes_of_scope().into_iter().map(|(_, n)| {
            let [x, y, w, h] = n.rect;
            (Bounds::new(point(x, y), gpui_kit::size(w, h)), super::project::label_index(&n.color).unwrap_or(1))
        });
        let plan = Rc::new(Plan::new(&self.shared.graph.borrow(), content, notes.collect(), made));
        self.map.plan = Some(plan.clone());
        Some(plan)
    }

    /// Whether something the card shows is different since it was asked last.
    pub(super) fn map_changed(&mut self) -> bool {
        let mut selected: Vec<u32> = self.sel.nodes.iter().copied().collect();
        selected.sort_unstable();
        let now = MapStamp {
            view: self.viewport,
            canvas: self.canvas_bounds(),
            generation: self.shared.generation.get(),
            revision: self.editor.revision(),
            looks: self.looks(),
            selected: Rc::new(selected),
            settings: self.settings,
            peek: self.map.peek,
        };
        let changed = self.map.told.as_ref() != Some(&now);
        if changed {
            self.map.told = Some(now);
        }
        changed
    }

    /// The card is drawn again when a step or a state it shows is new; nothing else is.
    pub(super) fn tell_map(&mut self, cx: &mut Context<Self>) {
        if self.map_changed() {
            self.map_card.update(cx, |_, cx| cx.notify());
        }
    }

    /// The card in its place.
    pub(super) fn map_card_slot(&self) -> Option<AnyElement> {
        let canvas = self.canvas_bounds()?;
        let r = self.map_card_geometry()?.bounds;
        let at = r.origin - canvas.origin;
        let view = AnyView::from(self.map_card.clone()).cached(StyleRefinement::default().size_full());
        Some(div().absolute().left(at.x).top(at.y).w(r.size.width).h(r.size.height).child(view).into_any_element())
    }

    /// The places the card can be dragged to, and the one it would take at `center` (its bar's).
    pub(super) fn map_places(&self, center: Point<Pixels>) -> Vec<(bool, Bounds<Pixels>)> {
        let Some(canvas) = self.canvas_bounds() else { return Vec::new() };
        let near = self.nearest_group_corner(center, canvas);
        let map = self.map_card_geometry().and_then(|g| g.minimap).map(|_| self.map_size(canvas));
        let place = |c: RunDock| Some((c == near, widgets::group(canvas, c, map, true)?.bounds));
        RunDock::CORNERS.into_iter().filter(|c| self.minimap_place_offered(*c)).filter_map(place).collect()
    }

    /// The offered corner whose bar is nearest to `center`.
    pub(super) fn nearest_group_corner(&self, center: Point<Pixels>, canvas: Bounds<Pixels>) -> RunDock {
        let dist = |c: RunDock| {
            widgets::group(canvas, c, None, true).and_then(|g| g.controls).map_or(f32::MAX, |r| {
                let (dx, dy) = (f32::from(r.center().x - center.x), f32::from(r.center().y - center.y));
                dx * dx + dy * dy
            })
        };
        RunDock::CORNERS
            .into_iter()
            .filter(|c| self.minimap_place_offered(*c))
            .min_by(|a, b| dist(*a).total_cmp(&dist(*b)))
            .unwrap_or(self.minimap_place())
    }
}
