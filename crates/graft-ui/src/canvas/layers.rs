//! The canvas in layers, so a moving part never redraws what stands still. `CanvasView` itself only stacks them:
//! the grid, frames and wires (`Back`), what moves under the cards (`motion`), the cards (`Cards`), what moves on
//! them, the notes with the minimap card over them (`Over`), and what lies over the canvas (`Chrome`: the Run widget,
//! cards, menus). The minimap card has a layer below the menus, so a step it shows draws no more than the notes again.
//! The four still layers are
//! views of their own that GPUI keeps from frame to frame; each is drawn again when the canvas changes. The
//! moving parts are drawn every frame while something moves, and nothing else is.

use gpui_kit::*;
use std::collections::HashSet;
use std::rc::Rc;

use super::activity::Activity;
use super::decor::Decor;
use super::element::{BackElement, CanvasElement};
use super::model::Socket;
use super::view::CanvasView;
use super::viewport::{Lod, Viewport};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Back,
    Cards,
    Over,
    Chrome,
}

/// One still layer of the canvas.
pub struct Layer {
    canvas: WeakEntity<CanvasView>,
    part: Part,
    _follow: Subscription,
}

impl Layer {
    fn new(part: Part, canvas: &Entity<CanvasView>, cx: &mut App) -> Entity<Self> {
        cx.new(|cx| Self { canvas: canvas.downgrade(), part, _follow: cx.observe(canvas, |_, _, cx| cx.notify()) })
    }

    pub fn stack(canvas: &Entity<CanvasView>, cx: &mut App) -> [Entity<Self>; 4] {
        [Part::Back, Part::Cards, Part::Over, Part::Chrome].map(|part| Self::new(part, canvas, cx))
    }
}

impl Render for Layer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let part = self.part;
        self.canvas.update(cx, |canvas, cx| canvas.render_part(part, window, cx)).unwrap_or_else(|_| Empty.into_any_element())
    }
}

/// What every layer of a frame reads.
#[derive(Clone, Default)]
pub struct Scene {
    pub decor: Rc<Decor>,
    pub activity: Rc<Activity>,
    /// The outputs that feed a running node.
    pub lit: Rc<HashSet<Socket>>,
    /// The engine paths the nodes on screen run under.
    pub prefixes: Rc<Vec<String>>,
}

/// What a layer drawn alone (a field in a card changed) can change for the others.
pub type Stamp = (Viewport, u64, u64, u64, u64, bool);

impl CanvasView {
    /// How often each still layer was drawn.
    #[cfg(test)]
    pub(crate) fn drawn_layers(&self) -> [usize; 4] {
        self.drawn
    }

    /// Brings everything the layers draw up to date, once per frame: the first layer that is drawn does it.
    fn begin_frame(&mut self, part: Part, window: &mut Window, cx: &mut Context<Self>) {
        if std::mem::replace(&mut self.frame_begun, true) {
            return;
        }
        if self.seen != (self.editor.revision(), self.editor.scope().clone()) {
            self.refresh(cx);
        }
        self.follow_number(window, cx);
        self.sync_widgets(window, cx);
        self.poll_file_issues(cx);
        self.sync_media(cx);
        self.sync_previews();
        self.track_dwell(cx);
        self.update_palette(cx);
        self.arm_notice_timer(cx);
        let bounds = self.shared.bounds.get();
        if let Some(b) = bounds {
            self.follow_resize(point(0.0, 0.0), b);
        }
        #[cfg(feature = "dev")]
        self.harness_frame(bounds);
        self.leave_gone_menus(window, cx);
        // The option list follows no pan or zoom: any view change closes it.
        if self.menu.as_ref().is_some_and(|m| m.viewport != self.viewport) {
            self.close_menu(window, cx);
        }
        let activity = self.activity();
        self.sync_living(&activity);
        let lit = self.living.sources(&self.shared.graph.borrow());
        self.scene = Scene { decor: Rc::new(self.decor(bounds)), activity, lit: Rc::new(lit), prefixes: Rc::new(self.run_prefixes()) };
        let stamp = self.stamp_now();
        if self.stamp.replace(stamp) != Some(stamp) && part != Part::Back {
            // The layers under this one are drawn as they were: all of them take part in the next frame.
            let canvas = cx.entity_id();
            window.on_next_frame(move |_, cx| cx.notify(canvas));
        }
        if self.map_changed() {
            let card = self.map_card.entity_id();
            window.on_next_frame(move |_, cx| cx.notify(card));
        }
    }

    pub(super) fn stamp_now(&self) -> Stamp {
        (self.viewport, self.shared.generation.get(), self.editor.revision(), self.runs.generation(), self.notice_seq, self.menu.is_some())
    }

    fn render_part(&mut self, part: Part, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.begin_frame(part, window, cx);
        #[cfg(test)]
        {
            self.drawn[part as usize] += 1;
        }
        match part {
            Part::Back => self.render_back(cx).into_any_element(),
            Part::Cards => self.render_cards(window, cx).into_any_element(),
            Part::Over => self.render_over(cx).into_any_element(),
            Part::Chrome => self.render_chrome(window, cx).into_any_element(),
        }
    }

    fn render_back(&mut self, cx: &mut Context<Self>) -> BackElement {
        self.lifted = Rc::new(if Lod::for_zoom(self.viewport.zoom) == Lod::Silhouette { Vec::new() } else { self.living.flowing() });
        BackElement {
            view: cx.entity(),
            shared: self.shared.clone(),
            viewport: self.viewport,
            hovered_wire: self.hover.wire,
            hovered_node: self.hover.node,
            decor: self.scene.decor.clone(),
            wire_style: self.settings.wire_style,
            grid: self.settings.show_grid,
            lifted: self.lifted.clone(),
            renaming: self.renaming().1,
        }
    }

    fn render_cards(&mut self, window: &mut Window, cx: &mut Context<Self>) -> CanvasElement {
        let (cards, media_cards) = self.shared.bounds.get().map(|b| self.build_cards(b, window, cx)).unwrap_or_default();
        #[cfg(feature = "dev")]
        {
            self.shared.stats.borrow_mut().counts.cards = cards.len();
        }
        let agent = self.agent_marks(cx.reduce_motion());
        let running = self.scene.activity.running();
        self.glowing = Rc::new(running.chain(agent.keys().copied()).collect());
        CanvasElement {
            view: cx.entity(),
            shared: self.shared.clone(),
            viewport: self.viewport,
            cards,
            media_cards,
            hovered_wire: self.hover.wire,
            hovered_node: self.hover.node,
            hovered_socket: self.hover.socket,
            hovered_row: self.hover.row,
            scene: self.scene.clone(),
            wire_style: self.settings.wire_style,
            agent,
            glowing: self.glowing.clone(),
            cursor: self.resize_cursor(),
            renaming: self.renaming().0,
        }
    }

    fn render_over(&mut self, cx: &mut Context<Self>) -> Div {
        let idle = self.palette.is_none() && self.context.is_none();
        let card = self.map_card_slot().filter(|_| !self.map_peeks());
        let height = self.canvas_bounds().map_or(Pixels::MAX, |b| b.size.height);
        let empty = (self.is_empty() && idle).then(|| super::empty_state(height));
        div().size_full().relative().children(self.notes_elements(cx)).children(empty).children(card)
    }

    fn render_chrome(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        div()
            .size_full()
            .relative()
            .children(self.edge_indicator_element(cx))
            .children(self.run_widget_slot())
            // Asked for where it has no room: over the Run widget, until a click elsewhere.
            .children(self.map_card_slot().filter(|_| self.map_peeks()))
            .children(self.tabs_element(cx))
            .children(self.history_element(cx))
            .children(self.recovered_element(cx))
            .children(self.notice_element())
            .children(self.hover_card_element(cx).filter(|_| !crate::dialog::is_open(window, cx)))
            .children(self.menu_element())
            .children(self.large_prompt_element(window, cx))
            .children(self.palette_element(cx))
            .children(self.context_element(cx))
            .children(self.rename_element(cx))
            .children(self.control_element(cx))
    }
}
