//! The root view: title bar, dock area, status bar and the narrow-layout overlay sheets. It owns the
//! panel entities, the saved layouts and the engine bridge; graph state lives in the core session.

use gpui_kit::component::dock::{
    DockArea, DockAreaState, DockEvent, DockPlacement, DockSkin, DockToggleEvent, PanelId, PanelStyle, register_panel,
};
use leaxer_tokens::{self as tk, breakpoints::Breakpoint};
use gpui_kit::*;
use std::rc::Rc;

use crate::actions::{self, ctx};
use crate::arrangement;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::chrome::{self, icon_button};
use crate::icons::{Icon, icon};
use crate::layout_store::{LAYOUT_VERSION, LayoutStore, SavedLayouts};
use crate::panels::{PanelKind, PanelSet};
use crate::theme::{self, StyledExt};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sheet {
    Left,
    Right,
}

pub struct Shell {
    bridge: Entity<EngineBridge>,
    area: Entity<DockArea>,
    panels: PanelSet,
    store: LayoutStore,
    saved: SavedLayouts,
    breakpoint: Breakpoint,
    sheet: Option<Sheet>,
    sheet_tab: PanelKind,
    save_generation: u64,
    focus: FocusHandle,
    _subscriptions: Vec<Subscription>,
}

impl Shell {
    pub fn new(bridge: Entity<EngineBridge>, store: LayoutStore, canvas: CanvasOptions, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let panels = PanelSet::new(&bridge, canvas, cx);
        for kind in PanelKind::ALL {
            let set = panels.clone();
            register_panel(cx, kind.name(), move |_, _, _| set.handle(kind));
        }
        let (area, skin): (Entity<DockArea>, Rc<DockSkin>) =
            DockSkin::dock_area("leaxer", Some(LAYOUT_VERSION), window, cx);
        skin.set_panel_style(PanelStyle::TabBar, cx);

        let subscriptions = vec![
            cx.subscribe(&area, |this, _, _: &DockEvent, cx| this.schedule_save(cx)),
            cx.subscribe(&area, |this, _, _: &DockToggleEvent, cx| this.schedule_save(cx)),
            cx.observe(&area, |_, _, cx| cx.notify()),
            cx.observe(&bridge, |_, _, cx| cx.notify()),
        ];
        let mut shell = Self {
            bridge,
            area,
            panels,
            saved: store.load(),
            store,
            breakpoint: tk::breakpoints::classify(theme::logical_width(window)),
            sheet: None,
            sheet_tab: PanelKind::Inspector,
            save_generation: 0,
            focus: cx.focus_handle(),
            _subscriptions: subscriptions,
        };
        shell.install(shell.breakpoint, window, cx);
        window.focus(&shell.focus, cx);
        shell
    }

    /// Put the saved layout for `bp` in place, or the default arrangement when there is none.
    fn install(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        let restored = self.saved.get(bp).cloned().is_some_and(|state| self.load_state(state, window, cx));
        if !restored {
            self.install_default(bp, window, cx);
        }
    }

    fn load_state(&mut self, state: DockAreaState, window: &mut Window, cx: &mut Context<Self>) -> bool {
        self.area.update(cx, |area, cx| area.load(state, window, cx).is_ok())
    }

    fn install_default(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        let panels = self.panels.clone();
        self.area.update(cx, |area, cx| arrangement::install_default(area, bp, &panels, window, cx));
    }

    fn set_breakpoint(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        if bp == self.breakpoint {
            return;
        }
        self.write_layout(cx);
        self.breakpoint = bp;
        self.sheet = None;
        self.install(bp, window, cx);
        cx.notify();
    }

    /// Record the live layout for the current breakpoint (the narrow layout has none to record).
    fn write_layout(&mut self, cx: &mut Context<Self>) {
        if self.breakpoint == Breakpoint::Narrow {
            return;
        }
        let state = self.area.read(cx).dump(cx);
        self.saved.set(self.breakpoint, state);
        if let Err(e) = self.store.save(&self.saved) {
            tracing::warn!("could not save the layout to {}: {e}", self.store.path().display());
        }
    }

    /// Debounced save: only the last of a burst of layout events writes.
    fn schedule_save(&mut self, cx: &mut Context<Self>) {
        self.save_generation += 1;
        let generation = self.save_generation;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(tk::timing::LAYOUT_SAVE_DEBOUNCE).await;
            this.update(cx, |this, cx| {
                if this.save_generation == generation {
                    this.write_layout(cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn dock_open(&self, placement: DockPlacement, cx: &App) -> bool {
        self.area.read(cx).is_dock_open(placement)
    }

    fn toggle(&mut self, placement: DockPlacement, window: &mut Window, cx: &mut Context<Self>) {
        let sheet = match (self.breakpoint, placement) {
            (Breakpoint::Narrow, DockPlacement::Left) => Some(Sheet::Left),
            (Breakpoint::Narrow, DockPlacement::Right) => Some(Sheet::Right),
            _ => None,
        };
        match sheet {
            Some(side) => self.sheet = if self.sheet == Some(side) { None } else { Some(side) },
            None => self.area.update(cx, |area, cx| area.toggle_dock(placement, window, cx)),
        }
        cx.notify();
    }

    /// Bring a panel into view: select its tab, open its dock (or sheet in the narrow layout).
    fn show_panel(&mut self, kind: PanelKind, window: &mut Window, cx: &mut Context<Self>) {
        let narrow = self.breakpoint == Breakpoint::Narrow;
        match (narrow, kind.home()) {
            (true, Some(DockPlacement::Left)) => self.sheet = Some(Sheet::Left),
            (true, Some(DockPlacement::Right)) => {
                self.sheet = Some(Sheet::Right);
                self.sheet_tab = kind;
            }
            (_, home) => {
                let id = PanelId::from(self.panels.entity_id(kind));
                self.area.update(cx, |area, cx| {
                    if let Some(placement) = home.filter(|p| !area.is_dock_open(*p)) {
                        area.toggle_dock(placement, window, cx);
                    }
                    area.select_panel(id, window, cx);
                });
            }
        }
        cx.notify();
    }

    fn reset_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.store.reset();
        self.saved = SavedLayouts::default();
        self.sheet = None;
        self.install_default(self.breakpoint, window, cx);
        cx.notify();
    }

    fn quit(&mut self, cx: &mut Context<Self>) {
        self.write_layout(cx);
        cx.quit();
    }
}

impl Render for Shell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bp = tk::breakpoints::classify(theme::logical_width(window));
        if bp != self.breakpoint {
            cx.defer_in(window, move |this, window, cx| this.set_breakpoint(bp, window, cx));
        }
        let narrow = self.breakpoint == Breakpoint::Narrow;
        let content = div()
            .flex_1()
            .min_h_0()
            .w_full()
            .relative()
            .child(self.area.clone())
            .children(self.sheet.map(|side| self.render_sheet(side, cx)));

        div()
            .id("shell")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                this.show_panel(PanelKind::Outputs, window, cx);
                this.panels.drop_files(paths.paths(), cx);
            }))
            .on_action(cx.listener(|this, _: &actions::Quit, _, cx| this.quit(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleLeftDock, w, cx| this.toggle(DockPlacement::Left, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleRightDock, w, cx| this.toggle(DockPlacement::Right, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleBottomDock, w, cx| this.toggle(DockPlacement::Bottom, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ResetLayout, w, cx| this.reset_layout(w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowGraph, w, cx| this.show_panel(PanelKind::Graph, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowOutputs, w, cx| this.show_panel(PanelKind::Outputs, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowInspector, w, cx| this.show_panel(PanelKind::Inspector, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowQueue, w, cx| this.show_panel(PanelKind::Queue, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowModels, w, cx| this.show_panel(PanelKind::Models, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowLog, w, cx| this.show_panel(PanelKind::Log, w, cx)))
            .child(self.render_title_bar(narrow, cx))
            .child(content)
            .child(self.render_status_bar(window, cx))
    }
}

impl Shell {
    fn dock_button(&self, id: &'static str, glyph: Icon, placement: DockPlacement, sheet: Sheet, cx: &mut Context<Self>) -> Stateful<Div> {
        let active = match self.breakpoint {
            Breakpoint::Narrow if placement != DockPlacement::Bottom => self.sheet == Some(sheet),
            _ => self.dock_open(placement, cx),
        };
        icon_button(id, glyph, active, true)
            .on_click(cx.listener(move |this, _, window, cx| this.toggle(placement, window, cx)))
    }

    fn render_title_bar(&self, _narrow: bool, cx: &mut Context<Self>) -> impl IntoElement {
        let has_engine = self.bridge.read(cx).engine().is_some();
        chrome::bar(true)
            .h(chrome::title_bar_height())
            .child(icon(Icon::Graph, tk::Size::Icon, tk::ColorRole::Accent))
            .child(div().type_role(tk::TypeRole::Title).child("Leaxer"))
            .child(div().flex_1().flex().justify_center().text_color(theme::color(tk::ColorRole::Muted)).child("Untitled graph"))
            .child(icon_button("run", Icon::Play, false, has_engine))
            .child(self.dock_button("toggle-left", Icon::DockLeft, DockPlacement::Left, Sheet::Left, cx))
            .child(self.dock_button("toggle-bottom", Icon::DockBottom, DockPlacement::Bottom, Sheet::Left, cx))
            .child(self.dock_button("toggle-right", Icon::DockRight, DockPlacement::Right, Sheet::Right, cx))
    }

    fn render_status_bar(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bridge = self.bridge.read(cx);
        let (engine, ink) = match (bridge.engine().is_some(), bridge.is_connected()) {
            (true, true) => ("engine attached", tk::ColorRole::Ok),
            (false, true) => ("event feed attached", tk::ColorRole::Ok),
            (_, false) if bridge.events_seen() > 0 => ("event stream closed", tk::ColorRole::Warn),
            _ => ("no engine", tk::ColorRole::Faint),
        };
        let width = theme::logical_width(window).round() as i32;
        let layout = match self.breakpoint {
            Breakpoint::Wide => "wide",
            Breakpoint::Medium => "medium",
            Breakpoint::Narrow => "narrow",
        };
        chrome::bar(false)
            .h(chrome::status_bar_height())
            .child(icon(Icon::Plug, tk::Size::IconSmall, ink))
            .child(chrome::status_text(engine))
            .child(chrome::status_text(format!("{} events", bridge.events_seen())))
            .child(div().flex_1())
            .child(chrome::status_text(format!("{layout} layout, {width} px")))
    }

    fn render_sheet(&self, side: Sheet, cx: &mut Context<Self>) -> impl IntoElement {
        let scrim = div()
            .id("sheet-scrim")
            .absolute()
            .inset_0()
            .bg(theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(0.35)))
            .on_click(cx.listener(|this, _, _, cx| {
                this.sheet = None;
                cx.notify();
            }));
        let sheet = chrome::sheet(side == Sheet::Right);
        let sheet = match side {
            Sheet::Left => sheet
                .child(
                    chrome::bar(true)
                        .h(chrome::title_bar_height())
                        .child(icon(PanelKind::Models.icon(), tk::Size::Icon, tk::ColorRole::Muted))
                        .child(div().type_role(tk::TypeRole::Title).child(PanelKind::Models.title())),
                )
                .child(div().flex_1().min_h_0().child(self.panels.view(PanelKind::Models))),
            Sheet::Right => {
                let tab = |kind: PanelKind, cx: &mut Context<Self>| {
                    icon_button(kind.name(), kind.icon(), self.sheet_tab == kind, true)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.sheet_tab = kind;
                            cx.notify();
                        }))
                };
                let strip = chrome::bar(true)
                    .h(chrome::title_bar_height())
                    .child(tab(PanelKind::Inspector, cx))
                    .child(tab(PanelKind::Outputs, cx))
                    .child(div().type_role(tk::TypeRole::Title).child(self.sheet_tab.title()));
                sheet.child(strip).child(div().flex_1().min_h_0().child(self.panels.view(self.sheet_tab)))
            }
        };
        div().absolute().inset_0().child(scrim).child(sheet)
    }
}
