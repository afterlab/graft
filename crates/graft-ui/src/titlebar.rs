//! The menu row: the Graft glyph and name and the menus (File, Edit, View, Graph, Run, Window, Help). Run is
//! the floating Run widget in the canvas (`run_widget`), the workflow tabs are in the workspace
//! (`workspace`) and the panel buttons in the status bar (`shell::status`).

use gpui_kit::component::dock::DockPlacement;
use gpui_kit::*;
use graft_tokens as tk;

use crate::actions;
use crate::chrome;
use crate::icons::{Icon, icon};
use crate::shell::Shell;
use crate::theme::StyledExt;

/// The title bar of a window on Windows, the same in the main window and in Preferences: our logo once, then
/// `content` (the menus, or the window's name), with the minimize, maximize and close buttons at the far right.
/// The empty bar is the drag area. Anything in `content` that takes a click must be `.occlude()` (the menu
/// names are): otherwise Windows takes the press for a window move and the click never arrives.
#[cfg_attr(not(any(target_os = "windows", test)), allow(dead_code))]
pub(crate) fn window_title_bar(content: impl IntoElement) -> impl IntoElement {
    gpui_kit::component::TitleBar::new()
        .h(chrome::title_bar_height())
        .pl(crate::theme::px_space(tk::Space::S))
        .bg(crate::theme::color(tk::ColorRole::Chrome))
        .border_color(crate::theme::color(tk::ColorRole::Divider))
        .child(
            div()
                .h_full()
                .flex()
                .items_center()
                .gap(crate::theme::px_space(tk::Space::S))
                .child(icon(Icon::Brand, tk::Size::Icon, tk::ColorRole::Foreground))
                .child(content),
        )
}

/// The window options that hand a window's title bar to `window_title_bar` (Windows).
#[cfg(target_os = "windows")]
pub(crate) fn own_title_bar(options: &mut WindowOptions, title: &str) {
    options.titlebar = Some(TitlebarOptions {
        title: Some(title.to_owned().into()),
        ..gpui_kit::component::TitleBar::title_bar_options()
    });
    options.app_owns_titlebar_drag = true;
}

impl Shell {
    /// How many jobs the Run button started are still queued or running (a job the engine has not
    /// reported on yet counts, and so does a Run whose jobs the engine has not named yet).
    pub(crate) fn live_jobs(&self, cx: &App) -> usize {
        let board = self.bridge.read(cx).board();
        self.pending_runs + self.jobs.iter().filter(|j| !board.has_ended(j)).count()
    }

    /// What the Run menu and the Run widget show now.
    pub(crate) fn run_state(&self, cx: &App) -> crate::menus::RunState {
        let bridge = self.bridge.read(cx);
        let batch = self
            .this_batch(cx)
            .map_or(0, |(_, p)| p.running + p.waiting);
        crate::menus::RunState {
            all: bridge.board().live().max(self.live_jobs(cx)),
            batch,
            cancelled: bridge.cancelled(),
            held: bridge.cancelled_held(),
            live: self.live_jobs(cx),
            count: self.run_count(cx),
            selection: self.panels.graph().read(cx).fits_selection(),
        }
    }

    /// A menu bar row's state: whether its action would do anything now, and its check for a toggle.
    /// View > Left Sidebar, Right Sidebar, Bottom Panel: checked while open, off while the region holds no tab.
    fn region_item(&self, region: DockPlacement, cx: &App) -> (bool, Option<bool>) {
        let tabs = self.arrangement().holds_tabs(region);
        (tabs, Some(self.region_open(region, cx)))
    }

    pub(crate) fn menu_state(&self, action: &dyn Action, cx: &App) -> (bool, Option<bool>) {
        let is = |other: &dyn Action| action.partial_eq(other);
        let engine = self.bridge.read(cx).engine().is_some();
        if let Some(a) = action.as_any().downcast_ref::<actions::SetRunDock>() {
            let canvas = self.panels.graph().read(cx);
            return (
                canvas.run_dock_offered(a.dock),
                Some(a.dock == canvas.run_dock()),
            );
        }
        if let Some(a) = action.as_any().downcast_ref::<actions::SetMinimapPlace>() {
            let canvas = self.panels.graph().read(cx);
            return (
                canvas.minimap_place_offered(a.place),
                Some(a.place == canvas.minimap_place()),
            );
        }
        match () {
            _ if is(&NoAction) => (false, None),
            _ if is(&actions::CancelRun) || is(&actions::CancelAllRuns) => {
                (self.stoppable(cx), None)
            }
            _ if is(&actions::CancelThisRun) => (self.this_run(cx).is_some(), None),
            _ if is(&actions::CancelThisBatch) => (self.this_batch(cx).is_some(), None),
            _ if is(&actions::PauseQueue) => {
                (engine && self.bridge.read(cx).queue_pause().is_none(), None)
            }
            _ if is(&actions::ResumeQueue) => (self.bridge.read(cx).queue_pause().is_some(), None),
            _ if is(&actions::BringBackRuns) => (self.bridge.read(cx).cancelled() > 0, None),
            _ if is(&actions::RunUntilCancelled) => {
                (engine && self.until.is_none(), Some(self.until.is_some()))
            }
            _ if is(&actions::RunGraph) || is(&actions::RunOnce) || is(&actions::ValidateGraph) => {
                (engine, None)
            }
            _ if is(&crate::awake::ToggleRunOnChange) => {
                (true, Some(crate::notify::settings::get().run_on_change))
            }
            _ if is(&actions::RunToSelected) => (
                engine && !self.panels.graph().read(cx).run_targets().is_empty(),
                None,
            ),
            // Of the workflow on screen: there is none under the Start page or a page.
            _ if is(&actions::SaveAsTemplate) => (
                engine && !self.start_open && self.pages.shown().is_none(),
                None,
            ),
            _ if is(&actions::ReopenClosedWorkflow) => {
                (self.panels.graph().read(cx).can_reopen(), None)
            }
            _ if is(&actions::WorkflowBack) => (self.panels.graph().read(cx).can_go(true), None),
            _ if is(&actions::WorkflowForward) => {
                (self.panels.graph().read(cx).can_go(false), None)
            }
            _ if is(&actions::CopyWorkflowPath) || is(&actions::ShowWorkflowInFolder) => (
                self.panels.graph().read(cx).current_file().0.is_some(),
                None,
            ),
            // A region without tabs has nothing to open.
            _ if is(&actions::ToggleBottomPanel) => self.region_item(DockPlacement::Bottom, cx),
            _ if is(&actions::ToggleLeftSidebar) => self.region_item(DockPlacement::Left, cx),
            _ if is(&actions::ToggleRightSidebar) => self.region_item(DockPlacement::Right, cx),
            _ => {
                let canvas = self.panels.graph().read(cx);
                (canvas.menu_enabled(action, cx), canvas.menu_checked(action))
            }
        }
    }

    /// Windows: the menu row is the title bar (drag area, double click, snap layouts, minimize, maximize and close
    /// at the far right): our logo once, then the menus.
    #[cfg(target_os = "windows")]
    pub(crate) fn render_menu_row(&self) -> impl IntoElement {
        window_title_bar(self.menu_bar.clone())
    }

    #[cfg(not(target_os = "windows"))]
    pub(crate) fn render_menu_row(&self) -> impl IntoElement {
        chrome::bar(true)
            .h(chrome::title_bar_height())
            .child(icon(Icon::Brand, tk::Size::Icon, tk::ColorRole::Foreground))
            .child(div().type_role(tk::TypeRole::Title).child("Graft"))
            .child(
                div()
                    .h_full()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .child(self.menu_bar.clone()),
            )
    }
}

/// What these tests prove, and what they cannot. Windows moves the window when a press lands where the window
/// asks for a drag area (`WindowControlArea::Drag`, the empty part of the bar), and swallows the release, so a
/// menu name there never opens. gpui's test platform has no public way to ask that hit test. What it does give
/// is the same hit test through the bar's own press handling: gpui-component's `TitleBar` calls
/// `start_window_move` on a press that drifts while the bar itself is hit, and the test platform's
/// `start_window_move` panics. A press that drifts over a menu name (the way a hand clicks) must open the menu and
/// never reach it; one that drifts beside the names must reach it. Both come from the same hit test (an
/// `.occlude()` element hides the bar under it), so they show the names are cut out of the drag area. They do not
/// show that Windows then delivers the press: that takes a real Windows machine.
#[cfg(test)]
mod tests {
    use super::window_title_bar;
    use crate::bridge::EngineBridge;
    use crate::canvas::CanvasOptions;
    use crate::layout_store::LayoutStore;
    use crate::menubar::MenuBar;
    use crate::shell::Shell;
    use gpui_kit::component::Root;
    use gpui_kit::{
        AppContext as _, Context, Entity, IntoElement, Modifiers, MouseButton, ParentElement as _,
        Pixels, Point, Render, Styled as _, TestAppContext, VisualTestContext, Window, div, point,
        px,
    };

    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("graft-titlebar-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("ui")).unwrap();
            Dir(dir)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn init(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            crate::actions::install(cx);
            crate::mounts::install(cx);
        });
    }

    struct MenuRow(Entity<MenuBar>);

    impl Render for MenuRow {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            window_title_bar(self.0.clone())
        }
    }

    struct NameRow;

    impl Render for NameRow {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            window_title_bar(div().w(px(200.)).child("Preferences"))
        }
    }

    /// A window holding only the main window's menu bar inside `window_title_bar`, drawn once. The menu bar
    /// is the shell's own (its menus, its actions), shown in this second window.
    fn menu_window<'a>(
        dir: &Dir,
        cx: &'a mut TestAppContext,
    ) -> (Entity<MenuBar>, &'a mut VisualTestContext) {
        cx.executor().allow_parking();
        init(cx);
        let mut shell = None;
        let (_, cx) = cx.add_window_view(|window, cx| {
            let (_, events) = async_channel::unbounded();
            let bridge = cx.new(|cx| EngineBridge::new(None, Some(events), cx));
            let view = cx.new(|cx| {
                Shell::new(
                    bridge,
                    LayoutStore::in_data_dir(&dir.0),
                    CanvasOptions::default(),
                    window,
                    cx,
                )
            });
            shell = Some(view.clone());
            Root::new(view, window, cx)
        });
        let menu = shell.unwrap().read_with(cx, |s, _| s.menu_bar.clone());
        let mut handle = None;
        let (_, cx) = cx.cx.add_window_view(|window, cx| {
            let view = cx.new(|_| MenuRow(menu.clone()));
            handle = Some(menu.clone());
            Root::new(view, window, cx)
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
        (handle.unwrap(), cx)
    }

    /// Press, move a pixel while pressed, release: the way a hand clicks.
    fn click_with_drift(cx: &mut VisualTestContext, at: Point<Pixels>) {
        let drift = point(at.x + px(1.), at.y);
        cx.simulate_mouse_down(at, MouseButton::Left, Modifiers::default());
        cx.simulate_mouse_move(drift, Some(MouseButton::Left), Modifiers::default());
        cx.simulate_mouse_up(drift, MouseButton::Left, Modifiers::default());
    }

    /// Every name: a press with drift opens its menu, a second one closes it.
    fn each_name_opens(bar: &Entity<MenuBar>, cx: &mut VisualTestContext) {
        let names = bar.read_with(cx, |b, _| b.name_bounds());
        assert_eq!(names.len(), 7, "File, Edit, View, Graph, Run, Window, Help");
        for (i, name) in names.iter().enumerate() {
            assert!(name.size.width > px(10.), "menu {i} was not drawn");
            click_with_drift(cx, name.center());
            assert_eq!(
                bar.read_with(cx, |b, _| b.opened()),
                Some(i),
                "menu {i} did not open"
            );
            click_with_drift(cx, name.center());
            assert_eq!(
                bar.read_with(cx, |b, _| b.opened()),
                None,
                "menu {i} did not close"
            );
        }
    }

    #[gpui_kit::test]
    fn a_drifting_press_on_each_menu_name_opens_it(cx: &mut TestAppContext) {
        let dir = Dir::new("names");
        let (bar, cx) = menu_window(&dir, cx);
        each_name_opens(&bar, cx);
    }

    /// The test platform's `start_window_move` is `unimplemented!()`: reaching it is the panic. This is the
    /// control for the test above: the same press, beside the names, does reach it.
    #[gpui_kit::test]
    #[should_panic(expected = "not implemented")]
    fn a_press_with_drift_beside_the_menu_names_moves_the_window(cx: &mut TestAppContext) {
        let dir = Dir::new("beside");
        let (bar, cx) = menu_window(&dir, cx);
        let last = bar
            .read_with(cx, |b, _| b.name_bounds())
            .pop()
            .expect("menu names");
        click_with_drift(cx, point(last.right() + px(120.), last.center().y));
    }

    /// Preferences has no menus, only its name: the bar is the same function, so the empty bar beside the
    /// name moves the window.
    #[gpui_kit::test]
    #[should_panic(expected = "not implemented")]
    fn a_press_with_drift_on_the_preferences_bar_moves_the_window(cx: &mut TestAppContext) {
        init(cx);
        let (_, cx) = cx.add_window_view(|window, cx| {
            let view = cx.new(|_| NameRow);
            Root::new(view, window, cx)
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
        click_with_drift(cx, point(px(400.), px(17.)));
    }
}
