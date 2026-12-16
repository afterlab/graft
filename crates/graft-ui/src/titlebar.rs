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

impl Shell {
    /// How many jobs the Run button started are still queued or running (a job the engine has not
    /// reported on yet counts, and so does a Run whose jobs the engine has not named yet).
    pub(crate) fn live_jobs(&self, cx: &App) -> usize {
        let board = self.bridge.read(cx).board();
        self.pending_runs
            + self
                .jobs
                .iter()
                .filter(|j| board.job(j).is_none_or(|r| r.live()))
                .count()
    }

    /// What the Run menu and the Run widget show now.
    pub(crate) fn run_state(&self, cx: &App) -> crate::menus::RunState {
        crate::menus::RunState {
            live: self.live_jobs(cx),
            count: self.run_count(cx),
            until: self.until.is_some(),
        }
    }

    /// A menu bar row's state: whether its action would do anything now, and its check for a toggle.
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
            _ if is(&actions::CancelRun) => (self.stoppable(cx), None),
            _ if is(&actions::RunUntilCancelled) => {
                (engine && self.until.is_none(), Some(self.until.is_some()))
            }
            _ if is(&actions::RunGraph) || is(&actions::ValidateGraph) => (engine, None),
            _ if is(&actions::RunToSelected) => (
                engine && !self.panels.graph().read(cx).run_targets().is_empty(),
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
            _ if is(&actions::ToggleBottomPanel) => {
                (true, Some(self.region_open(DockPlacement::Bottom, cx)))
            }
            _ if is(&actions::ToggleLeftSidebar) => {
                (true, Some(self.region_open(DockPlacement::Left, cx)))
            }
            _ if is(&actions::ToggleRightSidebar) => {
                (true, Some(self.region_open(DockPlacement::Right, cx)))
            }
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
                    .child(self.menu_bar.clone()),
            )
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
