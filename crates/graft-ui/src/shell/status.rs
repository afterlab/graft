use super::*;
use crate::chrome::status_note;
use crate::frame;
use crate::models::Status;
use crate::pages::PageKind;
use crate::queue::{span, tally_text};
use gpui_kit::component::tooltip::Tooltip;
use graft_engine::{PauseReason, QueuePause};

/// What the status bar says of the engine.
#[derive(Default, PartialEq)]
pub(super) struct StatusSeen {
    engine: (bool, bool, bool),
    pub(super) run: Option<runs::RunSegment>,
    live: usize,
    /// How many of them run: a tab turns its spinner when its run starts.
    running: usize,
    paused: Option<String>,
    cancelled: (usize, bool),
    failed: bool,
    summary: Option<crate::queue::Summary>,
    models: Status,
    memory: u64,
}

/// The status bar is monochrome: only the neutral inks and surfaces. What is open, running, nearly full or
/// wrong is told by brightness, an icon and words, never by a colour. Groups are separated by space.
impl Shell {
    pub(super) fn render_status_bar(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let bridge = self.bridge.read(cx);
        // Nothing while the engine is healthy: the bar only speaks up about a problem.
        let engine = match (bridge.engine().is_some(), bridge.is_connected()) {
            (true, true) => None,
            (false, true) => Some((Icon::Plug, "Event feed only", false)),
            (_, false) if bridge.events_seen() > 0 => Some((Icon::Warning, "Engine stopped", true)),
            _ => Some((Icon::Plug, "No engine", false)),
        };
        let packs = bridge.missing_packs().map(|_| runs::packs_missing());
        // The panel buttons follow the panels: the left sidebar's at the left end of the bar, the bottom panel's
        // and then the right sidebar's at its right end.
        let places = self.arrangement();
        let left: Vec<PanelKind> = places.tabs(DockPlacement::Left).collect();
        let right: Vec<PanelKind> = places
            .tabs(DockPlacement::Bottom)
            .chain(places.tabs(DockPlacement::Right))
            .collect();
        let (run, blocked) = (self.run_segment(cx), self.blocked_segment(cx));
        // The engine text is the first thing to go when a narrow bar needs the room for a message.
        let counter =
            !(self.breakpoint == Breakpoint::Narrow && (run.is_some() || blocked.is_some()));
        let engine = engine
            .filter(|_| counter)
            .map(|(glyph, text, loud)| status_note(glyph, text, loud));
        let group = || {
            div()
                .flex_none()
                .h_full()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xxs))
        };
        chrome::bar(false)
            .h(chrome::status_bar_height())
            .px(theme::px_space(tk::Space::Xs))
            .gap(theme::px_space(tk::Space::M))
            .child(group().children(left.into_iter().map(|k| self.panel_button(k, cx))))
            .children(engine)
            .children(packs)
            // What is running or why Run is blocked takes the room that is left and ends in an ellipsis; the
            // readings and labels on the right always keep their full text.
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::M))
                    .children(run)
                    .children(blocked),
            )
            .child(self.memory_segment(theme::logical_width(window) / theme::ui_scale(), cx))
            .child(
                group()
                    .children(self.setup_badge(cx))
                    .children(self.update_badge(cx))
                    .children(self.agent_badge(cx))
                    .child(self.approvals_badge(cx)),
            )
            .child(group().children(right.into_iter().flat_map(|k| {
                let assets = (k == PanelKind::Models).then(|| self.assets_button(cx));
                let button = match k {
                    PanelKind::Models => self.models_button(cx),
                    PanelKind::Assistant => self.assistant_button(cx),
                    _ => self.panel_button(k, cx),
                };
                assets.into_iter().chain([button])
            })))
    }

    /// The button of the Assets tab, beside the one of the models.
    fn assets_button(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let shown = self
            .pages
            .shown()
            .is_some_and(|p| p.kind == PageKind::Assets);
        let hint = frame::hint("Assets", &actions::ShowAssets);
        chrome::panel_button("assets-button", Icon::Assets, shown)
            .debug_selector(|| "assets-button".into())
            .aria_label("Assets")
            .aria_toggled(if shown { Toggled::True } else { Toggled::False })
            .tooltip(move |window, cx| Tooltip::new(hint.clone()).build(window, cx))
            // A second press leads back to the workflow, as it closes the panel of a button beside it.
            .on_click(cx.listener(move |this, _, window, cx| match shown {
                true => {
                    this.pages.leave();
                    this.show_panel(PanelKind::Graph, window, cx)
                }
                false => this.show_assets(None, window, cx),
            }))
    }

    /// A panel's button: bright on a neutral fill while its region shows it, muted otherwise.
    fn panel_button(&self, kind: PanelKind, cx: &mut Context<Self>) -> Stateful<Div> {
        self.panel_button_as(kind, kind.title(), cx)
    }

    fn panel_button_as(
        &self,
        kind: PanelKind,
        label: &str,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let shown = self.panel_shown(kind, cx);
        let hint = frame::hint(label, kind.show_action().as_ref());
        chrome::panel_button(("panel-button", kind as usize), kind.icon(), shown)
            .debug_selector(move || format!("panel-button {}", kind.name()))
            .aria_label(label.to_owned())
            .aria_toggled(if shown { Toggled::True } else { Toggled::False })
            .tooltip(move |window, cx| Tooltip::new(hint.clone()).build(window, cx))
            .on_click(cx.listener(move |this, _, window, cx| this.press_panel(kind, window, cx)))
            .relative()
            .child(crate::help::mark(kind))
    }

    /// The Assistant's button; a mark breathes on it while a chat works, also when its panel is closed.
    fn assistant_button(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let works = crate::assistant::working(cx).is_some();
        let button = self.panel_button(PanelKind::Assistant, cx);
        let dot = works.then(|| {
            let size = theme::scaled(tk::dock::DIRTY_DOT);
            let dot = svg()
                .path(Icon::Brand.path())
                .size(size)
                .text_color(theme::color(tk::ColorRole::Accent));
            div()
                .absolute()
                .top(theme::px_space(tk::Space::Xs))
                .right(theme::px_space(tk::Space::Xs))
                .child(crate::assistant::pulse(dot, "assistant-working"))
        });
        button.relative().children(dot)
    }

    /// The Models button, with how many models the workflow on screen misses, or how far a download is.
    fn models_button(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let status = crate::models::status(self.bridge.read(cx), cx);
        let (said, label) = match status {
            Status {
                percent: Some(done),
                ..
            } => (format!("{done}%"), format!("Models: downloading, {done}%")),
            Status { missing: 0, .. } => return self.panel_button(PanelKind::Models, cx),
            Status { missing: 1, .. } => (
                "1".to_owned(),
                "Models: this workflow needs 1 that is not installed".to_owned(),
            ),
            Status { missing, .. } => (
                missing.to_string(),
                format!("Models: this workflow needs {missing} that are not installed"),
            ),
        };
        self.panel_button_as(PanelKind::Models, &label, cx)
            .w_auto()
            .px(theme::px_space(tk::Space::Xs))
            .gap(theme::px_space(tk::Space::Xs))
            .child(chrome::status_text(said).text_color(theme::color(tk::ColorRole::Foreground)))
    }

    /// The engine said something: the window is drawn again when the bar says something else for it.
    pub(super) fn redraw_if_said(&mut self, cx: &mut Context<Self>) {
        let runs = self.bridge.read(cx).runs_changed();
        // The time left creeps with the clock: only news of the runs brings a new one.
        let run = match runs == self.status_seen.0 {
            true => self.status_seen.1.run.clone(),
            false => self.run_shown(cx).map(|(segment, _)| segment),
        };
        let now = self.status_seen(run, cx);
        let before = std::mem::replace(&mut self.status_seen, (runs, now));
        if before.1 != self.status_seen.1 {
            cx.notify();
        }
    }

    fn status_seen(&self, run: Option<runs::RunSegment>, cx: &App) -> StatusSeen {
        let bridge = self.bridge.read(cx);
        let board = bridge.board();

        let last = board.jobs().next();
        StatusSeen {
            engine: (
                bridge.is_connected(),
                bridge.events_seen() > 0,
                bridge.missing_packs().is_some(),
            ),
            run,
            live: board.live(),
            running: board
                .jobs()
                .filter(|j| j.status == graft_engine::JobStatus::Running)
                .count(),
            paused: bridge.queue_pause().map(|p| p.message.clone()),
            cancelled: (bridge.cancelled(), bridge.cancelled_held()),
            failed: last.is_some_and(|j| j.status == graft_engine::JobStatus::Failed),
            summary: self.panels.queue().read(cx).summary().cloned(),
            models: crate::models::status(bridge, cx),
            memory: bridge.memory_changed(),
        }
    }

    /// The node running now, or how far its batch is, with the job and the node.
    fn run_now(&self, cx: &App) -> Option<(runs::RunSegment, graft_engine::JobId, String)> {
        let board = self.bridge.read(cx).board();
        let running = board.running()?;
        let title = self
            .panels
            .graph()
            .read(cx)
            .job_node_title(&running.job, &running.node)
            .map_or_else(|| running.node.clone(), |t| t.to_string());
        let tag = board.job(&running.job).and_then(|j| j.batch);
        let batch = tag.and_then(|tag| Some((tag, board.progress(tag.id)?)));
        let doing = match board.job(&running.job).is_some_and(|j| j.stopping) {
            true => "Stopping…".to_owned(),
            false => runs::running_text(&running, &title),
        };
        let segment = match batch {
            // "Run 124 of 300 · 2 failed · Sampler · step 12/28", the bar and the time left of the whole batch.
            Some((tag, now)) => {
                let run = match tag.total {
                    Some(n) => format!("Run {} of {n}", tag.index),
                    None => format!("Run {}", tag.index),
                };
                let failed = match now.tally.failed {
                    0 => String::new(),
                    n => format!(" · {n} failed"),
                };
                let text = format!("{run}{failed} · {}", doing);
                runs::RunSegment {
                    text,
                    fraction: now.total.map(|_| now.fraction()),
                    left: runs::time_left_words(now.total == Some(1), now.left_ms, Some(&running)),
                    queued: board.waiting().saturating_sub(now.waiting),
                }
            }
            None => runs::RunSegment {
                text: doing,
                fraction: Some(match running.total {
                    0 => 0.0,
                    total => running.step as f32 / total as f32,
                }),
                left: runs::time_left_words(true, None, Some(&running)),
                queued: board.waiting(),
            },
        };
        Some((segment, running.job.clone(), running.node.clone()))
    }

    /// `run_now`, and between two nodes or two runs what was said last: the bar does not blink with every node.
    pub(crate) fn run_shown(
        &self,
        cx: &App,
    ) -> Option<(runs::RunSegment, Option<(graft_engine::JobId, String)>)> {
        if let Some((segment, job, node)) = self.run_now(cx) {
            return Some((segment, Some((job, node))));
        }
        let bridge = self.bridge.read(cx);
        let goes = bridge.board().live() > 0 && bridge.queue_pause().is_none();
        let last = self.status_seen.1.run.clone().filter(|_| goes)?;
        Some((last, None))
    }

    /// The node running now (name, step), or of a batch how far all of it is; a click pans the canvas to the node.
    /// With nothing running, the number of jobs waiting, else what the queue came to (`ended_segment`).
    pub(super) fn run_segment(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let bridge = self.bridge.read(cx);
        let board = bridge.board();
        let Some((segment, at)) = self.run_shown(cx) else {
            let live = board.live();
            let short = |p: &&QueuePause| p.reason == PauseReason::DiskSpace;
            // A pause somebody made is said with an empty queue too: the next run would wait.
            if let Some(pause) = bridge.queue_pause().filter(|p| live > 0 || !short(p)) {
                let why = SharedString::from(runs::pause_words(&pause));
                let (glyph, why_short) = match (short(&pause), crate::repair::of(pause)) {
                    (true, _) => (Icon::Warning, ": disk space".to_owned()),
                    (_, Some(fault)) => {
                        let what = crate::repair::title(fault);
                        (Icon::Warning, format!(": {what}"))
                    }
                    _ => (Icon::Pause, String::new()),
                };
                let text = match live {
                    0 => format!("Paused{why_short}"),
                    n => format!("Paused{why_short} ({n} queued)"),
                };
                return Some(
                    chrome::status_item("status-paused")
                        .debug_selector(|| "status-paused".into())
                        .tooltip(move |window, cx| Tooltip::new(why.clone()).build(window, cx))
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.show_panel(PanelKind::Queue, window, cx)
                        }))
                        .child(status_note(glyph, text, true))
                        .into_any_element(),
                );
            }
            if live > 0 {
                return Some(chrome::status_text(format!("{live} queued")).into_any_element());
            }
            return self.ended_segment(cx);
        };
        let graph = self.panels.graph().clone();
        Some(
            runs::running_segment(segment, move |_, _, cx| {
                if let Some((job, node)) = &at {
                    graph.update(cx, |c, cx| c.reveal_job_node(job, node, cx))
                }
            })
            .into_any_element(),
        )
    }

    /// Nothing runs: "Portrait: 288 done, 12 failed, in 6 h 40 min" until somebody opens it, else that the last run
    /// failed (until the next run). A click opens the Queue there. After a cancel, the way to take it back.
    fn ended_segment(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let summary = self.panels.queue().read(cx).summary().map(|s| {
            let title = s.title.as_deref().filter(|t| !t.is_empty());
            let text = format!(
                "{}: {}, in {}",
                title.unwrap_or("All runs"),
                tally_text(s.tally),
                span(s.ms)
            );
            (text, s.tally.failed > 0)
        });
        let bridge = self.bridge.read(cx);
        let back = match bridge.cancelled() {
            0 | 1 => None,
            _ => Some(runs::bring_back("status-bring-back", bridge)),
        };
        let last = bridge.board().jobs().next();
        let failed = last.is_some_and(|j| j.status == graft_engine::JobStatus::Failed);
        let why = match summary {
            Some((text, failed)) => {
                let glyph = if failed {
                    Icon::ErrorCircle
                } else {
                    Icon::Check
                };
                Some(
                    chrome::status_item("status-summary")
                        .tooltip(|window, cx| {
                            Tooltip::new("Show these runs in the Queue").build(window, cx)
                        })
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.show_panel(PanelKind::Queue, window, cx);
                            let queue = this.panels.queue().clone();
                            queue.update(cx, |q, cx| q.open_summary(cx));
                        }))
                        .child(status_note(glyph, text, true)),
                )
            }
            None if failed => Some(
                chrome::status_item("status-failed")
                    .tooltip(|window, cx| {
                        Tooltip::new("Show what went wrong in the Queue").build(window, cx)
                    })
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.show_panel(PanelKind::Queue, window, cx)
                    }))
                    .child(status_note(Icon::ErrorCircle, "Last run failed", true)),
            ),
            None => None,
        };
        // The Assistant's box gets "Fix the last error"; nothing is sent.
        let ask = (failed && PanelKind::Assistant.enabled()).then(|| {
            chrome::status_item("status-ask")
                .tooltip(|window, cx| Tooltip::new("Ask the Assistant about it").build(window, cx))
                .on_click(|_, window, cx| {
                    crate::assistant::ask(crate::assistant::Ask::last_error(), window, cx)
                })
                .child(status_note(Icon::Chat, "Ask the Assistant", false))
        });
        if why.is_none() && back.is_none() {
            return None;
        }
        Some(
            div()
                .flex_none()
                .flex()
                .items_center()
                .children(why)
                .children(ask)
                .children(back)
                .into_any_element(),
        )
    }

    /// The Python setup in the status bar while its screen is hidden: progress, a failure, or that
    /// it is needed; a click opens the screen.
    pub(super) fn setup_badge(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        // The first picture's card offers it, or does it, in sight.
        if self.start_open && self.start.read(cx).sets_up_python(cx) {
            return None;
        }
        let (label, loud) = self
            .setup
            .read(cx)
            .status()
            .filter(|_| !self.setup.read(cx).is_open())?;
        Some(
            chrome::status_item("setup-badge")
                .on_click(cx.listener(|this, _, _, cx| this.setup.update(cx, |s, cx| s.show(cx))))
                .child(if loud {
                    status_note(Icon::Warning, label, true)
                } else {
                    chrome::status_text(label)
                }),
        )
    }

    /// A refused Run: "Sampler: Latent is not connected" after a warning icon; a click pans to the node
    /// and pulses its socket.
    pub(super) fn blocked_segment(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        use crate::canvas::BlockAction;
        let block = self.blocked.as_ref()?;
        // An edit (the missing link made, an undo) or another tab makes the line stale.
        if !self.panels.graph().read(cx).block_current(block) {
            return None;
        }
        let path = block.path.clone();
        let graph = self.panels.graph().clone();
        let link = |id: &'static str, label: &'static str| {
            chrome::status_item(id)
                .flex_none()
                .whitespace_nowrap()
                .type_role(tk::TypeRole::Ui)
                .underline()
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(label)
        };
        let repair = |id: &'static str| {
            link(id, "Repair").on_click(|_, window, cx| {
                window.dispatch_action(Box::new(actions::RepairPython), cx)
            })
        };
        // The one line says what is wrong and offers the fix beside it: Download / Locate for a model that is not
        // installed, Install for a node whose plugin is not installed.
        let actions: Vec<AnyElement> = match block.action.clone() {
            Some(BlockAction::Repair) => vec![repair("run-blocked-repair").into_any_element()],
            Some(BlockAction::Install) => vec![
                link("run-blocked-install", "Install plugin…")
                    .on_click(
                        cx.listener(|this, _, window, cx| this.install_missing_plugins(window, cx)),
                    )
                    .into_any_element(),
            ],
            Some(BlockAction::Model {
                node,
                port,
                download,
            }) => {
                let mut v = Vec::new();
                if let Some((plugin, model)) = download {
                    v.push(
                        link("run-blocked-download", "Download…")
                            .on_click(move |_, window, cx| {
                                crate::models::downloads::declared(&plugin, &model, window, cx)
                            })
                            .into_any_element(),
                    );
                }
                let canvas = self.panels.graph().clone();
                v.push(
                    link("run-blocked-locate", "Locate…")
                        .on_click(move |_, _, cx| {
                            canvas.update(cx, |c, cx| c.locate_blocked(&node, &port, cx))
                        })
                        .into_any_element(),
                );
                v
            }
            None => Vec::new(),
        };
        Some(
            div()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .id("run-blocked")
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .cursor_pointer()
                        .child(icon(
                            Icon::ErrorCircle,
                            tk::Size::IconSmall,
                            tk::ColorRole::Foreground,
                        ))
                        .child(
                            chrome::status_text_shrink(block.text.clone())
                                .text_color(theme::color(tk::ColorRole::Foreground)),
                        )
                        .on_click(move |_, _, cx| {
                            graph.update(cx, |c, cx| c.show_blocked(&path, cx))
                        }),
                )
                .children(actions)
                .into_any_element(),
        )
    }

    /// Install what the workflow on screen needs: the install prompt when it records plugins that are missing,
    /// else the Plugins window (the workflow names no source to install from).
    pub(super) fn install_missing_plugins(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (graph, title) = self.panels.graph().read(cx).current_workflow();
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        if engine.check_requires(&graph.requires).needs.is_empty() {
            self.tell("This workflow does not record where its missing plugin comes from: add it under Add from git.", cx);
            self.show_plugins(window, cx);
        } else {
            self.plugin_prompt = None;
            self.check_workflow_plugins(graph, title, cx);
        }
    }

    /// Approvals: a muted icon, or the icon and "2 approvals waiting" while requests wait; a click opens
    /// Preferences > Agents and Approvals (Ask or Allow per kind, the remembered approvals).
    pub(super) fn approvals_badge(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let waiting = self.approvals.read(cx).waiting();
        let label = match waiting {
            0 => None,
            1 => Some("1 approval waiting".to_owned()),
            n => Some(format!("{n} approvals waiting")),
        };
        let ink = if waiting > 0 {
            tk::ColorRole::Foreground
        } else {
            tk::ColorRole::Muted
        };
        let hint = frame::hint(
            "Approvals",
            &actions::ShowPreferences {
                page: crate::prefs::Page::Approvals,
            },
        );
        chrome::status_item("approvals-badge")
            .aria_label("Approvals")
            .tooltip(move |window, cx| Tooltip::new(hint.clone()).build(window, cx))
            .on_click(
                cx.listener(|this, _, w, cx| this.show_prefs(crate::prefs::Page::Approvals, w, cx)),
            )
            .child(icon(Icon::Shield, tk::Size::Icon, ink))
            .children(label.map(|l| chrome::status_text(l).text_color(theme::color(ink))))
    }
}
