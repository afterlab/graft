use super::*;

impl Shell {
    pub(super) fn render_status_bar(
        &self,
        _window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let bridge = self.bridge.read(cx);
        // Nothing while the engine is healthy: the bar only speaks up about a problem.
        let engine = match (bridge.engine().is_some(), bridge.is_connected()) {
            (true, true) => None,
            (false, true) => Some(("Event feed only", tk::ColorRole::Muted)),
            (_, false) if bridge.events_seen() > 0 => Some(("Engine stopped", tk::ColorRole::Warn)),
            _ => Some(("No engine", tk::ColorRole::Faint)),
        };
        let packs = bridge.missing_packs().map(|_| {
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(runs::packs_missing())
                .child(chrome::status_divider())
        });
        let (run, blocked) = (self.run_segment(cx), self.blocked_segment(cx));
        // The engine text is the first thing to go when a narrow bar needs the room for a message.
        let counter =
            !(self.breakpoint == Breakpoint::Narrow && (run.is_some() || blocked.is_some()));
        let engine = engine.filter(|_| counter).map(|(text, ink)| {
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(icon(Icon::Plug, tk::Size::IconSmall, ink))
                .child(chrome::status_text(text))
        });
        chrome::bar(false)
            .h(chrome::status_bar_height())
            .children(engine)
            .children(packs)
            // What is running or why Run is blocked takes the room that is left and ends in an ellipsis; the
            // memory readings and labels on the right always keep their full text.
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .children(run)
                    .children(blocked),
            )
            .child(self.memory_segment(cx))
            .child(chrome::status_divider())
            .child(
                chrome::status_item("models-badge")
                    .on_click(cx.listener(|this, _, w, cx| {
                        let open = !this.models_open;
                        this.show_models(open, w, cx);
                    }))
                    .child(chrome::status_text("Models")),
            )
            .children(self.setup_badge(cx).map(|b| {
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(chrome::status_divider())
                    .child(b)
            }))
            .children(self.update_badge(cx).map(|b| {
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(chrome::status_divider())
                    .child(b)
            }))
            .children(self.agent_badge(cx).map(|b| {
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(chrome::status_divider())
                    .child(b)
            }))
            .child(chrome::status_divider())
            .child(self.approvals_badge(cx))
    }

    /// The node running now (name, step, bar, ETA); a click pans the canvas to it. With nothing
    /// running, the number of jobs waiting.
    pub(super) fn run_segment(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let bridge = self.bridge.read(cx);
        let board = bridge.board();
        let Some(running) = board.running() else {
            let live = board.live();
            return (live > 0).then(|| {
                chrome::status_text(format!("{live} queued"))
                    .text_color(theme::color(tk::ColorRole::Warn))
                    .into_any_element()
            });
        };
        let title = self
            .panels
            .graph()
            .read(cx)
            .job_node_title(&running.job, &running.node)
            .map_or_else(|| running.node.clone(), |t| t.to_string());
        // A run of a batch says which: "Run 3 of 10 · Sampler · step 12/28".
        let title = match board.job(&running.job).and_then(|j| j.batch) {
            Some(tag) => match tag.total {
                Some(n) => format!("Run {} of {n} · {title}", tag.index),
                None => format!("Run {} · {title}", tag.index),
            },
            None => title,
        };
        let waiting = board.waiting();
        let (node, job) = (running.node.clone(), running.job.clone());
        let graph = self.panels.graph().clone();
        Some(
            runs::running_segment(&running, &title, waiting, move |_, _, cx| {
                graph.update(cx, |c, cx| c.reveal_job_node(&job, &node, cx))
            })
            .into_any_element(),
        )
    }

    /// The Python setup in the status bar while its screen is hidden: progress, a failure, or that
    /// it is needed; a click opens the screen.
    pub(super) fn setup_badge(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let (label, ink) = self
            .setup
            .read(cx)
            .status()
            .filter(|_| !self.setup.read(cx).is_open())?;
        Some(
            chrome::status_item("setup-badge")
                .on_click(cx.listener(|this, _, _, cx| this.setup.update(cx, |s, cx| s.show(cx))))
                .child(chrome::status_text(label).text_color(theme::color(ink))),
        )
    }

    /// A refused Run: "Sampler: Latent is not connected" in the error colour; a click pans to the node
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
                .text_color(theme::color(tk::ColorRole::Accent))
                .child(label)
        };
        // The one line says what is wrong and offers the fix beside it: Download / Locate for a model that is not
        // installed, Install for a node whose plugin is not installed.
        let actions: Vec<AnyElement> = match block.action.clone() {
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
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.bridge
                                    .update(cx, |b, cx| b.download_model(&plugin, &model, cx))
                            }))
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
                            tk::ColorRole::Error,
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

    /// "Approvals" in the status bar: a warning count while requests wait; a click opens Preferences >
    /// Approvals (Ask or Allow per kind, the remembered approvals).
    pub(super) fn approvals_badge(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let waiting = self.approvals.read(cx).waiting();
        let label = if waiting > 0 {
            format!(
                "{waiting} approval{} waiting",
                if waiting == 1 { "" } else { "s" }
            )
        } else {
            "Approvals".to_owned()
        };
        let ink = if waiting > 0 {
            tk::ColorRole::Warn
        } else {
            tk::ColorRole::Muted
        };
        chrome::status_item("approvals-badge")
            .on_click(
                cx.listener(|this, _, w, cx| this.show_prefs(crate::prefs::Page::Approvals, w, cx)),
            )
            .child(chrome::status_text(label).text_color(theme::color(ink)))
    }
}
