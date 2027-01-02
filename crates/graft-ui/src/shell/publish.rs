//! Shell side of publishing: the rows editor of HTTP request's fields, and the one question before the first run of a
//! workflow from someone else that sends to the network (which sites; Run or Cancel; asked once, by workflow id and
//! sites, see `graft_core::PublishTrust`).

use super::*;
use crate::canvas::InputTarget;
use crate::dialog::Dialog;
use crate::fields_editor::{FieldsEditor, FieldsEvent};

/// What waits on the answer: the run that was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resume {
    /// So many runs.
    Run(u32),
    RunToHere,
    UntilCancelled,
}

pub(crate) struct PublishAsk {
    pub(super) sites: Vec<String>,
    /// The files and folders that go there, or what the workflow makes of them.
    pub(super) files: Vec<String>,
    title: String,
    doc: Arc<graft_graph::GraphDoc>,
    resume: Resume,
}

impl Shell {
    /// The rows editor for the fields of one HTTP request node.
    pub(super) fn open_fields_editor(
        &mut self,
        target: InputTarget,
        node: String,
        text: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let editor = cx.new(|cx| FieldsEditor::new(node, &text, window, cx));
        self._fields_subscription = Some(cx.subscribe_in(
            &editor,
            window,
            move |this, _, event: &FieldsEvent, window, cx| {
                if let FieldsEvent::Save(text) = event {
                    let (target, text) = (target.clone(), text.clone());
                    this.graph_do(cx, |c, cx| c.apply_fields(&target, text, cx));
                }
                this.close_fields_editor(window, cx);
            },
        ));
        self.fields_editor = Some(editor);
        cx.notify();
    }

    pub(crate) fn close_fields_editor(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.fields_editor.take().is_none() {
            return false;
        }
        self._fields_subscription = None;
        self.focus_canvas(window, cx);
        cx.notify();
        true
    }

    /// Before a Run from the window: true when the question is asked instead (the run waits for the answer).
    pub(crate) fn publish_gate(&mut self, resume: Resume, cx: &mut Context<Self>) -> bool {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return false;
        };
        let (doc, title) = self.panels.graph().read(cx).current_workflow();
        let vars = engine.variables();
        let plain = move |name: &str| vars.get(name).ok().flatten().and_then(|v| v.value);
        let sites = engine.publish_trust().to_ask(&doc, &plain);
        if sites.is_empty() {
            return false;
        }
        // The Python setup dialog is open: one dialog at a time. The run is not started and nothing is asked;
        // the question comes with the next Run, after setup is closed.
        if self.setup.read(cx).is_open() {
            return true;
        }
        let title = if title.is_empty() {
            "This workflow".to_owned()
        } else {
            title
        };
        self.publish_ask = Some(PublishAsk {
            files: engine.files_sent(&doc),
            sites,
            title,
            doc,
            resume,
        });
        cx.notify();
        true
    }

    /// Escape or Cancel: nothing runs. False when the question is not open.
    pub(crate) fn publish_cancel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.publish_ask.take().is_none() {
            return false;
        }
        self.focus_canvas(window, cx);
        cx.notify();
        true
    }

    /// Run: these sites are allowed for this workflow from now on, and the run goes on.
    pub(crate) fn publish_allow(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ask) = self.publish_ask.take() else {
            return;
        };
        if let Some(engine) = self.bridge.read(cx).engine() {
            let vars = engine.variables();
            let plain = move |name: &str| vars.get(name).ok().flatten().and_then(|v| v.value);
            engine.publish_trust().allow(&ask.doc, &plain);
        }
        self.focus_canvas(window, cx);
        match ask.resume {
            Resume::Run(count) => self.run_times(count, cx),
            Resume::RunToHere => self.run_to_selected(cx),
            Resume::UntilCancelled => self.run_until_cancelled(cx),
        }
        cx.notify();
    }

    /// The question, while it is open.
    pub(crate) fn publish_dialog(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Dialog> {
        let held = self
            .dialogs
            .publish
            .open(self.publish_ask.is_some(), window, cx)?;
        let ask = self.publish_ask.as_ref()?;
        let sites = ask.sites.iter().map(|s| {
            div()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(s.clone())
        });
        let yours = graft_core::publish_trust::assets_sent(&ask.doc);
        let yours =
            (!yours.is_empty()).then(|| format!("It sends your asset {}.", yours.join("; ")));
        let files = (!ask.files.is_empty()).then(|| {
            format!(
                "It sends these files, or what it makes of them: {}.",
                ask.files.join("; ")
            )
        });
        Some(
            Dialog::new("publish-ask", format!("Let {} send to these sites?", ask.title), &held)
                .question()
                .text("These addresses came with a file that was not made on this computer. The workflow sends pictures or data over the network. It will contact:")
                .child(div().flex().flex_col().gap(theme::px_space(tk::Space::Xxs)).pl(theme::px_space(tk::Space::S)).children(sites))
                .children(yours.map(|y| div().id("publish-assets").role(Role::Paragraph).aria_label(y.clone()).child(y)))
                .children(files.map(|f| div().id("publish-files").role(Role::Paragraph).aria_label(f.clone()).child(f)))
                .text("A key from Preferences > Variables goes only to the sites its \"Only send to\" names. You are asked once for this workflow, until its addresses change.")
                .cautious(true)
                .cancel("Cancel", cx.listener(|this, _: &(), window, cx| {
                    this.publish_cancel(window, cx);
                }))
                .main("Run", true, cx.listener(|this, _: &(), window, cx| this.publish_allow(window, cx))),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Resume;
    use crate::bridge::EngineBridge;
    use crate::canvas::CanvasOptions;
    use crate::layout_store::LayoutStore;
    use crate::shell::Shell;
    use gpui_kit::component::Root;
    use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
    use graft_core::{Config, LocalEngine};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("graft-publish-{name}-{}", std::process::id()));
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

    fn shell<'a>(
        dir: &Path,
        engine: Arc<LocalEngine>,
        cx: &'a mut TestAppContext,
    ) -> (Entity<Shell>, &'a mut VisualTestContext) {
        cx.executor().allow_parking();
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            crate::actions::install(cx);
            crate::mounts::install(cx);
        });
        let mut shell = None;
        let (_, cx) = cx.add_window_view(|window, cx| {
            let (_, events) = async_channel::unbounded();
            let bridge = cx.new(|cx| EngineBridge::new(Some(engine), Some(events), cx));
            let view = cx.new(|cx| {
                Shell::new(
                    bridge,
                    LayoutStore::in_data_dir(dir),
                    CanvasOptions::default(),
                    window,
                    cx,
                )
            });
            shell = Some(view.clone());
            Root::new(view, window, cx)
        });
        cx.run_until_parked();
        let shell = shell.unwrap();
        // A machine without Python opens the setup dialog at start (CI is one): these tests are about the question.
        let setup = shell.read_with(cx, |s, _| s.setup.clone());
        setup.update(cx, |s, cx| s.close(cx));
        (shell, cx)
    }

    /// A workflow with an HTTP request to a made-up site (nothing is ever sent: only the question is tested).
    fn workflow(id: &str, url: &str) -> String {
        serde_json::json!({
            "format": "graft.graph", "version": 1, "id": id,
            "nodes": {"n1": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": url}}}}
        })
        .to_string()
    }

    #[gpui_kit::test]
    fn a_workflow_from_a_file_asks_once_and_one_made_here_never(cx: &mut TestAppContext) {
        let dir = Dir::new("ask");
        let engine = LocalEngine::start(
            Config {
                data_dir: dir.0.join("data"),
                outputs_dir: dir.0.join("out"),
                ..Config::defaults()
            },
            true,
        )
        .unwrap();
        let (shell, cx) = shell(&dir.0, engine.clone(), cx);
        let open = |cx: &mut VisualTestContext, name: &str, text: String| {
            let path = dir.0.join(name);
            std::fs::write(&path, text).unwrap();
            shell.update(cx, |s, cx| {
                s.graph_do(cx, |c, cx| {
                    c.open_workflow_path(path, cx);
                })
            });
            cx.run_until_parked();
        };
        let gate = |cx: &mut VisualTestContext| {
            shell.update(cx, |s, cx| s.publish_gate(Resume::Run(1), cx))
        };
        let asking = |cx: &mut VisualTestContext| {
            shell.read_with(cx, |s, _| s.publish_ask.as_ref().map(|a| a.sites.clone()))
        };

        // Someone else's workflow (a file this machine never saved): asked about, with the site.
        open(
            cx,
            "theirs.graft",
            workflow(
                "0193c6a8-0000-7000-8000-000000000001",
                "https://api.example.com/upload",
            ),
        );
        assert!(gate(cx), "no question for a workflow from outside");
        assert_eq!(asking(cx), Some(vec!["api.example.com".to_owned()]));
        shell.update_in(cx, |s, window, cx| s.publish_cancel(window, cx));
        assert!(asking(cx).is_none());
        // Allowed once: no question again (a batch, a later run, another picture of it).
        let doc = shell.read_with(cx, |s, cx| s.panels.graph().read(cx).current_workflow().0);
        engine.publish_trust().allow(&doc, &|_| None);
        assert!(!gate(cx) && !gate(cx));

        // A workflow made on this machine never asks, and is remembered as made here.
        engine.publish_trust().saved(
            &graft_graph::GraphDoc::load(&workflow(
                "0193c6a8-0000-7000-8000-000000000002",
                "https://api.example.com/upload",
            ))
            .unwrap(),
        );
        open(
            cx,
            "mine.graft",
            workflow(
                "0193c6a8-0000-7000-8000-000000000002",
                "https://api.example.com/upload",
            ),
        );
        assert!(!gate(cx));
        assert!(asking(cx).is_none());
    }

    /// A workflow from a file that is saved here before its first run still asks, and the question names the host
    /// of the address variable it reads (not only the variable's name).
    #[gpui_kit::test]
    fn a_foreign_workflow_saved_before_its_first_run_still_asks_with_the_host(
        cx: &mut TestAppContext,
    ) {
        let dir = Dir::new("saved");
        let engine = LocalEngine::start(
            Config {
                data_dir: dir.0.join("data"),
                outputs_dir: dir.0.join("out"),
                ..Config::defaults()
            },
            true,
        )
        .unwrap();
        engine
            .variables()
            .set_plain("UP_URL", "https://files.example.net:9000/media?x=1")
            .unwrap();
        let (shell, cx) = shell(&dir.0, engine, cx);
        let path = dir.0.join("theirs.graft");
        std::fs::write(
            &path,
            serde_json::json!({
                "format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-000000000004",
                "nodes": {
                    "n1": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "UP_URL"}}},
                    "n2": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"from": "n1:text"}}}
                }
            })
            .to_string(),
        )
        .unwrap();
        shell.update(cx, |s, cx| {
            s.graph_do(cx, |c, cx| {
                c.open_workflow_path(path.clone(), cx);
            })
        });
        cx.run_until_parked();
        // Saved on this machine before it ever ran.
        shell.update(cx, |s, cx| s.graph_do(cx, |c, cx| c.save_workflow(cx)));
        cx.run_until_parked();
        assert!(
            shell.update(cx, |s, cx| s.publish_gate(Resume::Run(1), cx)),
            "saving made it ours"
        );
        let sites = shell.read_with(cx, |s, _| s.publish_ask.as_ref().map(|a| a.sites.clone()));
        assert_eq!(
            sites,
            Some(vec![
                "files.example.net:9000 (from variable UP_URL)".to_owned()
            ])
        );
    }

    /// Only one dialog shows: while the Python setup dialog is open, a Run from outside does not stack the
    /// publishing question on top of it; the question comes with the next Run once setup is closed.
    #[gpui_kit::test]
    fn the_question_waits_while_the_python_setup_dialog_is_open(cx: &mut TestAppContext) {
        let dir = Dir::new("setup");
        let engine = LocalEngine::start(
            Config {
                data_dir: dir.0.join("data"),
                outputs_dir: dir.0.join("out"),
                ..Config::defaults()
            },
            true,
        )
        .unwrap();
        let (shell, cx) = shell(&dir.0, engine, cx);
        let path = dir.0.join("theirs.graft");
        std::fs::write(
            &path,
            workflow(
                "0193c6a8-0000-7000-8000-000000000005",
                "https://api.example.com/upload",
            ),
        )
        .unwrap();
        shell.update(cx, |s, cx| {
            s.graph_do(cx, |c, cx| {
                c.open_workflow_path(path, cx);
            })
        });
        cx.run_until_parked();
        let setup = shell.read_with(cx, |s, _| s.setup.clone());
        setup.update(cx, |s, cx| s.show(cx));
        assert!(setup.read_with(cx, |s, _| s.is_open()));
        let dialogs = |cx: &mut VisualTestContext| {
            shell.read_with(cx, |s, cx| {
                usize::from(s.publish_ask.is_some()) + usize::from(s.setup.read(cx).is_open())
            })
        };
        // The run is held back (true) and the question is not opened on top of the setup dialog.
        assert!(shell.update(cx, |s, cx| s.publish_gate(Resume::Run(1), cx)));
        assert_eq!(dialogs(cx), 1, "setup and the question both open");
        // Setup closed: the next Run asks.
        setup.update(cx, |s, cx| s.close(cx));
        assert!(shell.update(cx, |s, cx| s.publish_gate(Resume::Run(1), cx)));
        assert_eq!(dialogs(cx), 1);
        assert!(shell.read_with(cx, |s, _| s.publish_ask.is_some()));
    }

    /// What the rows editor saves: the rows text is the node's `fields` input as it was, and the wired values the
    /// rows name get their inputs on the node in the same step.
    #[gpui_kit::test]
    fn saved_rows_set_the_fields_and_add_the_wired_value_inputs(cx: &mut TestAppContext) {
        let dir = Dir::new("rows");
        let engine = LocalEngine::start(
            Config {
                data_dir: dir.0.join("data"),
                outputs_dir: dir.0.join("out"),
                ..Config::defaults()
            },
            true,
        )
        .unwrap();
        let (shell, cx) = shell(&dir.0, engine, cx);
        let path = dir.0.join("rows.graft");
        std::fs::write(
            &path,
            workflow(
                "0193c6a8-0000-7000-8000-000000000003",
                "https://api.example.com",
            ),
        )
        .unwrap();
        shell.update(cx, |s, cx| {
            s.graph_do(cx, |c, cx| {
                c.open_workflow_path(path, cx);
            })
        });
        cx.run_until_parked();
        let rows = r#"[{"name":"title","value":"{0}","kind":"text"},{"name":"tags","value":"{1}","kind":"list"},{"name":"on","value":"yes","kind":"yes-no"}]"#;
        let target = crate::canvas::InputTarget {
            node: "n1".into(),
            port: "fields".into(),
        };
        shell.update(cx, |s, cx| {
            s.graph_do(cx, |c, cx| c.apply_fields(&target, rows.to_owned(), cx))
        });
        cx.run_until_parked();
        let doc = shell.read_with(cx, |s, cx| s.panels.graph().read(cx).active_graph());
        let inputs = &doc.nodes.values().next().unwrap().inputs;
        assert_eq!(
            inputs.get(&graft_types::PortName::new("fields")),
            Some(&graft_graph::Input::Const {
                value: serde_json::Value::String(rows.to_owned())
            })
        );
        assert!(
            inputs.contains_key(&graft_types::PortName::new("values.0"))
                && inputs.contains_key(&graft_types::PortName::new("values.1")),
            "{inputs:?}"
        );
        assert!(!inputs.contains_key(&graft_types::PortName::new("values.2")));
    }
}
