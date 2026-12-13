//! Shell commands that work on whole documents: open (graph files, PNGs with an embedded graph,
//! workflow bundles), import from PNG, export a bundle, and Run / Cancel for the active workflow.

use gpui_kit::*;
use graft_core::{CoreError, DocSource, EngineApi, RunRequest, RunTargets};
use graft_graph::{GraphDoc, Origin};
use std::path::{Path, PathBuf};

use crate::bridge::Severity;
use crate::file_dialog::{self, Purpose};
use crate::panels::PanelKind;
use crate::rt;
use crate::shell::Shell;
use crate::viewer::png_meta::read_png_meta;

/// A dev preset for the export target (the headless compositor has no file dialog).
static EXPORT_TARGET: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

#[cfg(feature = "dev")]
pub(crate) fn preset_export_target(path: PathBuf) {
    EXPORT_TARGET.set(path).ok();
}

fn extension(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

impl Shell {
    pub(crate) fn tell(&mut self, text: impl Into<SharedString>, cx: &mut Context<Self>) {
        let text = text.into();
        self.graph_do(cx, |c, cx| c.tell(text, cx));
    }

    /// File > Open: pick files (graphs, PNGs, bundles) and open each in a tab.
    pub(crate) fn open_dialog(&mut self, cx: &mut Context<Self>) {
        let dir = crate::start::open_dir(self.panels.graph().read(cx).workflow_dir());
        let chosen = file_dialog::open_files(Purpose::OpenWorkflow, true, &dir, cx);
        cx.spawn(async move |this, cx| {
            if let Some(paths) = chosen.await {
                this.update(cx, |shell, cx| {
                    for path in paths {
                        shell.open_any(path, cx);
                    }
                })
                .ok();
            }
        })
        .detach();
    }

    /// Opens one file by what it is: a workflow bundle (.zip) through the engine, a PNG with an
    /// embedded graph, or a graph file.
    pub(crate) fn open_any(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        match extension(&path).as_str() {
            "zip" => self.open_bundle(path, cx),
            "png" => self.import_png(&path, cx),
            _ => self.graph_do(cx, |c, cx| {
                c.open_workflow_path(path, cx);
            }),
        }
    }

    /// A folder beside the bundle for its unpacked files: the bundle's name, then `-2`, `-3`, ...
    fn bundle_dest(zip: &Path) -> PathBuf {
        let name = zip
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "workflow".into());
        let stem = name
            .strip_suffix(".zip")
            .or_else(|| name.strip_suffix(".ZIP"))
            .unwrap_or(&name);
        let stem = stem.strip_suffix(".graft").unwrap_or(stem).to_owned();
        let parent = zip.parent().unwrap_or(Path::new("."));
        let mut dest = parent.join(&stem);
        let mut n = 2;
        while dest.exists() {
            dest = parent.join(format!("{stem}-{n}"));
            n += 1;
        }
        dest
    }

    /// A workflow bundle: the engine unpacks it beside the zip and the workflow opens from the
    /// unpacked folder, so its input files resolve next to the document.
    fn open_bundle(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("Opening a workflow bundle needs the engine.", cx);
            return;
        };
        rt::call(
            cx,
            async move {
                let dest = Self::bundle_dest(&path);
                engine.import_workflow(path, Some(dest.clone())).await?;
                Ok::<_, graft_core::CoreError>(dest.join(graft_core::bundle::BUNDLE_DOC))
            },
            |this, result, cx| match result {
                Ok(doc_path) => this.graph_do(cx, |c, cx| {
                    c.open_workflow_path(doc_path, cx);
                }),
                Err(e) => this.tell(format!("Could not open the bundle: {e}"), cx),
            },
        );
    }

    /// File > Import Workflow from PNG.
    pub(crate) fn import_png_dialog(&mut self, cx: &mut Context<Self>) {
        let dir = self.panels.graph().read(cx).workflow_dir();
        let chosen = file_dialog::open_files(Purpose::OpenPng, false, &dir, cx);
        cx.spawn(async move |this, cx| {
            if let Some(paths) = chosen.await
                && let Some(path) = paths.into_iter().next()
            {
                this.update(cx, |shell, cx| shell.import_png(&path, cx))
                    .ok();
            }
        })
        .detach();
    }

    /// The graph a Graft PNG carries opens as a new workflow.
    pub(crate) fn import_png(&mut self, path: &Path, cx: &mut Context<Self>) {
        let graph = read_png_meta(path)
            .map_err(|e| e.to_string())
            .and_then(|m| m.graph.ok_or_else(|| "it carries no workflow".to_owned()))
            .and_then(|t| GraphDoc::load(&t).map_err(|e| e.to_string()));
        match graph {
            Ok(doc) => self.graph_do(cx, |c, cx| c.open_workflow(doc, None, cx)),
            Err(e) => self.tell(format!("Could not import {}: {e}", path.display()), cx),
        }
    }

    /// Files dropped on the window: graphs and PNGs with a workflow open tabs, the rest goes to the
    /// output viewer.
    pub(crate) fn drop_paths(
        &mut self,
        paths: &[PathBuf],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let mut rest = Vec::new();
        for path in paths {
            let ext = extension(path);
            let has_graph = ext == "png" && read_png_meta(path).is_ok_and(|m| m.graph.is_some());
            if has_graph
                || ext == "zip"
                || graft_types::docfile::is_workflow_file(path)
                || ext == "json"
            {
                self.open_any(path.clone(), cx);
            } else {
                rest.push(path.clone());
            }
        }
        if !rest.is_empty() {
            self.show_panel_pub(PanelKind::Outputs, window, cx);
            self.panels.drop_files(&rest, cx);
        }
    }

    /// File > Export Workflow: the document and every input file it names, as a .zip.
    pub(crate) fn export_workflow(&mut self, cx: &mut Context<Self>) {
        self.export_workflow_with(false, cx);
    }

    /// File > Export Workflow (with plugin sources when `vendor`: the bundle then opens and installs
    /// its git plugins without a network).
    pub(crate) fn export_workflow_with(&mut self, vendor: bool, cx: &mut Context<Self>) {
        let preset = EXPORT_TARGET.get().cloned();
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("Exporting a workflow needs the engine.", cx);
            return;
        };
        let graph = (*self.panels.graph().read(cx).active_graph()).clone();
        let name = format!("{}.zip", self.panels.graph().read(cx).workflow_title());
        let dir = self.panels.graph().read(cx).workflow_dir();
        let chosen = preset
            .is_none()
            .then(|| file_dialog::save_file(Purpose::SaveBundle, &dir, &name, cx));
        cx.spawn(async move |this, cx| {
            let target = match (preset, chosen) {
                (Some(target), _) => target,
                (None, Some(chosen)) => match chosen.await {
                    Some(target) => target,
                    _ => return,
                },
                (None, None) => return,
            };
            let done = rt::spawn(async move {
                let doc = engine.open_document(DocSource::Json { graph }).await?;
                let report = engine
                    .export_workflow_with(
                        doc.clone(),
                        target.clone(),
                        graft_core::ExportOptions {
                            vendor_plugins: vendor,
                        },
                    )
                    .await;
                engine.close_document(&doc).ok();
                report.map(|_| target)
            });
            if let Ok(result) = done.recv().await {
                this.update(cx, |shell, cx| match result {
                    Ok(target) => shell.tell(format!("Exported to {}", target.display()), cx),
                    Err(e) => shell.tell(format!("Export failed: {e}"), cx),
                })
                .ok();
            }
        })
        .detach();
    }

    /// The Run button and Ctrl+Enter: queue the active workflow.
    pub(crate) fn run_graph(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        // Nothing feeds an output node: the engine would queue a job that runs no node and says nothing.
        if !self.panels.graph().read(cx).runs_anything() {
            self.tell("Nothing to run: add a Save or Preview node", cx);
            return;
        }
        // The workflow on screen claims the jobs this Run starts (their events show on its tab).
        let ticket = self
            .panels
            .graph()
            .update(cx, |canvas, _| canvas.begin_run());
        self.blocked = None;
        let title = ticket.title;
        let req = RunRequest {
            source: ticket.source,
            inputs: Default::default(),
            set: Vec::new(),
            targets: RunTargets::AllOutputs,
            count: 1,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            origin: Origin::Ui,
        };
        rt::call(
            cx,
            async move { engine.run(req).await },
            move |this, result, cx| match result {
                Ok(jobs) => {
                    this.panels
                        .graph()
                        .update(cx, |canvas, _| canvas.run_accepted(&jobs));
                    this.bridge
                        .update(cx, |b, cx| b.name_jobs(&jobs, &title, cx));
                    // Queue Another Run adds to the jobs Cancel Run stops; finished ones are dropped.
                    let board = this.bridge.read(cx).board();
                    this.jobs.retain(|j| board.job(j).is_none_or(|r| r.live()));
                    this.jobs.extend(jobs);
                }
                Err(e) => {
                    this.panels
                        .graph()
                        .update(cx, |canvas, _| canvas.run_refused());
                    let block = match &e {
                        CoreError::Invalid { diagnostics } => this
                            .panels
                            .graph()
                            .update(cx, |canvas, cx| canvas.run_blocked(diagnostics, cx)),
                        _ => None,
                    };
                    match block {
                        // A needed node lacks an input (or has another error): one status line, the details in the Log.
                        Some(block) => {
                            this.bridge.update(cx, |b, cx| {
                                b.note(
                                    Severity::Error,
                                    "run",
                                    format!("Not run: {}", block.text),
                                    cx,
                                );
                                for line in &block.details {
                                    b.note(Severity::Info, "run", line.clone(), cx);
                                }
                            });
                            this.blocked = Some(block);
                            cx.notify();
                        }
                        None => this.tell(format!("Not run: {e}"), cx),
                    }
                }
            },
        );
    }

    /// Graph > Validate: the checks Run makes (types, links, models, files), without running. Errors take the
    /// status line a refused Run takes (a click pans to the node), every diagnostic goes to the Log.
    pub(crate) fn validate_graph(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        let source = self.panels.graph().read(cx).validate_source();
        rt::call(
            cx,
            async move { engine.validate(source).await },
            |this, result, cx| {
                let diagnostics = match result {
                    Ok(d) => d,
                    Err(CoreError::Invalid { diagnostics }) => diagnostics,
                    Err(e) => return this.tell(format!("Could not validate: {e}"), cx),
                };
                let block = this
                    .panels
                    .graph()
                    .update(cx, |canvas, cx| canvas.run_blocked(&diagnostics, cx));
                let canvas = this.panels.graph().read(cx);
                let warnings: Vec<String> = diagnostics
                    .0
                    .iter()
                    .filter(|d| d.severity == graft_graph::Severity::Warning)
                    .map(|d| canvas.diagnostic_line(d).1)
                    .collect();
                this.bridge.update(cx, |b, cx| {
                    if let Some(block) = &block {
                        b.note(
                            Severity::Error,
                            "validate",
                            format!("Validate: {}", block.text),
                            cx,
                        );
                        for line in &block.details {
                            b.note(Severity::Info, "validate", line.clone(), cx);
                        }
                    }
                    for line in &warnings {
                        b.note(Severity::Warn, "validate", line.clone(), cx);
                    }
                });
                this.blocked = block;
                let warnings = warnings.len();
                if this.blocked.is_none() {
                    let plural = if warnings == 1 { "" } else { "s" };
                    this.tell(
                        if warnings == 0 {
                            "Validate: no problems found.".to_owned()
                        } else {
                            format!(
                                "Validate: no errors, {warnings} warning{plural} (see the Log)."
                            )
                        },
                        cx,
                    );
                }
                cx.notify();
            },
        );
    }

    /// Stops the jobs the Run button started that are still queued or running.
    pub(crate) fn cancel_run(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let board = self.bridge.read(cx).board();
        let live: Vec<_> = std::mem::take(&mut self.jobs)
            .into_iter()
            .filter(|j| board.job(j).is_none_or(|r| r.live()))
            .collect();
        for job in live {
            let engine = engine.clone();
            rt::call(
                cx,
                async move { engine.cancel(job).await },
                |this, result, cx| {
                    if let Err(e) = result {
                        this.tell(format!("Could not cancel: {e}"), cx);
                    }
                },
            );
        }
    }
}
