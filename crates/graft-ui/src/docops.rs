//! Shell commands that work on whole documents: open (graph files, PNGs with an embedded graph,
//! workflow bundles), import from PNG, export a bundle and Validate (Run and Stop are `batch`).

use gpui_kit::*;
use graft_core::{CoreError, DocSource, EngineApi};
use graft_graph::GraphDoc;
use std::path::{Path, PathBuf};

use crate::bridge::Severity;
use crate::file_dialog::{self, Purpose};
use crate::panels::PanelKind;
use crate::rt;
use crate::shell::Shell;
use crate::viewer::png_meta::read_png_meta;

thread_local! {
    /// A preset for the export target: neither a test nor the headless compositor has a file dialog.
    static EXPORT_TARGET: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

#[cfg(any(test, feature = "dev"))]
pub(crate) fn preset_export_target(path: PathBuf) {
    EXPORT_TARGET.set(Some(path));
}

fn extension(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

impl Shell {
    pub(crate) fn tell(&mut self, text: impl Into<SharedString>, cx: &mut Context<Self>) {
        let text = text.into();
        if self.canvas_covered() {
            self.tell_over_start(text.clone(), cx);
        }
        self.graph_do(cx, |c, cx| c.tell(text, cx));
    }

    /// The start screen covers the canvas toast: the notice shows over the start screen for as long.
    fn tell_over_start(&mut self, text: SharedString, cx: &mut Context<Self>) {
        self.start_notice.0 += 1;
        self.start_notice.1 = Some(text);
        let seq = self.start_notice.0;
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(graft_tokens::timing::TOAST)
                .await;
            this.update(cx, |shell, cx| {
                if shell.start_notice.0 == seq {
                    shell.start_notice.1 = None;
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    /// The notice over the start screen, which covers the canvas.
    pub(crate) fn start_notice_toast(&self) -> Option<AnyElement> {
        let text = self
            .start_notice
            .1
            .clone()
            .filter(|_| self.canvas_covered())?;
        Some(crate::canvas::notice_toast(
            text,
            crate::theme::px_space(graft_tokens::Space::L),
        ))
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
                Err(e) => this.failed("Could not open the bundle", &e, cx),
            },
        );
    }

    /// File > Import…: a workflow made in ComfyUI, or a picture that carries one.
    pub(crate) fn import_dialog(&mut self, cx: &mut Context<Self>) {
        let dir = self.panels.graph().read(cx).workflow_dir();
        let chosen = file_dialog::open_files(Purpose::Import, false, &dir, cx);
        cx.spawn(async move |this, cx| {
            if let Some(paths) = chosen.await
                && let Some(path) = paths.into_iter().next()
            {
                this.update(cx, |shell, cx| shell.open_any(path, cx)).ok();
            }
        })
        .detach();
    }

    /// The graph a Graft PNG carries opens as a new workflow.
    pub(crate) fn import_png(&mut self, path: &Path, cx: &mut Context<Self>) {
        // No Graft graph: the canvas reads another tool's settings or says what the PNG is (lane UIQ).
        if read_png_meta(path).is_ok_and(|m| m.graph.is_none()) {
            self.graph_do(cx, |c, cx| c.import_image_settings(path, cx));
            return;
        }
        let graph = read_png_meta(path)
            .map_err(|e| e.to_string())
            .and_then(|m| m.graph.ok_or_else(|| "it carries no workflow".to_owned()))
            .and_then(|t| GraphDoc::load(&t).map_err(|e| e.to_string()));
        match graph {
            Ok(doc) => self.graph_do(cx, |c, cx| {
                c.flag_outside(&doc);
                c.open_workflow(doc, None, cx)
            }),
            Err(e) => {
                let name = path.file_name().unwrap_or(path.as_os_str());
                let what = format!("Could not import {}", name.to_string_lossy());
                self.failed(&what, &e, cx)
            }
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
        let at = window.mouse_position();
        // On an input they are for it, whatever a picture carries.
        let graph = self.panels.graph().clone();
        if graph.update(cx, |canvas, cx| canvas.drop_on_input(paths, at, window, cx)) {
            return;
        }
        let mut rest = Vec::new();
        for path in paths {
            let ext = extension(path);
            let has_graph = ext == "png" && read_png_meta(path).is_ok_and(|m| m.graph.is_some());
            if has_graph
                || ext == "zip"
                || graft_types::docfile::is_workflow_file(path)
                || (ext == "json" && !crate::media::material::load::is_material(path))
            {
                self.open_any(path.clone(), cx);
            } else {
                rest.push(path.clone());
            }
        }
        // The canvas takes what it handles (images become nodes); the outputs panel gets the rest.
        let rest = self
            .panels
            .graph()
            .update(cx, |canvas, cx| canvas.drop_files(rest, at, cx));
        if !rest.is_empty() {
            self.show_panel(PanelKind::Outputs, window, cx);
            self.panels.drop_files(&rest, cx);
        }
    }

    /// File > Export Workflow: the document and every input file it names, as a .zip.
    pub(crate) fn export_workflow(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.export_workflow_with(false, window, cx);
    }

    /// File > Export Workflow (with plugin sources when `vendor`: for when a repository cannot be
    /// reached; the app asks before it uses one).
    /// One that uses assets asks first which of them go along.
    pub(crate) fn export_workflow_with(
        &mut self,
        vendor: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let canvas = self.panels.graph().read(cx);
        let mut graph = (*canvas.active_graph()).clone();
        graph.drop_unused_assets();
        let folder = canvas.workflow_folder();
        if graph.assets.is_empty() || self.bridge.read(cx).engine().is_none() {
            return self.export_with(vendor, Vec::new(), cx);
        }
        let me = cx.weak_entity();
        window.defer(cx, move |window, cx| {
            let folder = folder.as_deref();
            crate::assets_tab::share::ask(&graph.assets, folder, window, cx, move |out, _, cx| {
                me.update(cx, |this, cx| this.export_with(vendor, out, cx))
                    .ok();
            });
        });
    }

    /// `leave`: the assets that stay out.
    fn export_with(&mut self, vendor: bool, leave: Vec<String>, cx: &mut Context<Self>) {
        let preset = EXPORT_TARGET.with_borrow(Clone::clone);
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("Exporting a workflow needs the engine.", cx);
            return;
        };
        let mut graph = (*self.panels.graph().read(cx).active_graph()).clone();
        crate::models::downloads::stamp_models(&engine, &mut graph);
        // The document that is written has no folder: files the workflow brought along are named in full.
        if let Some(folder) = self.panels.graph().read(cx).workflow_folder() {
            let files = graph.assets.values_mut().flat_map(|b| &mut b.files);
            for path in files.filter_map(|f| f.path.as_mut()) {
                *path = folder.join(&*path).to_string_lossy().into_owned();
            }
        }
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
                            assets: Some(true),
                            leave_assets: leave,
                        },
                    )
                    .await;
                engine.close_document(&doc).ok();
                report.map(|_| target)
            });
            if let Ok(result) = done.recv().await {
                this.update(cx, |shell, cx| match result {
                    Ok(target) => shell.tell(format!("Exported to {}", target.display()), cx),
                    Err(e) => shell.failed("Could not export the workflow", &e, cx),
                })
                .ok();
            }
        })
        .detach();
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
                    Err(e) => return this.failed("Could not check the workflow", &e, cx),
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
}
