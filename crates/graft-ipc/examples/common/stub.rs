//! An in-memory engine for the IPC and MCP examples: documents, runs, models and approvals answer
//! with plausible data; plugin, bundle and download calls say the stub does not do them.

use graft_core::graph::{
    Applied, ChangeSet, Diagnostics, GraphDoc, Item, Origin, Revision, SelectOp, Selection,
    Transaction,
};
use graft_core::*;
use graft_engine::{ErrorSummary, RunEvent};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

struct Doc {
    graph: GraphDoc,
    revision: Revision,
    path: Option<PathBuf>,
    dirty: bool,
    selection: Selection,
}

#[derive(Default)]
struct State {
    docs: BTreeMap<DocId, Doc>,
    jobs: BTreeMap<JobId, JobSnapshot>,
    subscribers: Vec<async_channel::Sender<EngineEvent>>,
    counter: u64,
}

/// Documents live in memory; a `run` takes a few steps per node and writes a small PNG per job.
pub struct StubEngine {
    pub headless: bool,
    out_dir: PathBuf,
    step_delay: Duration,
    state: Mutex<State>,
    me: std::sync::Weak<StubEngine>,
}

fn unsupported(what: &str) -> CoreError {
    CoreError::Other {
        message: format!("the stub engine does not do {what}"),
    }
}

impl StubEngine {
    pub fn new(out_dir: &Path, headless: bool) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            headless,
            out_dir: out_dir.to_path_buf(),
            step_delay: Duration::from_millis(120),
            state: Mutex::default(),
            me: me.clone(),
        })
    }

    fn emit(&self, event: EngineEvent) {
        self.state
            .lock()
            .expect("state")
            .subscribers
            .retain(|s| s.try_send(event.clone()).is_ok());
    }

    fn graph_json(id: &str, title: &str) -> GraphDoc {
        let json = serde_json::json!({
            "format": "graft.graph", "version": 1, "id": id,
            "meta": {"title": title}, "nodes": {}
        });
        serde_json::from_value(json).expect("a minimal graph document parses")
    }

    fn doc_or<T>(&self, doc: &DocId, f: impl FnOnce(&mut Doc) -> T) -> Result<T> {
        let mut st = self.state.lock().expect("state");
        st.docs
            .get_mut(doc)
            .map(f)
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })
    }

    /// A graph whose title mentions "effect" needs approval for a side-effect node first, so clients
    /// can be shown both the headless denial and the attached request.
    async fn approval_gate(
        &self,
        job: &JobId,
        title: &str,
        origin: Origin,
    ) -> Option<ErrorSummary> {
        if !title.contains("effect") {
            return None;
        }
        let kind = ApprovalKind::SideEffect {
            node: "n_post".into(),
            effect: "post".into(),
            sites: Vec::new(),
            files: Vec::new(),
            at_run: false,
        };
        let req = ApprovalRequest {
            id: format!("approval-{}", job.0),
            summary: "n_post has a side effect (post) and this run asks to perform it".into(),
            kind,
            details: serde_json::Value::Null,
            origin,
        };
        self.emit(EngineEvent::ApprovalRequested { req: req.clone() });
        let id = req.id.clone();
        let decision = self
            .request_approval(req)
            .await
            .unwrap_or(ApprovalDecision::Denied {
                reason: Some("approval failed".into()),
            });
        self.emit(EngineEvent::ApprovalResolved {
            id,
            decision: decision.clone(),
        });
        match decision {
            ApprovalDecision::Approved { .. } => None,
            ApprovalDecision::Denied { reason } => Some(ErrorSummary {
                node: Some("detect".into()),
                kind: "approval_denied".into(),
                message: reason.unwrap_or_else(|| "not approved".into()),
                detail: None,
                fix: None,
            }),
        }
    }

    async fn simulate(
        self: Arc<Self>,
        job: JobId,
        title: String,
        origin: Origin,
        nodes: Vec<String>,
    ) {
        let total = 5u32;
        self.emit(EngineEvent::Run {
            run: RunEvent::JobStarted { job: job.clone() },
        });
        if let Some(error) = self.approval_gate(&job, &title, origin).await {
            self.update_job(&job, |j| {
                j.status = JobStatus::Failed;
                j.error = Some(error.clone());
            });
            self.emit(EngineEvent::Run {
                run: RunEvent::JobFinished {
                    job,
                    status: JobStatus::Failed,
                    outputs: vec![],
                    error: Some(error),
                },
            });
            return;
        }
        for node in &nodes {
            for step in 1..=total {
                tokio::time::sleep(self.step_delay).await;
                if self
                    .state
                    .lock()
                    .expect("state")
                    .jobs
                    .get(&job)
                    .is_none_or(|j| j.status == JobStatus::Cancelled)
                {
                    return;
                }
                let state = NodeRunState::Running {
                    step,
                    total,
                    activity: "sampling".into(),
                };
                self.update_job(&job, |j| {
                    j.status = JobStatus::Running;
                    j.current = Some(node.clone());
                    j.nodes.insert(node.clone(), state.clone());
                });
                self.emit(EngineEvent::Run {
                    run: RunEvent::NodeProgress {
                        job: job.clone(),
                        node: node.clone(),
                        step,
                        total,
                        activity: "sampling".into(),
                        message: None,
                    },
                });
            }
            self.update_job(&job, |j| {
                j.nodes.insert(node.clone(), NodeRunState::Done { ms: 600 });
            });
        }
        let output = self.write_png(&job);
        let outputs: Vec<OutputRecord> = output.into_iter().collect();
        self.update_job(&job, |j| {
            j.status = JobStatus::Succeeded;
            j.current = None;
            j.outputs = outputs.clone();
        });
        self.emit(EngineEvent::Run {
            run: RunEvent::JobFinished {
                job,
                status: JobStatus::Succeeded,
                outputs,
                error: None,
            },
        });
    }

    fn update_job(&self, job: &JobId, f: impl FnOnce(&mut JobSnapshot)) {
        if let Some(j) = self.state.lock().expect("state").jobs.get_mut(job)
            && j.status != JobStatus::Cancelled
        {
            f(j);
        }
    }

    /// A 64 x 64 gradient, so get_outputs has a real image to return.
    fn write_png(&self, job: &JobId) -> Option<OutputRecord> {
        std::fs::create_dir_all(&self.out_dir).ok()?;
        let path = self.out_dir.join(format!("{}.png", job.0));
        let (w, h) = (64u32, 64u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.extend([(x * 4) as u8, (y * 4) as u8, 160]);
            }
        }
        let file = std::fs::File::create(&path).ok()?;
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().ok()?.write_image_data(&rgb).ok()?;
        let bytes = std::fs::metadata(&path).ok()?.len();
        Some(OutputRecord {
            job: job.clone(),
            node: "save".into(),
            port: "image".into(),
            index: 0,
            manifest: path.with_extension("png.graft-manifest.json"),
            path,
            mime: "image/png".into(),
            text: None,
            bytes,
            width: Some(w),
            height: Some(h),
            duration_ms: None,
            meta: serde_json::json!({"mime": "image/png", "width": w, "height": h}),
            kind: OutputKind::Saved,
            removed: false,
        })
    }
}

#[async_trait::async_trait]
impl EngineApi for StubEngine {
    async fn asset_report(&self, _: RunRequest) -> Result<AssetReport> {
        Ok(AssetReport::default())
    }
    async fn asset_call(&self, _: types::AssetCall) -> Result<types::AssetReply> {
        Ok(types::AssetReply::List(types::AssetList::default()))
    }
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>> {
        let all = [
            ("graft.core@1.0/Sampler", "Sampler", "sampling"),
            ("graft.core@1.0/SaveImage", "Save Image", "output"),
        ];
        Ok(all
            .iter()
            .filter(|(ty, title, _)| {
                q.query.is_empty()
                    || ty.to_lowercase().contains(&q.query.to_lowercase())
                    || title.to_lowercase().contains(&q.query.to_lowercase())
            })
            .map(|(ty, title, category)| NodeSummary {
                ty: (*ty).into(),
                title: (*title).into(),
                category: (*category).into(),
                description: "stub node".into(),
                signature: "image: Image -> ()".into(),
                aliases: Vec::new(),
            })
            .collect())
    }
    async fn describe_node(&self, ty: types::NodeTypeRef) -> Result<types::NodeSpec> {
        Err(CoreError::UnknownNodeType { ty: ty.to_string() })
    }
    async fn list_documents(&self) -> Result<Vec<DocInfo>> {
        let st = self.state.lock().expect("state");
        Ok(st
            .docs
            .iter()
            .enumerate()
            .map(|(i, (id, d))| DocInfo {
                doc: id.clone(),
                title: d.graph.meta.title.clone(),
                path: d.path.clone(),
                revision: d.revision,
                dirty: d.dirty,
                active: i == 0,
                recipe: None,
            })
            .collect())
    }
    async fn open_document(&self, src: DocSource) -> Result<DocId> {
        let (graph, path) = match src {
            DocSource::New { title } => {
                let n = self.state.lock().expect("state").counter;
                (
                    StubEngine::graph_json(&format!("stub-graph-{n}"), &title),
                    None,
                )
            }
            DocSource::Json { graph } => (graph, None),
            DocSource::Path { path } | DocSource::Png { path } => {
                let title = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let n = self.state.lock().expect("state").counter;
                // A readable graph file is loaded as it is; anything else opens as an empty graph.
                let loaded = std::fs::read(&path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<GraphDoc>(&b).ok());
                (
                    loaded.unwrap_or_else(|| {
                        StubEngine::graph_json(&format!("stub-graph-{n}"), &title)
                    }),
                    Some(path),
                )
            }
        };
        let id = {
            let mut st = self.state.lock().expect("state");
            st.counter += 1;
            let id = DocId(format!("doc-{}", st.counter));
            st.docs.insert(
                id.clone(),
                Doc {
                    graph,
                    revision: 0,
                    path,
                    dirty: false,
                    selection: Selection::default(),
                },
            );
            id
        };
        self.emit(EngineEvent::DocOpened { doc: id.clone() });
        Ok(id)
    }
    async fn save_document(&self, doc: DocId, path: Option<PathBuf>) -> Result<PathBuf> {
        self.doc_or(&doc, |d| {
            let target = path
                .or_else(|| d.path.clone())
                .unwrap_or_else(|| PathBuf::from("untitled.graft"));
            d.path = Some(target.clone());
            d.dirty = false;
            target
        })
    }
    async fn get_graph(&self, doc: DocId) -> Result<(Revision, GraphDoc)> {
        self.doc_or(&doc, |d| (d.revision, d.graph.clone()))
    }
    async fn edit_graph(
        &self,
        doc: DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<Applied> {
        let label = tx.label.clone();
        let applied = self.doc_or(&doc, |d| {
            if base.is_some_and(|b| b != d.revision) {
                return Err(CoreError::Other {
                    message: format!(
                        "stale base revision {base:?}, document is at {}",
                        d.revision
                    ),
                });
            }
            let (graph, id_map) = apply_simple_ops(&d.graph, &tx);
            d.graph = graph;
            d.revision += 1;
            d.dirty = true;
            Ok(Applied {
                revision: d.revision,
                inverse: Transaction::default(),
                id_map,
                changes: ChangeSet::default(),
                diagnostics: vec![],
                fitting: vec![],
                edit: None,
                summary: None,
            })
        })??;
        self.emit(EngineEvent::DocChanged {
            doc,
            revision: applied.revision,
            origin,
            label,
            changes: applied.changes.clone(),
        });
        Ok(applied)
    }
    async fn set_selection(&self, doc: DocId, op: SelectOp, _origin: Origin) -> Result<Selection> {
        let sel = self.doc_or(&doc, |d| {
            let items: Vec<Item> = match &op {
                SelectOp::Set(i) | SelectOp::Add(i) => i.clone(),
                _ => vec![],
            };
            match op {
                SelectOp::Set(_) => {
                    d.selection = Selection {
                        primary: items.first().cloned(),
                        items: items.into_iter().collect(),
                    }
                }
                SelectOp::Add(_) => d.selection.items.extend(items),
                SelectOp::Remove(i) => i.iter().for_each(|x| {
                    d.selection.items.remove(x);
                }),
                SelectOp::Clear => d.selection = Selection::default(),
                SelectOp::Toggle(_) | SelectOp::All(_) => {}
            }
            d.selection.clone()
        })?;
        self.emit(EngineEvent::SelectionChanged { doc });
        Ok(sel)
    }
    async fn undo(&self, doc: DocId, _origin: Origin) -> Result<Option<Revision>> {
        self.doc_or(&doc, |d| {
            (d.revision > 0).then(|| {
                d.revision -= 1;
                d.revision
            })
        })
    }
    async fn redo(&self, doc: DocId, _origin: Origin) -> Result<Option<Revision>> {
        self.doc_or(&doc, |_| None)
    }
    async fn validate(&self, _src: GraphSource) -> Result<Diagnostics> {
        Ok(Diagnostics::default())
    }
    async fn run(&self, req: RunRequest) -> Result<Vec<JobId>> {
        let mut title = match &req.source {
            GraphSource::Doc { doc } => self.doc_or(doc, |d| d.graph.meta.title.clone())?,
            GraphSource::Graph { graph, .. } => graph.meta.title.clone(),
            GraphSource::Recipe { slug } => slug.clone(),
        };
        if !req.inputs.is_empty() {
            title = format!(
                "{title} (inputs: {})",
                serde_json::to_string(&req.inputs).unwrap_or_default()
            );
        }
        let nodes: Vec<String> = vec!["sampler".into(), "decode".into()];
        let mut jobs = Vec::new();
        for _ in 0..req.count.max(1) {
            let job = {
                let mut st = self.state.lock().expect("state");
                st.counter += 1;
                let job = JobId(format!("job-{}", st.counter));
                let snap = JobSnapshot {
                    job: job.clone(),
                    status: JobStatus::Queued,
                    graph_title: title.clone(),
                    nodes: nodes
                        .iter()
                        .map(|n| (n.clone(), NodeRunState::Queued))
                        .collect(),
                    current: None,
                    eta_ms: None,
                    error: None,
                    outputs: vec![],
                    info: Default::default(),
                    paused: None,
                    held: vec![],
                    not_run: vec![],
                    values: Default::default(),
                    elapsed_ms: None,
                };
                st.jobs.insert(job.clone(), snap);
                job
            };
            let queued = RunEvent::JobQueued {
                job: job.clone(),
                batch: None,
            };
            self.emit(EngineEvent::Run { run: queued });
            let me = self.me.upgrade().expect("alive while serving");
            tokio::spawn(StubEngine::simulate(
                me,
                job.clone(),
                title.clone(),
                req.origin.clone(),
                nodes.clone(),
            ));
            jobs.push(job);
        }
        Ok(jobs)
    }
    async fn cancel(&self, job: JobId) -> Result<()> {
        let mut st = self.state.lock().expect("state");
        let snap = st
            .jobs
            .get_mut(&job)
            .ok_or(CoreError::UnknownJob { job: job.clone() })?;
        if matches!(snap.status, JobStatus::Queued | JobStatus::Running) {
            snap.status = JobStatus::Cancelled;
        }
        Ok(())
    }
    async fn job_status(&self, job: JobId) -> Result<JobSnapshot> {
        self.state
            .lock()
            .expect("state")
            .jobs
            .get(&job)
            .cloned()
            .ok_or(CoreError::UnknownJob { job })
    }
    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>> {
        self.job_status(job).await.map(|j| j.outputs)
    }
    async fn list_outputs(&self, _: OutputQuery) -> Result<OutputsPage> {
        Ok(OutputsPage::default())
    }
    async fn mark_outputs(&self, _: Vec<PathBuf>, _: Option<OutputMark>) -> Result<()> {
        Ok(())
    }
    async fn storage(&self) -> Result<StorageState> {
        Ok(StorageState::default())
    }
    async fn clear_storage(&self, _: StoragePart) -> Result<StorageCleared> {
        Ok(StorageCleared::default())
    }
    async fn details_files(&self, set: Option<bool>) -> Result<bool> {
        Ok(set.unwrap_or_default())
    }
    async fn queue(&self, _: QueueAction, _: Origin) -> Result<QueueStatus> {
        Ok(QueueStatus::default())
    }
    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>> {
        Ok(stub_models()
            .into_iter()
            .filter(|m| {
                q.kind
                    .as_ref()
                    .is_none_or(|k| m.detected.kind.as_str() == k)
            })
            .collect())
    }
    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>> {
        Ok(vec![stub_recipe()])
    }
    async fn list_variables(&self) -> Result<Vec<graft_core::VariableName>> {
        Ok(Vec::new())
    }
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision> {
        if self.headless {
            return Ok(ApprovalDecision::Denied {
                reason: Some(format!(
                    "{}: not approved. Approve it once in the Graft app with \"remember\", or pass --approve {} to graft run",
                    req.summary,
                    req.kind.tag().as_str()
                )),
            });
        }
        Ok(ApprovalDecision::Approved { remember: false })
    }
    async fn close_document(&self, _doc: DocId) -> Result<()> {
        Err(unsupported("close_document"))
    }
    async fn set_active_document(&self, _doc: DocId) -> Result<()> {
        Err(unsupported("set_active_document"))
    }
    async fn locate_file(
        &self,
        _doc: DocId,
        _target: FileTarget,
        _file: PathBuf,
        _origin: Origin,
    ) -> Result<Applied> {
        Err(unsupported("locate_file"))
    }
    async fn export_workflow(&self, _doc: DocId, _target: PathBuf) -> Result<BundleReport> {
        Err(unsupported("export_workflow"))
    }
    async fn import_workflow(&self, _bundle: PathBuf, _dest: Option<PathBuf>) -> Result<DocId> {
        Err(unsupported("import_workflow"))
    }
    async fn list_declared_models(&self) -> Result<Vec<DeclaredModelInfo>> {
        Ok(Vec::new())
    }
    async fn list_model_cards(&self) -> Result<Vec<graft_core::ModelCardInfo>> {
        Ok(Vec::new())
    }
    async fn installed_models(&self) -> Result<graft_core::InstalledModels> {
        Ok(Default::default())
    }
    async fn trash_models(&self, _req: graft_core::TrashModels) -> Result<graft_core::TrashReport> {
        Err(unsupported("trash_models"))
    }
    async fn restore_models(&self, _id: String) -> Result<graft_core::TrashedModels> {
        Err(unsupported("restore_models"))
    }
    async fn download_models(&self, _req: ModelDownloadRequest) -> Result<ModelDownloadReport> {
        Err(unsupported("download_models"))
    }
    async fn cancel_model_download(&self, _plugin: String, _model: String) -> Result<bool> {
        Ok(false)
    }
    async fn prepare_plan(
        &self,
        _req: graft_core::PrepareRequest,
    ) -> Result<graft_core::PreparePlan> {
        Err(unsupported("prepare_plan"))
    }
    async fn prepare(&self, _req: graft_core::PrepareRequest) -> Result<graft_core::Preparation> {
        Err(unsupported("prepare"))
    }
    async fn prepare_control(
        &self,
        _id: String,
        _action: graft_core::PrepareAction,
    ) -> Result<graft_core::Preparation> {
        Err(unsupported("prepare_control"))
    }
    async fn list_preparations(&self) -> Result<Vec<graft_core::Preparation>> {
        Ok(Vec::new())
    }
    async fn list_plugins(&self) -> Result<Vec<PluginInfo>> {
        Ok(Vec::new())
    }
    async fn reload_plugins(&self, _opts: ReloadOptions) -> Result<ReloadReport> {
        Err(unsupported("reload_plugins"))
    }
    async fn add_plugin(&self, _req: AddPlugin) -> Result<PluginAction> {
        Err(unsupported("add_plugin"))
    }
    async fn update_plugin(&self, _name: String) -> Result<PluginAction> {
        Err(unsupported("update_plugin"))
    }
    async fn remove_plugin(&self, _name: String) -> Result<PluginAction> {
        Err(unsupported("remove_plugin"))
    }
    async fn plugin_versions(&self, _source: String) -> Result<PluginVersions> {
        Err(unsupported("plugin_versions"))
    }
    async fn resolve_plugin(&self, _req: ResolvePlugin) -> Result<ResolvedPlugin> {
        Err(unsupported("resolve_plugin"))
    }
    async fn plugin_capabilities(&self, _req: CapabilityRequest) -> Result<PluginCapabilities> {
        Err(unsupported("plugin_capabilities"))
    }
    async fn plugin_gc(&self, _apply: bool, _origin: Origin) -> Result<PluginGcReport> {
        Err(unsupported("plugin_gc"))
    }
    async fn check_plugins(&self, _graph: GraphSource) -> Result<PluginCheck> {
        Err(unsupported("check_plugins"))
    }
    async fn sync_plugins(&self, _req: PluginSync) -> Result<SyncReport> {
        Err(unsupported("sync_plugins"))
    }
    async fn export_workflow_with(
        &self,
        _doc: DocId,
        _target: PathBuf,
        _opts: ExportOptions,
    ) -> Result<BundleReport> {
        Err(unsupported("export_workflow_with"))
    }
    async fn rename_document(&self, _doc: DocId, _name: String) -> Result<PathBuf> {
        Err(unsupported("rename_document"))
    }
    async fn check(&self, _req: CheckRequest) -> Result<CheckReport> {
        Err(unsupported("check"))
    }
    async fn read_graph(&self, _doc: DocId, _query: graph::GraphQuery) -> Result<graph::GraphPart> {
        Err(unsupported("read_graph"))
    }
    async fn describe_subgraph(&self, _doc: DocId, _id: String) -> Result<graph::SubgraphAbout> {
        Err(unsupported("describe_subgraph"))
    }
    async fn changes_since(&self, _doc: DocId, _since: Revision) -> Result<graph::ChangesSince> {
        Err(unsupported("changes_since"))
    }
    async fn preview_edit(
        &self,
        _doc: DocId,
        _tx: Transaction,
        _base: Option<Revision>,
        _origin: Origin,
    ) -> Result<Applied> {
        Err(unsupported("preview_edit"))
    }
    async fn edit_changes(&self, _doc: DocId, _edit: String) -> Result<graph::EditChanges> {
        Err(unsupported("edit_changes"))
    }
    async fn undo_edit(
        &self,
        _doc: DocId,
        _edit: String,
        _base: Option<Revision>,
        _origin: Origin,
        _turn: Option<graph::CoalesceKey>,
        _preview: bool,
    ) -> Result<graph::Undone> {
        Err(unsupported("undo_edit"))
    }
    async fn find_models(&self, _req: ModelFind) -> Result<Vec<FoundModel>> {
        Err(unsupported("find_models"))
    }
    async fn import_model(&self, _req: ImportModel) -> Result<ImportReport> {
        Err(unsupported("import_model"))
    }
    async fn find_results(&self, _req: ResultFind) -> Result<Vec<FoundResult>> {
        Err(unsupported("find_results"))
    }
    async fn list_runs(&self, _q: RunQuery) -> Result<RunsPage> {
        Err(unsupported("list_runs"))
    }
    async fn control_runs(&self, _req: RunsControl) -> Result<RunsChanged> {
        Err(unsupported("control_runs"))
    }
    async fn run_log(&self, _job: JobId, _lines: u32) -> Result<RunLog> {
        Err(unsupported("run_log"))
    }
    async fn memory(&self, _req: MemoryAsk) -> Result<MemoryReport> {
        Err(unsupported("memory"))
    }
    async fn open_workflow(&self, _path: PathBuf) -> Result<OpenedFile> {
        Err(unsupported("open_workflow"))
    }
    async fn copy_document(&self, _doc: DocId) -> Result<DocId> {
        Err(unsupported("copy_document"))
    }
    async fn compare_document(&self, _doc: DocId, _with: CompareWith) -> Result<Compared> {
        Err(unsupported("compare_document"))
    }
    async fn list_workflows(&self) -> Result<Vec<SavedWorkflow>> {
        Err(unsupported("list_workflows"))
    }
    async fn put_away(&self, _doc: DocId) -> Result<PutAway> {
        Err(unsupported("put_away"))
    }
    fn subscribe(&self) -> EventStream {
        let (tx, rx) = async_channel::unbounded();
        self.state.lock().expect("state").subscribers.push(tx);
        rx
    }
}

fn from_json<T: serde::de::DeserializeOwned>(v: serde_json::Value) -> T {
    serde_json::from_value(v).expect("stub fixture matches the contract types")
}

fn stub_models() -> Vec<ModelEntry> {
    let entry = |name: &str, kind: &str, arch: &str| {
        from_json(serde_json::json!({
            "path": format!("/models/{name}"), "name": name, "size": 6_938_000_000u64, "mtime_ns": 0, "sha256": null,
            "format": "safetensors",
            "detected": {"kind": kind, "arch": arch, "prediction": null, "dtype": "fp16", "rule": "stub"}
        }))
    };
    vec![
        entry("checkpoints/stub-sdxl.safetensors", "checkpoint", "sdxl"),
        entry("loras/stub-style.safetensors", "lora", "sdxl"),
    ]
}

/// A recipe from the "recipes folder": one input of each constant-capable family.
fn stub_recipe() -> RecipeInfo {
    from_json(serde_json::json!({
        "slug": "stub_portrait", "title": "Stub portrait", "description": "A stub recipe with typed inputs.",
        "path": "recipes/stub_portrait.graft",
        "interface": {
            "inputs": [
                {"name": "prompt", "type": "String", "label": "Prompt", "default": "a portrait", "bind": []},
                {"name": "steps", "type": "Int", "default": 20, "constraints": {"min": 1, "max": 100}, "bind": []},
                {"name": "cfg", "type": "Float", "default": 5.5, "constraints": {"min": 1, "max": 20}, "bind": []},
                {"name": "style", "type": "String", "constraints": {"choices": ["photo", "oil", "ink"]}, "bind": []},
                {"name": "seed", "type": "Seed", "bind": []},
                {"name": "checkpoint", "type": "ModelFile<checkpoint>", "bind": []},
                {"name": "reference", "type": "File<image/png>", "bind": []}
            ],
            "outputs": []
        }
    }))
}

/// The stub understands just enough of the edit ops (add_node, set_input, remove_nodes) for
/// `get_graph` to show an edit; every other op is accepted and ignored.
fn apply_simple_ops(graph: &GraphDoc, tx: &Transaction) -> (GraphDoc, BTreeMap<String, String>) {
    let mut doc = serde_json::to_value(graph).unwrap_or_default();
    let mut id_map = BTreeMap::new();
    for op in tx.ops.iter().filter_map(|o| serde_json::to_value(o).ok()) {
        let Some(nodes) = doc.get_mut("nodes").and_then(|n| n.as_object_mut()) else {
            continue;
        };
        match op["op"].as_str() {
            Some("add_node") => {
                let id = op["id"]
                    .as_str()
                    .map_or_else(|| format!("n{}", nodes.len() + 1), str::to_owned);
                id_map.insert(op["id"].as_str().unwrap_or(&id).to_owned(), id.clone());
                nodes.insert(
                    id,
                    serde_json::json!({"type": op["type"], "inputs": op["inputs"]}),
                );
            }
            Some("set_input") => {
                if let (Some(node), Some(port)) =
                    (op["to"]["node"].as_str(), op["to"]["port"].as_str())
                    && let Some(inputs) = nodes
                        .get_mut(node)
                        .and_then(|n| n.get_mut("inputs"))
                        .and_then(|i| i.as_object_mut())
                {
                    inputs.insert(port.to_owned(), serde_json::json!({"value": op["value"]}));
                }
            }
            Some("remove_nodes") => {
                for id in op["ids"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|i| i.as_str())
                {
                    nodes.remove(id);
                }
            }
            _ => {}
        }
    }
    (
        serde_json::from_value(doc).unwrap_or_else(|_| graph.clone()),
        id_map,
    )
}
