//! The wire messages. Framing is the worker protocol's (u32 LE length + named msgpack).

use graft_core::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub(crate) const IPC_PROTOCOL: &str = "graft-ipc";
pub(crate) const IPC_VERSION: (u16, u16) = (1, 4);
/// The minor since which `asset_call`, `asset_report` and the event `assets_changed` exist: an older side cannot read them.
pub(crate) const ASSETS_SINCE: u16 = 2;
/// The minor since which `storage`, `clear_storage`, `queue`, `list_outputs`, `mark_outputs` and the events `storage` and
/// `outputs_marked` exist: an older side cannot read them.
pub(crate) const STORAGE_SINCE: u16 = 2;
/// The minor since which a run can hold requests and files, and `check`, `read_graph`, `describe_subgraph`, `changes_since`,
/// `preview_edit`, `edit_changes`, `undo_edit`, `find_models`, `import_model`, `details_files`,
/// `find_results`, `list_runs`, `control_runs`, `run_log`, `memory`, `open_workflow`, `copy_document`, `compare_document`,
/// `list_workflows`, `put_away`, runs with other values or a port as their target, two edits of subgraphs, and the questions
/// that came with them exist: an older side cannot read them, or would leave out a part without a word.
pub(crate) const PARTS_SINCE: u16 = 3;
/// The minor since which the question about plugin code out of a bundle exists (0.1.7): an older side cannot read it.
pub(crate) const BUNDLE_CODE_SINCE: u16 = 4;

/// Largest frame either side accepts after the handshake.
pub(crate) const MAX_FRAME: u32 = 64 * 1024 * 1024;
/// The unauthenticated first frame is tiny; anything larger is refused before it is read.
pub(crate) const MAX_HELLO_FRAME: u32 = 4 * 1024;

/// The client label `graft mcp` sends in `hello`: the connections the app counts as agents.
pub const AGENT_CLIENT: &str = "graft-mcp";

/// What a refused agent is told.
pub(crate) const AGENTS_OFF: &str = "the Graft app does not let agents attach: turn on \"Allow agents\" in Preferences > Agents and Approvals";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ClientMsg {
    Hello {
        protocol: String,
        version: (u16, u16),
        token: String,
        client: String,
    },
    Request {
        id: u64,
        call: Box<ApiCall>,
    },
    Subscribe,
    /// The caller of `Request { id }` stopped waiting for it (since 1.1): a run not yet queued is dropped.
    Cancel {
        id: u64,
    },
    /// Sent by a starting GUI to a headless engine holding the lock.
    Handover,
    /// `graft mcp` names the MCP client it serves once that client initialized (the app shows it).
    Identify {
        name: String,
        version: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ServerMsg {
    Welcome {
        version: (u16, u16),
        headless: bool,
    },
    Response {
        id: u64,
        result: Result<serde_json::Value, CoreError>,
    },
    Event {
        event: EngineEvent,
    },
    /// The server is handing over to a GUI; reconnect after it closes.
    Handover {
        reconnect_after_ms: u32,
    },
    /// Instead of `welcome`: this client may not attach (agents are switched off in the app). The
    /// connection closes.
    Refused {
        reason: String,
    },
}

/// One variant per `EngineApi` method.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub(crate) enum ApiCall {
    SearchNodes {
        q: NodeQuery,
    },
    DescribeNode {
        ty: types::NodeTypeRef,
    },
    ListDocuments,
    OpenDocument {
        src: DocSource,
    },
    SaveDocument {
        doc: DocId,
        path: Option<PathBuf>,
    },
    GetGraph {
        doc: DocId,
    },
    EditGraph {
        doc: DocId,
        tx: graph::Transaction,
        base: Option<graph::Revision>,
        origin: graph::Origin,
    },
    SetSelection {
        doc: DocId,
        op: graph::SelectOp,
        origin: graph::Origin,
    },
    Undo {
        doc: DocId,
        origin: graph::Origin,
    },
    Redo {
        doc: DocId,
        origin: graph::Origin,
    },
    Validate {
        src: GraphSource,
    },
    Run {
        req: RunRequest,
    },
    Cancel {
        job: JobId,
    },
    JobStatus {
        job: JobId,
    },
    Outputs {
        job: JobId,
    },
    ListOutputs {
        q: OutputQuery,
    },
    MarkOutputs {
        paths: Vec<PathBuf>,
        mark: Option<OutputMark>,
    },
    Storage,
    ClearStorage {
        part: StoragePart,
    },
    DetailsFiles {
        set: Option<bool>,
    },
    Queue {
        action: QueueAction,
        origin: graph::Origin,
    },
    ListModels {
        q: ModelQuery,
    },
    ListRecipes,
    ListVariables,
    RequestApproval {
        req: ApprovalRequest,
    },
    CloseDocument {
        doc: DocId,
    },
    SetActiveDocument {
        doc: DocId,
    },
    LocateFile {
        doc: DocId,
        target: FileTarget,
        file: PathBuf,
        origin: graph::Origin,
    },
    ExportWorkflow {
        doc: DocId,
        target: PathBuf,
    },
    ImportWorkflow {
        bundle: PathBuf,
        dest: Option<PathBuf>,
    },
    ListPlugins,
    ReloadPlugins {
        opts: ReloadOptions,
    },
    AddPlugin {
        req: AddPlugin,
    },
    UpdatePlugin {
        name: String,
    },
    RemovePlugin {
        name: String,
    },
    ListDeclaredModels,
    ListModelCards,
    InstalledModels,
    TrashModels {
        req: graft_core::TrashModels,
    },
    RestoreModels {
        id: String,
    },
    DownloadModels {
        req: graft_core::ModelDownloadRequest,
    },
    CancelModelDownload {
        plugin: String,
        model: String,
    },
    PreparePlan {
        req: graft_core::PrepareRequest,
    },
    Prepare {
        req: graft_core::PrepareRequest,
    },
    PrepareControl {
        id: String,
        action: graft_core::PrepareAction,
    },
    ListPreparations,
    PluginVersions {
        source: String,
    },
    ResolvePlugin {
        req: ResolvePlugin,
    },
    PluginCapabilities {
        req: graft_core::CapabilityRequest,
    },
    PluginGc {
        apply: bool,
        origin: graft_core::graph::Origin,
    },
    CheckPlugins {
        graph: GraphSource,
    },
    SyncPlugins {
        req: PluginSync,
    },
    ExportWorkflowWith {
        doc: DocId,
        target: PathBuf,
        opts: ExportOptions,
    },
    RenameDocument {
        doc: DocId,
        name: String,
    },
    CardViews {
        doc: DocId,
    },
    AssetReport {
        req: RunRequest,
    },
    AssetCall {
        asset: Box<types::AssetCall>,
    },
    Check {
        req: CheckRequest,
    },
    ReadGraph {
        doc: DocId,
        query: graph::GraphQuery,
    },
    DescribeSubgraph {
        doc: DocId,
        id: String,
    },
    ChangesSince {
        doc: DocId,
        since: graph::Revision,
    },
    PreviewEdit {
        doc: DocId,
        tx: graph::Transaction,
        base: Option<graph::Revision>,
        origin: graph::Origin,
    },
    EditChanges {
        doc: DocId,
        edit: String,
    },
    UndoEdit {
        doc: DocId,
        edit: String,
        base: Option<graph::Revision>,
        origin: graph::Origin,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn: Option<graph::CoalesceKey>,
        preview: bool,
    },
    FindModels {
        req: ModelFind,
    },
    ImportModel {
        req: graft_core::ImportModel,
    },
    FindResults {
        req: ResultFind,
    },
    ListRuns {
        q: RunQuery,
    },
    ControlRuns {
        req: RunsControl,
    },
    RunLog {
        job: JobId,
        lines: u32,
    },
    Memory {
        req: MemoryAsk,
    },
    OpenWorkflow {
        path: PathBuf,
    },
    CopyDocument {
        doc: DocId,
    },
    CompareDocument {
        doc: DocId,
        with: CompareWith,
    },
    ListWorkflows,
    PutAway {
        doc: DocId,
    },
}

/// Whether an edit has an op that came with 1.3.
fn has_new_ops(tx: &graph::Transaction) -> bool {
    use graph::EditOp::{ChangeSockets, CopySubgraph};
    let new = |op: &graph::EditOp| matches!(op, CopySubgraph { .. } | ChangeSockets { .. });
    tx.ops.iter().any(new)
}

impl ApiCall {
    /// Short name for logs.
    pub fn name(&self) -> &'static str {
        match self {
            Self::SearchNodes { .. } => "search_nodes",
            Self::DescribeNode { .. } => "describe_node",
            Self::ListDocuments => "list_documents",
            Self::OpenDocument { .. } => "open_document",
            Self::SaveDocument { .. } => "save_document",
            Self::GetGraph { .. } => "get_graph",
            Self::EditGraph { .. } => "edit_graph",
            Self::SetSelection { .. } => "set_selection",
            Self::Undo { .. } => "undo",
            Self::Redo { .. } => "redo",
            Self::Validate { .. } => "validate",
            Self::Run { .. } => "run",
            Self::Cancel { .. } => "cancel",
            Self::JobStatus { .. } => "job_status",
            Self::Outputs { .. } => "outputs",
            Self::ListOutputs { .. } => "list_outputs",
            Self::MarkOutputs { .. } => "mark_outputs",
            Self::Storage => "storage",
            Self::ClearStorage { .. } => "clear_storage",
            Self::DetailsFiles { .. } => "details_files",
            Self::Queue { .. } => "queue",
            Self::ListModels { .. } => "list_models",
            Self::ListRecipes => "list_recipes",
            Self::ListVariables => "list_variables",
            Self::RequestApproval { .. } => "request_approval",
            Self::CloseDocument { .. } => "close_document",
            Self::SetActiveDocument { .. } => "set_active_document",
            Self::LocateFile { .. } => "locate_file",
            Self::ExportWorkflow { .. } => "export_workflow",
            Self::ImportWorkflow { .. } => "import_workflow",
            Self::ListPlugins => "list_plugins",
            Self::ReloadPlugins { .. } => "reload_plugins",
            Self::AddPlugin { .. } => "add_plugin",
            Self::UpdatePlugin { .. } => "update_plugin",
            Self::RemovePlugin { .. } => "remove_plugin",
            Self::ListDeclaredModels => "list_declared_models",
            Self::ListModelCards => "list_model_cards",
            Self::InstalledModels => "installed_models",
            Self::TrashModels { .. } => "trash_models",
            Self::RestoreModels { .. } => "restore_models",
            Self::DownloadModels { .. } => "download_models",
            Self::CancelModelDownload { .. } => "cancel_model_download",
            Self::PreparePlan { .. } => "prepare_plan",
            Self::Prepare { .. } => "prepare",
            Self::PrepareControl { .. } => "prepare_control",
            Self::ListPreparations => "list_preparations",
            Self::PluginVersions { .. } => "plugin_versions",
            Self::ResolvePlugin { .. } => "resolve_plugin",
            Self::PluginCapabilities { .. } => "plugin_capabilities",
            Self::PluginGc { .. } => "plugin_gc",
            Self::CheckPlugins { .. } => "check_plugins",
            Self::SyncPlugins { .. } => "sync_plugins",
            Self::ExportWorkflowWith { .. } => "export_workflow_with",
            Self::RenameDocument { .. } => "rename_document",
            Self::CardViews { .. } => "card_views",
            Self::AssetReport { .. } => "asset_report",
            Self::AssetCall { .. } => "asset_call",
            Self::Check { .. } => "check",
            Self::ReadGraph { .. } => "read_graph",
            Self::DescribeSubgraph { .. } => "describe_subgraph",
            Self::ChangesSince { .. } => "changes_since",
            Self::PreviewEdit { .. } => "preview_edit",
            Self::EditChanges { .. } => "edit_changes",
            Self::UndoEdit { .. } => "undo_edit",
            Self::FindModels { .. } => "find_models",
            Self::ImportModel { .. } => "import_model",
            Self::FindResults { .. } => "find_results",
            Self::ListRuns { .. } => "list_runs",
            Self::ControlRuns { .. } => "control_runs",
            Self::RunLog { .. } => "run_log",
            Self::Memory { .. } => "memory",
            Self::OpenWorkflow { .. } => "open_workflow",
            Self::CopyDocument { .. } => "copy_document",
            Self::CompareDocument { .. } => "compare_document",
            Self::ListWorkflows => "list_workflows",
            Self::PutAway { .. } => "put_away",
        }
    }

    /// The protocol minor the other side must have: with a lower one it cannot read the call, or would leave out a part
    /// of it without a word.
    pub(crate) fn since(&self) -> u16 {
        match self {
            Self::AssetReport { .. } | Self::AssetCall { .. } => ASSETS_SINCE,
            Self::ListOutputs { q } if q.query.is_some() || q.offset > 0 => PARTS_SINCE,
            Self::ListOutputs { .. }
            | Self::MarkOutputs { .. }
            | Self::Storage
            | Self::ClearStorage { .. }
            | Self::Queue { .. } => STORAGE_SINCE,
            Self::Run { req }
                if !req.hold.is_none() || !req.values.is_none() || req.targets.has_ports() =>
            {
                PARTS_SINCE
            }
            Self::EditGraph { tx, .. } if has_new_ops(tx) => PARTS_SINCE,
            Self::Check { .. }
            | Self::ReadGraph { .. }
            | Self::DescribeSubgraph { .. }
            | Self::ChangesSince { .. }
            | Self::PreviewEdit { .. }
            | Self::EditChanges { .. }
            | Self::UndoEdit { .. }
            | Self::FindModels { .. }
            | Self::ImportModel { .. }
            | Self::FindResults { .. }
            | Self::ListRuns { .. }
            | Self::ControlRuns { .. }
            | Self::RunLog { .. }
            | Self::Memory { .. }
            | Self::OpenWorkflow { .. }
            | Self::CopyDocument { .. }
            | Self::CompareDocument { .. }
            | Self::ListWorkflows
            | Self::PutAway { .. }
            | Self::DetailsFiles { .. } => PARTS_SINCE,
            _ => 0,
        }
    }

    /// Whether it queues runs: a Graft that hands over takes none.
    pub(crate) fn starts_runs(&self) -> bool {
        match self {
            Self::Run { .. } => true,
            Self::ControlRuns { req } => req.action == RunsAction::Retry,
            _ => false,
        }
    }

    /// Whether it may wait for the user's answer: it ends, with its question, when its caller gives it up.
    pub(crate) fn may_ask(&self) -> bool {
        matches!(
            self,
            Self::Run { .. } | Self::ControlRuns { .. } | Self::Memory { .. }
        )
    }
}

fn value<T: Serialize>(v: T) -> Result<serde_json::Value> {
    serde_json::to_value(v).map_err(|e| CoreError::Other {
        message: format!("encode: {e}"),
    })
}

/// Runs one call on an engine; the server's whole dispatch.
pub(crate) async fn call_engine(
    engine: &dyn EngineApi,
    call: ApiCall,
) -> Result<serde_json::Value> {
    match call {
        ApiCall::SearchNodes { q } => value(engine.search_nodes(q).await?),
        ApiCall::DescribeNode { ty } => value(engine.describe_node(ty).await?),
        ApiCall::ListDocuments => value(engine.list_documents().await?),
        ApiCall::OpenDocument { src } => value(engine.open_document(src).await?),
        ApiCall::SaveDocument { doc, path } => value(engine.save_document(doc, path).await?),
        ApiCall::GetGraph { doc } => value(engine.get_graph(doc).await?),
        ApiCall::EditGraph {
            doc,
            tx,
            base,
            origin,
        } => value(engine.edit_graph(doc, tx, base, origin).await?),
        ApiCall::SetSelection { doc, op, origin } => {
            value(engine.set_selection(doc, op, origin).await?)
        }
        ApiCall::Undo { doc, origin } => value(engine.undo(doc, origin).await?),
        ApiCall::Redo { doc, origin } => value(engine.redo(doc, origin).await?),
        ApiCall::Validate { src } => value(engine.validate(src).await?),
        ApiCall::Run { req } => value(engine.run(req).await?),
        ApiCall::Cancel { job } => value(engine.cancel(job).await?),
        ApiCall::JobStatus { job } => value(engine.job_status(job).await?),
        ApiCall::Outputs { job } => value(engine.outputs(job).await?),
        ApiCall::ListOutputs { q } => value(engine.list_outputs(q).await?),
        ApiCall::MarkOutputs { paths, mark } => value(engine.mark_outputs(paths, mark).await?),
        ApiCall::Storage => value(engine.storage().await?),
        ApiCall::ClearStorage { part } => value(engine.clear_storage(part).await?),
        ApiCall::DetailsFiles { set } => value(engine.details_files(set).await?),
        ApiCall::Queue { action, origin } => value(engine.queue(action, origin).await?),
        ApiCall::ListModels { q } => value(engine.list_models(q).await?),
        ApiCall::ListRecipes => value(engine.list_recipes().await?),
        ApiCall::ListVariables => value(engine.list_variables().await?),
        ApiCall::RequestApproval { req } => value(engine.request_approval(req).await?),
        ApiCall::CloseDocument { doc } => value(engine.close_document(doc).await?),
        ApiCall::SetActiveDocument { doc } => value(engine.set_active_document(doc).await?),
        ApiCall::LocateFile {
            doc,
            target,
            file,
            origin,
        } => value(engine.locate_file(doc, target, file, origin).await?),
        ApiCall::ExportWorkflow { doc, target } => {
            value(engine.export_workflow(doc, target).await?)
        }
        ApiCall::ImportWorkflow { bundle, dest } => {
            value(engine.import_workflow(bundle, dest).await?)
        }
        ApiCall::ListPlugins => value(engine.list_plugins().await?),
        ApiCall::ReloadPlugins { opts } => value(engine.reload_plugins(opts).await?),
        ApiCall::AddPlugin { req } => value(engine.add_plugin(req).await?),
        ApiCall::UpdatePlugin { name } => value(engine.update_plugin(name).await?),
        ApiCall::RemovePlugin { name } => value(engine.remove_plugin(name).await?),
        ApiCall::ListDeclaredModels => value(engine.list_declared_models().await?),
        ApiCall::ListModelCards => value(engine.list_model_cards().await?),
        ApiCall::InstalledModels => value(engine.installed_models().await?),
        ApiCall::TrashModels { req } => value(engine.trash_models(req).await?),
        ApiCall::RestoreModels { id } => value(engine.restore_models(id).await?),
        ApiCall::DownloadModels { req } => value(engine.download_models(req).await?),
        ApiCall::CancelModelDownload { plugin, model } => {
            value(engine.cancel_model_download(plugin, model).await?)
        }
        ApiCall::PreparePlan { req } => value(engine.prepare_plan(req).await?),
        ApiCall::Prepare { req } => value(engine.prepare(req).await?),
        ApiCall::PrepareControl { id, action } => value(engine.prepare_control(id, action).await?),
        ApiCall::ListPreparations => value(engine.list_preparations().await?),
        ApiCall::PluginVersions { source } => value(engine.plugin_versions(source).await?),
        ApiCall::ResolvePlugin { req } => value(engine.resolve_plugin(req).await?),
        ApiCall::PluginCapabilities { req } => value(engine.plugin_capabilities(req).await?),
        ApiCall::PluginGc { apply, origin } => value(engine.plugin_gc(apply, origin).await?),
        ApiCall::CheckPlugins { graph } => value(engine.check_plugins(graph).await?),
        ApiCall::SyncPlugins { req } => value(engine.sync_plugins(req).await?),
        ApiCall::ExportWorkflowWith { doc, target, opts } => {
            value(engine.export_workflow_with(doc, target, opts).await?)
        }
        ApiCall::RenameDocument { doc, name } => value(engine.rename_document(doc, name).await?),
        ApiCall::CardViews { doc } => value(engine.card_views(doc).await?),
        ApiCall::AssetReport { req } => value(engine.asset_report(req).await?),
        ApiCall::AssetCall { asset } => value(engine.asset_call(*asset).await?),
        ApiCall::Check { req } => value(engine.check(req).await?),
        ApiCall::ReadGraph { doc, query } => value(engine.read_graph(doc, query).await?),
        ApiCall::DescribeSubgraph { doc, id } => value(engine.describe_subgraph(doc, id).await?),
        ApiCall::ChangesSince { doc, since } => value(engine.changes_since(doc, since).await?),
        ApiCall::PreviewEdit {
            doc,
            tx,
            base,
            origin,
        } => value(engine.preview_edit(doc, tx, base, origin).await?),
        ApiCall::EditChanges { doc, edit } => value(engine.edit_changes(doc, edit).await?),
        ApiCall::UndoEdit {
            doc,
            edit,
            base,
            origin,
            turn,
            preview,
        } => value(
            engine
                .undo_edit(doc, edit, base, origin, turn, preview)
                .await?,
        ),
        ApiCall::FindModels { req } => value(engine.find_models(req).await?),
        ApiCall::ImportModel { req } => value(engine.import_model(req).await?),
        ApiCall::FindResults { req } => value(engine.find_results(req).await?),
        ApiCall::ListRuns { q } => value(engine.list_runs(q).await?),
        ApiCall::ControlRuns { req } => value(engine.control_runs(req).await?),
        ApiCall::RunLog { job, lines } => value(engine.run_log(job, lines).await?),
        ApiCall::Memory { req } => value(engine.memory(req).await?),
        ApiCall::OpenWorkflow { path } => value(engine.open_workflow(path).await?),
        ApiCall::CopyDocument { doc } => value(engine.copy_document(doc).await?),
        ApiCall::CompareDocument { doc, with } => value(engine.compare_document(doc, with).await?),
        ApiCall::ListWorkflows => value(engine.list_workflows().await?),
        ApiCall::PutAway { doc } => value(engine.put_away(doc).await?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_core::types::*;
    use graft_protocol::framing::{read_frame_async, write_frame_async};

    /// What the library is asked and answers comes through the wire as it was.
    #[tokio::test]
    async fn calls_and_answers_of_the_assets_keep_everything() {
        let sha = Sha256::new("a".repeat(64));
        let lora = AssetLora {
            sha256: sha.clone(),
            name: "mira.safetensors".into(),
            family: "sdxl".into(),
            strength: 0.8,
            words: String::new(),
            source: None,
            extra: [("later".to_owned(), 7.into())].into_iter().collect(),
        };
        let edit = AssetEdit {
            files: Some(vec![
                FileInput::path("/films/雨.png").label("顔"),
                FileInput::keep(sha.clone()),
            ]),
            loras: Some(vec![lora]),
            alt: Some([(sha.to_string(), "a face".to_owned())].into()),
            ..AssetEdit::default()
        };
        let asset = AssetCall::Edit {
            id: AssetId::new("as_1"),
            rev: u64::MAX,
            edit: Box::new(edit),
        };
        let sent = ClientMsg::Request {
            id: 1,
            call: Box::new(ApiCall::AssetCall {
                asset: Box::new(asset.clone()),
            }),
        };
        let mut wire = Vec::new();
        write_frame_async(&mut wire, &sent).await.unwrap();
        let got = read_frame_async::<_, ClientMsg>(&mut wire.as_slice(), MAX_FRAME).await;
        let Ok(Some(ClientMsg::Request { call, .. })) = got else {
            panic!("the call did not arrive");
        };
        assert!(matches!(*call, ApiCall::AssetCall { asset: a } if *a == asset));

        let counts = AssetCounts {
            all: 2,
            kinds: [(AssetKind::Character, 2)].into(),
            ..AssetCounts::default()
        };
        let list = AssetList {
            counts,
            ..AssetList::default()
        };
        let answers = [
            AssetReply::Done,
            AssetReply::Asset(None),
            AssetReply::List(list),
            AssetReply::Bytes(1 << 60),
            AssetReply::Thumb(AssetThumb::Waveform {
                peaks: vec![0, 255],
            }),
        ];
        for answer in answers {
            let sent = ServerMsg::Response {
                id: 1,
                result: value(answer.clone()),
            };
            let mut wire = Vec::new();
            write_frame_async(&mut wire, &sent).await.unwrap();
            let got = read_frame_async::<_, ServerMsg>(&mut wire.as_slice(), MAX_FRAME).await;
            let Ok(Some(ServerMsg::Response { result, .. })) = got else {
                panic!("the answer did not arrive");
            };
            let back: AssetReply = serde_json::from_value(result.unwrap()).unwrap();
            assert_eq!(back, answer);
        }
        let refused = CoreError::from(AssetError::Outdated {
            name: "mira".into(),
            rev: 3,
        });
        let json = serde_json::to_value(&refused).unwrap();
        let back: CoreError = serde_json::from_value(json).unwrap();
        assert!(matches!(
            back,
            CoreError::Asset {
                problem: AssetError::Outdated { rev: 3, .. }
            }
        ));
    }
}
