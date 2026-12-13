//! The declared-model tools: what plugins declare (with sizes, sources, licences, install state) and
//! downloading them. A download always asks the user first: attached, the app shows the consent prompt
//! (size, source, licence) and the call waits; headless it is denied unless the user remembered the
//! approval in the app. An agent never grants itself consent.

use crate::{
    args::parse,
    call::Call,
    reply::{Reply, ToolResult},
};
use graft_core::{EngineEvent, ModelDownloadRequest};
use serde::Deserialize;
use serde_json::{Map, Value, json};

type Args = Option<Map<String, Value>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Download {
    plugin: String,
    model: Option<String>,
}

/// Every declared model with its state, sizes, source and licence.
pub async fn list_declared_models(c: &Call<'_>, a: Args) -> ToolResult {
    let _: crate::args::NoArgs = parse("list_declared_models", a)?;
    let models = c.engine.list_declared_models().await?;
    let rows: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "plugin": m.plugin,
                "model": m.model.id,
                "title": m.model.title,
                "kind": m.model.kind,
                "arch": m.model.arch,
                "folder": m.model.folder,
                "required": m.model.required,
                "name": m.name,
                "sha256": m.digest,
                "installed": m.installed.is_some(),
                "downloading": m.downloading,
                "size": m.plan.total_bytes,
                "left_to_download": m.plan.download_bytes,
                "source": m.plan.source,
                "page": m.plan.page,
                "license": m.model.license,
                "gated": m.model.gated,
            })
        })
        .collect();
    Ok(Reply::json(&rows))
}

/// Downloads one declared model (or every missing one of a plugin) after the user's consent; reports
/// progress notifications while it runs.
pub async fn download_models(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Download = parse("download_models", a)?;
    let req = ModelDownloadRequest {
        plugin: a.plugin.clone(),
        model: a.model.clone(),
        origin: c.origin(),
        approvals: Vec::new(),
        asked: false,
    };
    let events = c.engine.subscribe();
    let engine = c.engine.clone();
    let task = tokio::spawn(async move { engine.download_models(req).await });
    let mut task = std::pin::pin!(task);
    let report = loop {
        tokio::select! {
            done = &mut task => break done.map_err(|e| Reply::error(format!("the download task failed: {e}")))??,
            ev = events.recv() => {
                if let Ok(EngineEvent::ModelDownload { progress: p }) = ev {
                    if p.plugin == a.plugin && a.model.as_ref().is_none_or(|m| *m == p.model) {
                        let msg = format!("{}: {:?} {}", p.title, p.state, p.message.clone().or(p.file.clone()).unwrap_or_default());
                        c.progress(p.done_bytes as f64, Some(p.total_bytes as f64), msg).await;
                    }
                }
            }
        }
    };
    let failed = report.failed();
    let reply = Reply::json(&report);
    if failed {
        Err(Reply::error(format!(
            "not every model was downloaded: {}",
            serde_json::to_string(&report).unwrap_or_default()
        )))
    } else {
        Ok(reply)
    }
}
