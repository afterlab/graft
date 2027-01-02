//! The declared-model tools: what plugins declare (with sizes, sources, licences, install state) and
//! downloading them. A download always asks the user first: attached, the app shows the consent prompt
//! (size, source, licence) and the call waits; headless it is denied unless the user remembered the
//! approval in the app. An agent never grants itself consent.

use crate::{
    args::parse,
    call::Call,
    reply::{Reply, ToolResult},
    results::{DeclaredModelRow, ImportAnswer, InstalledAnswer, ModelCardRow, ModelRow},
};
use graft_core::{
    CoreError, EngineEvent, ImportModel, ModelDownloadRequest, ModelFind, ModelQuery, TrashModels,
};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeSet;

type Args = Option<Map<String, Value>>;

/// The rows of `list_models`. One file left of the search also tells its trigger words and defaults; an older Graft
/// tells neither.
pub(crate) async fn rows(c: &Call<'_>, query: ModelQuery) -> Result<Vec<ModelRow>, CoreError> {
    let found = c.engine.list_models(query.clone()).await?;
    if found.len() == 1 {
        let one = ModelFind {
            query,
            ..Default::default()
        };
        if let Ok(told) = c.engine.find_models(one).await {
            return Ok(told.into_iter().map(ModelRow::from).collect());
        }
    }
    Ok(found.into_iter().map(ModelRow::from).collect())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Download {
    plugin: String,
    model: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Declared {
    kind: Option<String>,
    arch: Option<String>,
    query: Option<String>,
    /// Only what is not installed.
    #[serde(default)]
    missing: bool,
    limit: Option<usize>,
}

impl Declared {
    fn takes(&self, m: &DeclaredModelRow) -> bool {
        let is = |asked: &Option<String>, has: Option<&str>| {
            asked
                .as_deref()
                .is_none_or(|a| has.is_some_and(|h| h.eq_ignore_ascii_case(a)))
        };
        let text = format!("{} {} {} {}", m.plugin, m.model, m.title, m.name).to_lowercase();
        let words = self.query.as_deref().unwrap_or_default().to_lowercase();
        is(&self.kind, Some(m.kind.as_str()))
            && is(&self.arch, m.arch.as_ref().map(|a| a.as_str()))
            && words.split_whitespace().all(|w| text.contains(w))
            && !(self.missing && m.installed)
    }
}

/// The declared models with their state, sizes, source and licence: all, or those that are asked for.
pub async fn list_declared_models(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Declared = parse("list_declared_models", a)?;
    let models = c.engine.list_declared_models().await?;
    let rows = models.into_iter().map(DeclaredModelRow::from);
    let rows = rows.filter(|m| a.takes(m));
    let rows: Vec<DeclaredModelRow> = rows.take(a.limit.unwrap_or(usize::MAX)).collect();
    Ok(Reply::json(&rows))
}

/// Looks at a model file of the user's, and with `start` brings it in once the user said yes.
pub(crate) async fn import_model(c: &Call<'_>, a: Args) -> ToolResult {
    let a: crate::args::ImportModel = parse("import_model", a)?;
    let req = ImportModel {
        path: a.path,
        kind: a.kind,
        folder: a.folder,
        name: a.name,
        how: a.how,
        start: a.start,
        origin: c.origin(),
    };
    let report = c.engine.import_model(req).await?;
    Ok(Reply::json(&ImportAnswer::from(report)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cards {
    section: Option<String>,
    limit: Option<usize>,
}

/// The model library: what there is to try, first choices first.
pub async fn list_model_cards(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Cards = parse("list_model_cards", a)?;
    let cards = c.engine.list_model_cards().await?.into_iter();
    let rows = cards.filter(|m| a.section.as_ref().is_none_or(|s| *s == m.section));
    let mut rows: Vec<ModelCardRow> = rows.filter_map(ModelCardRow::new).collect();
    rows.sort_by_key(|m| !m.pick);
    rows.truncate(a.limit.unwrap_or(usize::MAX));
    Ok(Reply::json(&rows))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Installed {
    unused_days: Option<u32>,
    #[serde(default)]
    trash: Vec<String>,
    restore: Option<String>,
}

/// The models on this PC, and the way to the trash and back.
pub async fn installed_models(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Installed = parse("installed_models", a)?;
    if a.restore.is_some() && !a.trash.is_empty() {
        return Err(Reply::error("give trash or restore, not both"));
    }
    let mut report = None;
    if !a.trash.is_empty() {
        let all = c.engine.installed_models().await?;
        let (mut models, mut files, mut unknown) = (BTreeSet::new(), BTreeSet::new(), Vec::new());
        for name in &a.trash {
            let card = all.models.iter().position(|m| m.card == *name);
            let file = all.files.iter().position(|f| f.name == *name);
            match (card, file) {
                (Some(at), _) => drop(models.insert(at)),
                (None, Some(at)) => drop(files.insert(at)),
                (None, None) => unknown.push(name.as_str()),
            }
        }
        if !unknown.is_empty() {
            return Err(Reply::error(format!(
                "not on this PC: {}. Take the names or cards installed_models gives",
                unknown.join(", ")
            )));
        }
        let titles = models.iter().map(|at| all.models[*at].title.clone());
        let titles = titles.chain(files.iter().map(|at| all.files[*at].title.clone()));
        let title = titles.collect::<Vec<_>>().join(", ");
        let going: Vec<usize> = all.going(&models, &files);
        // The engine says of each file that stays why.
        let kept = models
            .iter()
            .flat_map(|at| &all.models[*at].own)
            .chain(&files);
        let kept = kept.filter(|f| all.files[**f].kept.is_some());
        let paths = going.iter().chain(kept);
        let req = TrashModels {
            files: paths.map(|f| all.files[*f].path.clone()).collect(),
            title,
            origin: c.origin(),
        };
        report = Some(c.engine.trash_models(req).await?);
    }
    if let Some(id) = a.restore {
        c.engine.restore_models(id).await?;
    }
    let all = c.engine.installed_models().await?;
    Ok(Reply::json(&InstalledAnswer::new(
        all,
        a.unused_days,
        report,
    )))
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
