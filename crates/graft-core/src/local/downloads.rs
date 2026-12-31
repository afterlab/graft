//! Declared model downloads (`download_models`): consent first (size, source and licence in the
//! approval), the user's Hugging Face token for gated models only, the download on a blocking thread
//! with progress as events, then a rescan so the picker shows the model.

use super::LocalEngine;
use crate::sources::network::DEFAULT_HF_ENDPOINT;
use crate::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, CoreError, DeclaredModelInfo, DownloadOutcome,
    EngineEvent, HF_TOKEN_ACCOUNT, ModelDownloadReport, ModelDownloadRequest, Result, RunConsent,
    util::{lock, short_id},
};
use graft_registry::DeclaredEntry;
use graft_registry::download::{self, DownloadError, DownloadProgress, ErrorKind};
use graft_types::fs_util::size_label;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, atomic::AtomicBool},
};

/// Running downloads by (plugin, model id): their cancel flags.
pub(crate) type Active = Arc<Mutex<HashMap<(String, String), Arc<AtomicBool>>>>;

impl LocalEngine {
    /// Every model the loaded plugins declare, with its install state and download plan (the model
    /// browser and picker read it synchronously).
    pub fn declared_models(&self) -> Vec<DeclaredModelInfo> {
        let dir = self.download_folder();
        let active = lock(&self.model_downloads).clone();
        let mut card_of = HashMap::new();
        for (plugin, card) in self.nodes.get().model_cards() {
            let versions = card.versions.iter().flat_map(|v| &v.models);
            for name in versions.chain(&card.extras) {
                let (plugin, model) = graft_types::card_model(plugin.as_str(), name);
                let key = (plugin.to_owned(), model.to_owned());
                card_of.entry(key).or_insert_with(|| card.id.clone());
            }
        }
        self.models
            .declared()
            .into_iter()
            .map(|d| DeclaredModelInfo {
                card: card_of.remove(&(d.plugin.to_string(), d.model.id.clone())),
                plugin: d.plugin.to_string(),
                installed: self.models.installed(&d).map(|e| e.name),
                downloading: active.contains_key(&(d.plugin.to_string(), d.model.id.clone())),
                plan: download::plan(&d, &dir),
                name: d.name.clone(),
                digest: d.digest.clone(),
                model: d.model,
            })
            .collect()
    }

    /// Asks a running download to stop (what arrived is kept for resuming). False when none runs.
    pub(crate) fn cancel_download(&self, plugin: &str, model: &str) -> bool {
        match lock(&self.model_downloads).get(&(plugin.to_owned(), model.to_owned())) {
            Some(flag) => {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    pub(crate) async fn download_declared(
        &self,
        req: ModelDownloadRequest,
    ) -> Result<ModelDownloadReport> {
        let all: Vec<DeclaredEntry> = self
            .models
            .declared()
            .into_iter()
            .filter(|d| d.plugin.as_str() == req.plugin)
            .collect();
        if all.is_empty() {
            return Err(CoreError::Other {
                message: format!(
                    "plugin {} declares no models (or is not loaded)",
                    req.plugin
                ),
            });
        }
        let chosen: Vec<DeclaredEntry> = match &req.model {
            Some(id) => {
                let one = all.iter().find(|d| &d.model.id == id).cloned();
                let names: Vec<&str> = all.iter().map(|d| d.model.id.as_str()).collect();
                vec![one.ok_or_else(|| CoreError::Other {
                    message: format!(
                        "plugin {} declares no model {id:?}; it declares: {}",
                        req.plugin,
                        names.join(", ")
                    ),
                })?]
            }
            None => all
                .into_iter()
                .filter(|d| self.models.installed(d).is_none())
                .collect(),
        };
        let mut report = ModelDownloadReport::default();
        for d in chosen {
            let outcome = self.download_one(&d, &req).await;
            let stop = matches!(&outcome.error, Some(e) if e.kind == ErrorKind::Cancelled);
            report.outcomes.push(outcome);
            if stop {
                break;
            }
        }
        if report
            .outcomes
            .iter()
            .any(|o| o.path.is_some() && !o.skipped)
            && let Err(e) = self.scan_models().await
        {
            tracing::warn!(
                "model scan after the download: {e}; the new model shows after the next scan"
            );
        }
        Ok(report)
    }

    async fn download_one(&self, d: &DeclaredEntry, req: &ModelDownloadRequest) -> DownloadOutcome {
        let mut out = DownloadOutcome {
            plugin: d.plugin.to_string(),
            model: d.model.id.clone(),
            name: d.name.clone(),
            path: None,
            skipped: false,
            error: None,
        };
        let dir = self.download_folder();
        if let Some(e) = self.models.installed(d) {
            out.skipped = true;
            out.path = Some(e.path);
            return out;
        }
        if self.network().offline {
            out.error = Some(DownloadError::new(
                ErrorKind::Other,
                "Graft is set to work offline (Preferences > Network)",
            ));
            return out;
        }
        let plan = download::plan(d, &dir);
        if let Some(e) = plan.space_problem() {
            out.error = Some(e);
            return out;
        }
        let license = d.model.license.as_ref().map(|l| {
            if l.note.is_empty() {
                l.name.clone()
            } else {
                format!("{}: {}", l.name, l.note)
            }
        });
        let link = d
            .model
            .license
            .as_ref()
            .and_then(|l| l.url.clone())
            .or_else(|| plan.page.clone());
        let resumed = if plan.download_bytes < plan.total_bytes {
            format!(
                ", {} already here",
                size_label(plan.total_bytes - plan.download_bytes)
            )
        } else {
            String::new()
        };
        let summary = format!(
            "Download {} ({}{resumed}) from {} into {}{}{}",
            d.model.title,
            size_label(plan.download_bytes),
            plan.source,
            dir.display(),
            license
                .as_ref()
                .map(|l| format!("; licence {l}"))
                .unwrap_or_default(),
            if d.model.gated {
                "; gated: your Hugging Face token is used"
            } else {
                ""
            },
        );
        let kind = ApprovalKind::Download {
            url_or_repo: plan.source.clone(),
            bytes: Some(plan.download_bytes),
            license,
            link,
            gated: d.model.gated,
        };
        let details = serde_json::json!({"plugin": d.plugin.as_str(), "model": d.model.id, "files": plan.files.len(), "total_bytes": plan.total_bytes, "name": d.name});
        let approval = ApprovalRequest {
            id: short_id('a'),
            kind,
            summary,
            details,
            origin: req.origin.clone(),
        };
        let consent = RunConsent {
            origin: req.origin.clone(),
            grants: req.approvals.clone(),
        };
        // The app's Download click already was the question (as for plugin installs from the app).
        let decided = if req.asked && req.origin == graft_graph::Origin::Ui {
            tracing::info!(
                "download {}: the user clicked Download ({})",
                plan.source,
                approval.summary
            );
            Ok(ApprovalDecision::Approved { remember: false })
        } else {
            self.request_approval_with(approval, Some(consent)).await
        };
        match decided {
            Ok(ApprovalDecision::Approved { .. }) => {}
            Ok(ApprovalDecision::Denied { reason }) => {
                out.error = Some(DownloadError::new(
                    ErrorKind::Other,
                    format!(
                        "not downloaded: {}{}",
                        reason.unwrap_or_else(|| "denied".into()),
                        format_args!(
                            " (from a terminal: `graft models download {} {}`)",
                            d.plugin, d.model.id
                        )
                    ),
                ));
                return out;
            }
            Err(e) => {
                out.error = Some(DownloadError::new(ErrorKind::Other, e.to_string()));
                return out;
            }
        }
        // The token is read only for a gated model and only from the OS keychain.
        let token = if d.model.gated {
            match self
                .credentials
                .get_async(HF_TOKEN_ACCOUNT.to_owned())
                .await
            {
                Ok(Some(t)) if !t.trim().is_empty() => Some(t.trim().to_owned()),
                Ok(_) => {
                    let page = plan.page.clone().unwrap_or_default();
                    out.error = Some(DownloadError::new(
                        ErrorKind::Unauthorized,
                        format!(
                            "{} is gated: accept its terms at {page}, then store a Hugging Face token with `graft models token set` (it goes to the OS keychain)",
                            d.model.title
                        ),
                    ));
                    return out;
                }
                Err(e) => {
                    out.error = Some(DownloadError::new(
                        ErrorKind::Unauthorized,
                        format!(
                            "{} is gated and the OS keychain cannot be read: {e}",
                            d.model.title
                        ),
                    ));
                    return out;
                }
            }
        } else {
            None
        };
        match self
            .fetch_declared(d, token, Arc::default(), Box::new(|_| {}))
            .await
        {
            Ok(path) => out.path = Some(path),
            Err(e) => out.error = Some(e),
        }
        out
    }

    pub(super) fn is_downloading(&self, d: &DeclaredEntry) -> bool {
        lock(&self.model_downloads).contains_key(&(d.plugin.to_string(), d.model.id.clone()))
    }

    /// Downloads one model, whoever asked, and lists it once it is here. `cancel` stops it and keeps what arrived;
    /// `on_progress` hears what the events tell.
    pub(super) async fn fetch_declared(
        &self,
        d: &DeclaredEntry,
        token: Option<String>,
        cancel: Arc<AtomicBool>,
        on_progress: Box<dyn Fn(&DownloadProgress) + Send + Sync>,
    ) -> std::result::Result<PathBuf, DownloadError> {
        let key = (d.plugin.to_string(), d.model.id.clone());
        {
            let mut active = lock(&self.model_downloads);
            if active.contains_key(&key) {
                return Err(DownloadError::new(
                    ErrorKind::Other,
                    format!("{} is already downloading", d.model.title),
                ));
            }
            active.insert(key.clone(), cancel.clone());
        }
        let (hub, dir) = (self.hub.clone(), self.download_folder());
        let entry = mirrored(d, &self.network().hf_endpoint());
        let result = tokio::task::spawn_blocking(move || {
            let publish = |progress: DownloadProgress| {
                on_progress(&progress);
                hub.publish(EngineEvent::ModelDownload { progress });
            };
            download::download(&entry, &dir, token.as_deref(), &cancel, &publish)
        })
        .await;
        lock(&self.model_downloads).remove(&key);
        let path = result.unwrap_or_else(|e| {
            let message = format!("the download task failed: {e}");
            Err(DownloadError::new(ErrorKind::Other, message))
        })?;
        tracing::info!(
            "downloaded {} of plugin {} into the model folder",
            d.model.id,
            d.plugin
        );
        // Every file was verified against its declared sha256: the content hash is known.
        let (models, here, digest) = (self.models.clone(), path.clone(), d.digest.clone());
        let _ = tokio::task::spawn_blocking(move || {
            if let Err(e) = models.scan() {
                tracing::warn!("model scan after the download: {e}");
            }
            models.record_verified(&here, digest);
        })
        .await;
        Ok(path)
    }
}

/// The same files from the Hugging Face mirror of Preferences > Network; hashes and names stay.
fn mirrored(d: &DeclaredEntry, endpoint: &str) -> DeclaredEntry {
    let mut d = d.clone();
    if endpoint != DEFAULT_HF_ENDPOINT {
        let urls: Vec<Option<String>> = (d.model.files.iter())
            .map(|f| {
                let url = d.model.url_of(f)?;
                let rest = url.strip_prefix(DEFAULT_HF_ENDPOINT)?;
                Some(format!("{endpoint}{rest}"))
            })
            .collect();
        for (f, url) in d.model.files.iter_mut().zip(urls) {
            f.url = url.or_else(|| f.url.take());
        }
    }
    d
}
