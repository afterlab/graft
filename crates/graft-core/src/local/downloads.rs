//! Declared model downloads (`download_models`): consent first (size, source and licence in the
//! approval), then a download like any other ([`super::prepare`]): in the list of the window, shared with whoever wants
//! the same file, kept over a restart.

use super::LocalEngine;
use crate::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, CoreError, DeclaredModelInfo, DownloadOutcome,
    HF_TOKEN_ACCOUNT, ModelDownloadReport, ModelDownloadRequest, Result, RunConsent,
    util::short_id,
};
use graft_registry::DeclaredEntry;
use graft_registry::download::{self, DownloadError, ErrorKind};
use graft_types::fs_util::size_label;
use std::collections::HashMap;

impl LocalEngine {
    /// Every model the loaded plugins declare, with its install state and download plan (the model
    /// browser and picker read it synchronously).
    pub fn declared_models(&self) -> Vec<DeclaredModelInfo> {
        let dir = self.download_folder();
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
            .map(|d| (self.models.installed(&d).map(|e| e.name), d))
            .map(|(installed, d)| DeclaredModelInfo {
                card: card_of.remove(&(d.plugin.to_string(), d.model.id.clone())),
                plugin: d.plugin.to_string(),
                downloading: self.transfers.runs(&d.name),
                // A file in its place that is not the declared one is no part of it.
                plan: match &installed {
                    Some(_) => download::plan(&d, &dir),
                    None => download::plan_missing(&d, &dir),
                },
                installed,
                name: d.name.clone(),
                digest: d.digest.clone(),
                model: d.model,
            })
            .collect()
    }

    /// Asks a running download to stop (what arrived is kept for resuming). False when none runs.
    pub(crate) fn cancel_download(&self, plugin: &str, model: &str) -> bool {
        let mut all = self.models.declared().into_iter();
        let d = all.find(|d| d.plugin.as_str() == plugin && d.model.id == model);
        d.is_some_and(|d| self.transfers.stop(&d.name))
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
        let plan = download::plan_missing(d, &dir);
        let room = self.download_room();
        if !room.fits(plan.download_bytes) {
            let text = format!(
                "{} needs {} in {}, Graft leaves {} free, and {} is free; free some space and retry",
                d.model.title,
                size_label(plan.download_bytes),
                dir.display(),
                size_label(room.keep_free),
                size_label(room.free.unwrap_or(0))
            );
            out.error = Some(DownloadError::new(ErrorKind::DiskFull, text));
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
                // How to do it by hand is for whoever has no window with a button.
                let hint = match req.origin {
                    graft_graph::Origin::Ui => String::new(),
                    _ => format!(
                        " (from a terminal: `graft models download {} {}`)",
                        d.plugin, d.model.id
                    ),
                };
                let reason = reason.unwrap_or_else(|| "denied".into());
                out.error = Some(DownloadError::new(
                    ErrorKind::Other,
                    format!("not downloaded: {reason}{hint}"),
                ));
                return out;
            }
            Err(e) => {
                out.error = Some(DownloadError::new(ErrorKind::Other, e.to_string()));
                return out;
            }
        }
        // Said at once: the download itself reads it again, only for a gated model and only from the OS keychain.
        if d.model.gated {
            match self
                .credentials
                .get_async(HF_TOKEN_ACCOUNT.to_owned())
                .await
            {
                Ok(Some(t)) if !t.trim().is_empty() => {}
                Ok(_) => {
                    let page = plan.page.clone().unwrap_or_default();
                    let how = match req.origin {
                        graft_graph::Origin::Cli => {
                            "store a Hugging Face token with `graft models token set` (it goes to the OS keychain)"
                        }
                        _ => {
                            "store a Hugging Face token in Preferences > Models (it goes to the OS keychain; never type it into a chat)"
                        }
                    };
                    out.error = Some(DownloadError::new(
                        ErrorKind::Unauthorized,
                        format!(
                            "{} is gated: accept its terms at {page}, then {how}",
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
        }
        let what = crate::DownloadWhat::Declared {
            plugin: d.plugin.to_string(),
            model: d.model.id.clone(),
        };
        let start = crate::DownloadRequest {
            origin: req.origin.clone(),
            // The question named this one.
            only: true,
            ..crate::DownloadRequest::new(d.model.title.clone(), what)
        };
        let events = self.stream();
        let ended = match self.start_download(start) {
            Ok(p) => self.download_ended(&p.id, &events).await,
            Err(e) => Err(e),
        };
        match ended {
            Ok(p) if p.state == crate::PrepareState::Done => {
                out.path = self.models.installed(d).map(|e| e.path);
                if out.path.is_none() {
                    out.path = Some(download::destination(d, &dir));
                }
            }
            Ok(p) => {
                out.error = Some(match p.state {
                    crate::PrepareState::Failed => self.download_error(&p.id),
                    _ => None,
                }
                .unwrap_or_else(|| {
                    DownloadError::new(
                        ErrorKind::Cancelled,
                        "the download was cancelled; what arrived is kept and resumes next time",
                    )
                }));
            }
            Err(e) => out.error = Some(DownloadError::new(ErrorKind::Other, e.to_string())),
        }
        out
    }
}
