//! Models without a workflow: a click in the library, a panel or a picker, a link, the assistant's own models, an agent's
//! `download_models`. They are the same work as the files of a workflow ([`super::job`]): one list, one card each, kept
//! over a restart.

use super::job::Kept;
use crate::{
    DownloadRequest, DownloadWhat, EngineEvent, Preparation, PrepareAction, PrepareDownload,
    PrepareFile, PrepareFileState, PreparePlan, PrepareState, Result, download as installer,
    local::LocalEngine,
    sources::{Host, ResolvedModel},
    util::{lock, other, short_id},
};
use graft_registry::{DeclaredEntry, download};
use std::collections::BTreeSet;

impl LocalEngine {
    /// What `req` would download: the same list as for a workflow, with why it cannot be done now (`blocked`). Changes and
    /// asks nothing. A model that is here has no row.
    pub fn plan_download(&self, req: &DownloadRequest) -> Result<PreparePlan> {
        let (rows, _) = self.rows_of(req)?;
        Ok(self.plan_of(req, rows))
    }

    /// [`Self::plan_download`], once it is known whether a gated model has its token.
    pub async fn offer_download(&self, req: &DownloadRequest) -> Result<PreparePlan> {
        let plan = self.plan_download(req)?;
        let asks = plan.downloads.iter().any(|d| d.needs_token);
        if !asks || self.hf_token().await.is_none() {
            return Ok(plan);
        }
        self.set_room(graft_registry::Room {
            token: true,
            ..self.models.room()
        });
        self.plan_download(req)
    }

    /// Starts it, after the user's answer; returns at once. One that is on its way for the same models already is given
    /// back, and goes on when it was paused.
    pub fn start_download(&self, req: DownloadRequest) -> Result<Preparation> {
        let (rows, links) = self.rows_of(&req)?;
        let plan = self.plan_of(&req, rows);
        let files: Vec<PrepareFile> = plan
            .downloads
            .iter()
            .map(|d| PrepareFile {
                plugin: d.plugin.clone(),
                model: d.model.clone(),
                title: d.title.clone(),
                bytes: d.bytes,
                done_bytes: d.bytes.saturating_sub(d.left_bytes),
                state: PrepareFileState::Waiting,
                note: None,
                problem: None,
            })
            .collect();
        let rows: Vec<(String, String)> = (files.iter())
            .map(|f| (f.plugin.clone(), f.model.clone()))
            .collect();
        let running = {
            let jobs = lock(&self.preparing.jobs);
            let same = jobs
                .iter()
                .map(|j| &j.kept)
                .find(|k| k.shown.is_download() && !k.shown.state.is_over() && k.rows() == rows);
            same.map(|k| (k.shown.id.clone(), k.shown.state))
        };
        match running {
            Some((id, PrepareState::Paused)) => return self.resume_preparation(&id),
            Some((id, _)) => return self.preparation(&id),
            None => {}
        }
        // One that waits for its token stands in the list and says what to do.
        let waits = |b: &crate::PrepareProblem| matches!(b.help, crate::PrepareHelp::Token { .. });
        if let Some(blocked) = plan.blocked.filter(|b| !waits(b)) {
            return Err(other(blocked.message));
        }
        let nothing = files.is_empty();
        let kept = Kept {
            shown: Preparation {
                id: short_id('p'),
                graph: String::new(),
                doc: None,
                title: req.title,
                state: PrepareState::Downloading,
                files,
                python: None,
                done_bytes: 0,
                total_bytes: 0,
                bytes_per_sec: 0,
                seconds_left: None,
                ready: false,
                problems: Vec::new(),
                then_run: false,
                jobs: Vec::new(),
                origin: req.origin,
                turn: None,
                card: req.card,
                ended_ms: None,
                stopping: false,
                removed_bytes: 0,
            },
            choices: Vec::new(),
            given: Vec::new(),
            envs: Vec::new(),
            source: None,
            links,
            line: req.line,
            folder: Some(plan.folder),
            import: None,
        };
        let id = kept.shown.id.clone();
        self.enlist(kept, Vec::new());
        self.change(&id, true, |k| {
            if nothing {
                k.shown.state = PrepareState::Done;
            }
        });
        if !nothing {
            self.go(&id);
        }
        self.preparation(&id)
    }

    /// Waits until it is over or paused.
    pub(in crate::local) async fn download_ended(
        &self,
        id: &str,
        events: &crate::EventStream,
    ) -> Result<Preparation> {
        loop {
            let p = self.preparation(id)?;
            if (p.state.is_over() || p.state == PrepareState::Paused) && !p.stopping {
                return Ok(p);
            }
            // An event may have come before this caller listened: look again now and then.
            let next = async {
                while let Ok(event) = events.recv().await {
                    if matches!(&event, EngineEvent::Preparation { preparation } if preparation.id == id)
                    {
                        return;
                    }
                }
            };
            let _ = tokio::time::timeout(std::time::Duration::from_secs(1), next).await;
        }
    }

    /// Why the file of a card failed last, as the downloader said it.
    pub(in crate::local) fn download_error(&self, id: &str) -> Option<download::DownloadError> {
        let jobs = lock(&self.preparing.jobs);
        let job = jobs.iter().find(|j| j.kept.shown.id == id)?;
        job.errors.last().map(|(_, e)| e.clone())
    }

    /// Pauses, or takes up again, everything in the list. What failed stays as it is.
    pub fn control_downloads(&self, action: PrepareAction) {
        for p in self.preparations() {
            let fits = match action {
                PrepareAction::Pause => p.state == PrepareState::Downloading,
                PrepareAction::Resume => p.state == PrepareState::Paused,
                PrepareAction::Cancel => !p.state.is_over(),
            };
            if fits && let Err(e) = self.control_preparation(&p.id, action) {
                tracing::warn!("{}: {e}", p.title);
            }
        }
    }

    /// Takes what is finished or cancelled off the list. The files stay.
    pub fn clear_downloads(&self) {
        lock(&self.preparing.jobs).retain(|j| {
            let p = &j.kept.shown;
            !matches!(p.state, PrepareState::Done | PrepareState::Cancelled) || p.stopping
        });
        self.save_preparations();
    }

    fn plan_of(&self, req: &DownloadRequest, rows: Vec<PrepareDownload>) -> PreparePlan {
        let mut plan = PreparePlan {
            title: req.title.clone(),
            download_bytes: rows.iter().map(|d| d.left_bytes).sum(),
            ready: rows.is_empty(),
            downloads: rows,
            ..PreparePlan::default()
        };
        self.measure(&mut plan);
        plan.blocked = self.blocked(&plan);
        plan
    }

    /// One row per model that is not here, and what the links among them are.
    #[allow(clippy::type_complexity)]
    fn rows_of(
        &self,
        req: &DownloadRequest,
    ) -> Result<(Vec<PrepareDownload>, Vec<(usize, ResolvedModel)>)> {
        let all = self.models.declared();
        let companions: &[DeclaredEntry] = if req.only { &[] } else { &all };
        let (mut rows, mut links, mut seen) = (Vec::new(), Vec::new(), BTreeSet::new());
        for what in &req.what {
            let link = match what {
                DownloadWhat::Declared { plugin, model } => {
                    let d = all
                        .iter()
                        .find(|d| d.plugin.as_str() == plugin && d.model.id == *model);
                    let d = d.ok_or_else(|| other(format!("no pack offers {plugin}/{model}")))?;
                    self.with_companions(d, companions, &mut seen, &mut rows);
                    continue;
                }
                DownloadWhat::Link(m) => m,
            };
            // A link to a file a pack declares is that model: it goes where the pack looks for it.
            let same = |d: &&DeclaredEntry| {
                let sha = link.files.first().and_then(|f| f.sha256.as_deref());
                !d.model.folder && link.files.len() == 1 && sha == Some(d.digest.as_str())
            };
            match all.iter().find(same).filter(|_| req.line.is_none()) {
                Some(d) => self.with_companions(d, companions, &mut seen, &mut rows),
                None => {
                    links.push((rows.len(), link.clone()));
                    rows.push(self.link_row(link));
                }
            }
        }
        Ok((rows, links))
    }

    /// The row of a model that is not here, and of what it does not run without.
    fn with_companions(
        &self,
        d: &DeclaredEntry,
        declared: &[DeclaredEntry],
        seen: &mut BTreeSet<String>,
        rows: &mut Vec<PrepareDownload>,
    ) {
        if !seen.insert(d.name.clone()) {
            return;
        }
        if self.models.installed(d).is_none() {
            let mut row = super::plan::row_of(d, &self.download_folder(), self.models.room().token);
            row.chosen = true;
            row.optional = false;
            rows.push(row);
        }
        for id in &d.model.needs {
            let mut all = declared.iter();
            if let Some(needed) = all.find(|o| o.plugin == d.plugin && o.model.id == *id) {
                self.with_companions(needed, declared, seen, rows);
            }
        }
    }

    fn link_row(&self, m: &ResolvedModel) -> PrepareDownload {
        let dir = self.download_folder();
        let left = |f: &crate::sources::ResolvedFile| match installer::in_place(f, &dir) {
            true => 0,
            false => f.size.saturating_sub(installer::partial_bytes(f, &dir)),
        };
        let gated = m.gated && m.host == Host::HuggingFace;
        PrepareDownload {
            plugin: m.host.label().to_owned(),
            model: m.key.clone(),
            title: m.title.clone(),
            file: m.files.first().map(|f| f.name.clone()).unwrap_or_default(),
            bytes: m.total_bytes(),
            left_bytes: m.files.iter().map(left).sum(),
            source: m.source.split('@').next().unwrap_or_default().to_owned(),
            page: m.page.clone(),
            license: m.license.clone(),
            gated: m.gated,
            needs_token: gated && !self.models.room().token,
            why: String::new(),
            inputs: Vec::new(),
            optional: false,
            chosen: true,
            others: Vec::new(),
        }
    }
}
