//! `graft models declared | download | cancel | token`: declared model downloads from the command line.
//! The prompt shows size, source and licence before anything is fetched; progress goes to stderr (or
//! JSON lines on stdout). The Hugging Face token lives in the OS keychain and is never printed.

use crate::{
    cli::TokenCmd,
    engine::{self, Mode},
    exit::{self, CliError, CliResult},
};
use graft_core::{
    ApprovalGrant, ApprovalKindTag, CredentialStore, DeclaredModelInfo, EngineEvent,
    HF_TOKEN_ACCOUNT, ModelDownloadRequest,
};
use graft_registry::download::{DownloadProgress, DownloadState};
use graft_types::fs_util::size_label;
use std::io::{BufRead, IsTerminal, Write};

pub async fn declared(json: bool) -> CliResult {
    let session = engine::open(Mode::Auto, false, "graft models", engine::load_config()?).await?;
    let models = session.api.list_declared_models().await;
    session.close().await;
    let models = models?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&models).unwrap_or_default()
        );
        return Ok(exit::OK);
    }
    if models.is_empty() {
        println!("no installed plugin declares a model");
    }
    for m in &models {
        let state = if m.installed.is_some() {
            "installed".to_owned()
        } else if m.downloading {
            "downloading".into()
        } else if m.plan.download_bytes < m.plan.total_bytes {
            format!("partial, {} left", size_label(m.plan.download_bytes))
        } else {
            "not installed".into()
        };
        let what = if m.model.folder { "folder" } else { "file" };
        let need = if m.model.required {
            "needed"
        } else {
            "recommended"
        };
        println!(
            "{}	{}	{} ({what}, {need})	{}	{}	{state}",
            m.plugin,
            m.model.id,
            m.model.title,
            size_label(m.plan.total_bytes),
            m.plan.source
        );
    }
    Ok(exit::OK)
}

/// What the prompt shows for one model.
fn describe(m: &DeclaredModelInfo) {
    let p = &m.plan;
    eprintln!(
        "{} ({}/{}): {} model {}",
        m.model.title,
        m.plugin,
        m.model.id,
        m.model.kind,
        if m.model.folder { "folder" } else { "file" }
    );
    eprintln!(
        "  source   {}{}",
        p.source,
        p.page
            .as_ref()
            .map(|u| format!("  ({u})"))
            .unwrap_or_default()
    );
    eprintln!(
        "  size     {} in {} file(s){}",
        size_label(p.total_bytes),
        p.files.len(),
        if p.download_bytes < p.total_bytes {
            format!(
                ", {} left to download (the rest is already here)",
                size_label(p.download_bytes)
            )
        } else {
            String::new()
        }
    );
    if let Some(l) = &m.model.license {
        eprintln!(
            "  licence  {}{}{}",
            l.name,
            l.url
                .as_ref()
                .map(|u| format!("  ({u})"))
                .unwrap_or_default(),
            if l.note.is_empty() {
                String::new()
            } else {
                format!("\n           {}", l.note)
            }
        );
    }
    if m.model.gated {
        eprintln!(
            "  gated    accept the terms on the source page first; your Hugging Face token from the OS keychain is used"
        );
    }
    eprintln!("  into     Graft's model folder as {}", m.name);
    if let Some(free) = p.free_bytes {
        eprintln!("  free     {} on that drive", size_label(free));
    }
}

pub async fn download(plugin: String, model: Option<String>, yes: bool, json: bool) -> CliResult {
    let session = engine::open(
        Mode::Auto,
        false,
        "graft models download",
        engine::load_config()?,
    )
    .await?;
    let result = run_download(&session, plugin, model, yes, json).await;
    session.close().await;
    result
}

async fn run_download(
    session: &engine::Session,
    plugin: String,
    model: Option<String>,
    yes: bool,
    json: bool,
) -> CliResult {
    let all = session.api.list_declared_models().await?;
    let of_plugin: Vec<&DeclaredModelInfo> = all.iter().filter(|m| m.plugin == plugin).collect();
    if of_plugin.is_empty() {
        return Err(CliError::failed(format!(
            "plugin {plugin} declares no models (or is not installed); `graft models declared` lists them"
        )));
    }
    let chosen: Vec<&DeclaredModelInfo> = match &model {
        Some(id) => of_plugin
            .iter()
            .copied()
            .filter(|m| &m.model.id == id)
            .collect(),
        None => of_plugin
            .iter()
            .copied()
            .filter(|m| m.installed.is_none())
            .collect(),
    };
    if chosen.is_empty() {
        if let Some(id) = &model {
            let ids: Vec<&str> = of_plugin.iter().map(|m| m.model.id.as_str()).collect();
            return Err(CliError::failed(format!(
                "plugin {plugin} declares no model {id:?}; it declares: {}",
                ids.join(", ")
            )));
        }
        eprintln!("every model of {plugin} is installed");
        return Ok(exit::OK);
    }
    for m in &chosen {
        describe(m);
    }
    let bytes: u64 = chosen.iter().map(|m| m.plan.download_bytes).sum();
    if chosen.iter().all(|m| m.installed.is_some()) {
        eprintln!("already installed");
        return Ok(exit::OK);
    }
    if !yes {
        if !std::io::stdin().is_terminal() {
            return Err(CliError::usage(
                "this downloads files: run it in a terminal to answer the prompt, or pass --yes",
            ));
        }
        eprint!("Download {} now? [y/N] ", size_label(bytes));
        let _ = std::io::stderr().flush();
        let mut answer = String::new();
        std::io::stdin().lock().read_line(&mut answer)?;
        if !matches!(answer.trim(), "y" | "Y" | "yes") {
            eprintln!("not downloaded");
            return Ok(exit::CANCELLED);
        }
    }
    // The answer above (or --yes) is the user's own consent for exactly these sources.
    let approvals: Vec<ApprovalGrant> = chosen
        .iter()
        .map(|m| ApprovalGrant {
            kind: ApprovalKindTag::Download,
            subject: Some(m.plan.source.clone()),
        })
        .collect();
    let events = session.api.subscribe();
    let req = ModelDownloadRequest {
        plugin: plugin.clone(),
        model: model.clone(),
        origin: graft_core::graph::Origin::Cli,
        approvals,
        asked: false,
    };
    let api = session.api.clone();
    let mut task = std::pin::pin!(tokio::spawn(async move { api.download_models(req).await }));
    let mut printer = Printer::new(json);
    let report = loop {
        tokio::select! {
            done = &mut task => break done.map_err(|e| CliError::failed(format!("the download task failed: {e}")))??,
            ev = events.recv() => match ev {
                Ok(EngineEvent::ModelDownload { progress }) if progress.plugin == plugin => printer.show(&progress),
                Ok(EngineEvent::ApprovalRequested { req }) if session.app => eprintln!("waiting for approval in the Graft app: {}", req.summary),
                _ => {}
            }
        }
    };
    printer.finish();
    let mut code = exit::OK;
    for o in &report.outcomes {
        match (&o.error, &o.path) {
            (Some(e), _) => {
                eprintln!("{}/{}: {}", o.plugin, o.model, e.message);
                code = if e.kind == graft_registry::download::ErrorKind::Cancelled {
                    exit::CANCELLED
                } else {
                    exit::FAILED
                };
            }
            (None, Some(p)) if o.skipped => {
                println!("{} already installed at {}", o.name, p.display())
            }
            (None, Some(p)) => println!("installed {} at {}", o.name, p.display()),
            (None, None) => {}
        }
    }
    Ok(code)
}

/// Progress on stderr: one rewritten line on a terminal, a line every few seconds otherwise.
struct Printer {
    json: bool,
    tty: bool,
    last: std::time::Instant,
    open_line: bool,
    /// The file the last progress line was about (a new file always gets a line).
    file: Option<String>,
}

impl Printer {
    fn new(json: bool) -> Self {
        Self {
            json,
            tty: std::io::stderr().is_terminal(),
            last: std::time::Instant::now(),
            open_line: false,
            file: None,
        }
    }

    fn show(&mut self, p: &DownloadProgress) {
        if self.json {
            println!("{}", serde_json::to_string(p).unwrap_or_default());
            return;
        }
        if let Some(m) = &p.message {
            self.finish();
            eprintln!("[{}] {m}", p.model);
            return;
        }
        let pct = if p.total_bytes > 0 {
            p.done_bytes as f64 * 100.0 / p.total_bytes as f64
        } else {
            100.0
        };
        let line = format!(
            "[{}] {:?} {} {} / {} ({pct:.0}%) {}/s",
            p.model,
            p.state,
            p.file.as_deref().unwrap_or(""),
            size_label(p.done_bytes),
            size_label(p.total_bytes),
            size_label(p.bytes_per_sec)
        );
        let boundary = !matches!(p.state, DownloadState::Downloading);
        if self.tty {
            eprint!("\r\x1b[2K{line}");
            self.open_line = true;
            if boundary {
                self.finish();
            }
        } else if boundary {
            eprintln!("{line}");
        } else if self.file != p.file || self.last.elapsed().as_secs_f32() >= 2.0 {
            eprintln!("{line}");
            self.last = std::time::Instant::now();
            self.file = p.file.clone();
        }
    }

    fn finish(&mut self) {
        if self.open_line {
            eprintln!();
            self.open_line = false;
        }
    }
}

pub async fn cancel(plugin: String, model: String) -> CliResult {
    let session = engine::open(
        Mode::AttachOnly,
        false,
        "graft models cancel",
        engine::load_config()?,
    )
    .await?;
    let stopped = session
        .api
        .cancel_model_download(plugin.clone(), model.clone())
        .await;
    session.close().await;
    if stopped? {
        println!("stopping the download of {plugin}/{model}; what arrived is kept");
        Ok(exit::OK)
    } else {
        Err(CliError::failed(format!(
            "no download of {plugin}/{model} is running"
        )))
    }
}

pub fn token(cmd: TokenCmd) -> CliResult {
    let store = CredentialStore::default();
    match cmd {
        TokenCmd::Set => {
            if std::io::stdin().is_terminal() {
                eprintln!("Paste the Hugging Face token (read access is enough) and press Enter:");
            }
            let mut line = String::new();
            std::io::stdin().lock().read_line(&mut line)?;
            let token = line.trim();
            if token.is_empty() {
                return Err(CliError::usage("no token on stdin"));
            }
            store
                .set(HF_TOKEN_ACCOUNT, token)
                .map_err(|e| CliError::failed(e.to_string()))?;
            println!("stored the Hugging Face token in the OS keychain");
        }
        TokenCmd::Clear => {
            let removed = store
                .delete(HF_TOKEN_ACCOUNT)
                .map_err(|e| CliError::failed(e.to_string()))?;
            println!(
                "{}",
                if removed {
                    "removed the Hugging Face token"
                } else {
                    "no Hugging Face token was stored"
                }
            );
        }
        TokenCmd::Status => {
            let have = store
                .get(HF_TOKEN_ACCOUNT)
                .map_err(|e| CliError::failed(e.to_string()))?
                .is_some_and(|t| !t.trim().is_empty());
            println!(
                "{}",
                if have {
                    "a Hugging Face token is stored in the OS keychain"
                } else {
                    "no Hugging Face token is stored"
                }
            );
        }
    }
    Ok(exit::OK)
}
