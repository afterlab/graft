//! Results by name, with what made them (`find_results`).

use super::LocalEngine;
use crate::{
    CoreError, FoundResult, MOST_RESULTS, PromptFact, Result, ResultFacts, ResultFind, ResultRef,
    SourceResult, util::other,
};
use graft_engine::{
    JobId, JobSnapshot, OutputKind, OutputRecord, RunManifest, facts,
    manifest::sidecar_path,
    records::{self, DetailsFrom},
};
use graft_graph::GraphDoc;
use graft_types::{NodeTypeRef, fs_util};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// What Preview Any writes about a value.
const VALUE_MIME: &str = "application/vnd.graft.value+json";
/// Its file has at most 64 KiB of the value and what is known of it.
const MOST_VALUE: u64 = 1 << 20;

/// A result, and the record of the run that made it.
type Known = (OutputRecord, Option<RunManifest>);

impl LocalEngine {
    pub(super) async fn results_of(&self, req: ResultFind) -> Result<Vec<FoundResult>> {
        if !(1..=MOST_RESULTS).contains(&req.of.len()) {
            return Err(other(format!("give 1 to {MOST_RESULTS} results")));
        }
        let Some(engine) = self.me.upgrade() else {
            return Err(other("the engine is stopping"));
        };
        // It reads records and folders.
        let work = move || {
            let mut out = Vec::new();
            for of in &req.of {
                for (output, manifest) in engine.named(of)? {
                    let made = manifest.map(|m| engine.facts(&m, &output, req.details));
                    let files = match engine.files_shown(&output) {
                        files if files.is_empty() => vec![output],
                        files => files,
                    };
                    out.extend(files.into_iter().map(|output| FoundResult {
                        of: of.clone(),
                        by: engine.runtime.begun_by(&output.job),
                        made: made.clone(),
                        output,
                    }));
                }
            }
            // Who asks for a result reads its file next.
            let all: Vec<OutputRecord> = out.iter().map(|f| f.output.clone()).collect();
            engine.runtime.lease_files(&all);
            Ok(out)
        };
        tokio::task::spawn_blocking(work)
            .await
            .map_err(|e| other(e.to_string()))?
    }

    fn named(&self, of: &ResultRef) -> Result<Vec<Known>> {
        let found = match of {
            ResultRef::Newest(n) => vec![self.newest(*n)?],
            ResultRef::Path(path) => vec![self.at_path(path)?],
            ResultRef::Job { job, node, port } => {
                let all = match self.runtime.snapshot(job) {
                    Some(snap) if snap.outputs.is_empty() => {
                        let why = match snap.error {
                            Some(e) => format!("it failed: {}", e.message),
                            None => format!("it is {}", word(&snap)),
                        };
                        return Err(other(format!("{} made nothing yet: {why}", job.0)));
                    }
                    Some(snap) => self.of_session(snap),
                    None => self.of_before(job),
                };
                if all.is_empty() {
                    return Err(CoreError::UnknownJob { job: job.clone() });
                }
                of_node(all, job, node.as_deref(), port.as_deref())?
            }
        };
        Ok(found)
    }

    /// What a run of this session made: what it saved before its previews.
    fn of_session(&self, snap: JobSnapshot) -> Vec<Known> {
        let manifest = self.runtime.manifest(&snap.job);
        let mut outputs = snap.outputs;
        outputs.sort_by_key(|o| o.kind != OutputKind::Saved);
        let record = |o: OutputRecord| {
            // The run's own record says what it was given, also when a result was there already.
            let known = manifest.clone().or_else(|| read(&o.manifest));
            (o, known)
        };
        outputs.into_iter().map(record).collect()
    }

    /// The newest first. Job ids sort by time.
    fn runs_with_results(&self) -> Vec<JobSnapshot> {
        let mut jobs = self.runtime.jobs();
        jobs.retain(|j| !j.outputs.is_empty());
        jobs.sort_by(|a, b| b.job.cmp(&a.job));
        jobs
    }

    fn newest(&self, n: usize) -> Result<Known> {
        let jobs = self.runs_with_results();
        let all: usize = jobs.iter().map(|j| j.outputs.len()).sum();
        let mut left = n - 1;
        for job in jobs {
            if left < job.outputs.len() {
                // Once more, for which previews are still there.
                let job = self.runtime.snapshot(&job.job).unwrap_or(job);
                let found = self.of_session(job).into_iter().nth(left);
                return found.ok_or_else(|| other("that result is gone"));
            }
            left -= job.outputs.len();
        }
        Err(other(match all {
            0 => "there is no result of this session yet: run a workflow, or take a path of list_outputs"
                .to_owned(),
            1 => "there is one result of this session: output:1".to_owned(),
            all => format!("the results of this session are output:1 to output:{all}"),
        }))
    }

    /// What a run of an earlier session saved, as far as it is still where it was.
    fn of_before(&self, job: &JobId) -> Vec<Known> {
        let files = self.records().files_of(&job.0);
        let mut all: Vec<Known> = files.iter().filter_map(|f| self.saved(f)).collect();
        all.sort_by(|(a, _), (b, _)| (&a.node, a.index).cmp(&(&b.node, b.index)));
        all
    }

    /// A file counts when it is a result of this session, or an output Graft saved in one of its folders.
    fn at_path(&self, path: &Path) -> Result<Known> {
        let real = real(path);
        let same = |o: &OutputRecord| {
            let name = o.path.file_name() == path.file_name();
            o.path == path || name && self::real(&o.path) == real
        };
        for job in self.runs_with_results() {
            if job.outputs.iter().any(same) {
                let job = self.runtime.snapshot(&job.job).unwrap_or(job);
                let found = self.of_session(job).into_iter().find(|(o, _)| same(o));
                return found.ok_or_else(|| other("that result is gone"));
            }
        }
        // The file a previewed value is.
        for job in self.runs_with_results() {
            for (output, manifest) in self.of_session(job) {
                if let Some(file) = self.files_shown(&output).into_iter().find(same) {
                    return Ok((file, manifest));
                }
            }
        }
        let saved = self.in_an_output_folder(&real).then(|| self.saved(&real));
        // The same words whether the file is there or not.
        saved.flatten().ok_or_else(|| {
            other(format!(
                "{} is not a result Graft knows: list_outputs gives the paths of saved ones",
                path.display()
            ))
        })
    }

    /// A previewed value is a description in JSON. When the value is a file the run made (a drawn SVG), or a list of them,
    /// these are what there is to see. A file from elsewhere stays a name: nobody gets to open it this way.
    fn files_shown(&self, o: &OutputRecord) -> Vec<OutputRecord> {
        if o.mime != VALUE_MIME || o.removed || o.bytes > MOST_VALUE {
            return Vec::new();
        }
        let text = std::fs::read_to_string(&o.path).unwrap_or_default();
        let value: Value = serde_json::from_str(&text).unwrap_or_default();
        let session = self.runtime.session_dir();
        let session = fs_util::canonicalize(session).unwrap_or_else(|_| session.to_path_buf());
        // A file of a worker is described, one of Graft's own nodes is the value.
        let of = |v: &Value| -> Vec<Value> {
            match v {
                Value::Array(all) => all.clone(),
                one => vec![one.clone()],
            }
        };
        let all = of(&value["value"]).into_iter().chain(of(&value["meta"]));
        let all = all.filter_map(|v| {
            let path = PathBuf::from(v.get("path")?.as_str()?);
            let ours = path.is_absolute() && real(&path).starts_with(&session);
            ours.then(|| {
                let about = std::fs::metadata(&path).ok();
                let told = v["mime"].as_str().filter(|m| !m.contains('*'));
                OutputRecord {
                    mime: told.unwrap_or(mime(&path)).to_owned(),
                    bytes: about.as_ref().map_or(0, |m| m.len()),
                    removed: about.is_none(),
                    width: None,
                    height: None,
                    duration_ms: None,
                    meta: Value::Null,
                    text: None,
                    path,
                    ..o.clone()
                }
            })
        });
        all.collect()
    }

    fn in_an_output_folder(&self, real: &Path) -> bool {
        // Of a material the folder counts.
        let folder = match real.file_name().is_some_and(|n| n == "material.json") {
            true => real.parent().and_then(Path::parent),
            false => real.parent(),
        };
        let dirs = self.output_dirs();
        let mut dirs = dirs.iter().filter_map(|d| fs_util::canonicalize(d).ok());
        dirs.any(|d| Some(d.as_path()) == folder || Some(d.as_path()) == real.parent())
    }

    /// The saved output at `path`, from the record of its run.
    fn saved(&self, path: &Path) -> Option<Known> {
        let about = std::fs::metadata(path).ok().filter(|m| m.is_file())?;
        if !records::is_output(Some(self.records()), path, &about) {
            return None;
        }
        let details = records::details(Some(self.records()), path).ok().flatten();
        let manifest: Option<RunManifest> = (details.as_ref()).and_then(|d| {
            serde_json::from_str(&d.text)
                .map_err(|e| tracing::warn!("the record of an output: {e}"))
                .ok()
        });
        let place = match details.map(|d| d.from) {
            Some(DetailsFrom::Beside) => sidecar_path(path),
            Some(DetailsFrom::Kept) => self.records().plain_of(path).unwrap_or_default(),
            // The picture holds its own.
            Some(DetailsFrom::Inside) => path.to_path_buf(),
            None => PathBuf::new(),
        };
        let name = path.file_name()?.to_string_lossy().into_owned();
        let outputs = manifest.iter().flat_map(|m| &m.outputs);
        let all: Vec<_> = outputs.collect();
        let entry = match all.iter().find(|o| o.file == name) {
            Some(one) => Some(*one),
            // It was renamed.
            None if all.len() == 1 => Some(all[0]),
            None => {
                let sha = (!all.is_empty()).then(|| fs_util::sha256_file(path, None).ok());
                let sha = sha.flatten();
                sha.and_then(|sha| all.iter().find(|o| o.sha256 == sha).copied())
            }
        };
        let output = OutputRecord {
            job: JobId(manifest.as_ref().map(|m| m.job.clone()).unwrap_or_default()),
            node: entry.map(|o| o.node.clone()).unwrap_or_default(),
            port: entry.map(|o| o.port.clone()).unwrap_or_default(),
            index: entry.map_or(0, |o| o.index),
            path: path.to_path_buf(),
            mime: mime(path).into(),
            bytes: about.len(),
            width: None,
            height: None,
            duration_ms: None,
            kind: OutputKind::Saved,
            manifest: place,
            meta: Value::Null,
            text: None,
            removed: false,
        };
        Some((output, manifest))
    }

    fn facts(&self, m: &RunManifest, output: &OutputRecord, details: bool) -> ResultFacts {
        let whole = GraphDoc::load(&m.graph.to_string()).ok();
        // Of a workflow that makes several things, what is behind this one.
        let part = whole.as_ref().map(|g| facts::behind(g, &output.node));
        let ours = |path: &str| {
            let all = part.as_ref().is_none_or(|p| p.nodes.is_empty());
            all || (part.as_ref())
                .is_some_and(|p| p.nodes.keys().any(|id| id.as_str() == facts::top(path)))
        };
        let asked = match &part {
            Some(part) => serde_json::to_value(part)
                .ok()
                .and_then(|g| facts::asked(&g)),
            None => facts::asked(&m.graph),
        };
        let mut out = ResultFacts {
            workflow: whole
                .as_ref()
                .map(|g| g.meta.title.clone())
                .unwrap_or_default(),
            created: m.created.clone(),
            run_ms: m.timings.total_ms,
            prompts: asked
                .map(|a| PromptFact {
                    node: a.node,
                    port: a.port,
                    text: a.text,
                })
                .into_iter()
                .collect(),
            seeds: m
                .seeds
                .clone()
                .into_iter()
                .filter(|(n, _)| ours(n))
                .collect(),
            models: m.models.iter().map(|m| m.name.clone()).collect(),
            values: m.values.clone(),
            ..ResultFacts::default()
        };
        if out.workflow.is_empty()
            && let Some(snap) = self.runtime.snapshot(&output.job)
        {
            out.workflow = snap.graph_title;
        }
        let Some(part) = part.as_ref().filter(|_| details) else {
            return out;
        };
        for ((node, port), (ty, value)) in facts::typed(part) {
            for file in facts::files(&value) {
                let path = Path::new(file);
                if path.is_absolute() && path != output.path && self.at_path(path).is_ok() {
                    out.sources.push(SourceResult {
                        path: path.to_path_buf(),
                        node: node.clone(),
                        port: port.clone(),
                    });
                }
            }
            let told = out.prompts.iter().any(|p| p.node == node && p.port == port);
            let seed = value.get("mode").is_some() && out.seeds.contains_key(&node);
            if !told && !seed && self.default_of(&ty, &port).as_ref() != Some(&value) {
                out.settings.insert(format!("{node}:{port}"), value);
            }
        }
        let times = m.timings.nodes.iter().filter(|(n, _)| ours(n));
        out.node_ms = times.map(|(n, ms)| (n.clone(), *ms)).collect();
        out.cached = m.cache.nodes.iter().filter(|n| ours(n)).cloned().collect();
        out
    }

    fn default_of(&self, ty: &NodeTypeRef, port: &str) -> Option<Value> {
        let spec = self.registry().resolve(ty)?;
        let port = spec.inputs.iter().find(|p| p.name.as_str() == port)?;
        port.default.clone()
    }
}

/// The results of this node, or of all that is in it when it is a subgraph, a map or a loop.
fn of_node(
    all: Vec<Known>,
    job: &JobId,
    node: Option<&str>,
    port: Option<&str>,
) -> Result<Vec<Known>> {
    let Some(node) = node else {
        return Ok(all);
    };
    let nodes: std::collections::BTreeSet<String> =
        all.iter().map(|(o, _)| o.node.clone()).collect();
    let inside = |o: &OutputRecord| {
        let rest = o.node.strip_prefix(node);
        rest.is_some_and(|r| r.is_empty() || r.starts_with(['/', '[']))
    };
    let mut found: Vec<Known> = all.into_iter().filter(|(o, _)| inside(o)).collect();
    // Of a node that saves or shows, the input it takes is as good a name as the file it makes.
    if found.iter().any(|(o, _)| Some(o.port.as_str()) == port) {
        found.retain(|(o, _)| Some(o.port.as_str()) == port);
    }
    if found.is_empty() {
        let nodes: Vec<String> = nodes.into_iter().collect();
        return Err(other(format!(
            "{node} has no result in {}; these nodes have: {}. To see what another node gives, run with the target node:port",
            job.0,
            nodes.join(", ")
        )));
    }
    Ok(found)
}

fn word(snap: &JobSnapshot) -> String {
    let word = serde_json::to_value(snap.status).ok();
    word.and_then(|w| Some(w.as_str()?.to_owned()))
        .unwrap_or_default()
}

fn read(manifest: &Path) -> Option<RunManifest> {
    serde_json::from_str(&records::named_by_record(manifest)?).ok()
}

/// The path with its folder as the system names it, whatever link or `..` is in it.
fn real(path: &Path) -> PathBuf {
    let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else {
        return path.to_path_buf();
    };
    fs_util::canonicalize(folder).map_or_else(|_| path.to_path_buf(), |f| f.join(name))
}

fn mime(path: &Path) -> &'static str {
    let ending = path
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    match ending.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "avif" => "image/avif",
        "tif" | "tiff" => "image/tiff",
        "psd" => "image/vnd.adobe.photoshop",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "txt" | "md" | "srt" | "csv" => "text/plain",
        "json" => "application/json",
        "glb" => "model/gltf-binary",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
#[path = "results_tests.rs"]
mod tests;
