//! One tool call: the model's arguments to the tool, the tool's answer to short text. The tools themselves are Graft's MCP
//! ones ([`graft_mcp::call_tool`]); their refusals reach the model word for word.

use super::{OPS, TOOLS, stop::Stop, turn::without_places, views};
use crate::chats::AssetTouch;
use crate::context::prepare;
use crate::context::{
    changes, fit, fit_lines,
    problems::{First, line, place, problem, told},
};
use graft_core::{
    ASSISTANT, ASSISTANT_FOLDERS, ApprovalDecision, DocId, EngineApi, EngineEvent, ImportFolder,
    ImportFound, JobId, JobSnapshot, LocalEngine, OutputRecord, Preparation, PreparePlan,
    graph::{
        ChangesSince, CoalesceKey, Diagnostic, GraphDoc, HeldNode, NotRun, Revision, RunPath,
        Severity, SubgraphAbout, SubgraphSocket, Unproven,
    },
    types::{AssetUndo, fs_util::size_label},
};
use graft_mcp::{
    assets::{self, Access, Things},
    call::{Call, Caller},
    lines::{LARGE, Types, Which, count, lines, near as neighbours, places, quoted, short_value},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
};

/// Hits of a search, files of a list: more only cost the model time.
const HITS: u32 = 10;
const FILES: usize = 30;
const DOWNLOADS: usize = 15;
/// Pictures of a run a model that sees is shown.
const SHOWN: usize = 2;
/// Said with an asset the Assistant made or changed, as a version keeps it.
const MADE_BY: &str = "the Assistant, from this chat";
/// Bytes of an answer about a large workflow, and of those the lines of its nodes; the ids of the rest follow.
const GRAPH: usize = 5_800;
const LINES: usize = 3_400;
/// Bytes of an answer about problems.
const PROBLEMS: usize = 2_600;
/// Calls of a subgraph that are told one by one.
const CALLS: usize = 12;
/// Nodes a run held or left out, told one by one.
const LEFT: usize = 8;
/// Characters of an error's details.
const DETAIL: usize = 600;

/// What the tools of a turn started and Stop has to end.
#[derive(Default)]
pub(super) struct Started {
    jobs: Mutex<Vec<JobId>>,
    download: Mutex<Option<(String, String)>>,
}

impl Started {
    pub fn jobs(&self) -> Vec<JobId> {
        self.jobs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn set_download(&self, d: Option<(String, String)>) {
        *self.download.lock().unwrap_or_else(PoisonError::into_inner) = d;
    }

    /// Denies the assistant's open questions, cancels its runs and its download.
    pub async fn end(&self, engine: &Arc<LocalEngine>) {
        for q in engine.pending_approvals() {
            if is_ours(&q.origin) {
                let reason = Some("the user stopped the assistant".into());
                engine.resolve_approval(&q.id, ApprovalDecision::Denied { reason });
            }
        }
        for job in self.jobs() {
            let _ = engine.cancel(job).await;
        }
        let download = self
            .download
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some((plugin, model)) = download {
            let _ = engine.cancel_model_download(plugin, model).await;
        }
    }
}

pub(super) fn is_ours(origin: &graft_core::graph::Origin) -> bool {
    matches!(origin, graft_core::graph::Origin::Mcp { client } if client == ASSISTANT)
}

#[derive(Default)]
pub(super) struct Answer {
    pub text: String,
    pub failed: bool,
    pub pictures: Vec<PathBuf>,
    pub jobs: Vec<String>,
    /// What it began in the background.
    pub preparation: Option<String>,
    /// The document a template was opened as: the chat goes there.
    pub moved: Option<DocId>,
    pub edited: bool,
    /// The revision an edit of the nodes led to.
    pub revision: Option<Revision>,
    /// The assets it made or changed.
    pub assets: Vec<AssetTouch>,
    /// How those changes are taken back.
    pub undo: Vec<AssetUndo>,
}

impl Answer {
    fn ok(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    fn failed(text: impl Into<String>) -> Self {
        Self {
            failed: true,
            ..Self::ok(text)
        }
    }
}

pub(super) struct Tools<'a> {
    pub engine: &'a Arc<LocalEngine>,
    pub api: &'a Arc<dyn EngineApi>,
    pub stop: &'a Stop,
    /// The user said something: a tool that only waits answers at once, so that it is read.
    pub said: &'a Stop,
    pub started: &'a Started,
    pub doc: DocId,
    pub turn: CoalesceKey,
    pub sees: bool,
    /// What this model or program may see of the user's assets.
    pub access: &'a Access,
    /// The files attached in this chat, in order.
    pub attached: &'a [PathBuf],
}

#[async_trait::async_trait]
impl Caller for &Stop {
    fn name(&self) -> String {
        ASSISTANT.into()
    }
    fn wants_progress(&self) -> bool {
        false
    }
    async fn progress(&self, _: f64, _: Option<f64>, _: String) {}
    async fn cancelled(&self) {
        self.wait().await;
    }
}

impl Tools<'_> {
    pub async fn call(&self, name: &str, args: &Value) -> Answer {
        let done = match name {
            "search_nodes" => self.search(args).await,
            "describe_node" => self.describe(args).await,
            "get_graph" => self.graph(args).await,
            "edit_graph" => self.edit(args).await,
            "tidy_workflow" => self.tidy(args).await,
            "view_workflow" => self.view(args).await,
            "validate_graph" => self.validate(args).await,
            "set_selection" => self.select(args).await,
            "list_models" => self.models(args).await,
            "import_model" => self.import(args).await,
            "download_models" => self.download(args).await,
            "prepare_workflow" => self.prepare(args).await,
            "run" => self.run(args).await,
            "open_template" => self.template(args).await,
            "list_outputs" => self.outputs(args).await,
            "mark_outputs" => self.mark(args).await,
            "list_assets" => self.list_assets(args).await,
            "edit_asset" => self.edit_asset(args).await,
            // Whatever the model is talked into: nothing but these.
            _ => Err(format!(
                "there is no tool {name:?}; the tools are {}",
                TOOLS.join(", ")
            )),
        };
        let mut answer = done.unwrap_or_else(Answer::failed);
        if self.access.leaves() {
            answer.text = assets::without_places(self.api, self.access, &answer.text).await;
        }
        answer
    }

    fn context(&self) -> Call<'_> {
        Call {
            engine: self.api,
            caller: &self.stop,
            attached: true,
            doc: Some(self.doc.clone()),
            turn: Some(self.turn.clone()),
            assets: self.access,
        }
    }

    async fn list_assets(&self, args: &Value) -> Result<Answer, String> {
        let given = args.as_object().cloned();
        let found = assets::list(&self.context(), given, self.sees).await?;
        Ok(Answer {
            pictures: found.pictures,
            ..Answer::ok(found.text)
        })
    }

    async fn edit_asset(&self, args: &Value) -> Result<Answer, String> {
        let things = Things {
            results: self.results(),
            attachments: self.attached.to_vec(),
            paths: false,
        };
        let given = args.as_object().cloned();
        let done = assets::edit(&self.context(), given, &things, MADE_BY).await?;
        Ok(Answer {
            assets: vec![AssetTouch {
                id: done.asset,
                name: done.name,
            }],
            undo: done.undo,
            ..Answer::ok(done.text)
        })
    }

    fn results(&self) -> Vec<assets::Thing> {
        results(self.engine, &self.doc)
    }

    /// The tool's answer as text, and whether it is a refusal.
    async fn raw(&self, name: &str, args: Value) -> (bool, Vec<String>) {
        let (refused, blocks) = self.blocks(name, args).await;
        let text = |b: &Value| b["text"].as_str().map(str::to_owned);
        (refused, blocks.iter().filter_map(text).collect())
    }

    async fn blocks(&self, name: &str, args: Value) -> (bool, Vec<Value>) {
        let call = self.context();
        let Some(reply) = graft_mcp::call_tool(&call, name, args.as_object().cloned()).await else {
            let why = format!("there is no tool {name:?}");
            return (true, vec![json!({"text": why})]);
        };
        let reply = reply.unwrap_or_else(|refusal| refusal);
        let blocks = reply.content.iter().map(|b| json!(b));
        (reply.is_error, blocks.collect())
    }

    /// The tool's JSON answer; a refusal as the sentence it gave, with the problems it names.
    async fn json(&self, name: &str, args: Value) -> Result<Value, String> {
        let (refused, blocks) = self.raw(name, args).await;
        let first = blocks.first().cloned().unwrap_or_default();
        if !refused {
            return serde_json::from_str(&first).map_err(|e| e.to_string());
        }
        let details: Option<Value> = blocks.get(1).and_then(|b| serde_json::from_str(b).ok());
        let found = details.map(|d| diagnostics(&d["diagnostics"]));
        let lines: Vec<String> = found.iter().flatten().map(problem).collect();
        // A refused run may say them in its sentence already.
        let new = lines.iter().filter(|l| !first.contains(l.as_str()));
        Err(new.fold(first.clone(), |text, line| format!("{text}\n- {line}")))
    }

    fn types(&self) -> Types {
        types(self.engine)
    }

    async fn document(&self) -> Result<GraphDoc, String> {
        // Not from the tool: what get_graph answers leaves out what a program of another vendor is not told of the assets,
        // and is no workflow any more.
        let got = self.api.get_graph(self.doc.clone()).await;
        let (_, graph) = got.map_err(|e| e.to_string())?;
        let clean = without_places(self.api, self.access, graph).await;
        clean.ok_or_else(|| "The workflow cannot be read.".into())
    }

    async fn search(&self, args: &Value) -> Result<Answer, String> {
        let mut q = only(args, &["query", "accepts", "produces"]);
        q["limit"] = json!(HITS);
        let found = self.json("search_nodes", q).await?;
        let types = self.types();
        let line = |n: &Value| {
            let ty = n["type"].as_str().unwrap_or_default();
            let short = ty
                .parse()
                .map_or_else(|_| ty.to_owned(), |t| types.name(&t));
            let (title, about) = (str(&n["title"]), str(&n["description"]));
            let about = about.lines().next().unwrap_or_default();
            format!("{short} \"{title}\": {about} | {}", str(&n["signature"]))
        };
        let lines: Vec<String> = found.as_array().into_iter().flatten().map(line).collect();
        Ok(Answer::ok(match lines.is_empty() {
            true => "Nothing found. Try one simpler word.".to_owned(),
            false => lines.join("\n"),
        }))
    }

    async fn describe(&self, args: &Value) -> Result<Answer, String> {
        let v = self.json("describe_node", only(args, &["type"])).await?;
        if v["calls"].is_array() {
            let about = serde_json::from_value(v).map_err(|e| e.to_string())?;
            return Ok(Answer::ok(subgraph(&about)));
        }
        let ty = str(&v["type"]);
        let short = ty
            .parse()
            .map_or_else(|_| ty.to_owned(), |t| self.types().name(&t));
        let mut out = format!(
            "{short} \"{}\": {}\ninputs:\n",
            str(&v["title"]),
            str(&v["description"])
        );
        for p in v["inputs"].as_array().into_iter().flatten() {
            let _ = writeln!(out, "- {}", port(p));
        }
        out.push_str("outputs:\n");
        for p in v["outputs"].as_array().into_iter().flatten() {
            let _ = writeln!(out, "- {}: {}", str(&p["name"]), str(&p["type"]));
        }
        Ok(Answer::ok(out.trim_end()))
    }

    async fn graph(&self, args: &Value) -> Result<Answer, String> {
        if let Some(since) = args["since"].as_u64() {
            return self.since(since).await;
        }
        let doc = self.document().await?;
        let mut asked = only(args, &["scope", "types", "find", "upstream", "downstream"]);
        let ids = strings(&args["nodes"]);
        if !ids.is_empty() {
            let here = places(&doc, &ids);
            if here.is_empty() {
                return Err("None of these nodes is in the workflow.".into());
            }
            // What they are linked to comes along.
            let near: BTreeSet<String> = (neighbours(&doc, &here).into_iter())
                .map(|(_, id)| id.to_string())
                .collect();
            asked["nodes"] = json!(near);
        }
        let all = asked.as_object().is_some_and(serde_json::Map::is_empty);
        asked["as"] = json!("lines");
        if args["layout"] == true {
            asked["include_layout"] = json!(true);
        }
        let got = self.json("get_graph", asked).await?;
        let found = str(&got["lines"]);
        if found.is_empty() {
            return Ok(Answer::ok(match all {
                true => "The workflow is empty.",
                false => "No node of the workflow is like that.",
            }));
        }
        let mut rest = String::new();
        if all && let Some(used) = assets::used_line(&doc.assets) {
            let _ = writeln!(rest, "assets it uses: {used}");
        }
        for scope in got["arrangement"].as_array().into_iter().flatten() {
            rest.push_str(&arranged(scope));
        }
        if count(&doc) <= LARGE {
            return Ok(Answer::ok(format!("{found}{rest}").trim_end()));
        }
        let mut out = format!(
            "{} nodes in all, revision {}\n",
            count(&doc),
            got["revision"]
        );
        // Places are asked for to be read: they share the room with the nodes.
        let room = match rest.is_empty() {
            true => (LINES, GRAPH),
            false => (LINES / 2, GRAPH / 2),
        };
        out.push_str(&shortened(found, room.0, room.1 - out.len()));
        out.push_str(&fit_lines(&rest, GRAPH.saturating_sub(out.len() + 60)));
        Ok(Answer::ok(out.trim_end()))
    }

    async fn since(&self, since: Revision) -> Result<Answer, String> {
        let got = self.json("get_graph", json!({"since": since})).await?;
        let got: ChangesSince = serde_json::from_value(got).map_err(|e| e.to_string())?;
        if got.too_old {
            return Ok(Answer::ok(format!(
                "Revision {since} is too long ago, or of a workflow that was opened again. Read the workflow as it is now, at revision {}.",
                got.revision
            )));
        }
        let doc = self.document().await?;
        let mut out = format!("since revision {since}, now revision {}\n", got.revision);
        let what = changes::told(&got.changes, &doc, &self.types());
        if what.is_empty() {
            out.push_str("Nothing changed.\n");
        }
        out.push_str(&fit_lines(&what, LINES));
        if !got.problems_gone.is_empty() {
            let _ = writeln!(out, "problems that are gone: {}", got.problems_gone.len());
        }
        if !got.problems_new.is_empty() {
            let new = self.told(&doc, &got.problems_new);
            let _ = write!(out, "new problems:\n{new}");
        }
        Ok(Answer::ok(out.trim_end()))
    }

    /// Problems in the room those of a message have.
    fn told(&self, doc: &GraphDoc, problems: &[Diagnostic]) -> String {
        let first = First {
            near: &BTreeSet::new(),
            fresh: &[],
        };
        let bytes = self.engine.config.assistant.problem_bytes;
        told(doc, problems, &first, bytes)
    }

    async fn problems(&self) -> Result<Vec<Diagnostic>, String> {
        let v = self.json("validate_graph", json!({})).await?;
        Ok(diagnostics(&v["diagnostics"]))
    }

    /// The problems in groups or those that are asked for, and what a run of `targets` would do.
    async fn validate(&self, args: &Value) -> Result<Answer, String> {
        let targets = strings(&args["targets"]);
        let mut asked = json!({});
        if args["path"] == true {
            asked["level"] = json!("resource");
        }
        if !targets.is_empty() {
            // As `run` with targets does it.
            asked["targets"] = json!(targets);
            asked["hold"] = json!(["requests", "files"]);
        }
        let v = self.json("validate_graph", asked).await?;
        let mut all = diagnostics(&v["diagnostics"]);
        let is = |k: &str, has: Option<String>| {
            let asked = args[k].as_str().filter(|a| !a.is_empty());
            asked.is_none_or(|a| has.as_deref() == Some(a))
        };
        let group = str(&args["group"]);
        let of_group =
            |d: &Diagnostic| group.is_empty() || d.code == group || d.id.as_deref() == Some(group);
        let whole = all.len();
        all.retain(|d| {
            of_group(d)
                && is("scope", Some(d.scope.to_string()))
                && is("node", d.node.as_ref().map(ToString::to_string))
        });
        let count_of = |s: Severity| all.iter().filter(|d| d.severity == s).count();
        let mut out = match all.len() {
            0 if whole == 0 => "No problems.\n".to_owned(),
            0 => format!("None of the {whole} problems is like that.\n"),
            _ => {
                let warnings = count_of(Severity::Warning);
                let errors = many(count_of(Severity::Error) as u64, "problem");
                match warnings {
                    0 => format!("{errors}:\n"),
                    n => format!("{errors}, {}:\n", many(n as u64, "warning")),
                }
            }
        };
        let some = ["group", "scope", "node"]
            .iter()
            .any(|k| !str(&args[*k]).is_empty());
        let offset = args["offset"].as_u64().unwrap_or(0) as usize;
        if some || offset > 0 {
            out.push_str(&page(&all, offset));
        } else {
            let first = First {
                near: &BTreeSet::new(),
                fresh: &[],
            };
            out.push_str(&told(&self.document().await?, &all, &first, PROBLEMS));
        }
        if let Ok(path) = serde_json::from_value::<RunPath>(v["path"].clone()) {
            let unproven: Vec<Unproven> =
                serde_json::from_value(v["unproven"].clone()).unwrap_or_default();
            out.push_str(&would_run(&path, &unproven));
        }
        let assets = strings(&v["assets"]).join("\n");
        if !assets.is_empty() {
            out.push_str(&fit_lines(&assets, PROBLEMS / 4));
        }
        Ok(Answer::ok(out.trim_end()))
    }

    /// The edit, and the problems it made: those that were there before are not its fault.
    async fn edit(&self, args: &Value) -> Result<Answer, String> {
        let undo = str(&args["undo"]);
        let mut ops = args["ops"].as_array().cloned().unwrap_or_default();
        match (ops.is_empty(), undo.is_empty()) {
            (true, true) => return Err("ops is empty: there is nothing to change".into()),
            (false, false) => return Err("give ops or undo, not both".into()),
            _ => {}
        }
        for (i, op) in ops.iter_mut().enumerate() {
            if let (Some(op), Some(scope)) = (op.as_object_mut(), args["scope"].as_str()) {
                op.entry("scope").or_insert(json!(scope));
            }
            let name = str(&op["op"]);
            if !OPS.contains(&name) {
                return Err(format!(
                    "ops[{i}]: no op {name:?}; the ops are {}",
                    OPS.join(", ")
                ));
            }
            if let Some(ty) = op["type"].as_str() {
                let full = graft_core::resolve_node_type(&**self.api, ty).await;
                let full =
                    full.map_err(|e| format!("ops[{i}]: {e}; search_nodes finds its name"))?;
                op["type"] = json!(full.to_string());
            }
        }
        let mut tx = only(args, &["label", "undo"]);
        if undo.is_empty() {
            tx["ops"] = json!(ops);
        }
        let preview = args["preview"] == true;
        if preview {
            tx["preview"] = json!(true);
        }
        let mut done = self.json("edit_graph", tx).await?;
        let edit = done["edit"].as_str().map(str::to_owned);
        let summary = done["summary"].clone();
        let mut out = match (preview, undo.is_empty()) {
            (true, _) => format!(
                "Nothing is changed yet. It would change {} and {}, and solve {}.",
                many(summary["nodes_modified"].as_u64().unwrap_or(0), "node"),
                many(summary["links_changed"].as_u64().unwrap_or(0), "link"),
                many(
                    summary["problems_resolved"].as_u64().unwrap_or(0),
                    "problem"
                ),
            ),
            (false, true) => "Done.".to_owned(),
            (false, false) if edit.is_none() => {
                format!("There is nothing left of {undo} to take back.")
            }
            (false, false) => format!("Took {undo} back."),
        };
        for (asked, given) in done["id_map"].as_object().into_iter().flatten() {
            if given != asked.as_str() {
                let _ = write!(out, "\nThe id of {asked} is {}.", str(given));
            }
        }
        for k in done["kept"].as_array().into_iter().flatten() {
            let scope = match str(&k["scope"]) {
                "root" | "" => String::new(),
                inner => format!(" in {inner}"),
            };
            let _ = write!(
                out,
                "\nLeft as it is: {}{scope}: {}.",
                str(&k["what"]),
                str(&k["why"])
            );
        }
        for line in strings(&done["assets"]) {
            let _ = write!(out, "\n{line}.");
        }
        let new = diagnostics(&done["diagnostics"]);
        let revision = done["revision"].as_u64();
        // What a later version of the tool adds is passed on as it is.
        if let Some(fields) = done.as_object_mut() {
            let known = [
                "doc",
                "revision",
                "id_map",
                "changes",
                "diagnostics",
                "assets",
                "edit",
                "summary",
                "kept",
                "preview",
            ];
            for known in known {
                fields.remove(known);
            }
            fields.retain(|_, v| !v.is_null());
            if !fields.is_empty() {
                let _ = write!(out, "\n{done}");
            }
        }
        let new: Vec<Diagnostic> = new
            .into_iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        if new.is_empty() {
            let errors = |all: Vec<Diagnostic>| {
                let errors = all.iter().filter(|d| d.severity == Severity::Error);
                errors.count()
            };
            match preview {
                true => out.push_str(" No new problems."),
                false => match errors(self.problems().await.unwrap_or_default()) {
                    0 => out.push_str(" The workflow has no problems."),
                    left => {
                        let _ = write!(out, " No new problems; {left} from before are left.");
                    }
                },
            }
        } else {
            let lines = self.told(&self.document().await?, &new);
            let _ = write!(out, "\nNew problems:\n{}", lines.trim_end());
        }
        if let Some(edit) = &edit {
            let _ = write!(
                out,
                "\nThis edit: {edit}, revision {}.",
                revision.unwrap_or(0)
            );
        }
        Ok(Answer {
            edited: edit.is_some(),
            revision: revision.filter(|_| edit.is_some()),
            ..Answer::ok(out)
        })
    }

    /// Graft's own tidy: the layout when the model asks for stages, nodes or nothing else, the moves and the tab's name.
    async fn tidy(&self, args: &Value) -> Result<Answer, String> {
        let mut asked = only(args, &["moves", "name", "scope", "frames"]);
        let laid = only(args, &["stages", "nodes", "stages_as"]);
        let nothing_else = ["moves", "name", "frames"]
            .iter()
            .all(|k| asked.get(k).is_none());
        if laid.as_object().is_some_and(|l| !l.is_empty()) || nothing_else {
            asked["layout"] = laid;
        }
        let only_name = ["layout", "moves", "frames"]
            .iter()
            .all(|k| asked.get(k).is_none());
        let done = self.json("tidy_workflow", asked).await?;
        let stages = done["stages"].as_array().map_or(&[][..], Vec::as_slice);
        let moved = done["moved"].as_u64().unwrap_or(0);
        let mut out = match stages.len() {
            0 if moved == 0 => String::new(),
            0 => format!("Moved {}.", many(moved, "node")),
            n => {
                let nodes: usize = stages
                    .iter()
                    .map(|s| s["nodes"].as_array().map_or(0, Vec::len))
                    .sum();
                format!(
                    "Tidied the workflow: {} in {}.",
                    many(nodes as u64, "node"),
                    many(n as u64, "stage")
                )
            }
        };
        for (i, s) in stages.iter().enumerate() {
            let name = match str(&s["name"]) {
                "" => format!("Stage {}", i + 1),
                name => name.to_owned(),
            };
            let _ = write!(out, "\n- {name}: {}", strings(&s["nodes"]).join(", "));
        }
        let locked = strings(&done["locked"]);
        if !locked.is_empty() {
            let _ = write!(
                out,
                "\nLocked, left where they were: {}.",
                locked.join(", ")
            );
        }
        let frames = strings(&done["locked_frames"]);
        if !frames.is_empty() {
            let _ = write!(
                out,
                "\nLocked frames, left where they were: {}.",
                frames.join(", ")
            );
        }
        let mut edited = moved > 0 || done["title"].is_string();
        for f in done["frames"].as_array().into_iter().flatten() {
            let what = str(&f["what"]);
            edited |= what != "kept";
            // The stages above say it.
            if what == "added" && stages.iter().any(|s| s["frame"] == f["id"]) {
                continue;
            }
            let _ = write!(
                out,
                "\nFrame {} {} {what}",
                str(&f["id"]),
                quoted(str(&f["title"]))
            );
            if let Some(was) = f["was"].as_str() {
                let _ = write!(out, " (was {})", quoted(was));
            }
            if let Some(why) = f["why"].as_str() {
                let _ = write!(out, ": {why}");
            }
            out.push('.');
        }
        if !only_name {
            if out.is_empty() {
                out.push_str("Nothing changed place.");
            }
            let _ = write!(out, "\n{}", wrong(&done["arrangement"]));
        }
        let tab = match (done["title"].as_str(), done["renamed"].as_str()) {
            (Some(title), _) => Some(title.to_owned()),
            (_, Some(file)) => graft_core::types::docfile::stem(file),
            _ => None,
        };
        if let Some(tab) = tab {
            let _ = write!(out, "\nRenamed the tab to {}.", quoted(&tab));
        }
        if let Some(why) = done["not_renamed"].as_str() {
            let _ = write!(out, "\nThe file was not renamed: {why}");
        }
        let out = match out.trim_start() {
            "" => "Nothing changed place.".to_owned(),
            said => said.to_owned(),
        };
        Ok(Answer {
            edited,
            ..Answer::ok(out)
        })
    }

    /// The picture of the workflow for a model that sees, and the list of what is wrong for every one.
    async fn view(&self, args: &Value) -> Result<Answer, String> {
        let asked = only(args, &["nodes", "scope"]);
        let (refused, blocks) = self.blocks("view_workflow", asked).await;
        let first = blocks.first().map_or("", |b| str(&b["text"]));
        if refused {
            return Err(first.to_owned());
        }
        let about: Value = serde_json::from_str(first).map_err(|e| e.to_string())?;
        let mut out = wrong(&about);
        if !self.sees {
            out.push_str(
                "\nYou cannot see pictures: get_graph with layout says where everything is.",
            );
            return Ok(Answer::ok(out));
        }
        let blank = strings(&about["blank"]);
        if !blank.is_empty() {
            let _ = write!(
                out,
                "\nLeft blank, the user's own pictures: {}.",
                blank.join(", ")
            );
        }
        let data = blocks.iter().find_map(|b| b["data"].as_str());
        let path = data.map(|d| views::keep(&self.engine.config.data_dir, d));
        let path = path.ok_or("there is no picture")?;
        Ok(Answer {
            pictures: vec![path.map_err(|e| format!("the picture was not written: {e}"))?],
            ..Answer::ok(out)
        })
    }

    async fn select(&self, args: &Value) -> Result<Answer, String> {
        let doc = self.document().await?;
        let ids = strings(&args["nodes"]);
        let mut items = Vec::new();
        for id in &ids {
            let of = doc.scopes().into_iter().find(|s| {
                let nodes = doc.scope_nodes(s).into_iter().flat_map(|n| n.keys());
                nodes.into_iter().any(|n| n.as_str() == id)
            });
            let scope = of.ok_or_else(|| format!("no node is called {id:?}"))?;
            items.push(json!({"kind": "node", "id": [scope, id]}));
        }
        let args = json!({"op": "set", "items": items});
        self.json("set_selection", args).await?;
        Ok(Answer::ok(format!("Selected: {}.", ids.join(", "))))
    }

    async fn outputs(&self, args: &Value) -> Result<Answer, String> {
        let mut q = only(args, &["mark"]);
        q["limit"] = json!(HITS);
        let page = self.json("list_outputs", q).await?;
        let mut out = format!(
            "{} kept, {} rejected, {} without a mark.",
            page["kept"], page["rejected"], page["unmarked"]
        );
        for o in page["outputs"].as_array().into_iter().flatten() {
            let mark = o["mark"]
                .as_str()
                .map_or(String::new(), |m| format!(", {m}"));
            let _ = write!(out, "\n{} ({}{mark})", str(&o["path"]), str(&o["modified"]));
        }
        Ok(Answer::ok(out))
    }

    async fn mark(&self, args: &Value) -> Result<Answer, String> {
        let done = self
            .json("mark_outputs", only(args, &["paths", "mark"]))
            .await?;
        Ok(Answer::ok(format!("Marked: {}.", done["marked"])))
    }

    async fn models(&self, args: &Value) -> Result<Answer, String> {
        let query = only(args, &["kind", "arch", "query"]);
        let here = self.json("list_models", query).await?;
        let declared = self.json("list_declared_models", json!({})).await?;
        let own = |m: &&Value| {
            // The assistant's own files fit no input.
            let name = str(&m["name"]);
            let of = |id: &&str| name.contains(&format!("llm/{id}/"));
            m["unsupported"].is_null() && !ASSISTANT_FOLDERS.iter().any(of)
        };
        let about = |m: &Value| {
            let arch = m["arch"]
                .as_str()
                .map_or(String::new(), |a| format!(", {a}"));
            let size = size_label(m["size"].as_u64().unwrap_or(0));
            format!("{}{arch}, {size}", str(&m["kind"]))
        };
        let files: Vec<&Value> = here.as_array().into_iter().flatten().filter(own).collect();
        let mut out = String::new();
        for m in files.iter().take(FILES) {
            let _ = writeln!(out, "{} ({})", quoted(str(&m["name"])), about(m));
        }
        if files.len() > FILES {
            let _ = writeln!(
                out,
                "and {} more: ask for a kind or a word",
                files.len() - FILES
            );
        }
        if files.is_empty() {
            out.push_str("No such file on this PC.\n");
        }
        let wanted = |m: &&Value| {
            let is = |k: &str| {
                let asked = args[k].as_str().filter(|a| !a.is_empty());
                asked.is_none_or(|a| m[k].as_str().is_some_and(|v| v.starts_with(a)))
            };
            let text = format!("{} {}", str(&m["title"]), str(&m["name"])).to_lowercase();
            let words = args["query"].as_str().unwrap_or_default().to_lowercase();
            m["installed"] == false
                && is("kind")
                && is("arch")
                && words.split_whitespace().all(|w| text.contains(w))
        };
        let more: Vec<&Value> = (declared.as_array().into_iter().flatten())
            .filter(wanted)
            .collect();
        if !more.is_empty() {
            out.push_str("Can be downloaded:\n");
        }
        for m in more.iter().take(DOWNLOADS) {
            let (title, plugin, model) = (str(&m["title"]), str(&m["plugin"]), str(&m["model"]));
            let _ = writeln!(out, "{title} ({}): plugin={plugin} model={model}", about(m));
        }
        if more.len() > DOWNLOADS {
            let _ = writeln!(out, "and {} more", more.len() - DOWNLOADS);
        }
        Ok(Answer::ok(out.trim_end()))
    }

    async fn download(&self, args: &Value) -> Result<Answer, String> {
        let (plugin, model) = (str(&args["plugin"]), str(&args["model"]));
        if plugin.is_empty() || model.is_empty() {
            return Err("plugin and model are both needed; list_models names them".into());
        }
        self.started
            .set_download(Some((plugin.to_owned(), model.to_owned())));
        let asked = only(args, &["plugin", "model"]);
        let done = tokio::select! {
            biased;
            done = self.json("download_models", asked) => done,
            // Not before it was allowed: the question stays. It goes on by itself, and Stop still ends it.
            () = self.downloads(plugin, model) => {
                return Ok(Answer::ok(format!(
                    "The download of {model} goes on: the user wrote something meanwhile. Read that first. Call \
                     download_models again to wait for it."
                )));
            }
        };
        self.started.set_download(None);
        done?;
        let left = self.problems().await.unwrap_or_default();
        let left: Vec<Diagnostic> = left
            .into_iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        Ok(Answer::ok(match left.is_empty() {
            true => "Downloaded. The workflow has no problems.".to_owned(),
            false => {
                let lines = self.told(&self.document().await?, &left);
                format!("Downloaded. Problems left:\n{}", lines.trim_end())
            }
        }))
    }

    /// Looks at a model file of the user's; with `start` the user is asked and it is brought in.
    async fn import(&self, args: &Value) -> Result<Answer, String> {
        let asked = only(args, &["path", "kind", "folder", "name", "how", "start"]);
        let v = self.json("import_model", asked).await?;
        Ok(Answer {
            preparation: v["preparation"].as_str().map(str::to_owned),
            ..Answer::ok(imported(&v)?)
        })
    }

    /// Asks, and answers when the work has begun: it goes on without the turn.
    async fn prepare(&self, args: &Value) -> Result<Answer, String> {
        let mut asked = only(args, &["then_run", "instead"]);
        asked["start"] = json!(true);
        let v = self.json("prepare_workflow", asked).await?;
        let read = |e: serde_json::Error| e.to_string();
        let plan: PreparePlan = serde_json::from_value(v["plan"].clone()).map_err(read)?;
        let work: Preparation = serde_json::from_value(v["preparation"].clone()).map_err(read)?;
        Ok(Answer {
            // What it fills in, now or later, belongs to this turn's undo step.
            edited: !(plan.downloads.is_empty() && plan.found.is_empty()),
            jobs: work.jobs.iter().map(|j| j.0.clone()).collect(),
            preparation: Some(work.id.clone()),
            ..Answer::ok(prepare::begun(&plan, &work))
        })
    }

    /// Queues first and waits then, so that Stop knows the runs it has to cancel.
    async fn run(&self, args: &Value) -> Result<Answer, String> {
        let targets = strings(&args["targets"]);
        let mut asked = only(args, &["count"]);
        // A part of the workflow is run to see whether it works: it sends, uploads and saves nothing.
        if args["test"] == true || !targets.is_empty() {
            asked["hold"] = json!(["requests", "files"]);
        }
        if !targets.is_empty() {
            asked["targets"] = json!(targets);
        }
        let queued = self.json("run", asked).await?;
        let jobs = strings(&queued["job_ids"]);
        {
            let mut started = self
                .started
                .jobs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            started.extend(jobs.iter().cloned().map(JobId));
        }
        let mut answer = Answer {
            jobs: jobs.clone(),
            ..Answer::default()
        };
        let mut ended = Vec::new();
        let mut goes_on = false;
        for job in &jobs {
            // A failed run is an answer, flagged as a refusal.
            let (_, blocks) = tokio::select! {
                biased;
                done = self.raw("job_status", json!({"job_id": job, "wait": true})) => done,
                () = self.said.wait() => {
                    goes_on = true;
                    break;
                }
            };
            let text = blocks.first().cloned().unwrap_or_default();
            let Ok(v) = serde_json::from_str::<Value>(&text) else {
                return Ok(Answer {
                    failed: true,
                    text,
                    ..answer
                });
            };
            ended.push(v);
        }
        let results = self.results();
        for v in &ended {
            let outputs: Vec<OutputRecord> =
                serde_json::from_value(v["outputs"].clone()).unwrap_or_default();
            let kept = graft_mcp::shown::withheld(&self.context(), &outputs).await;
            self.ran(v, &results, &kept, &targets, &mut answer);
        }
        if goes_on {
            // First, where the window looks for it.
            answer.text.insert_str(
                0,
                &format!(
                    "{}: the user wrote something meanwhile. Read that first. What the run makes is shown to the user \
                     here when it is done; only the user can stop it.\n",
                    crate::GOES_ON
                ),
            );
        }
        answer.text = answer.text.trim_end().to_owned();
        Ok(answer)
    }

    /// Until this download is under way and the user said something.
    async fn downloads(&self, plugin: &str, model: &str) {
        let events = self.api.subscribe();
        loop {
            match events.recv().await {
                Ok(EngineEvent::ModelDownload { progress: p })
                    if p.plugin == plugin && p.model == model =>
                {
                    break;
                }
                Ok(_) => {}
                Err(_) => std::future::pending().await,
            }
        }
        self.said.wait().await;
    }

    /// `results`: for the numbers edit_asset takes them by.
    /// `kept`: results that are an asset as it is and that the user does not show.
    fn ran(
        &self,
        job: &Value,
        results: &[assets::Thing],
        kept: &BTreeMap<usize, String>,
        targets: &[String],
        answer: &mut Answer,
    ) {
        let held: Vec<HeldNode> = serde_json::from_value(job["held"].clone()).unwrap_or_default();
        let not_run: Vec<NotRun> =
            serde_json::from_value(job["not_run"].clone()).unwrap_or_default();
        let (asked, held): (Vec<HeldNode>, Vec<HeldNode>) =
            held.into_iter().partition(|h| targets.contains(&h.node));
        let out = &mut answer.text;
        // What was asked for and did not run comes first.
        for h in asked {
            let _ = writeln!(out, "{}: {}", h.node, h.why);
        }
        match str(&job["status"]) {
            "succeeded" => out.push_str("The run is done.\n"),
            "cancelled" => {
                answer.failed = true;
                out.push_str("The run was cancelled.\n");
            }
            _ => {
                answer.failed = true;
                let e = &job["error"];
                let at = e["node"]
                    .as_str()
                    .map_or(String::new(), |n| format!(" at {n}"));
                let _ = writeln!(out, "The run failed{at}: {}", str(&e["message"]));
                if let Some(detail) = e["detail"].as_str() {
                    // The end of a traceback says most.
                    let skip = detail.chars().count().saturating_sub(DETAIL);
                    let end: String = detail.chars().skip(skip).collect();
                    let _ = writeln!(out, "{end}");
                }
            }
        }
        out.push_str(&left_out(&held, &not_run));
        for (i, o) in (job["outputs"].as_array().into_iter().flatten()).enumerate() {
            if let Some(why) = kept.get(&i) {
                let _ = writeln!(
                    out,
                    "{} made something that is not shown: {why}",
                    str(&o["node"])
                );
                continue;
            }
            let path = PathBuf::from(str(&o["path"]));
            out.push_str(&made(o, &path));
            if let Some(n) = results.iter().position(|r| r.path == path) {
                let _ = write!(out, " (output:{})", n + 1);
            }
            out.push('\n');
            let picture = str(&o["mime"]).starts_with("image/");
            if self.sees && picture && answer.pictures.len() < SHOWN {
                self.access.gave(&path);
                answer.pictures.push(path);
            }
        }
    }

    async fn template(&self, args: &Value) -> Result<Answer, String> {
        let opened = self.json("open_template", only(args, &["name"])).await?;
        let doc = DocId(str(&opened["doc"]).to_owned());
        let there = Tools {
            doc: doc.clone(),
            turn: self.turn.clone(),
            ..*self
        };
        let graph = there.document().await?;
        let mut out = format!("Opened in a new tab: {}\n", quoted(&graph.meta.title));
        if count(&graph) <= LARGE {
            out.push_str(&lines(&graph, &self.types(), &Which::All));
        }
        let problems = there.problems().await.unwrap_or_default();
        out.push_str(&there.told(&graph, &problems));
        Ok(Answer {
            moved: Some(doc),
            ..Answer::ok(out.trim_end())
        })
    }
}

/// Where the nodes and frames of a scope are, and what is wrong.
fn arranged(scope: &Value) -> String {
    let numbers = |v: &Value| {
        let all = v.as_array().into_iter().flatten();
        let all = all.map(|n| n.as_f64().unwrap_or(0.0).round().to_string());
        all.collect::<Vec<_>>().join(" ")
    };
    let mut out = format!("places in {} (x y width height):\n", str(&scope["scope"]));
    for (id, rect) in scope["nodes"].as_object().into_iter().flatten() {
        let _ = writeln!(out, "{id}: {}", numbers(rect));
    }
    for f in scope["frames"].as_array().into_iter().flatten() {
        let _ = write!(
            out,
            "frame {} {} {}: {}; holds {}",
            str(&f["id"]),
            quoted(str(&f["title"])),
            str(&f["color"]),
            numbers(&f["rect"]),
            strings(&f["nodes"]).join(", ")
        );
        if f["locked"] == true {
            out.push_str("; locked");
        }
        if let Some(mode) = f["mode"].as_str() {
            let _ = write!(out, "; {mode}");
        }
        out.push('\n');
    }
    out + &wrong(scope) + "\n"
}

/// What is wrong with an arrangement, in words.
fn wrong(of: &Value) -> String {
    let issues = of["issues"].as_array().map_or(&[][..], Vec::as_slice);
    if issues.is_empty() {
        return "Nothing overlaps, no frame is empty.".into();
    }
    let all: Vec<&str> = issues.iter().map(|i| str(&i["what"])).collect();
    let mut out = format!("Wrong with the arrangement:\n* {}", all.join("\n* "));
    if let Some(more) = of["more_issues"].as_u64().filter(|n| *n > 0) {
        let _ = write!(out, "\n* and {more} more");
    }
    out
}

pub(super) fn types(engine: &LocalEngine) -> Types {
    Types::new(engine.registry().latest_nodes())
}

/// The lines of nodes in `most` bytes, the ids of the others after them, and where even those do not fit how many there
/// are: `bytes` in all.
fn shortened(lines: &str, most: usize, bytes: usize) -> String {
    if lines.len() <= most {
        return lines.to_owned();
    }
    let mut out = String::new();
    // The scope of a line, and the ids that are left, by scope.
    let (mut scope, mut left): (&str, Vec<(&str, Vec<&str>)>) = ("root", Vec::new());
    for line in lines.lines() {
        let inner = line.strip_prefix("inside subgraph ");
        if let Some(head) = inner {
            scope = head.trim_end_matches(':');
        }
        if left.is_empty() && out.len() + line.len() < most {
            let _ = writeln!(out, "{line}");
            continue;
        }
        if inner.is_some() {
            continue;
        }
        let id = line.split(": ").next().unwrap_or_default();
        match left.last_mut().filter(|(s, _)| *s == scope) {
            Some((_, ids)) => ids.push(id),
            None => left.push((scope, vec![id])),
        }
    }
    let of: usize = left.iter().map(|(_, ids)| ids.len()).sum();
    let _ = writeln!(
        out,
        "{of} more, by their ids (scope, nodes, types, find, upstream or downstream show a part whole):"
    );
    // The scopes share what is left.
    let mut scopes = left.len();
    for (scope, ids) in left {
        let share = bytes.saturating_sub(out.len()) / scopes;
        scopes -= 1;
        let mut line = format!("{}, {}: ", fit(scope, 90), ids.len());
        for (i, id) in ids.iter().enumerate() {
            if line.len() + id.len() + 8 > share {
                line.push_str(if i == 0 { "" } else { "..." });
                break;
            }
            let _ = write!(line, "{id} ");
        }
        let _ = writeln!(out, "{}", line.trim_end());
    }
    out
}

/// Problems one by one from `offset` on, each with its id.
fn page(all: &[Diagnostic], offset: usize) -> String {
    let mut out = String::new();
    for (i, d) in all.iter().enumerate().skip(offset) {
        let id = d.id.as_deref().unwrap_or_default();
        let one = format!("{} [{id}]\n", line(d));
        if i > offset && out.len() + one.len() > PROBLEMS - 60 {
            let _ = writeln!(out, "{} more: offset {i}", all.len() - i);
            break;
        }
        out.push_str(&fit(&one, PROBLEMS / 2));
    }
    out
}

/// "a, b and 5 more".
fn first_of(all: &[String], most: usize) -> String {
    let mut out = all[..all.len().min(most)].join(", ");
    if all.len() > most {
        let _ = write!(out, " and {} more", all.len() - most);
    }
    out
}

/// Nodes that do not run, those first that need a held one.
fn skipped(not_run: &[NotRun]) -> String {
    let (needy, others): (Vec<&NotRun>, Vec<&NotRun>) =
        not_run.iter().partition(|n| n.why.starts_with("needs "));
    let all = needy.into_iter().chain(others);
    let all: Vec<String> = all.map(|n| format!("{} ({})", n.node, n.why)).collect();
    first_of(&all, LEFT)
}

/// What a run held and what needed that.
fn left_out(held: &[HeldNode], not_run: &[NotRun]) -> String {
    let mut out = String::new();
    let held: Vec<String> = held
        .iter()
        .map(|h| format!("{} ({})", h.node, h.why))
        .collect();
    if !held.is_empty() {
        let _ = writeln!(out, "Held back: {}", first_of(&held, LEFT));
    }
    if !not_run.is_empty() {
        let _ = writeln!(out, "Did not run: {}", skipped(not_run));
    }
    out
}

/// What a run would do, and what only a run can show.
fn would_run(path: &RunPath, unproven: &[Unproven]) -> String {
    let mut out = match (path.missing.len(), path.runs.len()) {
        (0, 0) => "A run would do nothing.\n".to_owned(),
        (0, n) => format!(
            "A run would take {}: {}\n",
            many(n as u64, "node"),
            first_of(&path.runs, 2 * LEFT)
        ),
        (n, _) => format!(
            "A run would not start: {} in its way ({})\n",
            many(n as u64, "problem"),
            first_of(&path.missing, 3)
        ),
    };
    let held: Vec<String> = path
        .held
        .iter()
        .map(|h| format!("{} ({})", h.node, h.why))
        .collect();
    if !held.is_empty() {
        let _ = writeln!(out, "It would hold back: {}", first_of(&held, LEFT));
    }
    if !path.not_run.is_empty() {
        let _ = writeln!(out, "It would leave out: {}", skipped(&path.not_run));
    }
    let open: Vec<String> = unproven
        .iter()
        .map(|u| {
            format!(
                "{}: {}",
                place(&u.scope, Some(&u.node), u.port.as_ref()),
                u.why
            )
        })
        .collect();
    if !open.is_empty() {
        let _ = writeln!(out, "Only a run shows: {}", first_of(&open, 4));
    }
    fit(&out, PROBLEMS) + if out.len() > PROBLEMS { "\n" } else { "" }
}

/// A subgraph: its sockets, and its calls with what they give.
fn subgraph(about: &SubgraphAbout) -> String {
    let mut out = format!("{} {}\n", about.r#type, quoted(&about.title));
    let mut sockets = |what: &str, all: &[SubgraphSocket], to: &str| {
        let _ = writeln!(out, "{what}:");
        for s in all {
            let _ = write!(out, "- {}: {}", s.name, s.r#type);
            if let Some(default) = &s.default {
                let _ = write!(out, " = {}", fit(&short_value(default), 200));
            }
            if !s.inner.is_empty() {
                let _ = write!(out, ", {to} {}", first_of(&s.inner, LEFT));
            }
            out.push('\n');
        }
    };
    sockets("inputs", &about.inputs, "to");
    sockets("outputs", &about.outputs, "from");
    if !about.inside.is_empty() {
        let inside: Vec<String> = about.inside.iter().map(ToString::to_string).collect();
        let _ = writeln!(out, "uses {}", first_of(&inside, CALLS));
    }
    let _ = writeln!(out, "{}:", many(about.calls.len() as u64, "call"));
    for c in about.calls.iter().take(CALLS) {
        let _ = write!(out, "- {}", place(&c.scope, Some(&c.node), None));
        for (name, v) in &c.inputs {
            let from = v.from.as_ref().map(ToString::to_string);
            let value = v.value.as_ref().map(|v| fit(&short_value(v), 120));
            let _ = match (from, value) {
                (Some(from), Some(value)) => write!(out, " {name}={from}(={value})"),
                (Some(one), None) | (None, Some(one)) => write!(out, " {name}={one}"),
                (None, None) => write!(out, " {name}=?"),
            };
        }
        out.push('\n');
    }
    if about.calls.len() > CALLS {
        let _ = writeln!(out, "and {} more", about.calls.len() - CALLS);
    }
    out.trim_end().to_owned()
}

/// What a model file is, where it can go and what became of it.
fn imported(v: &Value) -> Result<String, String> {
    let found: ImportFound =
        serde_json::from_value(v["found"].clone()).map_err(|e| e.to_string())?;
    let folders: Vec<ImportFolder> =
        serde_json::from_value(v["folders"].clone()).unwrap_or_default();
    let name = quoted(str(&v["name"]));
    let mut out = String::new();
    let kind = found.kind.as_ref().map(ToString::to_string);
    let arch = found.arch.as_ref().map(|a| format!(", {a}"));
    let what = format!(
        "{}{}, {}",
        kind.as_deref().unwrap_or("a file of no kind Graft knows"),
        arch.unwrap_or_default(),
        size_label(found.size)
    );
    if let Some(m) = v["model"]["name"].as_str() {
        let _ = writeln!(out, "It is in Graft now: {} ({what}).", quoted(m));
    } else if v["preparation"].is_string() {
        let _ = writeln!(
            out,
            "The user agreed. {} ({what}) is copied in the background; the user sees the progress. Do not wait for it.",
            name
        );
    } else {
        let _ = writeln!(out, "{what}. Nothing was done yet: start brings it in.");
        for m in v["same"].as_array().into_iter().flatten() {
            let _ = writeln!(
                out,
                "The same file is here already: {}",
                quoted(str(&m["name"]))
            );
        }
        if let Some(taken) = v["taken"].as_str() {
            let _ = writeln!(out, "{} is taken there; {} is free.", quoted(taken), name);
        }
        for f in folders.iter().take(LEFT) {
            let free = f.free_bytes.map(|b| format!(", {} free", size_label(b)));
            let _ = writeln!(
                out,
                "folder {} ({}{})",
                quoted(&f.path.to_string_lossy()),
                f.kind,
                free.unwrap_or_default()
            );
        }
    }
    if found.can_run_code {
        out.push_str("It is a pickle file: it can run code when it is loaded.\n");
    }
    if let Some(note) = v["note"].as_str() {
        let _ = writeln!(out, "{note}");
    }
    Ok(out.trim_end().to_owned())
}

/// `steps: Int = 28 (1 to 200)`, with the choices, whether it may be left out, and the label the user sees.
fn port(p: &Value) -> String {
    let mut out = format!("{}: {}", str(&p["name"]), str(&p["type"]));
    if !p["default"].is_null() {
        let _ = write!(out, " = {}", p["default"]);
    } else if p["optional"] == true {
        out.push_str(", optional");
    } else {
        out.push_str(", needed");
    }
    let limits = &p["constraints"];
    if let (Some(min), Some(max)) = (limits["min"].as_f64(), limits["max"].as_f64()) {
        let _ = write!(out, " ({min} to {max})");
    }
    let choices = strings(&limits["choices"]);
    if !choices.is_empty() {
        let _ = write!(out, " one of {}", choices.join(", "));
    }
    if !p["variadic"].is_null() {
        let _ = write!(out, ", a list: {0}.0, {0}.1, ...", str(&p["name"]));
    }
    if let Some(label) = p["label"].as_str() {
        let _ = write!(out, ", shown as \"{label}\"");
    }
    if let Some(about) = p["description"].as_str() {
        let _ = write!(out, ". {}", about.lines().next().unwrap_or_default());
    }
    out
}

/// "1 node", "3 nodes".
fn many(n: u64, what: &str) -> String {
    match n {
        1 => format!("1 {what}"),
        n => format!("{n} {what}s"),
    }
}

/// What a run's answer says of one file it made.
fn made(o: &Value, path: &std::path::Path) -> String {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let mut line = format!("{} made {}", str(&o["node"]), quoted(&name));
    if let (Some(w), Some(h)) = (o["width"].as_u64(), o["height"].as_u64()) {
        let _ = write!(line, ", {w}x{h}");
    }
    if o["kind"] == "preview" {
        line.push_str(crate::PREVIEW_MARK);
    }
    if let Some(text) = o["text"].as_str() {
        let _ = write!(line, ": {}", quoted(text));
    }
    line
}

fn str(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

fn strings(v: &Value) -> Vec<String> {
    let all = v.as_array().into_iter().flatten();
    all.filter_map(|s| s.as_str().map(str::to_owned)).collect()
}

fn diagnostics(v: &Value) -> Vec<Diagnostic> {
    serde_json::from_value(v.clone()).unwrap_or_default()
}

/// The arguments the model was shown, without the empty ones; a tool knows more than it is told here.
fn only(args: &Value, names: &[&str]) -> Value {
    let given = names.iter().filter_map(|n| {
        let v = args.get(*n).filter(|v| !v.is_null() && **v != json!(""))?;
        Some(((*n).to_owned(), v.clone()))
    });
    Value::Object(given.collect())
}

/// What the runs of this workflow made, the newest first; when it has none, what any made.
pub(super) fn results(engine: &LocalEngine, doc: &DocId) -> Vec<assets::Thing> {
    let title = engine
        .with_session(doc, |s| {
            let (title, path) = (&s.snapshot().meta.title, s.path());
            [
                title.clone(),
                graft_core::types::docfile::run_title(title, path.map(|p| p.as_path())),
            ]
        })
        .unwrap_or_default();
    let ours = |j: &JobSnapshot| title.contains(&j.graph_title);
    let mut jobs = engine.runtime().jobs();
    jobs.retain(|j| !j.outputs.is_empty());
    // Job ids sort by time.
    jobs.sort_by(|a, b| b.job.cmp(&a.job));
    if jobs.iter().any(ours) {
        jobs.retain(ours);
    }
    assets::results(jobs.into_iter().map(|j| j.outputs))
}

#[cfg(test)]
mod tests {
    use super::made;
    use serde_json::json;
    use std::path::Path;

    #[test]
    fn a_run_says_which_files_are_previews() {
        let saved = json!({"node": "Save Image", "kind": "saved", "width": 64, "height": 32});
        assert_eq!(
            made(&saved, Path::new("/o/a.png")),
            "Save Image made \"a.png\", 64x32"
        );
        let shown = json!({"node": "Preview Text", "kind": "preview", "text": "hello"});
        assert_eq!(
            made(&shown, Path::new("/t/t1-1.txt")),
            "Preview Text made \"t1-1.txt\" (preview): \"hello\""
        );
    }
}
