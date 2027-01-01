//! The tools behind `more_tools` that are not about runs or models: tabs and files of workflows, memory, plugins, variables.

use super::DOOR;
use super::calls::{Answer, Tools, many, only, str, strings};
use crate::context::{changes, fit, fit_lines, lines};
use graft_core::{
    DiskHolds, DocId, DocInfo, MemoryReport, PluginInfo, SavedWorkflow, VariableName,
    graph::{Changes, GraphDoc},
    types::{docfile, fs_util::size_label},
};
use graft_mcp::lines::{LARGE, Which, count, quoted};
use serde_json::{Value, json};
use std::fmt::Write;

/// Bytes of an answer.
const MOST: usize = 2_600;
/// Files that are listed.
const FILES: usize = 30;

impl Tools<'_> {
    pub(super) async fn workflows(&self, args: &Value) -> Result<Answer, String> {
        let needed = |name: &str, why: &str| match str(&args[name]).trim() {
            "" => Err(format!("give {name}: {why}")),
            given => Ok(given.to_owned()),
        };
        match str(&args["action"]) {
            "tabs" => self.tabs().await,
            "saved" => self.saved(str(&args["name"])).await,
            "open" => {
                let path = needed("path", "the whole path of a file, as saved lists them")?;
                let got = self.json("open_graph", json!({"path": path})).await?;
                let left = strings(&got["left_out"]);
                let mut more = String::new();
                if !left.is_empty() {
                    let _ = write!(
                        more,
                        "\nCould not be taken over:\n- {}",
                        fit_lines(&left.join("\n- "), MOST / 2)
                    );
                }
                self.gone_to(
                    str(&got["doc"]),
                    "Opened in a tab, and this chat goes on there",
                    &more,
                )
                .await
            }
            "new" => {
                let name = needed("name", "what the new workflow is called")?;
                let got = self.json("open_graph", json!({"new_title": name})).await?;
                self.gone_to(
                    str(&got["doc"]),
                    "A new, empty workflow, and this chat goes on there",
                    "",
                )
                .await
            }
            "copy" => {
                let of = match str(&args["doc"]) {
                    "" => self.doc.0.clone(),
                    doc => doc.to_owned(),
                };
                let got = self.json("open_graph", json!({"copy": of})).await?;
                let back =
                    json!({"tool": "workflows", "arguments": {"action": "go_to", "doc": of}});
                let more =
                    format!("\nThe original is untouched in tab {of}; back to it: {DOOR} {back}.");
                self.gone_to(
                    str(&got["doc"]),
                    "A copy in a tab beside it, not saved yet, and this chat goes on there",
                    &more,
                )
                .await
            }
            "go_to" => {
                let doc = needed("doc", "a tab's id, as tabs lists them")?;
                if doc == self.doc.0 {
                    return Ok(Answer::ok("This chat is in that tab already."));
                }
                self.tab(&doc).await?;
                self.gone_to(&doc, "This chat goes on in that tab", "")
                    .await
            }
            "compare" => {
                self.compare(needed("with", "a tab's id, a whole path, or saved")?)
                    .await
            }
            "save" => self.save(str(&args["name"]).trim()).await,
            "export" => {
                let path = needed("path", "a .zip or a new folder, as a whole path")?;
                let done = self.json("export_workflow", json!({"path": path})).await?;
                let missing = strings(&done["missing"]);
                let mut out = format!("Exported to {path}.");
                if !missing.is_empty() {
                    let _ = write!(
                        out,
                        " Not in it, because they are gone: {}.",
                        fit(&missing.join(", "), 600)
                    );
                }
                Ok(Answer::ok(out))
            }
            other => Err(format!(
                "there is no action {other:?}; there are tabs, saved, open, new, copy, go_to, compare, save, export"
            )),
        }
    }

    async fn documents(&self) -> Result<Vec<DocInfo>, String> {
        self.api.list_documents().await.map_err(|e| e.to_string())
    }

    async fn tab(&self, doc: &str) -> Result<DocInfo, String> {
        let all = self.documents().await?;
        let found = all.into_iter().find(|d| d.doc.0 == doc);
        found.ok_or_else(|| format!("there is no tab {doc:?}; tabs lists them"))
    }

    async fn tabs(&self) -> Result<Answer, String> {
        let mut out = String::new();
        for d in self.documents().await? {
            let name = d.path.as_deref().and_then(docfile::stem).unwrap_or(d.title);
            let _ = write!(out, "{} {}", d.doc.0, quoted(&name));
            match &d.path {
                Some(path) => {
                    let _ = write!(out, ", {}", path.display());
                }
                None => out.push_str(", never saved"),
            }
            if d.dirty {
                out.push_str(", has unsaved changes");
            }
            if d.doc == self.doc {
                out.push_str(", this chat's");
            }
            out.push('\n');
        }
        Ok(Answer::ok(fit_lines(&out, MOST).trim_end()))
    }

    async fn saved(&self, words: &str) -> Result<Answer, String> {
        let all = self.json("list_documents", json!({"saved": true})).await?;
        let mut all: Vec<SavedWorkflow> = serde_json::from_value(all).map_err(|e| e.to_string())?;
        let words = words.to_lowercase();
        all.retain(|w| {
            let title = w.title.to_lowercase();
            words.split_whitespace().all(|word| title.contains(word))
        });
        if all.is_empty() {
            return Ok(Answer::ok("No such file in the workflows folder."));
        }
        let mut out = String::new();
        for w in all.iter().take(FILES) {
            let day = w.modified.get(..10).unwrap_or_default();
            let _ = writeln!(out, "{}, {day}, {}", quoted(&w.title), w.path.display());
        }
        if all.len() > FILES {
            let _ = writeln!(
                out,
                "and {} more: give words of its name",
                all.len() - FILES
            );
        }
        Ok(Answer::ok(fit_lines(&out, MOST).trim_end()))
    }

    /// What stands in the tab the chat goes to now.
    pub(super) async fn gone_to(&self, doc: &str, how: &str, more: &str) -> Result<Answer, String> {
        let doc = DocId(doc.to_owned());
        let there = Tools {
            doc: doc.clone(),
            turn: self.turn.clone(),
            ..*self
        };
        let graph = there.document().await?;
        // A saved workflow goes by its file's name, as on its tab.
        let info = there.tab(&doc.0).await?;
        let name = info.path.as_deref().and_then(docfile::stem);
        let mut out = format!(
            "{how}: {}{more}\n",
            quoted(&name.unwrap_or_else(|| graph.meta.title.clone()))
        );
        match count(&graph) {
            0 => out.push_str("It is empty.\n"),
            n if n <= LARGE => out.push_str(&lines(&graph, &self.types(), &Which::All)),
            n => {
                let _ = writeln!(out, "It has {n} nodes: read a part of it with get_graph.");
            }
        }
        let problems = there.problems().await.unwrap_or_default();
        out.push_str(&there.told(&graph, &problems));
        Ok(Answer {
            moved: Some(doc),
            ..Answer::ok(out.trim_end())
        })
    }

    async fn compare(&self, with: String) -> Result<Answer, String> {
        let got = self.json("get_graph", json!({"against": with})).await?;
        let mut found: Changes =
            serde_json::from_value(got["changes"].clone()).map_err(|e| e.to_string())?;
        // The name of a copy is another one: nobody asks about that.
        found.other.retain(|what| what != "meta");
        let doc: GraphDoc = self.document().await?;
        let what = changes::told(&found, &doc, &self.types());
        Ok(Answer::ok(match what.is_empty() {
            true => format!("This workflow and {with} say the same."),
            false => format!(
                "What leads from {with} to this workflow:\n{}",
                fit_lines(&what, 2 * MOST).trim_end()
            ),
        }))
    }

    /// Into its own file, or under a new name in the workflows folder. Another workflow's file is never written over.
    async fn save(&self, name: &str) -> Result<Answer, String> {
        let here = self.tab(&self.doc.0).await?;
        let mut asked = json!({});
        match (&here.path, name) {
            (None, "") => return Err("it was never saved: give it a name".into()),
            (Some(_), "") => {}
            (own, name) => {
                let name = docfile::stem(name)
                    .filter(|_| docfile::is_workflow_file(name.as_ref()))
                    .unwrap_or_else(|| name.to_owned());
                if let Some(why) = docfile::name_problem(&name) {
                    return Err(format!("{why} Give a name, without a folder."));
                }
                let folder = self.engine.workflows_folder();
                let file = folder.join(format!("{name}.graft"));
                let same =
                    |own: &std::path::PathBuf| docfile::canonical(own) == docfile::canonical(&file);
                if file.exists() && !own.as_ref().is_some_and(same) {
                    return Err(format!(
                        "another workflow is saved as {name:?} already: take another name"
                    ));
                }
                std::fs::create_dir_all(&folder)
                    .map_err(|e| format!("{}: {e}", folder.display()))?;
                asked["path"] = json!(file);
            }
        }
        let done = self.json("save_graph", asked).await?;
        Ok(Answer::ok(format!("Saved: {}.", str(&done["path"]))))
    }

    pub(super) async fn memory(&self, args: &Value) -> Result<Answer, String> {
        let asked = only(args, &["free"]);
        let report = self.json("memory", asked).await?;
        let report: MemoryReport = serde_json::from_value(report).map_err(|e| e.to_string())?;
        Ok(Answer::ok(remembered(&report)))
    }

    pub(super) async fn plugins(&self) -> Result<Answer, String> {
        let all = self.json("list_plugins", json!({})).await?;
        let mut all: Vec<PluginInfo> = serde_json::from_value(all).map_err(|e| e.to_string())?;
        // Those with something wrong first.
        all.sort_by_key(|p| p.issues.is_empty());
        let mut out = String::new();
        for p in &all {
            let _ = write!(
                out,
                "{} {} ({}): {}",
                p.name,
                p.version,
                p.title,
                many(p.nodes as u64, "node")
            );
            if !p.active {
                out.push_str(", not in use");
            }
            if let Some(env) = p.environment.as_ref().filter(|e| e.state != "ready") {
                let _ = write!(out, ", its Python parts are {}", env.state);
            }
            for issue in &p.issues {
                let _ = write!(out, "; {}", fit(&issue.message, 240));
            }
            out.push('\n');
        }
        Ok(Answer::ok(fit_lines(&out, 2 * MOST).trim_end()))
    }

    pub(super) async fn variables(&self) -> Result<Answer, String> {
        let all = self.json("list_variables", json!({})).await?;
        let all: Vec<VariableName> = serde_json::from_value(all).map_err(|e| e.to_string())?;
        if all.is_empty() {
            return Ok(Answer::ok(
                "There are no variables. The user adds them in Preferences.",
            ));
        }
        let mut out = String::new();
        for v in all {
            let secret = if v.secret { ", secret" } else { "" };
            let set = if v.set { "" } else { ", has no value yet" };
            let _ = writeln!(out, "{}{secret}{set}", v.name);
        }
        Ok(Answer::ok(fit_lines(&out, MOST).trim_end()))
    }
}

/// What memory and disks hold, in words; what nothing told is left out.
fn remembered(r: &MemoryReport) -> String {
    let mut out = String::new();
    if let Some(f) = &r.freed {
        let results = many(f.results as u64, "kept result");
        let _ = match f.models.is_empty() && f.results == 0 {
            true => writeln!(out, "Nothing was freed."),
            false => writeln!(
                out,
                "Freed {}: {}.",
                size_label(f.bytes),
                f.models
                    .iter()
                    .cloned()
                    .chain([results])
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        if !f.in_use.is_empty() {
            let _ = writeln!(
                out,
                "Left, because a run uses them: {}.",
                f.in_use.join(", ")
            );
        }
    }
    match &r.card {
        Some(card) => {
            let name = card.name.as_deref().unwrap_or("graphics card");
            let _ = write!(
                out,
                "{name}: {} of {} free",
                size_label(card.vram.free()),
                size_label(card.vram.total)
            );
            if let Some(busy) = card.busy {
                let _ = write!(out, ", {busy} % busy");
            }
            if let Some(c) = card.celsius {
                let _ = write!(out, ", {c} °C");
            }
            out.push('\n');
        }
        None => out.push_str("No graphics card tells its numbers.\n"),
    }
    if let Some(ram) = &r.ram {
        let _ = writeln!(
            out,
            "RAM: {} of {} free",
            size_label(ram.free()),
            size_label(ram.total)
        );
    }
    for d in &r.disks {
        let what = match d.holds {
            DiskHolds::Outputs => "results",
            DiskHolds::Models => "downloaded models",
        };
        let _ = writeln!(out, "Disk of the {what}: {} free", size_label(d.free));
    }
    match r.models.is_empty() {
        true => out.push_str("No model is loaded.\n"),
        false => out.push_str("Loaded models:\n"),
    }
    for m in &r.models {
        let at = match json!(m.tier).as_str() {
            Some("gpu") => "on the card",
            Some("cpu") => "in RAM",
            _ => "read from its file when used",
        };
        let used = if m.in_use { ", in use" } else { "" };
        let _ = writeln!(out, "- {}, {}, {at}{used}", m.name, size_label(m.bytes));
    }
    if r.more_models > 0 {
        let _ = writeln!(out, "- and {} smaller ones", r.more_models);
    }
    let _ = match r.results.count {
        0 => write!(out, "No results are kept."),
        n => write!(
            out,
            "{} of earlier runs: {} of RAM, {} of the card",
            many(n as u64, "kept result"),
            size_label(r.results.ram_bytes),
            size_label(r.results.vram_bytes)
        ),
    };
    out
}

#[cfg(test)]
#[path = "seldom_tests.rs"]
mod tests;
