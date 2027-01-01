//! What the names of assets in a workflow became, in short sentences for the answers of edit_graph and validate_graph:
//! "@mira in n_pos: Picture 1 to 3, Audio 1", or why not. A program that is not on this PC gets names and labels of the
//! assets the workflow uses, never the text or a description that goes to the model.

use crate::{assets::known_names, call::Call, jobs::mcp_request};
use graft_core::{
    CoreError, DocId, GraphSource, RunTargets,
    graph::{
        AssetInPrompt, AssetNote, AssetReport, AssetSent, Diagnostic, Diagnostics, GraphDoc,
        NamedAsset, Severity,
    },
    types::asset_names::{KnownNames, close_name, unknown_names},
};
use serde_json::Value;
use std::collections::BTreeSet;

/// A line for each name in each prompt, and for each Asset node.
pub(crate) async fn became(c: &Call<'_>, source: GraphSource) -> Vec<String> {
    let used = match &source {
        GraphSource::Doc { doc } => (c.engine.get_graph(doc.clone()).await)
            .map(|(_, graph)| graph.asset_names_used())
            .unwrap_or_default(),
        GraphSource::Graph { graph, .. } => graph.asset_names_used(),
        _ => BTreeSet::new(),
    };
    if used.is_empty() {
        return Vec::new();
    }
    let request = mcp_request(c, source, Default::default(), RunTargets::AllOutputs, 1);
    let Ok(report) = c.engine.asset_report(request).await else {
        return Vec::new();
    };
    let mut out = lines(&report, c.assets.leaves());
    let prompts = report.prompts.iter().flat_map(|p| &p.names);
    let told: BTreeSet<&String> = (prompts.map(|n| &n.asset.name))
        .chain(report.nodes.iter().map(|n| &n.asset.name))
        .collect();
    let idle = used.iter().filter(|n| !told.contains(n));
    out.extend(
        idle.map(|n| {
            format!("@{n} is the asset; no node that saves or shows something uses it yet")
        }),
    );
    out
}

/// The lines of a report. `leaves`: for a program that is not on this PC.
pub fn lines(report: &AssetReport, leaves: bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for p in &report.prompts {
        for n in &p.names {
            // The words of a schedule change during the run, the files do not.
            let whole = if n.whole_run {
                ", for the whole run"
            } else {
                ""
            };
            let line = format!("@{} in {}: {}{whole}", n.asset.name, p.path, sent(n));
            out.push(line + &notes(&n.notes, leaves));
        }
    }
    for n in &report.nodes {
        let files = files(&n.asset);
        let line = format!("@{} in {}: {files}", n.asset.name, n.path);
        out.push(line + &notes(&n.notes, leaves));
    }
    out.dedup();
    out
}

/// Of a workflow that was just edited: [`became`], and which "@word" of the edit is no asset.
pub(crate) async fn after_edit(c: &Call<'_>, doc: &DocId, ops: &[Value]) -> Vec<String> {
    let Ok((_, graph)) = c.engine.get_graph(doc.clone()).await else {
        return Vec::new();
    };
    let mut out = match graph.assets.is_empty() {
        true => Vec::new(),
        false => became(c, GraphSource::Doc { doc: doc.clone() }).await,
    };
    out.extend(stayed_text(c, ops, &graph).await);
    out
}

fn sent(n: &AssetInPrompt) -> String {
    match n.sent {
        AssetSent::Files => files(&n.asset),
        AssetSent::Description => "its description, no files".into(),
        AssetSent::Text => "its text".into(),
        AssetSent::Name => "the name as a word".into(),
        AssetSent::Nothing if n.one_of => "not drawn this time".into(),
        AssetSent::Nothing => "nothing".into(),
    }
}

/// `Picture 1 to 3, Audio 1`, as the prompt calls the files; those without such a word by their labels.
fn files(asset: &NamedAsset) -> String {
    // The word, its first and its last number.
    let mut runs: Vec<(String, u32, u32)> = Vec::new();
    let mut plain = Vec::new();
    for f in asset.files.iter().filter(|f| f.used) {
        let word = f.sent_as.as_deref().unwrap_or_default();
        let word = word.trim_matches(['<', '>', '[', ']']);
        let numbered = word
            .rsplit_once(' ')
            .and_then(|(w, n)| Some((w, n.parse::<u32>().ok()?)));
        match numbered {
            Some((w, n)) => match runs.last_mut() {
                Some((last, _, to)) if last == w && *to + 1 == n => *to = n,
                _ => runs.push((w.to_owned(), n, n)),
            },
            None if word.is_empty() => plain.push(format!("{} ({})", f.label, f.kind.as_str())),
            None => plain.push(word.to_owned()),
        }
    }
    let run = |(word, from, to): (String, u32, u32)| match from == to {
        true => format!("{word} {from}"),
        false => format!("{word} {from} to {to}"),
    };
    let all: Vec<String> = runs.into_iter().map(run).chain(plain).collect();
    match all.is_empty() {
        true => "no files".into(),
        false => all.join(", "),
    }
}

fn notes(all: &[AssetNote], leaves: bool) -> String {
    let say = |n: &AssetNote| match leaves {
        true => outside(&n.code, &n.message),
        false => n.message.clone(),
    };
    all.iter().map(|n| format!("; {}", say(n))).collect()
}

/// A LoRA of an asset is not told to a program that is not on this PC.
fn outside(code: &str, message: &str) -> String {
    match (code, message.split_once(':')) {
        ("asset.lora", Some((name, _))) if name.starts_with('@') => {
            format!("{name}: a LoRA of it is not used here")
        }
        ("asset.lora", _) => "a LoRA of an asset is not used here".into(),
        _ => message.to_owned(),
    }
}

/// The problems of a workflow as this reader may have them.
pub fn problems(access: &crate::assets::Access, all: &mut Vec<Diagnostic>) {
    if access.leaves() {
        // A hint that a word of a bank is an asset of the library, which this workflow does not use: that is the list.
        all.retain(|d| d.code != "asset.unbound" || d.severity != Severity::Info);
        for d in all {
            d.message = outside(&d.code, &d.message);
        }
    }
}

pub(crate) fn refusal(access: &crate::assets::Access, e: CoreError) -> CoreError {
    match e {
        CoreError::Invalid {
            diagnostics: Diagnostics(mut all),
        } => {
            problems(access, &mut all);
            CoreError::Invalid {
                diagnostics: Diagnostics(all),
            }
        }
        e => e,
    }
}

/// Every "@word" of these edits that stayed text. Only the model on this PC is told which asset is called almost so.
async fn stayed_text(c: &Call<'_>, ops: &[Value], graph: &GraphDoc) -> Vec<String> {
    let mut texts = Vec::new();
    for op in ops {
        strings(op, &mut texts);
    }
    let own = graft_core::graph::assets::known(&graph.assets);
    let mut words: Vec<String> = Vec::new();
    for text in texts {
        for (_, w) in unknown_names(text, &own) {
            if !words.iter().any(|had| had == w) {
                words.push(w.to_owned());
            }
        }
    }
    if words.is_empty() {
        return Vec::new();
    }
    let library = match c.assets.leaves() {
        true => KnownNames::default(),
        false => known_names(c).await,
    };
    let say = |w: String| match (library.get(&w), close_name(&w, &library)) {
        (Some(_), _) => format!("@{w} stays text: it stood there before the asset did"),
        (None, Some(close)) => format!("@{w} is no asset and stays text; the closest is @{close}"),
        (None, None) => format!("@{w} stays text in this workflow"),
    };
    words.into_iter().map(say).collect()
}

fn strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::String(s) if s.contains('@') => out.push(s),
        Value::Array(all) => all.iter().for_each(|v| strings(v, out)),
        Value::Object(all) => all.values().for_each(|v| strings(v, out)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{Access, Reader};

    #[test]
    fn a_problem_tells_a_program_nothing_of_the_library() {
        let all: Vec<Diagnostic> = [
            (
                "asset.unbound",
                "info",
                "The bank people wrote @zoltan, which this workflow does not use yet. Add it",
            ),
            (
                "asset.unbound",
                "error",
                "this workflow has no asset called @zoe. Choose it again in this node",
            ),
            (
                "asset.lora",
                "warning",
                "@mira: her private-shoot.safetensors is made for SDXL",
            ),
            (
                "asset.lora",
                "warning",
                "private-shoot.safetensors is missing",
            ),
        ]
        .map(|(code, severity, message)| {
            let d = serde_json::json!({"scope": "root", "code": code, "severity": severity, "message": message});
            serde_json::from_value(d).unwrap()
        })
        .into();
        let read = |reader| {
            let mut all = all.clone();
            problems(&Access::new(reader), &mut all);
            all.into_iter().map(|d| d.message).collect::<Vec<_>>()
        };
        assert_eq!(read(Reader::Here).len(), 4);
        assert_eq!(
            read(Reader::Client),
            [
                "this workflow has no asset called @zoe. Choose it again in this node",
                "@mira: a LoRA of it is not used here",
                "a LoRA of an asset is not used here",
            ]
        );
    }
}
