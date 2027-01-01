//! What `view_result` tells, in words for the Assistant. What all results have in common is said once, and the whole stays
//! within a size that depends on what was asked.

use super::{ViewedResult, ViewedResults, cut};
use crate::lines::short_value;
use graft_core::{ResultRef, types::fs_util::size_label};
use serde_json::{Value, json};
use std::fmt::Write;

/// Bytes of an answer about one result, about several, and with `details`. A page of a text comes on top.
const ONE: usize = 1_500;
const SEVERAL: usize = 2_600;
const DETAILS: usize = 5_800;
/// Results of which each is told with its path.
const PLACES: usize = 3;
const MODELS: usize = 4;
const SEEDS: usize = 4;

pub(super) fn words(all: &ViewedResults, details: bool) -> String {
    let results = &all.results;
    let most = match (details, results.len()) {
        (true, _) => DETAILS,
        (_, 1) => ONE,
        _ => SEVERAL,
    };
    let facts: Vec<[String; 4]> = results.iter().map(|r| made(r, details)).collect();
    // What is the same for all of them is said once.
    let common: Vec<bool> = (0..4)
        .map(|i| facts.len() > 1 && facts.iter().all(|f| f[i] == facts[0][i]))
        .collect();
    let mut out = String::new();
    let mut pages = String::new();
    for (i, said) in facts.first().into_iter().flatten().enumerate() {
        if common[i] && !said.is_empty() {
            let _ = writeln!(out, "All: {said}");
        }
    }
    let share = most.saturating_sub(out.len() + 200) / results.len().max(1);
    for (r, facts) in results.iter().zip(&facts) {
        let mut one = first_line(r, results.len());
        for (said, _) in facts
            .iter()
            .zip(&common)
            .filter(|(s, c)| !**c && !s.is_empty())
        {
            let _ = write!(one, "\n  {said}");
        }
        if !r.take_over.is_empty() && results.len() == 1 {
            let what = match (r.values.is_empty(), r.seeds.is_empty()) {
                (_, true) => "them",
                (true, false) => "the seed",
                (false, false) => "them and the seed",
            };
            let line = format!("\n  To take {what} over: edit_graph {}", take_over(r));
            one.push_str(&match one.len() + line.len() > share {
                // Half an edit is none.
                true => format!(
                    "\n  To take {what} over: set_input for each (a seed as {{\"mode\":\"fixed\",\"value\":1}})"
                ),
                false => line,
            });
        }
        if !r.not_taken.is_empty() && results.len() == 1 {
            let not = some(r.not_taken.iter().cloned(), SEEDS);
            let _ = write!(one, "\n  Cannot be taken over: {not}");
        }
        if details {
            one.push_str(&more(r));
        }
        out.push_str(&fit(&one, share));
        out.push('\n');
        if let Some(text) = &r.text {
            let to = text.offset + text.text.chars().count();
            let _ = write!(
                pages,
                "\nText {}, characters {} to {to} of {}",
                r.number, text.offset, text.chars
            );
            if let Some(next) = text.next {
                let _ = write!(pages, " (offset {next} goes on)");
            }
            let _ = writeln!(pages, ":\n{}", text.text);
        }
    }
    if results.len() > 1 && results.iter().any(|r| !r.take_over.is_empty()) {
        out.push_str("To take one over with its values and seed, look at that one alone: it says the edits.\n");
    }
    if all.more > 0 {
        let _ = writeln!(out, "{} more: name one node, or output:2 and on.", all.more);
    }
    out + &pages
}

fn first_line(r: &ViewedResult, of: usize) -> String {
    let mut out = match of {
        1 => String::new(),
        _ => format!("{}. ", r.number),
    };
    match &r.of {
        // Its path comes at the end.
        ResultRef::Path(_) => {
            let name = r.path.file_name().unwrap_or_default().to_string_lossy();
            out.push_str(&name);
        }
        of => {
            let _ = write!(out, "{of}");
        }
    }
    let _ = write!(out, " of {}: {}", r.node, r.mime);
    if let (Some(w), Some(h)) = (r.width, r.height) {
        let _ = write!(out, " {w}x{h}");
    }
    if let Some(ms) = r.duration_ms {
        let _ = write!(out, ", {} long", seconds(ms));
    }
    match r.scale {
        Some(1.0) => out.push_str(", shown at full size"),
        Some(s) => {
            let _ = write!(out, ", shown at {s} times its size");
        }
        None => {}
    }
    if !r.at.is_empty() {
        let at: Vec<String> = r.at.iter().map(|s| format!("{s:.2}")).collect();
        let _ = write!(out, ", at {} s", at.join(", "));
    }
    if r.see_through {
        out.push_str(", see-through where the checkerboard is");
    }
    if let Some(ms) = r.run_ms {
        let _ = write!(out, ", run {}", seconds(ms));
    }
    if let Some(why) = &r.not_shown {
        // No tool of its opens a file.
        let why = why.trim_end_matches(": open its path");
        let _ = write!(out, ". Not shown: {why}");
    }
    if of <= PLACES {
        let _ = write!(
            out,
            "\n  {}, {}, {}",
            r.job.0,
            size_label(r.bytes),
            r.path.display()
        );
    }
    if !r.sound.is_empty() {
        let of = r.sound.iter().map(|(k, v)| format!("{k} {v}"));
        let _ = write!(out, "\n  {}", of.collect::<Vec<_>>().join(", "));
    }
    out
}

/// The edits that take values and seeds over, as the Assistant's `edit_graph` is called: one scope for all of them, or each says its
/// own.
fn take_over(r: &ViewedResult) -> Value {
    let mut ops = json!(r.take_over);
    let of = |op: &Value| op["scope"].as_str().unwrap_or("root").to_owned();
    let scope = ops.get(0).map(&of).unwrap_or_default();
    let all = ops.as_array_mut().into_iter().flatten();
    let mut all: Vec<&mut Value> = all.collect();
    if all.iter().any(|op| of(op) != scope) {
        return json!({"ops": ops});
    }
    for op in all.iter_mut().filter_map(|op| op.as_object_mut()) {
        op.remove("scope");
    }
    match scope.as_str() {
        "root" => json!({"ops": ops}),
        scope => json!({"scope": scope, "ops": ops}),
    }
}

/// Prompt, seeds, models and values, each in a line.
fn made(r: &ViewedResult, details: bool) -> [String; 4] {
    let prompt = r.prompts.iter().map(|p| {
        let text = match details {
            true => p.text.clone(),
            false => cut(&p.text, super::PROMPT),
        };
        // As data: in quotes, and unable to end the block it stands in.
        let text = Value::String(text).to_string().replace("</", "<\\/");
        format!("prompt ({}:{}): {text}", p.node, p.port)
    });
    let seeds = some(r.seeds.iter().map(|(n, s)| format!("{n} {s}")), SEEDS);
    let models = some(r.models.iter().cloned(), MODELS);
    let values = r
        .values
        .iter()
        .map(|(k, v)| format!("{k}={}", short_value(v)));
    let named = |name: &str, said: String| match said.is_empty() {
        true => said,
        false => format!("{name}: {said}"),
    };
    [
        prompt.collect::<Vec<_>>().join("; "),
        named("seeds", seeds),
        named("models", models),
        named("values of this run", values.collect::<Vec<_>>().join(", ")),
    ]
}

/// What only `details` tells.
fn more(r: &ViewedResult) -> String {
    let mut out = String::new();
    if !r.settings.is_empty() {
        let all = r
            .settings
            .iter()
            .map(|(k, v)| format!("{k}={}", short_value(v)));
        let _ = write!(out, "\n  set: {}", all.collect::<Vec<_>>().join(", "));
    }
    if !r.node_ms.is_empty() {
        let mut times: Vec<(&String, &u64)> = r.node_ms.iter().collect();
        times.sort_by_key(|(_, ms)| std::cmp::Reverse(**ms));
        let times = times.iter().map(|(n, ms)| format!("{n} {}", seconds(**ms)));
        let _ = write!(out, "\n  times: {}", some(times, 20));
    }
    if !r.cached.is_empty() {
        let _ = write!(
            out,
            "\n  from the cache: {}",
            some(r.cached.iter().cloned(), 20)
        );
    }
    for s in &r.sources {
        let _ = write!(
            out,
            "\n  made from {} ({}:{})",
            s.path.display(),
            s.node,
            s.port
        );
    }
    out
}

fn seconds(ms: u64) -> String {
    format!("{:.2} s", ms as f64 / 1000.0)
}

fn some(all: impl Iterator<Item = String>, most: usize) -> String {
    let all: Vec<String> = all.collect();
    let mut out = all
        .iter()
        .take(most)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    if all.len() > most {
        let _ = write!(out, " and {} more", all.len() - most);
    }
    out
}

/// At most so many bytes.
fn fit(text: &str, most: usize) -> String {
    const CUT: &str = "… (cut)";
    if text.len() <= most {
        return text.to_owned();
    }
    let mut end = most.saturating_sub(CUT.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{CUT}", &text[..end])
}
