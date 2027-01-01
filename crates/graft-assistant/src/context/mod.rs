//! What the model reads: the rules, the chat in a form no model owns, and the workflow as it is now. Everything that
//! changes stands at the end of the newest message, so that a step reads only what is new
//! (`docs/contracts/assistant-step.md`).

pub mod graph;
pub mod prepare;

use crate::chats::{Chat, Draft, Part, ToolUse, Turn};
use graft_core::{
    Preparation,
    graph::{Diagnostic, GraphDoc, Severity},
};
use graft_mcp::assets::used_line;
use graph::{LARGE, Types, Which, quoted};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fmt::Write, path::PathBuf};

/// The rules: the same for every chat and every turn.
pub const RULES: &str = include_str!("rules.md");
/// Bytes of one token, on the safe side: JSON and code take more tokens than prose.
pub(crate) const BYTES_PER_TOKEN: usize = 3;
/// Tokens of one picture.
const PICTURE: usize = 1_400;
/// A chat that became too long is cut to this much of the room, not just to the brim: the next turns are then read from
/// where the last one ended.
const CUT_TO: f64 = 0.7;
/// What is left of an old tool answer when the turn itself is too long.
const LEFT_OUT: &str = "(left out to make room; call the tool again if you need it)";

/// The state of the workflow at the start of a turn.
pub struct Now<'a> {
    pub doc: &'a GraphDoc,
    pub types: &'a Types,
    /// Ids of the selected nodes.
    pub selected: BTreeSet<String>,
    /// The node and the message of the last run, when it failed.
    pub failed: Option<(Option<String>, String)>,
    pub problems: &'a [Diagnostic],
    /// What is being downloaded for it, or could not be.
    pub preparing: Option<&'a Preparation>,
    /// `NVIDIA GeForce RTX 4070, 12 GB`.
    pub card: Option<String>,
}

impl Now<'_> {
    /// The block at the end of the newest message.
    pub fn block(&self, named: &[String]) -> String {
        let mut out = String::from("<workflow>\n");
        let n = graph::count(self.doc);
        let title = quoted(&self.doc.meta.title);
        let nodes = if n == 1 { "node" } else { "nodes" };
        let _ = writeln!(out, "title: {title}, {n} {nodes}");
        let mut near = self.selected.clone();
        near.extend(named.iter().cloned());
        if n <= LARGE {
            out.push_str(&graph::lines(self.doc, self.types, &Which::All));
        } else {
            let _ = writeln!(out, "(large: get_graph shows all of it)");
            out.push_str(&graph::lines(self.doc, self.types, &Which::Near(&near)));
        }
        let list = |ids: &mut dyn Iterator<Item = &String>| {
            ids.map(String::as_str).collect::<Vec<_>>().join(", ")
        };
        if !self.selected.is_empty() {
            let _ = writeln!(out, "selected: {}", list(&mut self.selected.iter()));
        }
        if !named.is_empty() {
            let _ = writeln!(out, "the message names: {}", list(&mut named.iter()));
        }
        if let Some(used) = used_line(&self.doc.assets) {
            let _ = writeln!(out, "assets it uses: {used}");
        }
        if let Some((node, message)) = &self.failed {
            let at = node.as_ref().map_or(String::new(), |n| format!(" at {n}"));
            let _ = writeln!(out, "the last run failed{at}: {}", quoted(message));
        }
        for d in self
            .problems
            .iter()
            .filter(|d| d.severity == Severity::Error)
        {
            let _ = writeln!(out, "problem: {}", problem(d));
        }
        if let Some(p) = self.preparing {
            let _ = writeln!(out, "its models are being installed: {}", prepare::state(p));
        }
        if let Some(card) = &self.card {
            let _ = writeln!(out, "graphics card: {card}");
        }
        out.push_str("</workflow>");
        out
    }
}

/// A problem in one line: where, what (word for word), what helps, and how a missing model is downloaded.
pub fn problem(d: &Diagnostic) -> String {
    let mut out = String::new();
    if let Some(node) = &d.node {
        let _ = write!(out, "{node}");
        if let Some(port) = &d.port {
            let _ = write!(out, ":{port}");
        }
        if !d.scope.is_root() {
            let _ = write!(out, " in {}", d.scope);
        }
        out.push_str(": ");
    }
    out.push_str(&d.message);
    if let Some(hint) = &d.hint {
        let _ = write!(out, " ({hint})");
    }
    if let Some(m) = &d.download {
        let _ = write!(
            out,
            " [download_models plugin={} model={}]",
            m.plugin, m.model
        );
    }
    out
}

/// The messages of a step, and the first turn they hold.
pub struct Messages {
    pub list: Vec<Value>,
    pub first: usize,
}

/// The chat as messages that fit `room` tokens, from turn `first` on; `now` stands at the end of the newest one of the user
/// that was read. (none before a new one is written). When it is too long the oldest turns go, then the older tool answers of the last turn.
pub fn messages(chat: &Chat, now: Option<&str>, first: usize, room: usize) -> Messages {
    let turns: Vec<&Turn> = chat.turns().collect();
    let Some(last) = turns.len().checked_sub(1) else {
        return Messages {
            list: vec![system()],
            first: 0,
        };
    };
    let of = |i: usize| turn(turns[i], now.filter(|_| i == last));
    let mut each: Vec<Vec<Value>> = (0..=last).map(of).collect();
    let mut first = first.min(last);
    let rules = tokens(&system());
    let size = |each: &[Vec<Value>]| rules + each.iter().flatten().map(tokens).sum::<usize>();
    if size(&each[first..]) > room {
        let aim = (room as f64 * CUT_TO) as usize;
        while first < last && size(&each[first..]) > aim {
            first += 1;
        }
    }
    if size(&each[first..]) > room {
        // Only the last turn is left. Its newest answers stay whole.
        let answers: Vec<usize> = (0..each[last].len())
            .filter(|i| each[last][*i]["role"] == "tool")
            .collect();
        for i in answers.iter().rev().skip(2).rev() {
            if size(&each[last..]) <= room {
                break;
            }
            each[last][*i] = json!({"role": "tool", "text": LEFT_OUT});
        }
    }
    let list = std::iter::once(system())
        .chain(each.into_iter().skip(first).flatten())
        .collect();
    Messages { list, first }
}

fn system() -> Value {
    json!({"role": "system", "text": RULES.trim()})
}

/// The pictures that are still there, and a line for the ones that are gone: one lost file must not end the chat.
fn pictures(all: &[PathBuf]) -> (Vec<&PathBuf>, String) {
    let (there, gone): (Vec<_>, Vec<_>) = all.iter().partition(|p| p.is_file());
    let names = gone.iter().filter_map(|p| p.file_name());
    let line = names.map(|n| format!("(The picture {} is gone.)", n.to_string_lossy()));
    (there, line.collect::<Vec<_>>().join("\n"))
}

/// A message of the user.
fn user(draft: &Draft, now: Option<&str>) -> Value {
    let mut text = draft.said();
    if let Some(now) = now {
        text = format!("{text}\n\n{now}").trim_start().to_owned();
    }
    let mut user = json!({"role": "user", "text": text});
    let (there, gone) = pictures(&draft.pictures);
    if !there.is_empty() {
        user["pictures"] = json!(there);
    }
    if !gone.is_empty() {
        let text = user["text"].as_str().unwrap_or_default();
        user["text"] = json!(format!("{text}\n\n{gone}").trim_start());
    }
    user
}

/// One turn: the user's message, then an assistant message per step with the answers of its tools, and what the user said
/// on the way where it was read.
fn turn(turn: &Turn, now: Option<&str>) -> Vec<Value> {
    let newest = turn.said().filter(|s| s.is_read()).last().map(|s| &s.id);
    let mut out = vec![user(&turn.draft, now.filter(|_| newest.is_none()))];
    let (mut said, mut thought) = (String::new(), String::new());
    let mut calls: Vec<&ToolUse> = Vec::new();
    let close = |out: &mut Vec<Value>,
                 said: &mut String,
                 thought: &mut String,
                 calls: &mut Vec<&ToolUse>| {
        if said.is_empty() && calls.is_empty() {
            thought.clear();
            return;
        }
        let call = |t: &&ToolUse| json!({"name": t.name, "arguments": t.arguments});
        out.push(json!({
            "role": "assistant",
            "text": std::mem::take(said),
            "thinking": std::mem::take(thought),
            "calls": calls.iter().map(call).collect::<Vec<_>>(),
        }));
        for t in calls.drain(..) {
            let mut answer = json!({"role": "tool", "text": t.result});
            let (there, _) = pictures(&t.pictures);
            if !there.is_empty() {
                answer["pictures"] = json!(there);
            }
            out.push(answer);
        }
    };
    for part in &turn.parts {
        match part {
            Part::Thinking { text } => {
                if !calls.is_empty() {
                    close(&mut out, &mut said, &mut thought, &mut calls);
                }
                thought.push_str(text);
            }
            Part::Text { text } => {
                if !calls.is_empty() {
                    close(&mut out, &mut said, &mut thought, &mut calls);
                }
                said.push_str(text);
            }
            // A call that was cut off while it was written has no arguments to repeat. A tool of another program's own
            // (it has a title) was never a call of the model's.
            Part::Tool(t) if t.arguments.is_null() || !t.title.is_empty() => {}
            Part::Tool(t) => {
                if calls.last().is_some_and(|c| c.step != t.step) {
                    close(&mut out, &mut said, &mut thought, &mut calls);
                }
                calls.push(t);
            }
            Part::Said(s) if s.is_read() => {
                close(&mut out, &mut said, &mut thought, &mut calls);
                out.push(user(&s.draft, now.filter(|_| newest == Some(&s.id))));
            }
            Part::Said(_) => {}
        }
    }
    close(&mut out, &mut said, &mut thought, &mut calls);
    out
}

/// Tokens of a message, more rather than fewer.
pub fn tokens(message: &Value) -> usize {
    let pictures = message["pictures"].as_array().map_or(0, Vec::len);
    message.to_string().len() / BYTES_PER_TOKEN + pictures * PICTURE
}

#[cfg(test)]
mod tests;
