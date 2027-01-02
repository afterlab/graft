//! What the model reads: the rules, the chat in a form no model owns, and the workflow as it is now. Everything that
//! changes stands at the end of the newest message, so that a step reads only what is new
//! (`docs/contracts/assistant-step.md`).

pub mod changes;
pub mod prepare;
pub mod problems;

use crate::chats::{Chat, Draft, Part, ToolUse, Turn};
use graft_core::{
    Preparation,
    graph::{Changes, Diagnostic, GraphDoc, Revision},
};
use graft_mcp::{
    assets::used_line,
    lines::{Beside, LARGE, Place, Types, Which, count, lines_with, places, quoted},
};
use problems::First;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    path::PathBuf,
};

/// The rules: the same for every chat and every turn.
pub const RULES: &str = include_str!("rules.md");
/// Bytes of one token, on the safe side: JSON and code take more tokens than prose.
pub(crate) const BYTES_PER_TOKEN: usize = 3;
/// Tokens of one picture.
const PICTURE: usize = 1_400;
/// A chat that became too long is cut to this much of the room, not just to the brim: the next turns are then read from
/// where the last one ended.
const CUT_TO: f64 = 0.7;
/// Bytes of the block about a large workflow: what is near the selection takes the room the rest leaves, within [`NEAR`].
pub const BLOCK: usize = 2_800;
const NEAR: (usize, usize) = (300, 900);
/// Bytes of one fact about a large workflow.
const FACT: usize = 240;
/// Ids said one by one.
const NAMED: usize = 10;
const LARGE_NOTE: &str = "(large: get_graph shows its parts, here only what is near)\n";
/// What is left of an old tool answer when the turn itself is too long.
const LEFT_OUT: &str = "(left out to make room; call the tool again if you need it)";

/// The lines of the workflow as the model reads them: where one is cut they say how the rest is read.
pub(crate) fn lines(doc: &GraphDoc, types: &Types, which: &Which) -> String {
    let beside = Beside {
        whole: Some("get_graph"),
        ..Beside::default()
    };
    lines_with(doc, types, which, &beside)
}

/// The state of the workflow when a message is read.
pub struct Now<'a> {
    pub doc: &'a GraphDoc,
    pub revision: Revision,
    pub types: &'a Types,
    /// The selected nodes.
    pub selected: BTreeSet<Place>,
    /// The node and the message of the last run, when it failed.
    pub failed: Option<(Option<String>, String)>,
    /// Errors and warnings, each with its id.
    pub problems: &'a [Diagnostic],
    /// The ids of those the last edit made.
    pub fresh: Vec<String>,
    /// What is being downloaded for it, or could not be.
    pub preparing: Option<&'a Preparation>,
    /// `NVIDIA GeForce RTX 4070, 12 GB`.
    pub card: Option<String>,
    /// `[assistant] problem_bytes`.
    pub problem_bytes: usize,
}

/// What a program knows of a workflow that has read a message about it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Known {
    pub revision: Revision,
    /// Where each problem is, by its id.
    problems: BTreeMap<String, String>,
    facts: Vec<(Fact, String)>,
}

/// What stands beside the nodes, and can change without an edit.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fact {
    Selected,
    Assets,
    Failed,
    Preparing,
    Card,
}

impl Fact {
    /// Said when it holds no longer.
    fn over(self) -> &'static str {
        match self {
            Self::Selected => "nothing is selected now",
            Self::Assets => "it uses no assets now",
            Self::Failed => "the last run did not fail",
            Self::Preparing => "no models are being installed now",
            Self::Card => "the graphics card is not known now",
        }
    }
}

/// The first of them, and how many more.
fn some(ids: &[String]) -> String {
    let mut out = ids[..ids.len().min(NAMED)].join(", ");
    if ids.len() > NAMED {
        let _ = write!(out, " and {} more", ids.len() - NAMED);
    }
    out
}

impl Now<'_> {
    fn is_large(&self) -> bool {
        count(self.doc) > LARGE
    }

    fn facts(&self) -> Vec<(Fact, String)> {
        // A large workflow leaves less room for each.
        let most = if self.is_large() { FACT } else { usize::MAX };
        let mut out = Vec::new();
        if !self.selected.is_empty() {
            let all = self.selected.iter();
            let all: Vec<String> = all
                .map(|(s, id)| problems::place(s, Some(id), None))
                .collect();
            out.push((Fact::Selected, format!("selected: {}", some(&all))));
        }
        if let Some(used) = used_line(&self.doc.assets) {
            out.push((
                Fact::Assets,
                format!("assets it uses: {}", fit(&used, most)),
            ));
        }
        if let Some((node, message)) = &self.failed {
            let at = node.as_ref().map_or(String::new(), |n| format!(" at {n}"));
            let message = fit(&quoted(message), most);
            out.push((Fact::Failed, format!("the last run failed{at}: {message}")));
        }
        if let Some(p) = self.preparing {
            let state = prepare::state(p);
            let line = format!("its models are being installed: {state}");
            out.push((Fact::Preparing, line));
        }
        if let Some(card) = &self.card {
            out.push((Fact::Card, format!("graphics card: {card}")));
        }
        out
    }

    /// What somebody knows who has read this.
    pub fn known(&self) -> Known {
        let at = |d: &Diagnostic| {
            let at = problems::place(&d.scope, d.node.as_ref(), d.port.as_ref());
            Some((d.id.clone()?, format!("{} {at}", d.code)))
        };
        Known {
            revision: self.revision,
            problems: self.problems.iter().filter_map(at).collect(),
            facts: self.facts(),
        }
    }

    fn problems(&self, of: &[Diagnostic], named: &[String]) -> String {
        let mut near = places(self.doc, named);
        near.extend(self.selected.iter().cloned());
        let first = First {
            near: &near,
            fresh: &self.fresh,
        };
        problems::told(self.doc, of, &first, self.problem_bytes)
    }

    /// The block at the end of the newest message.
    pub fn block(&self, named: &[String]) -> String {
        let n = count(self.doc);
        let nodes = if n == 1 { "node" } else { "nodes" };
        let title = quoted(&self.doc.meta.title);
        let head = format!(
            "<workflow>\ntitle: {title}, {n} {nodes}\nrevision: {}\n",
            self.revision
        );
        let mut rest = String::new();
        let mut facts = self.facts();
        let selected = facts.first().is_some_and(|(f, _)| *f == Fact::Selected);
        if selected {
            let _ = writeln!(rest, "{}", facts.remove(0).1);
        }
        if !named.is_empty() {
            let _ = writeln!(rest, "the message names: {}", some(named));
        }
        for (_, line) in facts {
            let _ = writeln!(rest, "{line}");
        }
        rest.push_str(&self.problems(self.problems, named));
        rest.push_str("</workflow>");
        if !self.is_large() {
            return head + &lines(self.doc, self.types, &Which::All) + &rest;
        }
        let mut near = self.selected.clone();
        near.extend(places(self.doc, named));
        let near = lines(self.doc, self.types, &Which::Near(&near));
        let room = BLOCK.saturating_sub(head.len() + LARGE_NOTE.len() + rest.len());
        head + LARGE_NOTE + &fit_lines(&near, room.clamp(NEAR.0, NEAR.1)) + &rest
    }

    /// The same for a program that has read an earlier message: only what is different. `then`: the workflow as it was.
    pub fn since(&self, known: &Known, then: &GraphDoc, named: &[String]) -> String {
        let mut out = format!(
            "<workflow>\nsince revision {}, now revision {}; what is not said here is as it was\n",
            known.revision, self.revision
        );
        let changes = changes::told(&Changes::between(then, self.doc), self.doc, self.types);
        out.push_str(&changes);
        let is: BTreeSet<&String> = self.problems.iter().filter_map(|d| d.id.as_ref()).collect();
        let gone = known.problems.iter().filter(|(id, _)| !is.contains(id));
        let gone: Vec<String> = gone.map(|(_, at)| at.clone()).collect();
        if !gone.is_empty() {
            let _ = writeln!(out, "problems that are gone: {}", some(&gone));
        }
        let new = self.problems.iter().filter(|d| {
            let id = d.id.as_ref();
            id.is_none_or(|id| !known.problems.contains_key(id))
        });
        let new: Vec<Diagnostic> = new.cloned().collect();
        if !new.is_empty() {
            let _ = write!(out, "new problems:\n{}", self.problems(&new, named));
        }
        let facts = self.facts();
        for (_, line) in facts.iter().filter(|f| !known.facts.contains(f)) {
            let _ = writeln!(out, "{line}");
        }
        for (fact, _) in &known.facts {
            if !facts.iter().any(|(f, _)| f == fact) {
                let _ = writeln!(out, "{}", fact.over());
            }
        }
        if !named.is_empty() {
            let _ = writeln!(out, "the message names: {}", some(named));
        }
        out.push_str("</workflow>");
        out
    }
}

/// The start of a text, at most so many bytes.
pub fn fit(text: &str, bytes: usize) -> String {
    if text.len() <= bytes {
        return text.to_owned();
    }
    let end = (0..=bytes).rev().find(|i| text.is_char_boundary(*i));
    format!("{}…", &text[..end.unwrap_or(0)])
}

/// The first lines of a text in so many bytes, and how many more there are.
pub fn fit_lines(text: &str, bytes: usize) -> String {
    if text.len() <= bytes {
        return text.to_owned();
    }
    let mut out = String::new();
    let all: Vec<&str> = text.lines().collect();
    for (i, line) in all.iter().enumerate() {
        if out.len() + line.len() + 1 > bytes {
            if i == 0 {
                out = fit(line, bytes) + "\n";
            }
            let left = all.len() - i.max(1);
            if left > 0 {
                let _ = writeln!(out, "({left} more lines: ask for a part of it)");
            }
            break;
        }
        let _ = writeln!(out, "{line}");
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
        // As the model wrote it: what it reads again is what it said.
        let call = |t: &&ToolUse| match t.more {
            true => crate::agent::behind_the_door(&t.name, &t.arguments),
            false => json!({"name": t.name, "arguments": t.arguments}),
        };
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
mod problem_tests;
#[cfg(test)]
mod tests;
