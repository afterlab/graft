//! The rows of the transcript: a chat as the list draws it. Pure, so that what a state of the chat looks like can be
//! tested without a window. A row keeps its [`Key`] while the chat grows; the list only learns of the rows that differ.

use graft_assistant::chats::{End, Entry, Part, ToolState, Turn};
use graft_assistant::{Snapshot, State};
use std::collections::{HashMap, HashSet};

/// What the user answered, by the turn and the part of the tool that asked.
pub type Said = HashMap<(String, usize), String>;

/// This many tool lines in a row fold into one.
const FOLD: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// "Earlier messages are no longer read by the model."
    Earlier,
    /// "Now using Qwen3.5 4B."
    Switched,
    User,
    Text,
    Thinking,
    Tool,
    /// "Worked in 7 steps": the tool lines that folded.
    Steps,
    /// A run the assistant started (slot: run card).
    Run,
    /// What goes on when no other row shows it: loading, reading, waiting.
    Status,
    /// A question to the user (slot).
    Question,
    /// What the user said while the turn went on.
    Message,
    /// "You allowed the download": what was answered, under the tool that asked.
    Answered,
    Changes,
    /// How the turn ended, when it was not with an answer.
    End,
    /// Copy and Try again.
    Actions,
}

/// What stays the same about a row while the chat grows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// The turn's id; a switch of the model has its place in the chat.
    pub turn: String,
    pub kind: Kind,
    /// Which part of the turn; the first of a fold.
    pub part: usize,
}

/// The space above a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gap {
    None,
    /// Between text and work.
    Part,
    /// Before the next message of the user.
    Turn,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub key: Key,
    /// The entry of the chat it belongs to.
    pub entry: usize,
    /// The parts of a fold: up to this one.
    pub until: usize,
    /// It goes on now.
    pub live: bool,
    /// A line inside an opened fold.
    pub inside: bool,
    pub gap: Gap,
}

/// The rows of a chat. `open`: what the user unfolded.
#[cfg(test)]
pub fn rows(now: &Snapshot, open: &HashSet<Key>) -> Vec<Row> {
    rows_with(now, open, &Said::new())
}

/// The same, with the answers the user gave to questions in the chat.
pub fn rows_with(now: &Snapshot, open: &HashSet<Key>, said: &Said) -> Vec<Row> {
    let mut out = Rows::default();
    let last = now.chat.entries.iter().rposition(is_turn);
    let mut turn = 0;
    for (entry, e) in now.chat.entries.iter().enumerate() {
        out.entry = entry;
        match e {
            Entry::Switched { .. } => {
                out.turn = format!("switched-{entry}");
                out.add(Kind::Switched, 0);
            }
            Entry::Turn(t) => {
                out.turn = t.id.clone();
                if turn > 0 && turn == now.first_read {
                    out.add(Kind::Earlier, 0);
                }
                turn += 1;
                let state = match Some(entry) == last && t.end.is_none() {
                    true => now.state.clone(),
                    false => State::Idle,
                };
                out.one(t, &state, open, said);
            }
        }
    }
    out.list
}

fn is_turn(e: &Entry) -> bool {
    matches!(e, Entry::Turn(_))
}

#[derive(Default)]
struct Rows {
    list: Vec<Row>,
    entry: usize,
    turn: String,
}

impl Rows {
    fn add(&mut self, kind: Kind, part: usize) -> &mut Row {
        let gap = match (self.list.last().map(|r| r.key.kind), kind) {
            (None, _) => Gap::None,
            (_, Kind::User | Kind::Earlier | Kind::Switched) => Gap::Turn,
            // The row of buttons under a message is its space.
            (Some(Kind::User | Kind::Message), _) | (_, Kind::Actions) => Gap::None,
            (Some(a), b) if is_line(a) && is_line(b) => Gap::None,
            _ => Gap::Part,
        };
        self.list.push(Row {
            key: Key {
                turn: self.turn.clone(),
                kind,
                part,
            },
            entry: self.entry,
            until: part + 1,
            live: false,
            inside: false,
            gap,
        });
        self.list.last_mut().expect("just added")
    }

    fn one(&mut self, t: &Turn, state: &State, open: &HashSet<Key>, said: &Said) {
        self.add(Kind::User, 0);
        let on = t.end.is_none() && *state != State::Idle;
        // What nobody has read yet stands under the work that goes on.
        let work = t.work().len();
        let last = work.saturating_sub(1);
        let live = |ix: usize| match &t.parts[ix] {
            // A tool that asks the user waits: the question is under it.
            Part::Tool(u) => {
                matches!(u.state, ToolState::Writing | ToolState::Running)
                    && !matches!(state, State::Question(_))
            }
            Part::Thinking { .. } => on && ix == last && *state == State::Thinking,
            Part::Text { .. } => on && ix == last && *state == State::Writing,
            Part::Said(_) => false,
        };
        let mut ix = 0;
        while ix < work {
            let until = ix + t.parts[ix..work].iter().take_while(|p| folds(p)).count();
            if until == ix {
                let kind = match &t.parts[ix] {
                    Part::Tool(_) => Kind::Run,
                    Part::Said(_) => Kind::Message,
                    _ => Kind::Text,
                };
                // A model may start with an empty line before its first tool.
                if !matches!(&t.parts[ix], Part::Text { text } if text.trim().is_empty()) {
                    self.add(kind, ix).live = live(ix);
                }
                self.answered(t, ix..ix + 1, said);
                ix += 1;
                continue;
            }
            self.work(t, ix, until, &live, open);
            self.answered(t, ix..until, said);
            ix = until;
        }
        if work == 0 || !self.list.last().is_some_and(|r| r.live) {
            match state {
                State::Idle => {}
                State::Question(_) => self.add(Kind::Question, 0).live = true,
                _ => self.add(Kind::Status, 0).live = true,
            }
        }
        for ix in work..t.parts.len() {
            self.add(Kind::Message, ix);
        }
        let Some(end) = &t.end else { return };
        if t.changes > 0 {
            self.add(Kind::Changes, 0);
        }
        // An answer without a word gets a line that says so.
        let says = |p: &Part| matches!(p, Part::Text { text } if !text.trim().is_empty());
        let silent = !t.parts.iter().any(says);
        if *end != End::Answered || silent {
            self.add(Kind::End, 0);
        }
        self.add(Kind::Actions, 0);
    }

    /// What the user answered to a tool of these parts, under them.
    fn answered(&mut self, t: &Turn, parts: std::ops::Range<usize>, said: &Said) {
        for ix in parts {
            if said.contains_key(&(t.id.clone(), ix)) {
                self.add(Kind::Answered, ix);
            }
        }
    }

    /// Tool lines and thoughts between two texts: from three tools on they fold, the one that runs stays out.
    fn work(
        &mut self,
        t: &Turn,
        from: usize,
        until: usize,
        live: &impl Fn(usize) -> bool,
        open: &HashSet<Key>,
    ) {
        let tools = |range: std::ops::Range<usize>| {
            let parts = t.parts[range].iter();
            parts.filter(|p| matches!(p, Part::Tool(_))).count()
        };
        let running = (from..until).find(|ix| live(*ix)).unwrap_or(until);
        let fold = tools(from..until) >= FOLD && running > from;
        if fold {
            let row = self.add(Kind::Steps, from);
            row.until = running;
            let key = row.key.clone();
            if open.contains(&key) {
                for ix in from..running {
                    self.line(t, ix, false).inside = true;
                }
            }
        }
        for ix in if fold { running } else { from }..until {
            self.line(t, ix, live(ix));
        }
    }

    fn line(&mut self, t: &Turn, ix: usize, live: bool) -> &mut Row {
        let kind = match &t.parts[ix] {
            Part::Thinking { .. } => Kind::Thinking,
            _ => Kind::Tool,
        };
        let row = self.add(kind, ix);
        row.live = live;
        row
    }
}

/// Lines stand close together.
fn is_line(kind: Kind) -> bool {
    use Kind::*;
    matches!(
        kind,
        Thinking | Tool | Steps | Status | Question | Answered | Run
    )
}

/// Parts that fold with their neighbours. A run stays: its pictures are what the user asked for.
fn folds(part: &Part) -> bool {
    match part {
        Part::Text { .. } | Part::Said(_) => false,
        Part::Thinking { .. } => true,
        Part::Tool(u) => !super::lines::is_run(u) && u.preparation.is_none() && u.assets.is_empty(),
    }
}

/// An item of the list: the rows of one turn. They are laid out together, so that the newest turn can fill the view
/// (`room`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub turn: String,
    pub rows: std::ops::Range<usize>,
}

pub fn blocks(rows: &[Row]) -> Vec<Block> {
    let mut from = 0;
    let turns = rows.chunk_by(|a, b| a.key.turn == b.key.turn);
    let block = turns.map(|of| {
        let rows = from..from + of.len();
        from = rows.end;
        Block {
            turn: of[0].key.turn.clone(),
            rows,
        }
    });
    block.collect()
}

/// What the list has to change to show `new` instead of `old`: the items that go, and how many come in their place.
pub fn difference<T>(
    old: &[T],
    new: &[T],
    same: impl Fn(&T, &T) -> bool,
) -> (std::ops::Range<usize>, usize) {
    let head = old.iter().zip(new).take_while(|(a, b)| same(a, b)).count();
    let rest = old[head..].iter().rev().zip(new[head..].iter().rev());
    let tail = rest.take_while(|(a, b)| same(a, b)).count();
    (head..old.len() - tail, new.len() - tail - head)
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_assistant::chats::{Chat, End as Ended, Failure, Help, ToolUse};

    fn tool(name: &str, state: ToolState) -> Part {
        Part::Tool(ToolUse {
            name: name.into(),
            state,
            ..ToolUse::default()
        })
    }

    fn done(name: &str) -> Part {
        tool(name, ToolState::Done)
    }

    fn text(t: &str) -> Part {
        Part::Text { text: t.into() }
    }

    fn turn(id: &str, parts: Vec<Part>, end: Option<End>) -> Turn {
        Turn {
            id: id.into(),
            draft: "Make it wider".into(),
            parts,
            end,
            ..Turn::default()
        }
    }

    fn snapshot(turns: Vec<Turn>, state: State) -> Snapshot {
        let head = graft_assistant::chats::Head {
            version: 1,
            id: "chat".into(),
            graph: "graph".into(),
            workflow: "SDXL Text to Image".into(),
            path: None,
            title: String::new(),
            created: String::new(),
            updated: String::new(),
        };
        Snapshot {
            doc: graft_core::DocId("doc".into()),
            chat: Chat {
                head,
                entries: turns.into_iter().map(Entry::Turn).collect(),
                waiting: Vec::new(),
            },
            state,
            first_read: 0,
            read_only: false,
        }
    }

    fn kinds(s: &Snapshot, open: &HashSet<Key>) -> Vec<(Kind, bool)> {
        rows(s, open).iter().map(|r| (r.key.kind, r.live)).collect()
    }

    #[test]
    fn a_turn_from_sending_to_its_answer() {
        use Kind::*;
        let none = HashSet::new();
        let at = |parts, state| kinds(&snapshot(vec![turn("a", parts, None)], state), &none);
        assert_eq!(at(vec![], State::Queued), [(User, false), (Status, true)]);
        let thought = Part::Thinking {
            text: "wider".into(),
        };
        assert_eq!(
            at(vec![thought.clone()], State::Thinking),
            [(User, false), (Thinking, true)]
        );
        // Between two steps nothing is written: the status says what goes on.
        let reading = State::Reading { done: 1, of: 4 };
        assert_eq!(
            at(vec![done("edit_graph")], reading),
            [(User, false), (Tool, false), (Status, true)]
        );
        assert_eq!(
            at(vec![thought, text("It is wider.")], State::Writing),
            [(User, false), (Thinking, false), (Text, true)]
        );
        let ended = turn("a", vec![text("It is wider.")], Some(Ended::Answered));
        let ended = Turn {
            changes: 1,
            ..ended
        };
        assert_eq!(
            kinds(&snapshot(vec![ended], State::Idle), &none),
            [User, Text, Changes, Actions].map(|k| (k, false))
        );
    }

    #[test]
    fn three_tools_fold_and_the_running_one_stays_out() {
        use Kind::*;
        let parts = |n: usize| {
            let mut all = vec![done("search_nodes"); n];
            all.push(tool("edit_graph", ToolState::Running));
            all
        };
        let none = HashSet::new();
        let at = |n| {
            kinds(
                &snapshot(vec![turn("a", parts(n), None)], State::Tool),
                &none,
            )
        };
        assert_eq!(at(1), [(User, false), (Tool, false), (Tool, true)]);
        // The third one starts: the two before it become one line, so nothing grows from here on.
        assert_eq!(at(2), [(User, false), (Steps, false), (Tool, true)]);
        assert_eq!(at(7), at(2));
        let s = snapshot(vec![turn("a", parts(7), None)], State::Tool);
        let steps = rows(&s, &none)[1].clone();
        assert_eq!((steps.key.part, steps.until), (0, 7));
        let open = HashSet::from([steps.key]);
        let opened = rows(&s, &open);
        assert_eq!(opened.iter().filter(|r| r.inside).count(), 7);
        assert!(opened.last().unwrap().live);
    }

    #[test]
    fn a_run_and_text_part_the_folds() {
        use Kind::*;
        let mut parts = vec![done("search_nodes"); 4];
        parts.push(done("run"));
        parts.push(text("Here it is."));
        parts.extend(vec![done("get_graph"); 2]);
        let s = snapshot(vec![turn("a", parts, Some(Ended::Stopped))], State::Idle);
        let all: Vec<Kind> = kinds(&s, &HashSet::new()).iter().map(|(k, _)| *k).collect();
        assert_eq!(all, [User, Steps, Run, Text, Tool, Tool, End, Actions]);
    }

    #[test]
    fn how_a_turn_ended_and_what_is_no_longer_read() {
        use Kind::*;
        let failed = Ended::Failed(Failure {
            help: Help::TryAgain,
            message: "The assistant stopped.".into(),
            detail: None,
        });
        let mut s = snapshot(
            vec![
                turn("a", vec![text("Yes.")], Some(Ended::Answered)),
                turn("b", vec![], Some(failed)),
            ],
            State::Idle,
        );
        s.first_read = 1;
        let all = rows(&s, &HashSet::new());
        let shown: Vec<Kind> = all.iter().map(|r| r.key.kind).collect();
        assert_eq!(shown, [User, Text, Actions, Earlier, User, End, Actions]);
        assert_eq!(all[0].gap, Gap::None);
        assert_eq!(all[3].gap, Gap::Turn);
    }

    #[test]
    fn the_list_only_hears_of_what_differs() {
        let none = HashSet::new();
        let one = |parts, state| rows(&snapshot(vec![turn("a", parts, None)], state), &none);
        let before = one(vec![], State::Thinking);
        let after = one(vec![text("It")], State::Writing);
        let difference = |a: &[Row], b: &[Row]| difference(a, b, |a, b| a.key == b.key);
        assert_eq!(difference(&before, &after), (1..2, 1));
        assert_eq!(difference(&after, &after), (2..2, 0));
        let more = one(vec![text("It"), done("edit_graph")], State::Thinking);
        assert_eq!(difference(&after, &more), (2..2, 2));
    }

    #[test]
    fn the_rows_of_a_turn_are_one_item_of_the_list() {
        let turns = vec![
            turn("a", vec![text("One")], Some(Ended::Answered)),
            turn("b", vec![], None),
        ];
        let all = rows(&snapshot(turns, State::Thinking), &HashSet::new());
        let of: Vec<_> = blocks(&all).into_iter().map(|b| (b.turn, b.rows)).collect();
        assert_eq!(of, [("a".into(), 0..3), ("b".into(), 3..5)]);
        assert!(blocks(&[]).is_empty());
    }

    #[test]
    fn what_was_answered_stays_under_the_tool_that_asked_and_a_preparation_is_a_card() {
        use Kind::*;
        let mut prepare = tool("prepare_workflow", ToolState::Done);
        if let Part::Tool(u) = &mut prepare {
            u.preparation = Some("p1".into());
        }
        let parts = vec![
            done("search_nodes"),
            done("get_graph"),
            done("list_models"),
            prepare,
            text("It is on its way."),
        ];
        let s = snapshot(vec![turn("a", parts, Some(Ended::Answered))], State::Idle);
        let none = HashSet::new();
        let said = Said::from([(("a".to_owned(), 3), "You allowed the download".to_owned())]);
        let all: Vec<Kind> = rows_with(&s, &none, &said)
            .iter()
            .map(|r| r.key.kind)
            .collect();
        // Three tools fold; the preparation does not: its card is what the user asked for.
        assert_eq!(all, [User, Steps, Run, Answered, Text, Actions]);
        let all: Vec<Kind> = rows_with(&s, &none, &Said::new())
            .iter()
            .map(|r| r.key.kind)
            .collect();
        assert_eq!(all, [User, Steps, Run, Text, Actions]);
    }

    #[test]
    fn what_was_said_on_the_way_waits_under_the_work_and_stays_where_it_was_read() {
        use Kind::*;
        use graft_assistant::chats::{Said, SaidState};
        let said = |text: &str, state| {
            Part::Said(Said {
                draft: text.into(),
                state,
                ..Said::default()
            })
        };
        let parts = vec![
            text("First"),
            said("wide", SaidState::Read),
            done("edit_graph"),
            text("Now it"),
            said("blue", SaidState::Given),
            said("fox", SaidState::Waiting),
        ];
        let s = snapshot(vec![turn("a", parts, None)], State::Writing);
        let all = [
            (User, false),
            (Text, false),
            (Message, false),
            (Tool, false),
            (Text, true),
            (Message, false),
            (Message, false),
        ];
        assert_eq!(kinds(&s, &HashSet::new()), all);
        // The status stands before them, not after.
        let parts = vec![said("wide", SaidState::Waiting)];
        let s = snapshot(vec![turn("a", parts, None)], State::Thinking);
        let all = [(User, false), (Status, true), (Message, false)];
        assert_eq!(kinds(&s, &HashSet::new()), all);
    }

    #[test]
    fn a_question_stands_under_the_step_that_asks() {
        let question = graft_core::ApprovalRequest {
            id: "a1".into(),
            kind: graft_core::ApprovalKind::SideEffect {
                node: "n".into(),
                effect: "post".into(),
                sites: Vec::new(),
                files: Vec::new(),
                at_run: false,
            },
            summary: String::new(),
            details: serde_json::Value::Null,
            origin: graft_core::graph::Origin::Cli,
        };
        let parts = vec![
            done("list_models"),
            tool("download_models", ToolState::Running),
        ];
        let turns = vec![turn("a", parts, None)];
        let all = rows(
            &snapshot(turns, State::Question(question.into())),
            &HashSet::new(),
        );
        let kinds: Vec<Kind> = all.iter().map(|r| r.key.kind).collect();
        assert_eq!(kinds, [Kind::User, Kind::Tool, Kind::Tool, Kind::Question]);
        assert!(!all[2].live, "it waits for the user");
    }
}
