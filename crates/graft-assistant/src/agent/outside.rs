//! A turn that the user's own Claude Code or Codex answers (`docs/outside-agents.md`). The program decides what to do next
//! and has its own limits; Graft gives it the workflow and its tools, shows what it does, and asks the user where it
//! wants to use a tool of its own. Nothing is started or sent before the user has agreed to where the words go.

use super::{
    calls::Answer,
    lock,
    more::opened,
    turn::{GRACE, Run, Told as Knows, with_turn},
};
use crate::{
    chats::{Chat, Draft, End, Entry, Failure, Help, Part, SaidState, ToolState, ToolUse},
    context,
    models::Choice,
    outside::{
        Agent, Heard, Message, Own, OwnState, Session, Steered, Trouble, adapter,
        bridge::{Ask, Bridge, Told},
    },
};
use graft_core::{ASSISTANT, ApprovalDecision, ApprovalKind, ApprovalRequest, graph::Origin};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    fmt::Write,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{sync::oneshot, time::Instant};

/// A tool call comes on another way than the words before it; they get this long to arrive.
const WORDS_FIRST: Duration = Duration::from_millis(250);
/// A message of the user is with the program before a tool's answer is, so that both are read together. A program that says
/// nothing for this long gets the answer all the same.
const TAKEN_WITHIN: Duration = Duration::from_secs(2);
/// Tokens of an earlier conversation a new session is told.
const EARLIER: usize = 30_000;
/// Characters kept of what a tool of the program's own said; the end says most.
const RESULT: usize = 4_000;
const GO_ON: &str = "Go on from where you stopped.";

/// Sessions kept waiting for the next message of their chat: switching back to one of them goes on in it. An older one
/// ends.
pub(super) const LIVE: usize = 3;

/// A session that waits for the next message of its chat.
pub(super) struct Live {
    // The session goes first, and the tools after it.
    session: Box<dyn Session>,
    bridge: Bridge,
    agent: Agent,
    chat: String,
    /// The turns it took part in. A chat that has others, or lacks one, gets a new session and is told as text.
    seen: Vec<String>,
    /// What it has read of the workflow: a message says only what is different. None: nothing yet.
    knows: Option<Knows>,
}

impl Live {
    pub(super) fn chat(&self) -> &str {
        &self.chat
    }
}

/// Why the turn ends before the program has said so.
enum Over {
    Stopped,
    Failed(Failure),
}

type Step<T> = Result<T, Over>;

impl From<std::io::Error> for Over {
    fn from(e: std::io::Error) -> Self {
        Self::Failed(failed(
            format!("Graft's tools could not be offered: {e}"),
            None,
        ))
    }
}

pub(super) async fn run(run: &mut Run<'_>, agent: Agent) -> End {
    match answer(run, agent).await {
        Ok(end) => end,
        Err(Over::Stopped) => End::Stopped,
        Err(Over::Failed(failure)) => End::Failed(failure),
    }
}

async fn answer(run: &mut Run<'_>, agent: Agent) -> Step<End> {
    let shared = run.talk.shared.clone();
    if shared.outside.installed(agent).is_none() {
        let message = format!("{} is not installed on this PC", agent.program());
        return Err(vendor(message, Help::Install(agent)));
    }
    agree(run, agent).await?;
    fetch(run, agent).await?;

    let (chat, before) = {
        let t = lock(&run.talk.inner);
        let ids = t.chat.turns().map(|t| t.id.clone());
        let before: Vec<String> = ids.take_while(|id| id != run.id).collect();
        (t.chat.head.id.clone(), before)
    };
    let with_this: Vec<String> = before.iter().cloned().chain([run.id.to_owned()]).collect();
    let knows =
        |l: &Live| l.agent == agent && l.chat == chat && (l.seen == before || l.seen == with_this);
    let live = {
        let mut all = lock(&shared.live);
        let mine = all.iter().position(|l| l.chat == chat);
        mine.map(|at| all.remove(at))
    };
    let live = live.filter(knows);
    run.now = run
        .first(live.as_ref().and_then(|l| l.knows.as_ref()))
        .await;
    let goes_on = with_turn(run.talk, run.id, |t| !t.work().is_empty()).unwrap_or_default();
    let message = match &live {
        // It heard the message already and goes on; or it stopped before it heard it.
        Some(l) => message(run, false, goes_on && l.seen == with_this),
        None => message(run, true, goes_on),
    };
    let mut live = match live {
        Some(live) => live,
        None => open(run, agent, chat).await?,
    };
    live.seen = with_this;
    live.bridge.let_in(true);
    let end = talk(run, agent, &mut live, message).await;
    live.bridge.let_in(false);
    while live.bridge.asks.try_recv().is_ok() {}
    settle(run);
    // After a failure it starts afresh: a login or a limit may have changed. Nor is it kept when the user chose
    // something else meanwhile.
    let chosen = *lock(&shared.choice) == Choice::Outside(agent);
    let well = matches!(end, Ok((_, true)));
    if well && chosen {
        let mut all = lock(&shared.live);
        all.push(live);
        if all.len() > LIVE {
            all.remove(0);
        }
    }
    end.map(|(end, _)| end)
}

/// "Your messages and details of the workflow go to ...": asked once, before anything is sent.
async fn agree(run: &Run<'_>, agent: Agent) -> Step<()> {
    let kind = ApprovalKind::AgentAccount {
        agent: agent.title().into(),
        notice: agent.notice(),
    };
    if run.talk.shared.engine.remembers(&kind) {
        return Ok(());
    }
    match ask(run, kind, agent.notice()).await? {
        true => Ok(()),
        false => Err(Over::Failed(Failure {
            help: Help::ChooseModel,
            message: format!("Nothing was sent to {}", agent.company()),
            detail: None,
        })),
    }
}

/// Claude's adapter, the first time.
async fn fetch(run: &Run<'_>, agent: Agent) -> Step<()> {
    let outside = &run.talk.shared.outside;
    let Some(archive) = outside.missing(agent) else {
        return Ok(());
    };
    let kind = ApprovalKind::Download {
        url_or_repo: archive.url(),
        bytes: Some(archive.size),
        license: Some(adapter::LICENSE.into()),
        link: Some(adapter::PAGE.into()),
        gated: false,
    };
    let summary = format!(
        "The official adapter that connects {} to Graft",
        agent.program()
    );
    if !ask(run, kind, summary).await? {
        let message = format!("{} needs its adapter to answer in Graft", agent.title());
        return Err(Over::Failed(failed(message, None)));
    }
    let (cancel, got) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicU64::new(0)),
    );
    let (data, stop, count) = (outside.data().to_owned(), cancel.clone(), got.clone());
    let mut work = tokio::task::spawn_blocking(move || {
        archive.install(&data, &stop, &|bytes| count.store(bytes, Ordering::Relaxed))
    });
    let megabytes = |bytes: u64| u32::try_from(bytes / 1_000_000).unwrap_or(u32::MAX);
    let mut look = tokio::time::interval(Duration::from_millis(200));
    let done = loop {
        tokio::select! {
            done = &mut work => break done,
            () = run.stop.wait() => {
                cancel.store(true, Ordering::SeqCst);
                return Err(Over::Stopped);
            }
            _ = look.tick() => run.talk.set_state(super::State::Loading {
                done: megabytes(got.load(Ordering::Relaxed)),
                of: megabytes(archive.size),
            }),
        }
    };
    let why = match done {
        Ok(Ok(_)) => return Ok(()),
        Ok(Err(e)) => e.to_string(),
        Err(e) => e.to_string(),
    };
    let message = "The adapter could not be downloaded".to_owned();
    Err(Over::Failed(failed(message, Some(why))))
}

async fn open(run: &Run<'_>, agent: Agent, chat: String) -> Step<Live> {
    run.talk.set_state(super::State::Loading { done: 0, of: 0 });
    let outside = &run.talk.shared.outside;
    let bridge = Bridge::open(outside.data(), outside.graft()).await?;
    let (backend, start) = outside
        .start(agent, bridge.way.clone(), context::RULES)
        .map_err(|t| over(agent, t))?;
    let session = tokio::select! {
        session = backend.open(start) => session.map_err(|t| over(agent, t))?,
        () = run.stop.wait() => return Err(Over::Stopped),
    };
    Ok(Live {
        session,
        bridge,
        agent,
        chat,
        seen: Vec::new(),
        knows: None,
    })
}

/// Until the program is done. With the end, whether the session can take another message.
async fn talk(
    run: &mut Run<'_>,
    agent: Agent,
    live: &mut Live,
    message: Message,
) -> Step<(End, bool)> {
    run.talk.set_state(super::State::Reading { done: 0, of: 0 });
    live.session.say(message);
    // It has read that when it does something.
    let mut reads = run.now.told.clone();
    let mut own = Lines::default();
    // Calls of Graft's tools that came, and the ones the program has told of.
    let mut due: VecDeque<(Ask, Instant)> = VecDeque::new();
    let mut told: Vec<String> = Vec::new();
    let mut hand = Hand::default();
    // The answer of a tool that waits until the program has what the user said meanwhile.
    let mut owed: Option<(oneshot::Sender<Told>, Told, Instant)> = None;
    loop {
        if run.stop.is_set() {
            return Ok((End::Stopped, halt(live).await));
        }
        if (owed.as_ref()).is_some_and(|(.., until)| hand.is_taken() || Instant::now() >= *until)
            && let Some((to, answer, _)) = owed.take()
        {
            let _ = to.send(answer);
        }
        // One that takes nothing on its way is stopped where no tool is at work.
        let quiet = || owed.is_none() && due.is_empty() && !own.at_work(run);
        let can = !hand.late && (!hand.refused || quiet());
        if can && run.said.is_set() {
            if !hand.refused {
                give(run, live, &mut hand).await;
                continue;
            }
            match pause(run, live, &mut own).await {
                Paused::Ready => {
                    settle(run);
                    told.clear();
                    reads = again(run, live).await;
                    continue;
                }
                // Done at this moment: what was said is the next message.
                Paused::Done(end) => return Ok((end, true)),
                Paused::Failed(trouble) => return Err(over(agent, trouble)),
                Paused::Deaf => {
                    let message = format!("{} did not stop to read your message", agent.title());
                    return Err(Over::Failed(failed(message, None)));
                }
            }
        }
        let first = due.front().filter(|_| owed.is_none());
        let first = first.map(|(ask, until)| {
            let at = told.iter().position(|name| *name == ask.name);
            (at, *until)
        });
        if let Some((at, until)) = first
            && (at.is_some() || Instant::now() >= until)
            && let Some((ask, _)) = due.pop_front()
        {
            at.map(|at| told.remove(at));
            let (to, answer) = tool(run, ask, &mut live.knows).await;
            if run.said.is_set() && !hand.late && !hand.refused {
                give(run, live, &mut hand).await;
            }
            owed = Some((to, answer, Instant::now() + TAKEN_WITHIN));
            continue;
        }
        let owes = owed.as_ref().map(|(.., until)| *until);
        let until = first.map(|(_, until)| until).or(owes);
        tokio::select! {
            biased;
            () = run.stop.wait() => {}
            heard = live.session.hear() => {
                if !matches!(heard, Heard::Stopped | Heard::Failed(_)) && reads.is_some() {
                    live.knows = reads.take();
                }
                match heard {
                Heard::Text { thinking, text } => run.write(thinking, text),
                Heard::Calls(name) => told.push(name),
                Heard::Own(what) => own.show(run, &what),
                Heard::Asks { what, why, answer } => {
                    own.show(run, &what);
                    let kind = what.kind.unwrap_or(crate::outside::Kind::Other);
                    let detail = asked_about(what, why);
                    let summary = format!("{} wants to {}", agent.title(), kind.wants());
                    let question = ApprovalKind::AgentTool {
                        agent: agent.title().into(),
                        wants: kind.wants().into(),
                        detail,
                    };
                    // Stop: dropped, which is a no.
                    if let Ok(yes) = ask(run, question, summary).await {
                        answer(yes);
                    }
                }
                Heard::Steered(id, became) => {
                    if let Some(read) = hand.became(run, &id, became) {
                        live.knows = Some(read);
                    }
                }
                Heard::Done(well) => {
                    // What it took it has read by now.
                    for id in std::mem::take(&mut hand.taken) {
                        with_turn(run.talk, run.id, |t| t.read(&id, false));
                        live.knows = hand.words(&id).or(live.knows.take());
                    }
                    return Ok((if well { End::Answered } else { End::Limit }, true));
                }
                Heard::Stopped => return Ok((End::Stopped, true)),
                Heard::Failed(trouble) => return Err(over(agent, trouble)),
                }
            },
            Some(ask) = live.bridge.asks.recv() => {
                live.knows = reads.take().or(live.knows.take());
                due.push_back((ask, Instant::now() + WORDS_FIRST));
            }
            () = run.said.wait(), if can => {}
            () = tokio::time::sleep_until(until.unwrap_or_else(Instant::now)), if until.is_some() => {}
        }
    }
}

/// What the user said into this turn and the program was given.
#[derive(Default)]
struct Hand {
    /// Those it has not answered for yet, by their ids.
    given: Vec<String>,
    /// Those it has and did not read yet.
    taken: Vec<String>,
    /// What it knows of the workflow when it has read one of them, by its id.
    said: Vec<(String, Knows)>,
    /// It takes none while it works.
    refused: bool,
    /// The turn was over when one came: nothing more is given, and what is left is the next message.
    late: bool,
}

impl Hand {
    fn is_taken(&self) -> bool {
        self.given.is_empty()
    }

    /// What was said of the workflow with this message.
    fn words(&mut self, id: &str) -> Option<Knows> {
        let at = self.said.iter().position(|(i, _)| i == id)?;
        Some(self.said.remove(at).1)
    }

    /// Gives what the program knows now, when it has read the message.
    fn became(&mut self, run: &Run<'_>, id: &str, became: Steered) -> Option<Knows> {
        let has = |all: &mut Vec<String>| {
            let at = all.iter().position(|i| i == id);
            at.map(|at| all.remove(at)).is_some()
        };
        // An answer to a message of an earlier turn says nothing here.
        if !(has(&mut self.given) | has(&mut self.taken)) {
            return None;
        }
        match became {
            Steered::Taken => self.taken.push(id.to_owned()),
            Steered::Read => {
                with_turn(run.talk, run.id, |t| t.read(id, false));
                run.talk.save();
                return self.words(id);
            }
            Steered::Late | Steered::Refused => {
                self.late |= became == Steered::Late;
                self.refused |= became == Steered::Refused;
                let mut t = lock(&run.talk.inner);
                let turn = t.chat.turn_mut(run.id);
                if let Some(said) = turn.and_then(|t| t.said_mut(id)) {
                    said.state = SaidState::Waiting;
                }
                t.flag();
                t.tell(super::Event::Changed);
                self.words(id);
            }
        }
        None
    }
}

/// Gives the program what the user said, in order, each as a message of its own.
async fn give(run: &Run<'_>, live: &mut Live, hand: &mut Hand) {
    let new = lock(&run.talk.inner).take_said(run.id, SaidState::Given);
    let (ids, drafts): (Vec<String>, Vec<Draft>) = new.into_iter().unzip();
    let now = run.now_with(&drafts, live.knows.as_ref()).await;
    let last = ids.len().saturating_sub(1);
    for (n, (id, draft)) in ids.into_iter().zip(drafts).enumerate() {
        // The workflow as it is now stands with the newest.
        live.session
            .steer(&id, worded(draft, if n == last { &now.text } else { "" }));
        if n == last {
            hand.said.extend(now.told.clone().map(|t| (id.clone(), t)));
        }
        hand.given.push(id);
    }
}

/// The same for a program that was stopped for it: it goes on with it. Gives what it knows once it has read it.
async fn again(run: &Run<'_>, live: &mut Live) -> Option<Knows> {
    let new = lock(&run.talk.inner).take_said(run.id, SaidState::Given);
    let mut all = Draft::default();
    for (id, draft) in &new {
        with_turn(run.talk, run.id, |t| t.read(id, true));
        all.text = format!("{}\n\n{}", all.text, draft.text).trim().to_owned();
        all.pictures.extend_from_slice(&draft.pictures);
        all.files.extend_from_slice(&draft.files);
    }
    let drafts: Vec<Draft> = new.into_iter().map(|(_, draft)| draft).collect();
    let now = run.now_with(&drafts, live.knows.as_ref()).await;
    run.talk.save();
    live.session.say(worded(all, &now.text));
    now.told
}

fn worded(draft: Draft, now: &str) -> Message {
    let text = format!("{}\n\n{now}", draft.said());
    Message {
        // The last look at all that is said to it: no path into the library of assets.
        text: graft_mcp::assets::without_paths(text.trim()),
        pictures: draft.pictures,
    }
}

enum Paused {
    Ready,
    Done(End),
    Failed(Trouble),
    Deaf,
}

/// Stops the program to say something else; what it has written by then stays.
async fn pause(run: &Run<'_>, live: &mut Live, own: &mut Lines) -> Paused {
    live.session.stop();
    let until = Instant::now() + GRACE;
    loop {
        match tokio::time::timeout_at(until, live.session.hear()).await {
            Ok(Heard::Text { thinking, text }) => run.write(thinking, text),
            Ok(Heard::Own(what)) => own.show(run, &what),
            Ok(Heard::Stopped) => break,
            Ok(Heard::Done(true)) => return Paused::Done(End::Answered),
            Ok(Heard::Done(false)) => return Paused::Done(End::Limit),
            Ok(Heard::Failed(trouble)) => return Paused::Failed(trouble),
            // A question is dropped, which is a no.
            Ok(Heard::Calls(_) | Heard::Asks { .. } | Heard::Steered(..)) => {}
            Err(_) => return Paused::Deaf,
        }
    }
    // Calls of Graft's tools on their way are refused: it may call them again.
    while live.bridge.asks.try_recv().is_ok() {}
    Paused::Ready
}

/// What a question shows: what would be done, with what, and the program's own reason.
fn asked_about(what: Own, why: Option<String>) -> String {
    let arguments = what
        .arguments
        .and_then(|a| serde_json::to_string_pretty(&a).ok());
    let parts = [what.title, arguments, why];
    let parts: Vec<String> = parts.into_iter().flatten().collect();
    parts.join("\n")
}

/// Tells the program to stop. `false`: it does not listen, and is ended.
async fn halt(live: &mut Live) -> bool {
    live.session.stop();
    let until = Instant::now() + GRACE;
    loop {
        match tokio::time::timeout_at(until, live.session.hear()).await {
            Ok(Heard::Stopped | Heard::Done(_)) => return true,
            Ok(Heard::Failed(_)) | Err(_) => return false,
            // What it still says is not shown; a question is dropped, which is a no.
            Ok(_) => {}
        }
    }
}

/// One of Graft's tools, as the local model calls it. Gives the answer and who waits for it.
async fn tool(
    run: &mut Run<'_>,
    ask: Ask,
    knows: &mut Option<Knows>,
) -> (oneshot::Sender<Told>, Told) {
    let (name, args, more) = opened(&ask.name, &ask.args);
    let doc = run.talk.doc();
    let was = run.talk.shared.engine.graph_revision(&doc);
    let at = with_turn(run.talk, run.id, |t| {
        let steps = t.parts.iter().filter_map(|p| match p {
            Part::Tool(u) => Some(u.step + 1),
            _ => None,
        });
        let step = steps.max().unwrap_or(0);
        t.put(Part::Tool(ToolUse {
            name: name.clone(),
            more,
            step,
            arguments: args.clone(),
            state: ToolState::Running,
            ..ToolUse::default()
        }))
    });
    let (state, answer, took) = run.call(&name, &args).await;
    let Answer {
        text,
        failed,
        pictures,
        jobs,
        preparation,
        assets,
        revision,
        // `call` has seen to these.
        moved: _,
        edited: _,
        undo: _,
    } = answer;
    // Its own edit is no news for it, when nobody else changed something before it.
    if let Some(k) = knows.as_mut().filter(|k| k.doc == doc)
        && k.known.revision == was
        && revision == Some(was + 1)
    {
        k.known.revision = was + 1;
    }
    let told = Told {
        text: text.clone(),
        failed,
        pictures: pictures.clone(),
    };
    with_turn(run.talk, run.id, |t| {
        if let Some(Part::Tool(u)) = at.and_then(|at| t.parts.get_mut(at)) {
            (u.state, u.result) = (state, text);
            (u.pictures, u.jobs) = (pictures, jobs);
            u.preparation = preparation;
            u.assets = assets;
            u.seconds = took.as_secs_f64();
        }
    });
    run.talk.save();
    (ask.answer, told)
}

/// The lines of the program's own tools in this turn, by its ids.
#[derive(Default)]
struct Lines(HashMap<String, (usize, Instant)>);

impl Lines {
    /// One of its own tools is at work.
    fn at_work(&self, run: &Run<'_>) -> bool {
        let t = lock(&run.talk.inner);
        let turn = t.chat.turns().next_back();
        let works = |at: usize| {
            let part = turn.and_then(|t| t.parts.get(at));
            matches!(part, Some(Part::Tool(u)) if u.state == ToolState::Running)
        };
        self.0.values().any(|(at, _)| works(*at))
    }

    fn show(&mut self, run: &Run<'_>, what: &Own) {
        let known = self.0.get(&what.id).copied();
        let at = with_turn(run.talk, run.id, |t| {
            let at = known.map(|(at, _)| at).unwrap_or_else(|| {
                t.put(Part::Tool(ToolUse {
                    state: ToolState::Running,
                    ..ToolUse::default()
                }))
            });
            let Some(Part::Tool(u)) = t.parts.get_mut(at) else {
                return at;
            };
            match what.kind {
                Some(kind) => kind.name().clone_into(&mut u.name),
                None if u.name.is_empty() => {
                    crate::outside::Kind::Other.name().clone_into(&mut u.name);
                }
                None => {}
            }
            if let Some(title) = what.title.as_ref().filter(|t| !t.is_empty()) {
                u.title.clone_from(title);
            } else if u.title.is_empty() {
                // Never empty: that is how it is told from Graft's tools.
                "a tool".clone_into(&mut u.title);
            }
            if let Some(arguments) = &what.arguments {
                u.arguments.clone_from(arguments);
            }
            if let Some(result) = &what.result {
                let skip = result.chars().count().saturating_sub(RESULT);
                u.result = result.chars().skip(skip).collect();
            }
            u.state = match what.state {
                Some(OwnState::Done) => ToolState::Done,
                Some(OwnState::Failed) => ToolState::Failed,
                Some(OwnState::Running) => ToolState::Running,
                None => u.state,
            };
            if let Some((_, began)) = known {
                u.seconds = began.elapsed().as_secs_f64();
            }
            at
        });
        if let (Some(at), None) = (at, known) {
            self.0.insert(what.id.clone(), (at, Instant::now()));
        }
        run.talk.set_state(super::State::Tool);
    }
}

/// A tool that was still at work when the turn ended was stopped.
fn settle(run: &Run<'_>) {
    with_turn(run.talk, run.id, |t| {
        for part in &mut t.parts {
            if let Part::Tool(u) = part
                && u.state == ToolState::Running
            {
                u.state = ToolState::Stopped;
            }
        }
    });
}

/// A question to the user, in the chat as all others.
async fn ask(run: &Run<'_>, kind: ApprovalKind, summary: String) -> Step<bool> {
    let shared = &run.talk.shared;
    let question = ApprovalRequest {
        id: uuid::Uuid::now_v7().to_string(),
        kind,
        summary,
        details: json!({}),
        origin: Origin::Mcp {
            client: ASSISTANT.into(),
        },
    };
    let events = shared.api.subscribe();
    let answer = shared.engine.request_approval_with(question, None);
    tokio::pin!(answer);
    let answer = loop {
        tokio::select! {
            biased;
            answer = &mut answer => break answer,
            () = run.stop.wait() => {
                let started = lock(&run.talk.inner).started.clone();
                started.end(&shared.engine).await;
                return Err(Over::Stopped);
            }
            Ok(event) = events.recv() => run.question(event),
        }
    };
    run.talk.set_state(super::State::Tool);
    if run.stop.is_set() {
        return Err(Over::Stopped);
    }
    Ok(matches!(answer, Ok(ApprovalDecision::Approved { .. })))
}

/// What the program is told. `new`: it knows nothing of this chat, so what was said comes along as text. `goes_on`: this
/// turn was begun already.
fn message(run: &Run<'_>, new: bool, goes_on: bool) -> Message {
    let t = lock(&run.talk.inner);
    let mut draft = t
        .chat
        .turns()
        .find(|t| t.id == run.id)
        .map(|t| t.draft.clone())
        .unwrap_or_default();
    let mut text = String::new();
    if new {
        let mut list = context::messages(&without_assets(&t.chat), None, 0, EARLIER).list;
        // The rules are given in another way, and the new message stands below.
        list.remove(0);
        if !goes_on {
            list.pop();
        }
        if !list.is_empty() {
            text = earlier(&list);
        }
    }
    if goes_on {
        GO_ON.clone_into(&mut draft.text);
        draft.files.clear();
        if !new {
            draft.pictures.clear();
        }
    }
    let said = worded(draft, &run.now.text);
    text.push_str(&said.text);
    Message {
        text: graft_mcp::assets::without_paths(text.trim()),
        pictures: said.pictures,
    }
}

/// The chat without what tools said of assets and of results that were looked at, their pictures and what they were asked:
/// the model on this PC may read all of it, and what one program was allowed to see is not another's.
fn without_assets(chat: &Chat) -> Chat {
    let mut chat = chat.clone();
    for entry in &mut chat.entries {
        let Entry::Turn(turn) = entry else { continue };
        let private = |p: &Part| matches!(p, Part::Tool(u) if matches!(u.name.as_str(), "list_assets" | "edit_asset" | "view_result"));
        if !turn.parts.iter().any(private) {
            continue;
        }
        for part in &mut Arc::make_mut(turn).parts {
            if private(part)
                && let Part::Tool(u) = part
            {
                (u.arguments, u.pictures) = (json!({}), Vec::new());
                "(not passed on; call it again if you need it)".clone_into(&mut u.result);
            }
        }
    }
    chat
}

/// The conversation so far, as text.
fn earlier(list: &[Value]) -> String {
    let mut out = String::from("<conversation>\n");
    for m in list {
        let text = m["text"].as_str().unwrap_or_default();
        let who = match m["role"].as_str() {
            Some("user") => "User",
            Some("tool") => "Result",
            _ => "Assistant",
        };
        if !text.is_empty() {
            let _ = writeln!(out, "{who}: {text}");
        }
        for path in m["pictures"].as_array().into_iter().flatten() {
            let _ = writeln!(out, "({who} showed a picture: {path})");
        }
        for call in m["calls"].as_array().into_iter().flatten() {
            let name = call["name"].as_str().unwrap_or_default();
            let _ = writeln!(out, "Assistant used {name}: {}", call["arguments"]);
        }
    }
    out.push_str("</conversation>\nThis was said in this chat before. Go on from there.\n\n");
    out
}

fn failed(message: String, detail: Option<String>) -> Failure {
    Failure {
        help: Help::TryAgain,
        message,
        detail,
    }
}

fn vendor(message: String, help: Help) -> Over {
    Over::Failed(Failure {
        help,
        message,
        detail: None,
    })
}

fn over(agent: Agent, trouble: Trouble) -> Over {
    match trouble {
        Trouble::SignedOut => {
            let message = format!("Nobody is signed in to {} on this PC", agent.program());
            vendor(message, Help::SignIn(agent))
        }
        Trouble::Failed { message, detail } => Over::Failed(failed(message, detail)),
    }
}
