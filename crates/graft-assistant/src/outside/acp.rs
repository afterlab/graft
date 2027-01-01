//! Claude through its official adapter, which speaks the Agent Client Protocol (agentclientprotocol.com) over stdio. Any
//! other agent of the protocol would work the same way; what is Claude's own stands in `_meta`.

use super::{
    Backend, Heard, Kind, Message, Own, OwnState, Session, Start, Steered, Trouble,
    bridge::NAME,
    given,
    process::{self, Program},
    served,
};
use crate::agent::{MORE, TOOLS};
use agent_client_protocol::{
    ByteStreams, Client, Error, UntypedMessage,
    schema::ProtocolVersion,
    v1::{
        Responder,
        schema::{
            CancelNotification, ContentBlock, EnvVariable, ErrorCode, ImageContent,
            InitializeRequest, McpServer, McpServerStdio, Meta, NewSessionRequest,
            PermissionOption, PermissionOptionKind, PromptRequest, RequestPermissionOutcome,
            RequestPermissionRequest, RequestPermissionResponse, SelectedPermissionOutcome,
            SessionNotification, SessionUpdate, SetSessionModeRequest, StopReason, TextContent,
            ToolCallContent, ToolCallLocation, ToolCallStatus, ToolKind,
        },
    },
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{
    process::{ChildStdin, ChildStdout, Command},
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};

const CLAUDE: &str = "Claude Agent";
/// The mode in which Claude asks before it does anything that is not harmless. Its own default here would be "auto",
/// where it decides itself.
const ASKS: &str = "default";
/// The mode in which it only thinks a plan out.
const PLANS: &str = "plan";
/// A larger picture is refused by the API.
const PICTURE_BYTES: u64 = 5 << 20;

/// How a message goes into a running turn. The protocol itself has no way; this extension of Claude's adapter says in
/// `_meta.steering` of its first answer whether it is there (`examples/steering.ts` of the adapter).
const STEER: &str = "_session/steering";
/// A turn that was just asked for takes nothing for a moment: the message is offered again after this.
const AGAIN: Duration = Duration::from_millis(100);
/// How long the end of a turn waits for the answer to a message that was sent into it.
const ANSWERS_WITHIN: Duration = Duration::from_secs(1);

pub(super) struct Acp;

enum Order {
    Say(Message),
    /// Into the turn that goes on, with our id for it.
    Steer(String, Message),
    Stop,
    /// Back to [`ASKS`], whatever made it leave.
    Ask,
}

struct Claude {
    // Dropped in this order: the connection closes the program's stdin, then it may end by itself.
    orders: mpsc::UnboundedSender<Order>,
    heard: mpsc::UnboundedReceiver<Heard>,
    link: JoinHandle<()>,
    program: Program,
}

impl Drop for Claude {
    fn drop(&mut self) {
        self.link.abort();
    }
}

#[async_trait::async_trait]
impl Backend for Acp {
    async fn open(&self, start: Start) -> Result<Box<dyn Session>, Trouble> {
        let Some(adapter) = &start.adapter else {
            return Err(Trouble::failed("Claude's adapter is missing"));
        };
        let mut command = Command::new(adapter);
        command
            .args(&start.args)
            .current_dir(&start.folder)
            .env("CLAUDE_CODE_EXECUTABLE", &start.program);
        let (program, stdin, stdout) = process::start(&mut command)?;
        let (orders, taken) = mpsc::unbounded_channel();
        let (tell, heard) = mpsc::unbounded_channel();
        let (ready, is_ready) = oneshot::channel();
        let link = tokio::spawn(link(
            start,
            stdin,
            stdout,
            orders.clone(),
            taken,
            tell,
            ready,
        ));
        let mut claude = Claude {
            orders,
            heard,
            link,
            program,
        };
        match is_ready.await {
            Ok(Ok(())) => Ok(Box::new(claude)),
            Ok(Err(trouble)) => Err(trouble),
            Err(_) => Err(claude.program.ended(CLAUDE).await),
        }
    }
}

#[async_trait::async_trait]
impl Session for Claude {
    fn say(&mut self, message: Message) {
        let _ = self.orders.send(Order::Say(message));
    }

    async fn hear(&mut self) -> Heard {
        match self.heard.recv().await {
            Some(heard) => heard,
            None => Heard::Failed(self.program.ended(CLAUDE).await),
        }
    }

    fn steer(&mut self, id: &str, message: Message) {
        let _ = self.orders.send(Order::Steer(id.to_owned(), message));
    }

    fn stop(&mut self) {
        let _ = self.orders.send(Order::Stop);
    }
}

/// Runs the connection. When it ends, `tell` is closed; before the session is there `ready` says why.
async fn link(
    start: Start,
    stdin: ChildStdin,
    stdout: ChildStdout,
    orders: mpsc::UnboundedSender<Order>,
    mut taken: mpsc::UnboundedReceiver<Order>,
    tell: mpsc::UnboundedSender<Heard>,
    ready: oneshot::Sender<Result<(), Trouble>>,
) {
    let taken_in = Arc::new(Mutex::new(TakenIn::default()));
    let updates = Updates::new(tell.clone(), orders, taken_in.clone());
    let questions = tell.clone();
    let client = Client
        .v1()
        .name("graft")
        .on_receive_notification(
            async move |n: SessionNotification, _| {
                updates.take(n.update);
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async move |r: RequestPermissionRequest, responder: Responder<_>, _| {
                permission(r, responder, &questions);
                Ok(())
            },
            agent_client_protocol::on_receive_request!(),
        );
    let transport = ByteStreams::new(stdin.compat_write(), stdout.compat());
    let mut ready = Some(ready);
    let talked = client
        .connect_with(transport, async |cx| {
            let hello = InitializeRequest::new(ProtocolVersion::V1);
            let opened = async {
                let able = cx.send_request(hello).block_task().await?;
                let session = cx.send_request(new_session(&start)).block_task().await?;
                let modes = session.modes.as_ref().map(|m| {
                    let offered = m.available_modes.iter().any(|m| &*m.id.0 == ASKS);
                    (&*m.current_mode_id.0 == ASKS, offered)
                });
                let sees = able.agent_capabilities.prompt_capabilities.image;
                let steers = able.meta.as_ref().and_then(|m| m.get("steering"));
                let steers = steers.is_some_and(|s| s["supported"] == true);
                Ok::<_, Error>((session.session_id.clone(), modes, sees, steers))
            };
            let (id, modes, sees, steers) = match opened.await {
                Ok(opened) => opened,
                Err(e) if cx_closed(&e) => return Err(e),
                Err(e) => {
                    let _ = ready.take().map(|r| r.send(Err(trouble(&e))));
                    return Ok(());
                }
            };
            let asks = match modes {
                // An agent without modes: its questions are all there is.
                None | Some((true, _)) => Ok(()),
                Some((false, false)) => Err("it has no such mode".to_owned()),
                Some((false, true)) => {
                    let set = cx.send_request(SetSessionModeRequest::new(id.clone(), ASKS));
                    set.block_task().await.map(drop).map_err(|e| e.message)
                }
            };
            if let Err(why) = asks {
                let message =
                    format!("{CLAUDE} could not be told to ask before it does things: {why}");
                let _ = ready.take().map(|r| r.send(Err(Trouble::failed(message))));
                return Ok(());
            }
            let _ = ready.take().map(|r| r.send(Ok(())));
            let mut turn = 0;
            // The turn that is being answered, by its number.
            let busy = Arc::new(AtomicU64::new(0));
            // Held while a message into the turn is on its way: the end of the turn is told after what became of it.
            let on_way = Arc::new(tokio::sync::Mutex::new(()));
            let (steer, mut steered) = mpsc::unbounded_channel::<(String, UntypedMessage, u64)>();
            {
                let (cx, tell, busy) = (cx.clone(), tell.clone(), busy.clone());
                let (on_way, taken_in) = (on_way.clone(), taken_in.clone());
                // One after the other, so that they are read in order.
                tokio::spawn(async move {
                    while let Some((said, asked, turn)) = steered.recv().await {
                        let _on_way = on_way.lock().await;
                        let goes_on = || busy.load(Ordering::SeqCst) == turn;
                        let became = loop {
                            if !goes_on() {
                                break Steered::Late;
                            }
                            match cx.send_request(asked.clone()).block_task().await {
                                Ok(r) if r["outcome"] == "injected" => break Steered::Taken,
                                // Asked before the turn had begun, or as it ended.
                                Ok(_) => tokio::time::sleep(AGAIN).await,
                                // The program is gone: its end says more.
                                Err(e) if cx_closed(&e) => return,
                                Err(e) => {
                                    tracing::debug!("{CLAUDE} took no message: {}", e.message);
                                    break Steered::Refused;
                                }
                            }
                        };
                        if became == Steered::Taken {
                            super::lock(&taken_in).given.push((said.clone(), false));
                        }
                        let _ = tell.send(Heard::Steered(said, became));
                    }
                });
            }
            loop {
                let order = tokio::select! {
                    order = taken.recv() => order,
                    () = cx.incoming_closed() => None,
                };
                match order {
                    None => return Ok(()),
                    Some(Order::Say(message)) => {
                        let prompt = PromptRequest::new(id.clone(), blocks(message, sees).await);
                        *super::lock(&taken_in) = TakenIn::default();
                        turn += 1;
                        busy.store(turn, Ordering::SeqCst);
                        let (sent, tell) = (cx.send_request(prompt), tell.clone());
                        let (busy, on_way) = (busy.clone(), on_way.clone());
                        tokio::spawn(async move {
                            let done = sent.block_task().await;
                            busy.store(0, Ordering::SeqCst);
                            let _ = tokio::time::timeout(ANSWERS_WITHIN, on_way.lock()).await;
                            let heard = match done {
                                Ok(done) => over(done.stop_reason),
                                // The program is gone: its end says more.
                                Err(e) if cx_closed(&e) => return,
                                Err(e) => Heard::Failed(trouble(&e)),
                            };
                            let _ = tell.send(heard);
                        });
                    }
                    Some(Order::Steer(said, _)) if !steers => {
                        let _ = tell.send(Heard::Steered(said, Steered::Refused));
                    }
                    Some(Order::Steer(said, message)) => {
                        let asked = UntypedMessage::new(
                            STEER,
                            json!({"sessionId": id, "prompt": blocks(message, sees).await,
                                // Else a message that comes too late would begin a turn nobody waits for.
                                "_meta": {"steering": {"idleBehavior": "promptRequired"}}}),
                        )?;
                        let _ = steer.send((said, asked, turn));
                    }
                    Some(Order::Stop) => {
                        cx.send_notification(CancelNotification::new(id.clone()))?;
                    }
                    Some(Order::Ask) => {
                        let set = cx.send_request(SetSessionModeRequest::new(id.clone(), ASKS));
                        tokio::spawn(async move { drop(set.block_task().await) });
                    }
                }
            }
        })
        .await;
    if let Err(e) = talked {
        tracing::debug!("the connection to {CLAUDE} ended: {}", e.code);
    }
}

/// The error the SDK gives to requests nobody can answer any more.
fn cx_closed(e: &Error) -> bool {
    agent_client_protocol::is_connection_terminated(e)
        || agent_client_protocol::is_incoming_transport_closed(e)
}

fn new_session(start: &Start) -> NewSessionRequest {
    let way = &start.tools;
    let env = way.env.iter();
    let tools = McpServerStdio::new(NAME, way.command.clone())
        .args(way.args.clone())
        .env(env.map(|(k, v)| EnvVariable::new(k, v)).collect::<Vec<_>>());
    // For this session only; no settings file is touched. Graft's tools are the only ones from outside, so that every
    // change of a workflow goes through the chat, and "skip all questions" is not on offer.
    let meta = json!({
        "systemPrompt": {"append": start.rules.trim()},
        "claudeCode": {"options": {
            "strictMcpConfig": true,
            "allowDangerouslySkipPermissions": false,
        }},
    });
    let meta: Meta = meta.as_object().cloned().unwrap_or_default();
    NewSessionRequest::new(start.folder.clone())
        .mcp_servers(vec![McpServer::Stdio(tools)])
        .meta(meta)
}

fn over(reason: StopReason) -> Heard {
    match reason {
        StopReason::EndTurn => Heard::Done(true),
        StopReason::Cancelled => Heard::Stopped,
        StopReason::Refusal => Heard::Failed(Trouble::failed(format!(
            "{CLAUDE} did not want to answer this"
        ))),
        _ => Heard::Done(false),
    }
}

/// The vendor's sentence word for word, without the protocol's words before it.
fn trouble(e: &Error) -> Trouble {
    if e.code == ErrorCode::AuthRequired {
        return Trouble::SignedOut;
    }
    let message = e
        .message
        .strip_prefix("Internal error: ")
        .unwrap_or(&e.message);
    let detail = e.data.as_ref().map(|d| match d {
        Value::String(text) => text.clone(),
        other => other["details"]
            .as_str()
            .map_or_else(|| other.to_string(), str::to_owned),
    });
    Trouble::Failed {
        message: message.to_owned(),
        detail,
    }
}

async fn blocks(message: Message, sees: bool) -> Vec<ContentBlock> {
    let mut out = vec![ContentBlock::Text(TextContent::new(message.text))];
    for path in message.pictures {
        let of = path.clone();
        let read = tokio::task::spawn_blocking(move || picture(&of)).await;
        match read {
            Ok(Some((data, mime))) if sees => {
                out.push(ContentBlock::Image(ImageContent::new(data, mime)));
            }
            _ => {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                let note = format!("(The picture {name} could not be attached.)");
                out.push(ContentBlock::Text(TextContent::new(note)));
            }
        }
    }
    out
}

fn picture(path: &Path) -> Option<(String, &'static str)> {
    let ending = path.extension()?.to_str()?.to_ascii_lowercase();
    let mime = match ending.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        // The API takes the four above: these go as PNG.
        _ if super::odd_picture(path) => "",
        _ => return None,
    };
    if !mime.is_empty() && std::fs::metadata(path).ok()?.len() <= PICTURE_BYTES {
        return Some((STANDARD.encode(std::fs::read(path).ok()?), mime));
    }
    let small = graft_mcp::outputs::thumbnail(path, super::PICTURE_SIDE).ok()?;
    Some((STANDARD.encode(small), "image/png"))
}

/// Messages that were given to Claude on its way. Nobody says when it reads one, but the adapter says where it can: with
/// the results of its tools, or as the next thing after an answer. So what comes after that point knows it.
#[derive(Default)]
struct TakenIn {
    /// By our id, and whether such a point has come since.
    given: Vec<(String, bool)>,
    /// The message Claude writes at the moment, thoughts too.
    writes: Option<String>,
    /// The message the last text belonged to.
    text: Option<String>,
}

impl TakenIn {
    fn tool_ended(&mut self) {
        self.writes = None;
        self.point();
    }

    fn point(&mut self) {
        for (_, passed) in &mut self.given {
            *passed = true;
        }
    }

    /// Claude writes or calls something: the ids of what it has read before that.
    fn says(&mut self, message: Option<&String>) -> Vec<String> {
        if let Some(message) = message
            && self.writes.as_ref() != Some(message)
        {
            if self.writes.is_some() {
                self.point();
            }
            self.writes = Some(message.clone());
        }
        let (read, left): (Vec<_>, _) = std::mem::take(&mut self.given)
            .into_iter()
            .partition(|(_, passed)| *passed);
        self.given = left;
        read.into_iter().map(|(id, _)| id).collect()
    }
}

/// What the session tells, as the chat needs it.
struct Updates {
    tell: mpsc::UnboundedSender<Heard>,
    orders: mpsc::UnboundedSender<Order>,
    /// Calls of Graft's tools: the bridge shows them.
    ours: Mutex<HashSet<String>>,
    /// The other calls, by id: an update names neither the kind nor the tool again.
    calls: Mutex<HashMap<String, Called>>,
    /// The message the last text belonged to.
    taken_in: Arc<Mutex<TakenIn>>,
}

impl Updates {
    fn new(
        tell: mpsc::UnboundedSender<Heard>,
        orders: mpsc::UnboundedSender<Order>,
        taken_in: Arc<Mutex<TakenIn>>,
    ) -> Self {
        Self {
            taken_in,
            tell,
            orders,
            ours: Mutex::default(),
            calls: Mutex::default(),
        }
    }

    /// A message the user said on the way is told as read before what comes after it.
    fn read_by(&self, update: &SessionUpdate) {
        let mut taken_in = super::lock(&self.taken_in);
        let writes = match update {
            SessionUpdate::AgentMessageChunk(c) | SessionUpdate::AgentThoughtChunk(c) => {
                c.message_id.as_ref().map(|id| id.0.to_string())
            }
            SessionUpdate::ToolCall(_) => None,
            SessionUpdate::ToolCallUpdate(u) => {
                let over = [ToolCallStatus::Completed, ToolCallStatus::Failed];
                if u.fields.status.is_some_and(|s| over.contains(&s)) {
                    taken_in.tool_ended();
                }
                return;
            }
            _ => return,
        };
        for id in taken_in.says(writes.as_ref()) {
            taken_in.text = None;
            let _ = self.tell.send(Heard::Steered(id, Steered::Read));
        }
    }

    fn take(&self, update: SessionUpdate) {
        self.read_by(&update);
        let heard = match update {
            SessionUpdate::AgentMessageChunk(c) => {
                let id = c.message_id.map(|id| id.0.to_string());
                self.text(false, c.content, id)
            }
            SessionUpdate::AgentThoughtChunk(c) => self.text(true, c.content, None),
            SessionUpdate::ToolCall(call) => {
                super::lock(&self.taken_in).text = None;
                let id = call.tool_call_id.0.to_string();
                if let Some(name) = ours(call.meta.as_ref()) {
                    super::lock(&self.ours).insert(id);
                    Some(Heard::Calls(name))
                } else {
                    let called = Called {
                        kind: Some(call.kind),
                        mcp: mcp(call.meta.as_ref(), Some(&call.title)),
                    };
                    let heard = own(
                        id.clone(),
                        &called,
                        Some(call.title),
                        call.raw_input.as_ref(),
                        Some(call.status),
                        Some(&call.content),
                        Some(&call.locations),
                    );
                    super::lock(&self.calls).insert(id, called);
                    Some(Heard::Own(heard))
                }
            }
            SessionUpdate::ToolCallUpdate(u) => {
                let (id, f) = (u.tool_call_id.0.to_string(), u.fields);
                (!super::lock(&self.ours).contains(&id)).then(|| {
                    let mut calls = super::lock(&self.calls);
                    let called = calls.entry(id.clone()).or_default();
                    called.kind = f.kind.or(called.kind);
                    if let Some(name) = mcp(u.meta.as_ref(), f.title.as_deref()) {
                        called.mcp = Some(name);
                    }
                    Heard::Own(own(
                        id,
                        called,
                        f.title,
                        f.raw_input.as_ref(),
                        f.status,
                        f.content.as_deref(),
                        f.locations.as_deref(),
                    ))
                })
            }
            SessionUpdate::CurrentModeUpdate(mode) => {
                // A plan that was agreed to may end in a mode that asks less.
                if ![ASKS, PLANS].contains(&&*mode.current_mode_id.0) {
                    let _ = self.orders.send(Order::Ask);
                }
                None
            }
            _ => None,
        };
        if let Some(heard) = heard {
            let _ = self.tell.send(heard);
        }
    }

    fn text(&self, thinking: bool, content: ContentBlock, id: Option<String>) -> Option<Heard> {
        let ContentBlock::Text(content) = content else {
            return None;
        };
        let mut text = content.text;
        if !thinking {
            // Two messages in a row are two paragraphs.
            let before = std::mem::replace(&mut super::lock(&self.taken_in).text, id.clone());
            if before.is_some() && before != id {
                text.insert_str(0, "\n\n");
            }
        }
        Some(Heard::Text { thinking, text })
    }
}

/// The name of one of Graft's tools, when Claude's adapter says that this call is one.
fn ours(meta: Option<&Meta>) -> Option<String> {
    let name = meta?.get("claudeCode")?.get("toolName")?.as_str()?;
    let name = name
        .strip_prefix("mcp__")?
        .strip_prefix(NAME)?
        .strip_prefix("__")?;
    // Those behind `more_tools` too: an older conversation calls them by their names.
    (TOOLS.contains(&name) || MORE.contains(&name)).then(|| name.to_owned())
}

/// What a call of the program's own tools is.
#[derive(Default)]
struct Called {
    kind: Option<ToolKind>,
    /// "server · tool", of a tool of an MCP server.
    mcp: Option<String>,
}

/// The tool of an MCP server a call is, by the name Claude gives it: `mcp__server__tool`.
fn mcp(meta: Option<&Meta>, title: Option<&str>) -> Option<String> {
    let named = || meta?.get("claudeCode")?.get("toolName")?.as_str();
    let split = |name: &str| {
        let (server, tool) = name.strip_prefix("mcp__")?.split_once("__")?;
        Some(served(server, tool))
    };
    named().and_then(split).or_else(|| split(title?))
}

#[allow(clippy::too_many_arguments)]
fn own(
    id: String,
    called: &Called,
    title: Option<String>,
    input: Option<&Value>,
    status: Option<ToolCallStatus>,
    content: Option<&[ToolCallContent]>,
    places: Option<&[ToolCallLocation]>,
) -> Own {
    let value = |name: &str| Some(input?.get(name)?.as_str()?.to_owned());
    let place = || Some(places?.first()?.path.to_string_lossy().into_owned());
    let whole = ["command", "file_path", "path", "url", "query", "pattern"];
    let result = content.map(|all| {
        let text = all.iter().filter_map(|c| match c {
            ToolCallContent::Content(c) => match &c.content {
                ContentBlock::Text(t) => Some(t.text.clone()),
                _ => None,
            },
            ToolCallContent::Diff(d) => Some(d.path.to_string_lossy().into_owned()),
            _ => None,
        });
        text.collect::<Vec<_>>().join("\n")
    });
    let other = match called.kind {
        Some(kind) => matches!(
            kind,
            ToolKind::Think | ToolKind::SwitchMode | ToolKind::Other
        ),
        None => called.mcp.is_some(),
    };
    Own {
        id,
        kind: called.kind.map(|k| match k {
            ToolKind::Execute => Kind::Command,
            ToolKind::Read => Kind::Read,
            ToolKind::Edit | ToolKind::Delete | ToolKind::Move => Kind::Change,
            ToolKind::Fetch => Kind::Web,
            ToolKind::Search => Kind::Search,
            _ => Kind::Other,
        }),
        // What it works on says more than "Terminal"; a tool of no kind has its own name, and its arguments whole.
        title: match (other, &called.mcp) {
            (true, Some(name)) => Some(name.clone()),
            (true, None) => title,
            (false, _) => whole.into_iter().find_map(value).or_else(place).or(title),
        },
        arguments: input.filter(|_| other).and_then(given),
        result: result.filter(|r| !r.is_empty()),
        state: status.map(|s| match s {
            ToolCallStatus::Completed => OwnState::Done,
            ToolCallStatus::Failed => OwnState::Failed,
            _ => OwnState::Running,
        }),
    }
}

/// Claude asks. Its question about one of Graft's own tools is answered by Graft, whose own questions come where they
/// are due; every other one goes to the user.
fn permission(
    r: RequestPermissionRequest,
    responder: Responder<RequestPermissionResponse>,
    tell: &mpsc::UnboundedSender<Heard>,
) {
    let options = r.options;
    if ours(r.tool_call.meta.as_ref()).is_some() {
        let _ = responder.respond(reply(&options, true));
        return;
    }
    let f = r.tool_call.fields;
    let called = Called {
        kind: f.kind,
        mcp: mcp(r.tool_call.meta.as_ref(), f.title.as_deref()),
    };
    let mut what = own(
        r.tool_call.tool_call_id.0.to_string(),
        &called,
        f.title,
        f.raw_input.as_ref(),
        None,
        f.content.as_deref(),
        f.locations.as_deref(),
    );
    what.result = None;
    let answer = Answer(Some((options, responder)));
    let _ = tell.send(Heard::Asks {
        what,
        why: None,
        answer: Box::new(move |yes| answer.give(yes)),
    });
}

/// A question that is dropped, with the turn it came in, is answered with no.
struct Answer(Option<(Vec<PermissionOption>, Responder<RequestPermissionResponse>)>);

impl Answer {
    fn give(mut self, yes: bool) {
        self.say(yes);
    }

    fn say(&mut self, yes: bool) {
        if let Some((options, responder)) = self.0.take() {
            let _ = responder.respond(reply(&options, yes));
        }
    }
}

impl Drop for Answer {
    fn drop(&mut self) {
        self.say(false);
    }
}

/// Yes is always "once": "always" would be written into Claude's settings.
fn reply(options: &[PermissionOption], yes: bool) -> RequestPermissionResponse {
    let wanted = match yes {
        true => PermissionOptionKind::AllowOnce,
        false => PermissionOptionKind::RejectOnce,
    };
    let option = options.iter().find(|o| o.kind == wanted);
    RequestPermissionResponse::new(match option {
        Some(o) => {
            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(o.option_id.clone()))
        }
        None => RequestPermissionOutcome::Cancelled,
    })
}
