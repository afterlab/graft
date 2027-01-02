//! Codex through `codex app-server`, the interface OpenAI documents for programs like Graft
//! (learn.chatgpt.com/docs/app-server): JSON-RPC, one message a line. Its official ACP adapter exists for Node only.
//!
//! Of the account only whether somebody is signed in is asked; no login method is ever called.

use super::{
    Backend, Heard, Kind, Message, Own, OwnState, Session, Start, Steered, Trouble,
    bridge::NAME,
    given,
    process::{self, Program},
    served,
};
use serde_json::{Value, json};
use std::{collections::HashMap, path::PathBuf};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines},
    process::{ChildStdin, ChildStdout, Command},
    sync::mpsc,
    task::JoinHandle,
};

const CODEX: &str = "Codex";
/// Runs and downloads of Graft take as long as they take; Stop ends them.
const TOOL_SECONDS: u64 = 7 * 24 * 3_600;

pub(super) struct Codex;

enum Order {
    Say(Message),
    /// Into the turn that goes on, with our id for it.
    Steer(String, Message),
    Stop,
    /// The user's answer to the question with this id.
    Answer(Value, Value),
}

struct Running {
    orders: mpsc::UnboundedSender<Order>,
    heard: mpsc::UnboundedReceiver<Heard>,
    link: JoinHandle<()>,
    program: Program,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.link.abort();
    }
}

#[async_trait::async_trait]
impl Backend for Codex {
    async fn open(&self, start: Start) -> Result<Box<dyn Session>, Trouble> {
        let mut command = Command::new(&start.program);
        command
            .args(&start.args)
            .arg("app-server")
            .current_dir(&start.folder);
        let (mut program, stdin, stdout) = process::start(&mut command)?;
        let mut wire = Wire {
            to: stdin,
            from: BufReader::new(stdout).lines(),
            next: 0,
        };
        let thread = match wire.open(&start).await {
            Ok(thread) => thread,
            Err(Closed::Trouble(trouble)) => return Err(trouble),
            Err(Closed::Gone) => return Err(program.ended(CODEX).await),
        };
        let (orders, taken) = mpsc::unbounded_channel();
        let (tell, heard) = mpsc::unbounded_channel();
        let link = Link {
            wire,
            thread,
            folder: start.folder.clone(),
            tell,
            orders: orders.clone(),
            turn: None,
            starting: None,
            stop: false,
            titles: HashMap::new(),
            served: Vec::new(),
            said: None,
            early: Vec::new(),
            steering: HashMap::new(),
            taken: Vec::new(),
        };
        Ok(Box::new(Running {
            orders,
            heard,
            link: tokio::spawn(link.run(taken)),
            program,
        }))
    }
}

#[async_trait::async_trait]
impl Session for Running {
    fn say(&mut self, message: Message) {
        let _ = self.orders.send(Order::Say(message));
    }

    async fn hear(&mut self) -> Heard {
        match self.heard.recv().await {
            Some(heard) => heard,
            None => Heard::Failed(self.program.ended(CODEX).await),
        }
    }

    fn steer(&mut self, id: &str, message: Message) {
        let _ = self.orders.send(Order::Steer(id.to_owned(), message));
    }

    fn stop(&mut self) {
        let _ = self.orders.send(Order::Stop);
    }
}

/// Why the beginning did not work.
enum Closed {
    Trouble(Trouble),
    /// Its output ended.
    Gone,
}

struct Wire {
    to: ChildStdin,
    from: Lines<BufReader<ChildStdout>>,
    next: u64,
}

impl Wire {
    /// `false`: the program is gone.
    async fn send(&mut self, message: Value) -> bool {
        let line = format!("{message}\n");
        self.to.write_all(line.as_bytes()).await.is_ok() && self.to.flush().await.is_ok()
    }

    async fn ask(&mut self, method: &str, params: Value) -> Option<u64> {
        let id = self.next;
        self.next += 1;
        let asked = json!({"id": id, "method": method, "params": params});
        self.send(asked).await.then_some(id)
    }

    /// The next message. May be dropped and called again.
    async fn read(&mut self) -> Option<Value> {
        loop {
            let line = self.from.next_line().await.ok()??;
            match serde_json::from_str(&line) {
                Ok(message) => return Some(message),
                Err(_) => tracing::debug!("{CODEX} wrote a line that is no message"),
            }
        }
    }

    /// Asks and waits for the answer: only before a conversation is there.
    async fn call(&mut self, method: &str, params: Value) -> Result<Value, Closed> {
        let id = self.ask(method, params).await.ok_or(Closed::Gone)?;
        loop {
            let mut message = self.read().await.ok_or(Closed::Gone)?;
            if message["id"] != id || !message["method"].is_null() {
                continue;
            }
            if !message["error"].is_null() {
                return Err(Closed::Trouble(trouble(&message["error"])));
            }
            return Ok(message["result"].take());
        }
    }

    async fn open(&mut self, start: &Start) -> Result<String, Closed> {
        let client =
            json!({"name": "graft", "title": "Graft", "version": env!("CARGO_PKG_VERSION")});
        self.call("initialize", json!({"clientInfo": client}))
            .await?;
        if !self.send(json!({"method": "initialized"})).await {
            return Err(Closed::Gone);
        }
        // Says who is signed in as well; only whether somebody is matters here, and the rest is dropped at once.
        let account = self
            .call("account/read", json!({"refreshToken": false}))
            .await?;
        if account["account"].is_null() && account["requiresOpenaiAuth"] == true {
            return Err(Closed::Trouble(Trouble::SignedOut));
        }
        drop(account);
        let started = self.call("thread/start", thread(start)).await?;
        // The rules of a company may change what was asked for. Without its sandbox Codex would not ask before it
        // changes a file.
        if started["sandbox"]["type"] != "readOnly" {
            let message = "Codex could not be told to ask before it changes files on this PC";
            return Err(Closed::Trouble(Trouble::failed(message)));
        }
        let id = started["thread"]["id"].as_str().unwrap_or_default();
        Ok(id.to_owned())
    }
}

/// The conversation: Codex's own "Read-only" preset, with the user as the one who answers. All of it is for this thread;
/// no settings file is touched.
fn thread(start: &Start) -> Value {
    let way = &start.tools;
    let env: serde_json::Map<String, Value> =
        way.env.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    json!({
        "cwd": start.folder,
        "approvalPolicy": "on-request",
        "approvalsReviewer": "user",
        "sandbox": "read-only",
        "ephemeral": true,
        "serviceName": "graft",
        "developerInstructions": start.rules.trim(),
        "config": {
            // Codex never asks before a search of the web, so there is none.
            "web_search": "disabled",
            // Nor before it runs a command that changes nothing, such as reading any file of the user, or opens a
            // picture. Its connectors to other services have no business in a chat about a workflow.
            "features": {"shell_tool": false, "view_image": false, "apps": false},
            "mcp_servers": {NAME: {
                "command": way.command,
                "args": way.args,
                "env": env,
                // Also where the user's own settings know Graft by this name: here its tools are those of the chat.
                "enabled": true,
                "required": true,
                // Graft asks its own questions where they are due.
                "default_tools_approval_mode": "approve",
                "tool_timeout_sec": TOOL_SECONDS,
            }},
        },
    })
}

/// The vendor's sentence word for word.
fn trouble(error: &Value) -> Trouble {
    if error["codexErrorInfo"] == "unauthorized" {
        return Trouble::SignedOut;
    }
    let text = |name: &str| error[name].as_str().map(str::to_owned);
    Trouble::Failed {
        message: text("message").unwrap_or_else(|| format!("{CODEX} could not answer")),
        detail: text("additionalDetails"),
    }
}

/// A picture as Codex opens it: itself, or its PNG in this file.
fn readable(path: PathBuf, png: PathBuf) -> PathBuf {
    if !super::odd_picture(&path) {
        return path;
    }
    let made = graft_mcp::outputs::thumbnail(&path, super::PICTURE_SIDE)
        .and_then(|bytes| std::fs::write(&png, bytes).map_err(|e| e.to_string()));
    match made {
        Ok(()) => png,
        Err(e) => {
            tracing::warn!("{}: {e}", path.display());
            path
        }
    }
}

struct Link {
    wire: Wire,
    thread: String,
    /// Where it works, and where a picture is put that has to become a PNG first.
    folder: PathBuf,
    tell: mpsc::UnboundedSender<Heard>,
    orders: mpsc::UnboundedSender<Order>,
    /// The turn that goes on.
    turn: Option<String>,
    /// The request that starts one.
    starting: Option<u64>,
    /// Stop came before the turn had an id.
    stop: bool,
    /// What its own tools work on, by item: a question names the item only.
    titles: HashMap<String, String>,
    /// Calls of other MCP servers that run, oldest first. A question about one names its server only.
    served: Vec<Served>,
    /// The message the last text belonged to.
    said: Option<String>,
    /// Said before the turn had an id.
    early: Vec<(String, Message)>,
    /// Requests that say something into the turn, with our id of the message and its text.
    steering: HashMap<u64, (String, String)>,
    /// What Codex took of it and has not read yet.
    taken: Vec<(String, String)>,
}

impl Link {
    /// Until the program or the session is gone.
    async fn run(mut self, mut taken: mpsc::UnboundedReceiver<Order>) {
        loop {
            let goes_on = tokio::select! {
                order = taken.recv() => match order {
                    Some(order) => self.order(order).await,
                    None => false,
                },
                message = self.wire.read() => match message {
                    Some(message) => self.message(message).await,
                    None => false,
                },
            };
            if !goes_on {
                return;
            }
        }
    }

    async fn order(&mut self, order: Order) -> bool {
        match order {
            Order::Say(message) => {
                let input = self.input(message, "picture").await;
                (self.stop, self.said) = (false, None);
                let params = json!({"threadId": self.thread, "input": input});
                self.starting = self.wire.ask("turn/start", params).await;
                self.starting.is_some()
            }
            Order::Steer(id, message) => match (&self.turn, self.starting) {
                (Some(_), _) => self.steer(id, message).await,
                (None, Some(_)) => {
                    self.early.push((id, message));
                    true
                }
                (None, None) => {
                    self.hear(Heard::Steered(id, Steered::Late));
                    true
                }
            },
            Order::Stop => {
                self.stop = true;
                self.interrupt().await
            }
            Order::Answer(id, result) => self.wire.send(json!({"id": id, "result": result})).await,
        }
    }

    /// A message as Codex takes it. `named`: a picture that has to become a PNG is written under this name.
    async fn input(&self, message: Message, named: &str) -> Vec<Value> {
        let mut input = vec![json!({"type": "text", "text": message.text, "text_elements": []})];
        for (n, path) in message.pictures.into_iter().enumerate() {
            let png = self.folder.join(format!("{named}-{n}.png"));
            let path = tokio::task::spawn_blocking(move || readable(path, png))
                .await
                .unwrap_or_default();
            input.push(json!({"type": "localImage", "path": path}));
        }
        input
    }

    /// `turn/steer`: Codex reads it with the results of the tools that run, and the turn goes on.
    async fn steer(&mut self, id: String, message: Message) -> bool {
        let text = message.text.clone();
        // The pictures of the turn's first message may not be read yet.
        let input = self.input(message, &format!("picture-{id}")).await;
        let params = json!({"threadId": self.thread, "expectedTurnId": self.turn, "input": input,
            "clientUserMessageId": id});
        let asked = self.wire.ask("turn/steer", params).await;
        asked.is_some_and(|n| self.steering.insert(n, (id, text)).is_none())
    }

    /// The turn has its id: what was waiting for it goes out.
    async fn begun(&mut self) -> bool {
        for (id, message) in std::mem::take(&mut self.early) {
            if !self.steer(id, message).await {
                return false;
            }
        }
        self.interrupt().await
    }

    async fn interrupt(&mut self) -> bool {
        let Some(turn) = self.turn.clone().filter(|_| self.stop) else {
            return true;
        };
        let params = json!({"threadId": self.thread, "turnId": turn});
        self.wire.ask("turn/interrupt", params).await.is_some()
    }

    fn hear(&self, heard: Heard) {
        let _ = self.tell.send(heard);
    }

    async fn message(&mut self, message: Value) -> bool {
        let Some(method) = message["method"].as_str() else {
            return self.answered(&message).await;
        };
        let params = &message["params"];
        if !message["id"].is_null() {
            return self.asked(method, &message["id"], params).await;
        }
        // Its helpers have threads of their own; what they find out comes back in this one.
        if params["threadId"]
            .as_str()
            .is_some_and(|t| t != self.thread)
        {
            return true;
        }
        let delta = || params["delta"].as_str().unwrap_or_default().to_owned();
        match method {
            "turn/started" => {
                self.turn = params["turn"]["id"].as_str().map(str::to_owned);
                return self.begun().await;
            }
            "item/agentMessage/delta" => {
                let mut text = delta();
                let item = params["itemId"].as_str().map(str::to_owned);
                // Two messages in a row are two paragraphs.
                if self.said.is_some() && self.said != item {
                    text.insert_str(0, "\n\n");
                }
                self.said = item;
                self.hear(Heard::Text {
                    thinking: false,
                    text,
                });
            }
            "item/reasoning/summaryTextDelta" => self.hear(Heard::Text {
                thinking: true,
                text: delta(),
            }),
            "item/reasoning/summaryPartAdded" if params["summaryIndex"] != 0 => {
                self.hear(Heard::Text {
                    thinking: true,
                    text: "\n\n".into(),
                });
            }
            "item/started" => self.item(&params["item"], false),
            "item/completed" => self.item(&params["item"], true),
            "turn/completed" => {
                (self.turn, self.starting) = (None, None);
                self.taken.clear();
                for (id, _) in std::mem::take(&mut self.early) {
                    self.hear(Heard::Steered(id, Steered::Late));
                }
                let turn = &params["turn"];
                self.hear(match turn["status"].as_str() {
                    Some("completed") => Heard::Done(true),
                    Some("interrupted") => Heard::Stopped,
                    _ => Heard::Failed(trouble(&turn["error"])),
                });
            }
            _ => {}
        }
        true
    }

    /// The answer to a request of ours. Only those that start a turn or say something into it matter.
    async fn answered(&mut self, message: &Value) -> bool {
        let steering = message["id"].as_u64();
        if let Some((id, text)) = steering.and_then(|n| self.steering.remove(&n)) {
            let error = &message["error"];
            let why = error["message"].as_str().unwrap_or_default();
            let became = match error.is_null() {
                true => Steered::Taken,
                // Its turn has ended meanwhile, or another one began.
                false if why.contains("no active turn") || why.contains("expected active turn") => {
                    Steered::Late
                }
                // An older Codex, or a turn that takes nothing.
                false => Steered::Refused,
            };
            if became == Steered::Taken {
                self.taken.push((id.clone(), text));
            }
            self.hear(Heard::Steered(id, became));
            return true;
        }
        if self.starting.is_none() || message["id"].as_u64() != self.starting {
            return true;
        }
        self.starting = None;
        if !message["error"].is_null() {
            self.hear(Heard::Failed(trouble(&message["error"])));
            return true;
        }
        if self.turn.is_none() {
            let id = &message["result"]["turn"]["id"];
            self.turn = id.as_str().map(str::to_owned);
            return self.begun().await;
        }
        true
    }

    fn item(&mut self, item: &Value, over: bool) {
        let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
        let id = text(&item["id"]);
        let mut arguments = None;
        let mut result = item["aggregatedOutput"].as_str().map(str::to_owned);
        let mut failed = false;
        let (kind, title) = match item["type"].as_str() {
            Some("userMessage") => return self.read(item),
            Some("commandExecution") => (Kind::Command, text(&item["command"])),
            Some("fileChange") => {
                let changes = item["changes"].as_array().into_iter().flatten();
                let paths: Vec<String> = changes.map(|c| text(&c["path"])).collect();
                (Kind::Change, paths.join("\n"))
            }
            Some("webSearch") => (Kind::Web, text(&item["query"])),
            Some("mcpToolCall") if item["server"] == NAME => {
                self.said = None;
                if !over {
                    self.hear(Heard::Calls(text(&item["tool"])));
                }
                return;
            }
            Some("mcpToolCall") => {
                let server = text(&item["server"]);
                let name = served(&server, &text(&item["tool"]));
                arguments = given(&item["arguments"]);
                (result, failed) = outcome(item);
                self.served.retain(|s| s.item != id);
                if !over {
                    self.served.push(Served {
                        server,
                        item: id.clone(),
                        title: name.clone(),
                        arguments: arguments.clone(),
                        asked: false,
                    });
                }
                (Kind::Other, name)
            }
            _ => return,
        };
        self.said = None;
        self.titles.insert(id.clone(), title.clone());
        let state = match (over, item["status"].as_str()) {
            (false, _) => OwnState::Running,
            (true, Some("failed" | "declined")) => OwnState::Failed,
            (true, _) if failed => OwnState::Failed,
            (true, _) => OwnState::Done,
        };
        self.hear(Heard::Own(Own {
            id,
            kind: Some(kind),
            title: Some(title),
            arguments,
            result,
            state: Some(state),
        }));
    }

    /// Codex shows a message of the user where it reads it: one of ours that was said on the way is read now.
    fn read(&mut self, item: &Value) {
        let text = item["content"][0]["text"].as_str().unwrap_or_default();
        let is = |(id, said): &(String, String)| match item["clientId"].as_str() {
            Some(client) => client == id,
            // An older one does not give our id back.
            None => said == text,
        };
        if let Some(at) = self.taken.iter().position(is) {
            self.said = None;
            let (id, _) = self.taken.remove(at);
            self.hear(Heard::Steered(id, Steered::Read));
        }
    }

    /// Codex asks. `accept` is once; "for the session" is never said.
    async fn asked(&mut self, method: &str, id: &Value, params: &Value) -> bool {
        let text = |name: &str| params[name].as_str().map(str::to_owned);
        let mut item = text("itemId").unwrap_or_default();
        let mut arguments = None;
        let because = text("reason").filter(|r| !r.is_empty());
        let (yes, no) = (
            json!({"decision": "accept"}),
            json!({"decision": "decline"}),
        );
        let (kind, title, yes, no) = match method {
            "item/commandExecution/requestApproval" => {
                let host = params["networkApprovalContext"]["host"].as_str();
                let (kind, title) = match host {
                    Some(host) => (Kind::Web, host.to_owned()),
                    None => {
                        let known = self.titles.get(&item).cloned();
                        (Kind::Command, text("command").or(known).unwrap_or_default())
                    }
                };
                (kind, title, yes, no)
            }
            "item/fileChange/requestApproval" => {
                let known = self.titles.get(&item).cloned();
                let title = known.or_else(|| text("grantRoot")).unwrap_or_default();
                (Kind::Change, title, yes, no)
            }
            "item/permissions/requestApproval" => {
                let wanted = &params["permissions"];
                let yes = json!({"permissions": wanted, "scope": "turn"});
                let no = json!({"permissions": {}, "scope": "turn"});
                (Kind::Other, wanted.to_string(), yes, no)
            }
            "mcpServer/elicitation/request" => {
                let of_tool = params["_meta"]["codex_approval_kind"] == "mcp_tool_call";
                let reply =
                    |action: &str| json!({"action": action, "content": null, "_meta": null});
                if of_tool && params["serverName"] == NAME {
                    return self.reply(id, reply("accept")).await;
                }
                if !of_tool {
                    return self.reply(id, reply("cancel")).await;
                }
                let server = params["serverName"].as_str().unwrap_or_default();
                let call = self
                    .served
                    .iter_mut()
                    .find(|s| !s.asked && s.server == server);
                let title = match call {
                    Some(call) => {
                        call.asked = true;
                        item.clone_from(&call.item);
                        arguments.clone_from(&call.arguments);
                        call.title.clone()
                    }
                    None => text("message").unwrap_or_default(),
                };
                (Kind::Other, title, reply("accept"), reply("decline"))
            }
            "item/tool/requestUserInput" => return self.reply(id, json!({"answers": {}})).await,
            // Tokens above all: Graft has none to give.
            _ => {
                let error = json!({"code": -32601, "message": "Graft does not offer this"});
                return self.wire.send(json!({"id": id, "error": error})).await;
            }
        };
        let answer = Answer {
            orders: self.orders.clone(),
            id: id.clone(),
            no: Some(no),
        };
        self.hear(Heard::Asks {
            what: Own {
                id: item,
                kind: Some(kind),
                title: Some(title),
                arguments,
                ..Own::default()
            },
            why: because,
            answer: Box::new(move |allowed| answer.give(allowed.then_some(yes))),
        });
        true
    }

    async fn reply(&mut self, id: &Value, result: Value) -> bool {
        self.wire.send(json!({"id": id, "result": result})).await
    }
}

/// A running call of an MCP server that is not Graft.
struct Served {
    server: String,
    item: String,
    title: String,
    arguments: Option<Value>,
    asked: bool,
}

/// What came of an MCP call: the text of its result, else its structured content, else the error's sentence; and
/// whether the server calls it an error.
fn outcome(item: &Value) -> (Option<String>, bool) {
    let (result, error) = (&item["result"], &item["error"]);
    let failed = !error.is_null() || result["isError"] == true;
    let parts = result["content"].as_array().into_iter().flatten();
    let text: Vec<&str> = parts.filter_map(|c| c["text"].as_str()).collect();
    let structured = &result["structuredContent"];
    let text = match (error["message"].as_str(), text.is_empty()) {
        (Some(message), _) => Some(message.to_owned()),
        (None, false) => Some(text.join("\n")),
        (None, true) => (!structured.is_null()).then(|| structured.to_string()),
    };
    (text, failed)
}

/// A question that is dropped, with the turn it came in, is answered with no.
struct Answer {
    orders: mpsc::UnboundedSender<Order>,
    id: Value,
    no: Option<Value>,
}

impl Answer {
    fn give(mut self, yes: Option<Value>) {
        if let (Some(yes), Some(_)) = (yes, &self.no) {
            self.no = None;
            let _ = self.orders.send(Order::Answer(self.id.clone(), yes));
        }
    }
}

impl Drop for Answer {
    fn drop(&mut self) {
        if let Some(no) = self.no.take() {
            let _ = self.orders.send(Order::Answer(self.id.clone(), no));
        }
    }
}
