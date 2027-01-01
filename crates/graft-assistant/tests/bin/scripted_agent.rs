//! Plays Claude's ACP adapter (no argument) and Codex's app-server (`app-server`), and passes Graft's tools on as
//! `graft mcp --chat` does. It talks to no network and knows no vendor: what it does stands in the message, one command a
//! line.
//!
//! | Line | What it does |
//! |---|---|
//! | `say words`, `think words` | writes them, word for word |
//! | `slow 200` | writes so many words, 20 ms each |
//! | `tool name {...}` | calls one of Graft's tools and says what came back |
//! | `own command` | asks whether it may run a command of its own (it never does) and says the answer |
//! | `mcp server tool {...}` | asks, then "calls" a tool of another MCP server; `"fail": "why"` makes it an error |
//! | `other Title {...}` | a tool of its own that is of no kind (ACP only) |
//! | `limit`, `signed-out` | ends like a used up limit, like a login that is gone |
//! | `crash` | writes to stderr and is gone |
//! | `deaf` | does not hear Stop |
//! | `heard` | says the whole message as it came |
//! | `env`, `cwd`, `pid`, `pictures` | says the names of its environment, its folder, its number, how many pictures came |
//!
//! What is said into a running turn is acknowledged at once and read where the real programs read it: after the line that is
//! being done. Its lines are done next. `--no-steering` takes none (an older Codex, an agent without the extension),
//! `--late-steering` says the turn is over.
//!
//! Started with `--signed-out`, `--crash` (at once), `--no-asking` (cannot be told to ask). With `--log file` it keeps every
//! line it was sent, those of Graft's tools among them.

use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, channel},
    },
    time::Duration,
};

const LIMIT: &str = "You've hit your session limit · resets 3pm";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |name: &str| args.iter().any(|a| a == name);
    if has("--chat") {
        let runtime = tokio::runtime::Runtime::new().expect("a runtime");
        if let Err(e) = runtime.block_on(graft_assistant::outside::bridge::pipe()) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        // Its stdin may still be read.
        std::process::exit(0);
    }
    if has("--crash") {
        eprintln!("cannot find a library");
        std::process::exit(7);
    }
    let log = args
        .iter()
        .position(|a| a == "--log")
        .map(|i| args[i + 1].clone());
    let (tx, lines) = channel();
    let said = log.clone();
    let steering = Steering {
        codex: has("app-server"),
        refuses: has("--no-steering"),
        late: has("--late-steering"),
        said: Arc::default(),
    };
    let hears = steering.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            keep(said.as_deref(), &line);
            let message: Value = serde_json::from_str(&line).expect("a message");
            // While a tool works, too.
            if hears.hear(&message) {
                continue;
            }
            if tx.send(message).is_err() {
                return;
            }
        }
    });
    let mut play = Play {
        lines,
        codex: has("app-server"),
        steering,
        writes: 0,
        signed_out: has("--signed-out"),
        no_asking: has("--no-asking"),
        tools: Value::Null,
        mode: "auto".into(),
        asks: true,
        stopped: false,
        deaf: false,
        next: 100,
        log,
    };
    while let Ok(message) = play.lines.recv() {
        play.take(&message);
    }
}

/// One line more in the log.
fn keep(log: Option<&str>, line: &str) {
    let Some(log) = log else { return };
    let mut options = std::fs::OpenOptions::new();
    let file = options.create(true).append(true).open(log);
    // In one piece: two threads write.
    file.and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()))
        .expect("the log");
}

/// What is said into the turn. `None`: no turn goes on.
#[derive(Clone)]
struct Steering {
    codex: bool,
    refuses: bool,
    late: bool,
    said: Arc<Mutex<Option<Vec<Value>>>>,
}

impl Steering {
    /// Whether this was for it.
    fn hear(&self, m: &Value) -> bool {
        let method = m["method"].as_str().unwrap_or_default();
        if !["turn/steer", "_session/steering"].contains(&method) {
            return false;
        }
        assert_eq!(method == "turn/steer", self.codex);
        let mut said = self.said.lock().expect("the lock");
        let turn = said.as_mut().filter(|_| !self.late);
        let answer = match (self.codex, turn) {
            (true, _) if self.refuses => {
                json!({"error": {"code": -32600, "message": "Invalid request: unknown variant `turn/steer`"}})
            }
            (false, _) if self.refuses => panic!("it said that it takes none"),
            (true, None) => {
                json!({"error": {"code": -32600, "message": "no active turn to steer"}})
            }
            (false, None) => {
                json!({"result": {"outcome": "promptRequired", "reason": "noRunningTurn"}})
            }
            (codex, Some(said)) => {
                said.push(m["params"].clone());
                match codex {
                    true => {
                        assert_eq!(m["params"]["expectedTurnId"], "u1");
                        json!({"result": {"turnId": "u1"}})
                    }
                    false => {
                        let idle = &m["params"]["_meta"]["steering"]["idleBehavior"];
                        assert_eq!(idle, "promptRequired");
                        json!({"result": {"outcome": "injected"}})
                    }
                }
            }
        };
        let mut answer = answer;
        answer["id"] = m["id"].clone();
        send(answer, self.codex);
        true
    }
}

struct Play {
    lines: Receiver<Value>,
    codex: bool,
    steering: Steering,
    /// The message it writes, by its number (ACP).
    writes: u32,
    signed_out: bool,
    no_asking: bool,
    /// How to start Graft's tools: `command`, `args`, `env`.
    tools: Value,
    mode: String,
    /// It was told to ask before it does anything.
    asks: bool,
    stopped: bool,
    deaf: bool,
    next: u64,
    log: Option<String>,
}

enum End {
    Done,
    Stopped,
    Limit,
    SignedOut,
}

fn send(mut message: Value, codex: bool) {
    if !codex {
        message["jsonrpc"] = json!("2.0");
    }
    println!("{message}");
    std::io::stdout().flush().expect("stdout");
}

impl Play {
    fn send(&self, message: Value) {
        send(message, self.codex);
    }

    fn reply(&self, to: &Value, result: Value) {
        self.send(json!({"id": to["id"], "result": result}));
    }

    fn refuse(&self, to: &Value, code: i64, message: &str) {
        self.send(json!({"id": to["id"], "error": {"code": code, "message": message}}));
    }

    fn take(&mut self, m: &Value) {
        let p = &m["params"];
        match m["method"].as_str().unwrap_or_default() {
            // Both.
            "initialize" if self.codex => {
                assert_eq!(p["clientInfo"]["name"], "graft");
                self.reply(m, json!({"userAgent": "scripted"}));
            }
            "initialize" => self.reply(
                m,
                json!({"protocolVersion": 1, "authMethods": [], "agentCapabilities": {
                    "promptCapabilities": {"image": true}},
                    "_meta": {"steering": {"supported": !self.steering.refuses}}}),
            ),
            // The Agent Client Protocol.
            "session/new" if self.signed_out => self.refuse(m, -32000, "Authentication required"),
            "session/new" => {
                let server = &p["mcpServers"][0];
                assert_eq!(server["name"], "graft");
                let env = server["env"].as_array().into_iter().flatten();
                let env: Vec<Value> = env.map(|e| json!([e["name"], e["value"]])).collect();
                self.tools =
                    json!({"command": server["command"], "args": server["args"], "env": env});
                let options = &p["_meta"]["claudeCode"]["options"];
                assert_eq!(options["allowDangerouslySkipPermissions"], false);
                let mode = |id: &str| json!({"id": id, "name": id});
                let modes = match self.no_asking {
                    true => vec![mode("auto")],
                    false => vec![mode("auto"), mode("default")],
                };
                let modes = json!({"currentModeId": "auto", "availableModes": modes});
                self.reply(m, json!({"sessionId": "s1", "modes": modes}));
            }
            "session/set_mode" => {
                self.mode = p["modeId"].as_str().unwrap_or_default().into();
                self.reply(m, json!({}));
            }
            "session/prompt" => {
                assert_eq!(self.mode, "default", "it was not told to ask");
                let blocks = p["prompt"].as_array().cloned().unwrap_or_default();
                let of = |kind: &str| blocks.iter().filter(|b| b["type"] == kind).count();
                let text = blocks[0]["text"].as_str().unwrap_or_default().to_owned();
                match self.act(&text, of("image")) {
                    End::Done => self.reply(m, json!({"stopReason": "end_turn"})),
                    End::Stopped => self.reply(m, json!({"stopReason": "cancelled"})),
                    End::Limit => self.refuse(m, -32003, LIMIT),
                    End::SignedOut => self.refuse(m, -32000, "Authentication required"),
                }
            }
            // Codex.
            "initialized" => {}
            "account/read" => {
                let account = match self.signed_out {
                    true => Value::Null,
                    false => json!({"type": "chatgpt", "email": "a@b.example", "planType": "plus"}),
                };
                self.reply(m, json!({"account": account, "requiresOpenaiAuth": true}));
            }
            "thread/start" => {
                let server = &p["config"]["mcp_servers"]["graft"];
                let env = server["env"].as_object().into_iter().flatten();
                let env: Vec<Value> = env.map(|(k, v)| json!([k, v])).collect();
                self.tools =
                    json!({"command": server["command"], "args": server["args"], "env": env});
                self.asks = p["approvalPolicy"] == "on-request"
                    && p["approvalsReviewer"] == "user"
                    && p["sandbox"] == "read-only";
                let sandbox = match self.no_asking {
                    true => "dangerFullAccess",
                    false => "readOnly",
                };
                let result = json!({"thread": {"id": "t1"}, "sandbox": {"type": sandbox}});
                self.reply(m, result);
            }
            "turn/start" => {
                assert!(self.asks, "it was not told to ask");
                self.reply(m, json!({"turn": {"id": "u1", "status": "inProgress"}}));
                self.note("turn/started", json!({"turn": {"id": "u1"}}));
                let input = p["input"].as_array().cloned().unwrap_or_default();
                let of = |kind: &str| input.iter().filter(|b| b["type"] == kind).count();
                let text = input[0]["text"].as_str().unwrap_or_default().to_owned();
                let failed = |info: &str, message: &str| {
                    json!({"id": "u1", "status": "failed", "error": {
                        "message": message, "codexErrorInfo": info, "additionalDetails": null}})
                };
                let turn = match self.act(&text, of("localImage")) {
                    End::Done => json!({"id": "u1", "status": "completed"}),
                    End::Stopped => json!({"id": "u1", "status": "interrupted"}),
                    End::Limit => failed("usageLimitExceeded", LIMIT),
                    End::SignedOut => failed("unauthorized", "Your session has ended"),
                };
                self.note("turn/completed", json!({"turn": turn}));
            }
            "session/cancel" | "turn/interrupt" | "" => {}
            other => panic!("Graft must not ask for {other}"),
        }
    }

    /// Codex: a notification of this conversation.
    fn note(&self, method: &str, mut params: Value) {
        params["threadId"] = json!("t1");
        params["turnId"] = json!("u1");
        self.send(json!({"method": method, "params": params}));
    }

    /// ACP: an update of the session.
    fn update(&self, update: Value) {
        let params = json!({"sessionId": "s1", "update": update});
        self.send(json!({"method": "session/update", "params": params}));
    }

    fn write(&self, thinking: bool, text: &str) {
        if self.codex {
            let method = match thinking {
                true => "item/reasoning/summaryTextDelta",
                false => "item/agentMessage/delta",
            };
            self.note(method, json!({"itemId": "i1", "delta": text}));
            return;
        }
        let kind = match thinking {
            true => "agent_thought_chunk",
            false => "agent_message_chunk",
        };
        self.update(
            json!({"sessionUpdate": kind, "messageId": format!("m{}", self.writes),
            "content": {"type": "text", "text": text}}),
        );
    }

    fn words(&mut self, thinking: bool, text: &str) {
        for word in text.split_inclusive(' ') {
            self.write(thinking, word);
        }
    }

    /// Whether Stop came.
    fn pause(&mut self, time: Duration) -> bool {
        if let Ok(m) = self.lines.recv_timeout(time) {
            let stop = ["session/cancel", "turn/interrupt"]
                .iter()
                .any(|s| m["method"] == *s);
            self.stopped |= stop;
        }
        self.stopped && !self.deaf
    }

    /// The lines of a message that say what to do.
    fn commands(message: &str) -> Vec<String> {
        let said = message
            .split("Go on from there.\n")
            .last()
            .unwrap_or_default();
        let said = said.split("<workflow>").next().unwrap_or_default();
        let lines = said.lines().filter(|l| !l.trim().is_empty());
        lines.map(str::to_owned).collect()
    }

    /// Reads what was said on the way. `None`: nothing; `last` ends the turn then.
    fn take_in(&mut self, last: bool) -> Option<Vec<String>> {
        let said = {
            let mut said = self.steering.said.lock().expect("the lock");
            let new = std::mem::take(said.as_mut()?);
            if new.is_empty() {
                if last {
                    *said = None;
                }
                return None;
            }
            new
        };
        self.writes += 1;
        let mut commands = Vec::new();
        for m in said {
            let content = &m[if self.codex { "input" } else { "prompt" }];
            if self.codex {
                let item = json!({"type": "userMessage", "id": self.id("s"),
                    "clientId": m["clientUserMessageId"], "content": content});
                self.note("item/started", json!({"item": item}));
                self.note("item/completed", json!({"item": item}));
            }
            commands.extend(Self::commands(
                content[0]["text"].as_str().unwrap_or_default(),
            ));
        }
        Some(commands)
    }

    fn act(&mut self, message: &str, pictures: usize) -> End {
        *self.steering.said.lock().expect("the lock") = Some(Vec::new());
        let end = self.play(message, pictures);
        *self.steering.said.lock().expect("the lock") = None;
        end
    }

    fn play(&mut self, message: &str, pictures: usize) -> End {
        (self.stopped, self.deaf) = (false, false);
        self.writes += 1;
        let mut lines = std::collections::VecDeque::from(Self::commands(message));
        loop {
            for line in self.take_in(lines.is_empty()).into_iter().flatten().rev() {
                lines.push_front(line);
            }
            let Some(line) = lines.pop_front() else {
                return End::Done;
            };
            let line = line.as_str();
            let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
            match word {
                "say" => self.words(false, rest),
                "think" => self.words(true, rest),
                "slow" => {
                    for n in 0..rest.parse().expect("a number") {
                        self.write(false, &format!("w{n} "));
                        if self.pause(Duration::from_millis(20)) {
                            return End::Stopped;
                        }
                    }
                }
                "tool" => {
                    let (name, args) = rest.split_once(' ').unwrap_or((rest, "{}"));
                    let args = serde_json::from_str(args).expect("arguments");
                    let got = self.tool(name, &args);
                    self.words(false, &got);
                }
                "own" => {
                    let Some(allowed) = self.own(rest) else {
                        return End::Stopped;
                    };
                    self.words(
                        false,
                        if allowed {
                            "I was allowed"
                        } else {
                            "I was refused"
                        },
                    );
                }
                "mcp" => {
                    let mut words = rest.splitn(3, ' ');
                    let server = words.next().unwrap_or_default();
                    let tool = words.next().unwrap_or_default();
                    let args = words.next().unwrap_or("{}");
                    let args = serde_json::from_str(args).expect("arguments");
                    if self.mcp(server, tool, &args).is_none() {
                        return End::Stopped;
                    }
                }
                "other" => {
                    let (title, args) = rest.split_once(' ').unwrap_or((rest, "{}"));
                    let args: Value = serde_json::from_str(args).expect("arguments");
                    let id = self.id("x");
                    self.update(json!({"sessionUpdate": "tool_call", "toolCallId": id,
                        "title": title, "kind": "other", "status": "pending", "rawInput": args}));
                    self.update(
                        json!({"sessionUpdate": "tool_call_update", "toolCallId": id,
                        "status": "completed", "content": [
                            {"type": "content", "content": {"type": "text", "text": "done it"}}]}),
                    );
                }
                "limit" => return End::Limit,
                "signed-out" => return End::SignedOut,
                "crash" => {
                    eprintln!("something broke in the program");
                    std::process::exit(3);
                }
                "deaf" => self.deaf = true,
                "heard" => self.write(false, message),
                "env" => {
                    let names = std::env::vars().map(|(k, _)| k).collect::<Vec<_>>();
                    self.write(false, &names.join("\n"));
                }
                "cwd" => {
                    let cwd = std::env::current_dir().expect("a folder");
                    self.write(false, &cwd.display().to_string());
                }
                "pid" => self.write(false, &std::process::id().to_string()),
                "pictures" => self.write(false, &pictures.to_string()),
                _ => self.words(false, &format!("You said: {line}")),
            }
            if self.pause(Duration::ZERO) {
                return End::Stopped;
            }
        }
    }

    /// Graft's tool, the way the real programs do it: told, agreed to, called, told again.
    fn tool(&mut self, name: &str, args: &Value) -> String {
        let id = self.id("c");
        if self.codex {
            let item = json!({"type": "mcpToolCall", "id": id, "server": "graft", "tool": name,
                "status": "inProgress", "arguments": args});
            self.note("item/started", json!({"item": item}));
            let asked = self.ask(
                "mcpServer/elicitation/request",
                json!({"threadId": "t1", "turnId": "u1", "serverName": "graft", "mode": "form",
                    "message": "Allow?", "_meta": {"codex_approval_kind": "mcp_tool_call"}}),
            );
            assert_eq!(asked.expect("an answer")["action"], "accept");
            let got = self.call(name, args);
            self.note("item/completed", json!({"item": item}));
            return got;
        }
        let meta = json!({"claudeCode": {"toolName": format!("mcp__graft__{name}")}});
        self.update(
            json!({"sessionUpdate": "tool_call", "toolCallId": id, "title": name,
            "kind": "other", "status": "pending", "rawInput": args, "_meta": meta}),
        );
        let call = json!({"toolCallId": id, "title": name, "rawInput": args, "_meta": meta});
        assert_eq!(
            self.permission(call),
            Some(true),
            "Graft's own tools need no question"
        );
        let got = self.call(name, args);
        let done =
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "status": "completed"});
        self.update(done);
        got
    }

    /// A tool of its own. `None`: stopped meanwhile.
    fn own(&mut self, command: &str) -> Option<bool> {
        let id = self.id("o");
        if self.codex {
            let item = |status: &str| {
                json!({"item": {"type": "commandExecution", "id": id, "command": command,
                    "status": status, "aggregatedOutput": "its output"}})
            };
            self.note("item/started", item("inProgress"));
            let answer = self.ask(
                "item/commandExecution/requestApproval",
                json!({"threadId": "t1", "turnId": "u1", "itemId": id, "command": command}),
            )?;
            let allowed = match answer["decision"].as_str() {
                Some("accept") => true,
                Some("decline") => false,
                other => panic!("it said {other:?}"),
            };
            let status = if allowed { "completed" } else { "declined" };
            self.note("item/completed", item(status));
            return Some(allowed);
        }
        // As the real one: the command comes with an update.
        self.update(
            json!({"sessionUpdate": "tool_call", "toolCallId": id, "title": "Terminal",
            "kind": "execute", "status": "pending", "rawInput": {}}),
        );
        let input = json!({"command": command});
        self.update(
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "title": command,
            "rawInput": input}),
        );
        let call =
            json!({"toolCallId": id, "title": command, "kind": "execute", "rawInput": input});
        let allowed = self.permission(call)?;
        let content =
            json!([{"type": "content", "content": {"type": "text", "text": "its output"}}]);
        self.update(
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id,
            "status": if allowed { "completed" } else { "failed" }, "content": content}),
        );
        Some(allowed)
    }

    /// A tool of another MCP server. `None`: stopped meanwhile.
    fn mcp(&mut self, server: &str, tool: &str, args: &Value) -> Option<()> {
        let id = self.id("m");
        let why = args["fail"].as_str();
        if self.codex {
            let mut item = json!({"type": "mcpToolCall", "id": id, "server": server, "tool": tool,
                "status": "inProgress", "arguments": args});
            self.note("item/started", json!({"item": item}));
            let answer = self.ask(
                "mcpServer/elicitation/request",
                json!({"threadId": "t1", "turnId": "u1", "serverName": server, "mode": "form",
                    "message": "Allow?", "_meta": {"codex_approval_kind": "mcp_tool_call"}}),
            )?;
            let allowed = answer["action"] == "accept";
            item["status"] = json!(if allowed && why.is_none() {
                "completed"
            } else {
                "failed"
            });
            match why {
                Some(why) => item["error"] = json!({"message": why}),
                None => {
                    item["result"] = json!({"content": [
                        {"type": "text", "text": "first line"},
                        {"type": "text", "text": "second line"}]});
                }
            }
            self.note("item/completed", json!({"item": item}));
            return Some(());
        }
        // As the real one: an MCP tool is named `mcp__server__tool`, and its input comes with an update.
        let name = format!("mcp__{server}__{tool}");
        let meta = json!({"claudeCode": {"toolName": name}});
        self.update(
            json!({"sessionUpdate": "tool_call", "toolCallId": id, "title": name,
            "kind": "other", "status": "pending", "rawInput": {}, "_meta": meta}),
        );
        self.update(
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id,
            "rawInput": args}),
        );
        let call = json!({"toolCallId": id, "title": name, "rawInput": args, "_meta": meta});
        let allowed = self.permission(call)?;
        let text = why.unwrap_or("first line\nsecond line");
        self.update(
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id,
            "status": if allowed && why.is_none() { "completed" } else { "failed" },
            "content": [{"type": "content", "content": {"type": "text", "text": text}}]}),
        );
        Some(())
    }

    fn permission(&mut self, call: Value) -> Option<bool> {
        let options = json!([
            {"optionId": "always", "name": "Always allow", "kind": "allow_always"},
            {"optionId": "once", "name": "Allow", "kind": "allow_once"},
            {"optionId": "no", "name": "Reject", "kind": "reject_once"},
        ]);
        let params = json!({"sessionId": "s1", "toolCall": call, "options": options});
        let answer = self.ask("session/request_permission", params)?;
        match answer["outcome"]["optionId"].as_str() {
            Some("once") => Some(true),
            Some("no") => Some(false),
            other => panic!("it said {other:?}"),
        }
    }

    /// Asks Graft and waits. `None`: Stop came first.
    fn ask(&mut self, method: &str, params: Value) -> Option<Value> {
        self.next += 1;
        let id = self.next;
        self.send(json!({"id": id, "method": method, "params": params}));
        loop {
            let m = self.lines.recv().ok()?;
            if m["id"] == id && m["method"].is_null() {
                assert!(m["error"].is_null(), "{method}: {m}");
                return Some(m["result"].clone());
            }
            if m["method"] == "session/cancel" || m["method"] == "turn/interrupt" {
                return None;
            }
        }
    }

    fn id(&mut self, of: &str) -> String {
        self.next += 1;
        format!("{of}{}", self.next)
    }

    /// Starts the server it was given, as every MCP client does, and calls one tool.
    fn call(&self, name: &str, args: &Value) -> String {
        let texts = |v: &Value| -> Vec<String> {
            let all = v.as_array().into_iter().flatten();
            all.map(|s| s.as_str().unwrap_or_default().to_owned())
                .collect()
        };
        let mut command = Command::new(self.tools["command"].as_str().expect("a command"));
        command.args(texts(&self.tools["args"]));
        for pair in self.tools["env"].as_array().into_iter().flatten() {
            let pair = texts(pair);
            command.env(&pair[0], &pair[1]);
        }
        let mut server = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("Graft's tools");
        let mut to = server.stdin.take().expect("stdin");
        let from = BufReader::new(server.stdout.take().expect("stdout"));
        let mut say = |message: Value| writeln!(to, "{message}").expect("a message");
        let hello = json!({"protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "scripted", "version": "1"}});
        say(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": hello}));
        let mut answers = from.lines().map_while(Result::ok);
        let mut answer = |id: u64| loop {
            let line = answers.next().expect("an answer of Graft's tools");
            keep(self.log.as_deref(), &line);
            let message: Value = serde_json::from_str(&line).expect("JSON");
            if message["id"] == id {
                return message["result"].clone();
            }
        };
        answer(1);
        say(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        say(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
        let tools = answer(2)["tools"].as_array().map_or(0, Vec::len);
        assert_eq!(tools, graft_assistant::agent::TOOLS.len(), "Graft's tools");
        let params = json!({"name": name, "arguments": args});
        say(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": params}));
        let result = answer(3);
        drop(to);
        let _ = server.wait();
        let mut text = result["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        let blocks = result["content"].as_array().into_iter().flatten();
        let pictures = blocks.filter(|b| b["type"] == "image").count();
        if pictures > 0 {
            text.push_str(&format!(" [{pictures} pictures]"));
        }
        text
    }
}
