//! Scripted MCP sessions over real stdio against `mcp_stub_server`: every JSON-RPC line both ways is
//! printed (`>>` to the server, `<<` from it), image blocks are saved as PNG files.
//!
//!   cargo build -p graft-mcp --examples
//!   cargo run -p graft-mcp --example mcp_session -- <attached|headless> [--save DIR]

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{path::PathBuf, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::mpsc,
    time::timeout,
};

struct Client {
    _child: Child,
    stdin: ChildStdin,
    lines: mpsc::Receiver<String>,
    next_id: u64,
    save: PathBuf,
    images: usize,
}

type R<T> = Result<T, Box<dyn std::error::Error>>;

impl Client {
    async fn start(headless: bool, save: PathBuf) -> R<Self> {
        let server = std::env::current_exe()?.with_file_name("examples/mcp_stub_server");
        let server = if server.exists() {
            server
        } else {
            std::env::current_exe()?.with_file_name("mcp_stub_server")
        };
        let mut cmd = Command::new(server);
        cmd.arg("--out").arg(save.join("stub-outputs"));
        if headless {
            cmd.arg("--headless");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let mut out = BufReader::new(child.stdout.take().ok_or("no stdout")?).lines();
        let (tx, lines) = mpsc::channel(256);
        tokio::spawn(async move {
            while let Ok(Some(l)) = out.next_line().await {
                if tx.send(l).await.is_err() {
                    break;
                }
            }
        });
        std::fs::create_dir_all(&save)?;
        Ok(Self {
            _child: child,
            stdin,
            lines,
            next_id: 1,
            save,
            images: 0,
        })
    }

    async fn send(&mut self, v: Value) -> R<()> {
        println!(">> {v}");
        self.stdin.write_all(format!("{v}\n").as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    /// Prints a server line with image data shortened, saving each image block to a file.
    fn show(&mut self, line: &str) -> R<Value> {
        let mut v: Value = serde_json::from_str(line)?;
        if let Some(blocks) = v
            .pointer_mut("/result/content")
            .and_then(Value::as_array_mut)
        {
            for b in blocks.iter_mut().filter(|b| b["type"] == "image") {
                let data = b["data"].as_str().unwrap_or_default().to_owned();
                self.images += 1;
                let path = self.save.join(format!("image-{}.png", self.images));
                std::fs::write(&path, STANDARD.decode(&data)?)?;
                b["data"] = json!(format!(
                    "<{} base64 chars, saved as {}>",
                    data.len(),
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("")
                ));
            }
        }
        println!("<< {v}");
        Ok(v)
    }

    async fn next_line(&mut self, wait: Duration) -> R<Option<Value>> {
        match timeout(wait, self.lines.recv()).await {
            Ok(Some(l)) => Ok(Some(self.show(&l)?)),
            Ok(None) => Err("server closed its output".into()),
            Err(_) => Ok(None),
        }
    }

    /// Sends a request and prints everything until its response (notifications included).
    async fn request(&mut self, method: &str, params: Value) -> R<(u64, Value)> {
        let id = self.send_request(method, params).await?;
        Ok((id, self.response(id).await?))
    }

    async fn send_request(&mut self, method: &str, params: Value) -> R<u64> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await?;
        Ok(id)
    }

    async fn response(&mut self, id: u64) -> R<Value> {
        loop {
            let v = self
                .next_line(Duration::from_secs(60))
                .await?
                .ok_or("timed out waiting for the server")?;
            if v["id"] == id {
                return Ok(v);
            }
        }
    }

    async fn notify(&mut self, method: &str, params: Value) -> R<()> {
        self.send(json!({"jsonrpc": "2.0", "method": method, "params": params}))
            .await
    }

    async fn call(&mut self, name: &str, args: Value) -> R<Value> {
        Ok(self
            .request("tools/call", json!({"name": name, "arguments": args}))
            .await?
            .1)
    }

    /// A call that asks for progress notifications under `token`.
    async fn call_progress(&mut self, name: &str, args: Value, token: u64) -> R<Value> {
        Ok(self
            .request(
                "tools/call",
                json!({"name": name, "arguments": args, "_meta": {"progressToken": token}}),
            )
            .await?
            .1)
    }

    /// Prints whatever else arrives within `ms` (late notifications).
    async fn drain(&mut self, ms: u64) -> R<()> {
        while self.next_line(Duration::from_millis(ms)).await?.is_some() {}
        Ok(())
    }

    async fn initialize(&mut self) -> R<()> {
        let params = json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "scripted-agent", "version": "1"}});
        self.request("initialize", params).await?;
        self.notify("notifications/initialized", json!({})).await
    }

    /// The text of the first content block, parsed as JSON when it is.
    fn text(r: &Value) -> Value {
        let t = r
            .pointer("/result/content/0/text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        serde_json::from_str(t).unwrap_or_else(|_| json!(t))
    }
}

fn heading(s: &str) {
    println!("\n===== {s} =====");
}

async fn attached(c: &mut Client, work: PathBuf) -> R<()> {
    heading("initialize");
    c.initialize().await?;

    heading("tools/list (names; the recipe tool in full)");
    let (_, list) = c.request("tools/list", json!({})).await?;
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| t["name"].as_str())
        .collect();
    println!("-- {} tools: {}", names.len(), names.join(", "));

    heading("open_graph (new), list_documents");
    let doc = Client::text(
        &c.call("open_graph", json!({"new_title": "Evidence graph"}))
            .await?,
    )["doc"]
        .clone();
    c.call("list_documents", json!({})).await?;

    heading("edit_graph: a malformed op is refused with its index, then a real edit");
    c.call("edit_graph", json!({"ops": [{"op": "add_nod"}]}))
        .await?;
    c.call(
        "edit_graph",
        json!({"label": "add sampler chain", "base_revision": 0, "ops": [
            {"op": "add_node", "scope": "root", "id": "sampler", "type": "graft.core@1.0/Sampler"},
            {"op": "add_node", "scope": "root", "id": "save", "type": "graft.core@1.0/SaveImage"},
            {"op": "set_input", "scope": "root", "to": "sampler:steps", "value": 30}
        ]}),
    )
    .await?;
    heading("edit_graph: the tool description's examples, then an older client's ty with no scope");
    c.call(
        "edit_graph",
        json!({"ops": [
            {"op": "add_node", "scope": "root", "id": "latent", "type": "graft.core@1.0/EmptyLatent", "inputs": {"arch": {"value": "flux1"}}},
            {"op": "connect", "scope": "root", "from": "latent:latent", "to": "sampler:latent"},
            {"op": "set_input", "scope": "root", "to": "sampler:steps", "value": 20},
            {"op": "expose_input", "input": {"name": "steps", "type": "Int", "bind": ["sampler:steps"]}},
            {"op": "add_node", "id": "decode", "ty": "graft.core@1.0/VAEDecode"},
            {"op": "expose_output", "output": {"name": "image", "from": "decode:image"}}
        ]}),
    )
    .await?;
    c.call("get_graph", json!({"doc": doc})).await?;
    heading(
        "search_nodes (type), describe_node (an unknown type is a tool error; ty is read as type)",
    );
    c.call("search_nodes", json!({"query": "sampler"})).await?;
    c.call("describe_node", json!({"type": "graft.core@1.0/Nope"}))
        .await?;
    c.call("describe_node", json!({"ty": "graft.core@1.0/Nope"}))
        .await?;

    heading("set_selection (flat form, then the nested SelectOp object), validate_graph");
    c.call(
        "set_selection",
        json!({"op": "set", "items": [{"kind": "node", "id": ["root", "sampler"]}]}),
    )
    .await?;
    c.call("set_selection", json!({"op": {"op": "clear"}}))
        .await?;
    c.call("validate_graph", json!({})).await?;

    heading("run with wait and a progress token");
    let run = Client::text(&c.call_progress("run", json!({"wait": true}), 1).await?);
    let job = run["job_ids"][0].clone();

    heading("get_outputs: an image block (saved) plus the JSON listing");
    c.call("get_outputs", json!({"job_id": job, "max_side": 32}))
        .await?;
    c.call("list_models", json!({"kind": "checkpoint"})).await?;

    heading("a recipe document opens: tools/list_changed arrives, the new tool is listed");
    let recipe = work.join("doc_recipe.json");
    std::fs::write(
        &recipe,
        json!({"format": "graft.graph", "version": 1, "id": "doc-recipe", "nodes": {},
            "meta": {"title": "Doc recipe", "recipe": {"slug": "doc_recipe", "description": "published from an open document", "publish": true}},
            "interface": {"inputs": [{"name": "strength", "type": "Float", "default": 0.5, "constraints": {"min": 0, "max": 1}, "bind": []}], "outputs": []}})
        .to_string(),
    )?;
    c.call("open_graph", json!({"path": recipe})).await?;
    c.drain(600).await?;
    let (_, list) = c.request("tools/list", json!({})).await?;
    let tools = list["result"]["tools"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for t in tools
        .iter()
        .filter(|t| t["name"].as_str().is_some_and(|n| n.starts_with("recipe_")))
    {
        println!("-- recipe tool: {t}");
    }

    heading(
        "recipe tools: a typed call (seed, model, file become constants), then an unknown input",
    );
    let r = c
        .call_progress(
            "recipe_stub_portrait",
            json!({"prompt": "a lighthouse", "steps": 12, "seed": "random", "style": "ink", "checkpoint": "checkpoints/stub-sdxl.safetensors", "reference": "ref.png"}),
            2,
        )
        .await?;
    let job = Client::text(&r)["job_id"].clone();
    c.call("job_status", json!({"job_id": job})).await?;
    c.call("recipe_stub_portrait", json!({"steps": 12, "stepz": 3}))
        .await?;
    c.call("recipe_doc_recipe", json!({"strength": 0.8}))
        .await?;

    heading("attached approval: the run waits for the app, then proceeds");
    c.call("open_graph", json!({"new_title": "side effect graph"}))
        .await?;
    let docs = Client::text(&c.call("list_documents", json!({})).await?);
    let effect_doc = docs
        .as_array()
        .and_then(|d| d.iter().find(|d| d["title"] == "side effect graph"))
        .map(|d| d["doc"].clone())
        .ok_or("no side effect doc")?;
    c.call_progress("run", json!({"doc": effect_doc, "wait": true}), 3)
        .await?;

    heading(
        "client cancellation: job_status(wait) is cancelled mid-run and the job is cancelled with it",
    );
    let job = Client::text(&c.call("run", json!({"count": 1})).await?)["job_ids"][0].clone();
    let id = c.send_request("tools/call", json!({"name": "job_status", "arguments": {"job_id": job, "wait": true}, "_meta": {"progressToken": 4}})).await?;
    for _ in 0..3 {
        c.next_line(Duration::from_secs(10)).await?;
    }
    c.notify(
        "notifications/cancelled",
        json!({"requestId": id, "reason": "scripted cancel"}),
    )
    .await?;
    c.drain(800).await?;
    c.call("job_status", json!({"job_id": job})).await?;
    Ok(())
}

async fn headless(c: &mut Client) -> R<()> {
    heading("initialize (headless instructions)");
    c.initialize().await?;
    heading("a graph with a side-effect node: the headless run is denied with its explanation");
    let doc = Client::text(
        &c.call("open_graph", json!({"new_title": "side effect graph"}))
            .await?,
    )["doc"]
        .clone();
    c.call_progress("run", json!({"doc": doc, "wait": true}), 1)
        .await?;
    heading("an agent cannot grant itself consent: an unknown argument is refused");
    c.call(
        "run",
        json!({"doc": doc, "approvals": [{"kind": "side_effect"}]}),
    )
    .await?;
    Ok(())
}

#[tokio::main]
async fn main() -> R<()> {
    let mut args = std::env::args().skip(1);
    let mode = args
        .next()
        .ok_or("usage: mcp_session <attached|headless> [--save DIR]")?;
    let mut save = std::env::temp_dir().join("graft-mcp-session");
    while let Some(a) = args.next() {
        if a == "--save" {
            save = args.next().ok_or("--save needs a directory")?.into();
        }
    }
    let mut c = Client::start(mode == "headless", save.clone()).await?;
    match mode.as_str() {
        "attached" => attached(&mut c, save).await,
        "headless" => headless(&mut c).await,
        other => Err(format!("unknown mode {other}").into()),
    }
}
