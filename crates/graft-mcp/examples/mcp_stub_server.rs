//! The MCP server over stdio against the in-memory stub engine, for scripted sessions
//! (`mcp_session` starts it). `--headless` makes approvals deny, as `graft mcp --headless` does.
//!
//!   cargo run -p graft-mcp --example mcp_stub_server -- [--headless] [--out DIR]

use graft_mcp::GraftMcp;
use stub::StubEngine;

// The stub engine is shared with the IPC examples.
#[path = "../../graft-ipc/examples/common/stub.rs"]
mod stub;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut headless = false;
    let mut out = std::env::temp_dir().join("graft-mcp-stub");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--headless" => headless = true,
            "--out" => out = args.next().ok_or("--out needs a directory")?.into(),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let engine = StubEngine::new(&out, headless);
    GraftMcp::new(engine, !headless).serve_stdio().await?;
    Ok(())
}
