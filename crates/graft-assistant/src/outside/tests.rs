//! The words, and the tools without a turn.

use super::{
    bridge::{Bridge, Told},
    *,
};
use graft_ipc::side;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[test]
fn the_names_are_plain_and_nothing_sounds_like_a_partnership() {
    for agent in Agent::ALL {
        assert_eq!(Agent::from_id(agent.id()), Some(agent));
        let words = format!("{} {} {}", agent.title(), agent.about(), agent.notice());
        for word in ["official", "partner", "powered", "with Graft"] {
            assert!(!words.to_lowercase().contains(word), "{words}");
        }
        for steps in [agent.install(), agent.sign_in()] {
            assert!(steps.link.starts_with("https://"), "{steps:?}");
        }
    }
    assert_eq!(Agent::from_id("gemini"), None);
}

#[test]
fn a_picture_the_programs_do_not_open_goes_as_png() {
    for name in ["a.bmp", "a.TIF", "a.tiff"] {
        assert!(odd_picture(std::path::Path::new(name)), "{name}");
    }
    for name in ["a.png", "a.jpg", "a.webp", "a.gif", "a"] {
        assert!(!odd_picture(std::path::Path::new(name)), "{name}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_tools_work_only_while_a_message_is_answered() {
    let data = std::env::temp_dir().join(format!("graft-bridge-{}", std::process::id()));
    let mut bridge = Bridge::open(&data, "graft".into()).await.unwrap();
    assert_eq!(bridge.way.args, ["mcp", "--chat"]);
    let env = |i: usize| bridge.way.env[i].1.clone();
    let stream = side::connect(&env(0), &env(1)).await.unwrap();
    let (from, mut to) = tokio::io::split(stream);
    let mut lines = BufReader::new(from).lines();
    let hello = json!({"protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"}});
    let call = |id: u64| {
        json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
        "params": {"name": "run", "arguments": {}}})
    };
    let say = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": hello}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        call(2),
    ];
    for message in say {
        to.write_all(format!("{message}\n").as_bytes())
            .await
            .unwrap();
    }
    let mut answer = async || -> Value {
        serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap()
    };
    answer().await;
    let refused = answer().await;
    assert_eq!(refused["result"]["isError"], true);
    assert!(
        refused.to_string().contains("nothing was done"),
        "{refused}"
    );
    assert!(bridge.asks.try_recv().is_err());

    bridge.let_in(true);
    to.write_all(format!("{}\n", call(3)).as_bytes())
        .await
        .unwrap();
    let ask = bridge.asks.recv().await.unwrap();
    assert_eq!((ask.name.as_str(), &ask.args), ("run", &json!({})));
    let told = Told {
        text: "The run is done.".into(),
        failed: false,
        pictures: Vec::new(),
    };
    assert!(ask.answer.send(told).is_ok());
    let done = answer().await;
    assert_eq!(done["result"]["content"][0]["text"], "The run is done.");

    // One that nobody answers is refused.
    to.write_all(format!("{}\n", call(4)).as_bytes())
        .await
        .unwrap();
    drop(bridge.asks.recv().await.unwrap());
    assert_eq!(answer().await["result"]["isError"], true);
    drop(bridge);
    let _ = std::fs::remove_dir_all(&data);
}
