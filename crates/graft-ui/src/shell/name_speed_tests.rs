//! How long a key press takes in a large workflow with a large library. Measurements, so not part of the usual run:
//! `cargo test -p graft-ui --lib -- --ignored --nocapture name_speed`.

use gpui_kit::{Keystroke, TestAppContext};
use graft_core::AssetsExt as _;
use std::sync::Arc;
use std::time::Instant;

use super::asset_tests::Lib;
use super::layout_tests::Dir;
use super::name_tests::repo;

/// Copies of the asset "tom" under other names, until there are `count`.
fn fill(lib: &mut Lib, count: usize) {
    let items = lib.dir.join("assets/items");
    let tom = lib.named("tom");
    let text =
        std::fs::read_to_string(items.join(format!("{}.json", tom.id.as_str()))).expect("an asset");
    let words = [
        "ferry", "harbour", "kettle", "lamp", "mira", "narrator", "pier", "station",
    ];
    for n in 1..count {
        let id = format!("as_{n:032x}");
        let name = format!("{}_{n}", words[n % words.len()]);
        let own = text
            .replace(tom.id.as_str(), &id)
            .replace("\"name\": \"tom\"", &format!("\"name\": \"{name}\""));
        std::fs::write(items.join(format!("{id}.json")), own).expect("written");
    }
    lib.engine.asset_library().refresh().expect("read again");
    // A change tells the window to read the names again.
    let file = lib.dir.join("last.txt");
    std::fs::write(&file, "the last one").expect("a file");
    let last = graft_types::NewAsset {
        name: "last".into(),
        files: vec![graft_types::FileInput::path(file)],
        ..Default::default()
    };
    let engine = lib.engine.clone();
    crate::rt::spawn(async move { engine.assets().add(last).await.expect("an asset") });
    lib.wait("the names", |s| {
        s.cx.update(|_, cx| crate::assets_tab::at_list::named("pier_6", cx).is_some())
    });
}

/// The work that other threads do in the app is done first and not counted.
fn others(lib: &Lib) {
    let executor = lib.cx.executor();
    let test = executor.dispatcher().as_test().expect("a test");
    while test.scheduler().tick_background_only() {}
}

/// What the window's thread did in one go, in milliseconds: the longest of the key press itself, with its frame, and of
/// each answer that came in after it, with its own.
fn settle(lib: &mut Lib, first: impl FnOnce(&mut Lib)) -> f64 {
    let time = |start: Instant| start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    first(lib);
    let mut longest = time(start);
    let mut step = 0;
    if longest > 16.0 {
        eprintln!("  the press itself: {longest:.1} ms");
    }
    loop {
        others(lib);
        let start = Instant::now();
        if !lib.cx.executor().tick() {
            return longest;
        }
        step += 1;
        let took = time(start);
        if took > 16.0 {
            eprintln!("  step {step} after it: {took:.1} ms");
        }
        longest = longest.max(took);
    }
}

fn press(lib: &mut Lib, key: &str) -> f64 {
    let key = match key {
        " " => "space",
        key => key,
    };
    settle(lib, |lib| {
        lib.cx.update(|window, cx| {
            let key = Keystroke::parse_with_os(key, cx.platform_info().os).expect("a key");
            window.dispatch_keystroke(key, cx)
        });
    })
}

/// The middle, the slowest twentieth and the worst.
fn sum_up(what: &str, mut all: Vec<f64>) -> f64 {
    all.sort_by(f64::total_cmp);
    let at = |part: f64| all[((all.len() - 1) as f64 * part) as usize];
    eprintln!(
        "{what}: {} times, middle {:.1} ms, 95 % {:.1} ms, worst {:.1} ms",
        all.len(),
        at(0.5),
        at(0.95),
        at(1.0)
    );
    at(1.0)
}

fn write(lib: &mut Lib, what: &str, text: &str) -> f64 {
    let one = |(n, c): (usize, char)| {
        let took = press(lib, &c.to_string());
        if took > 16.0 {
            eprintln!("  key {n} of {what}: {took:.1} ms");
        }
        took
    };
    let all = text.chars().enumerate().map(one).collect();
    sum_up(what, all)
}

#[gpui_kit::test]
#[ignore = "a measurement"]
fn a_key_press_is_one_frame(cx: &mut TestAppContext) {
    let dir = Dir::new("name-speed");
    let packs = vec![repo("python/plugins")];
    let mut lib = Lib::start_with(&dir, &["tom"], packs, cx);
    let (nodes, assets) = (1500, 5000);
    fill(&mut lib, assets);
    let words: Vec<String> = (0..2000)
        .map(|n| match n % 100 {
            7 => format!("@mira_{}", n / 100 * 8 + 4),
            _ => ["rain", "falls", "over", "the", "quiet", "harbour"][n % 6].to_owned(),
        })
        .collect();
    let mut doc = serde_json::to_value(crate::canvas::editing_tests::large(nodes)).expect("JSON");
    doc["nodes"]["p"] = serde_json::json!({"type": "graft.std@1.0/StringTemplate", "inputs": {"template": {"value": words.join(" ")}}});
    doc["layout"]["root"]["nodes"]["p"] = serde_json::json!({"pos": [-2000, -2000]});
    let doc = serde_json::from_value(doc).expect("a workflow");
    lib.shell
        .update(lib.cx, |s, cx| s.open_graph(Arc::new(doc), None, cx));
    lib.cx.dispatch_action(crate::actions::ShowGraph);
    lib.cx.run_until_parked();
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    lib.wait("the field", |s| {
        canvas.update_in(s.cx, |c, window, cx| {
            c.write_in("p", "template", window, cx)
        })
    });
    lib.keys("ctrl-end");
    press(&mut lib, " ");
    let mut worst = write(
        &mut lib,
        "plain words",
        "and then the rain stops for a while ",
    );
    let opens = press(&mut lib, "@");
    eprintln!("the list opens: {opens:.1} ms");
    assert!(lib.cx.debug_bounds("pick-list").is_some());
    worst = worst.max(write(&mut lib, "a name with the list", "harbour_1"));
    let back = (0..9).map(|_| press(&mut lib, "backspace")).collect();
    worst = worst.max(sum_up("and back", back));
    lib.keys("escape");
    worst = worst.max(write(&mut lib, "a new name by hand", " @mira_12 "));
    worst = worst.max(write(&mut lib, "after a name", "walks home alone at night"));
    // What the engine says comes in on its own.
    let mut steps = Vec::new();
    let began = Instant::now();
    while began.elapsed().as_secs_f64() < 6.0 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        steps.push(settle(&mut lib, |lib| {
            lib.cx
                .executor()
                .advance_clock(std::time::Duration::from_millis(20))
        }));
    }
    worst = worst.max(sum_up("what comes in after", steps));
    eprintln!("worst {worst:.1} ms with {nodes} nodes, {assets} assets, 2000 words");
    if std::env::var_os("GRAFT_SPEED").is_some() {
        assert!(worst <= 16.0 && opens <= 50.0);
    }
}
