//! What a node streams while it runs (`ctx.stream`) shows on its card: text, pictures and sound, until its files arrive or
//! the next run starts.

use gpui_kit::{Entity, TestAppContext, VisualTestContext};
use graft_engine::{JobId, NodeRunState, RunEvent};
use serde_json::json;

use super::controls::WidgetSet;
use super::untouched_tests::{Dir, frames, open};
use super::view::CanvasView;
use crate::media::audio::AudioState;

/// A node that makes a sound, one that saves it, and one without any link.
fn window<'a>(dir: &Dir, cx: &'a mut TestAppContext) -> (Entity<CanvasView>, &'a mut VisualTestContext) {
    let node = |id: &str, inputs: serde_json::Value, outputs: serde_json::Value, saves: bool| {
        json!({"id": id, "version": "1.0", "title": id, "category": "test", "implementations": [], "inputs": inputs, "outputs": outputs, "output_node": saves})
    };
    let audio = json!([{"name": "sound", "ty": "Audio"}]);
    let manifest = json!({
        "manifest_version": graft_types::MANIFEST_VERSION, "name": "test.stream", "version": "0.1.0", "title": "Stream", "license": "", "sdk": "*", "manifest_hash": "",
        "nodes": [node("Make", json!([]), audio.clone(), false), node("Save", audio, json!([]), true), node("Other", json!([]), json!([{"name": "n", "ty": "Int"}]), false)],
    });
    let doc = json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000003", "meta": {"title": "Stream"},
        "nodes": {
            "make": {"type": "test.stream@1.0/Make", "inputs": {}},
            "save": {"type": "test.stream@1.0/Save", "inputs": {"sound": {"from": "make:sound"}}},
            "other": {"type": "test.stream@1.0/Other", "inputs": {}},
        },
        "layout": {"root": {"nodes": {"make": {"pos": [0, 0]}, "save": {"pos": [420, 0]}, "other": {"pos": [840, 0]}}}},
    });
    open(dir.write("stream.graft", &doc), dir.write("manifest.json", &manifest), WidgetSet::Rem, cx)
}

/// The heights of what the three cards show under their rows.
fn heights(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> [f32; 3] {
    frames(canvas, cx);
    canvas.read_with(cx, |v, _| {
        let graph = v.shared.graph.borrow();
        ["make", "save", "other"].map(|id| super::geometry::media_rect(&graph.nodes[graph.find(id).expect("on screen") as usize]).map_or(0.0, |r| r.size.height))
    })
}

#[gpui_kit::test]
fn what_a_node_streams_shows_on_its_card(cx: &mut TestAppContext) {
    let dir = Dir::new("stream");
    let (canvas, cx) = window(&dir, cx);
    let job = JobId("j1".into());
    let tell = |event: RunEvent, cx: &mut VisualTestContext| {
        canvas.update(cx, |v, _| v.runs.apply(&event));
        heights(&canvas, cx)
    };
    let state = |state| RunEvent::NodeState { job: job.clone(), node: "make".into(), state };
    let running = || state(NodeRunState::Running { step: 0, total: 0, activity: String::new() });
    let text = |text: &str| RunEvent::NodeText { job: job.clone(), node: "make".into(), port: "text".into(), text: text.into() };
    let picture = |index: u32| RunEvent::NodeImage { job: job.clone(), node: "make".into(), port: "pictures".into(), index, width: 4, height: 2, rgb: vec![200; 24] };
    let sound = || RunEvent::NodeAudio { job: job.clone(), node: "make".into(), port: "sound".into(), sample_rate: 8000, channels: 1, pcm: vec![0; 4 * 800] };

    tell(RunEvent::JobStarted { job: job.clone() }, cx);
    assert_eq!(tell(running(), cx), [0.0; 3], "nothing streamed yet");
    let one = tell(text("one line"), cx);
    assert!(one[0] > 0.0 && one[1..] == [0.0; 2], "{one:?}");
    let two = tell(text("\nand another"), cx);
    assert!(two[0] > one[0], "the card grows with the text: {one:?} {two:?}");
    let shown = tell(picture(0), cx);
    assert!(shown[0] > two[0] + 50.0, "a picture above the text: {two:?} {shown:?}");
    assert!(tell(picture(1), cx)[0] > shown[0], "the second picture says how many there were");
    let heard = tell(sound(), cx);
    assert!(heard[0] > shown[0] + 50.0 && heard[1] > 0.0 && heard[2] == 0.0, "a player on the node and on the one it feeds: {heard:?}");
    canvas.read_with(cx, |v, _| {
        let live = v.runs.live_any(&["make".into()]).expect("a stream");
        assert_eq!((live.texts.len(), live.texts[0].1.as_str(), live.pictures), (1, "one line\nand another", 2));
        assert_eq!(live.sound.as_ref().map(|s| s.samples.len()), Some(800));
    });
    assert_eq!(tell(state(NodeRunState::Done { ms: 5 }), cx)[0], heard[0], "it stays after the node is done");

    assert_eq!(tell(running(), cx), [0.0; 3], "a node that starts over starts with nothing");
    assert!(tell(text("again"), cx)[0] > 0.0);
    assert_eq!(tell(RunEvent::JobStarted { job: JobId("j2".into()) }, cx), [0.0; 3], "the next run starts empty");
}

/// The sound of a node that hears the listener plays by itself, from the canvas's own player, which the card shows; the
/// output node it feeds waits for Play. It stays, cut off, with Save take.
#[gpui_kit::test]
fn a_live_take_plays_on_the_card_of_its_node_only(cx: &mut TestAppContext) {
    let dir = Dir::new("live-take");
    let (canvas, cx) = window(&dir, cx);
    let job = JobId("j1".into());
    let tell = |event: RunEvent, cx: &mut VisualTestContext| {
        canvas.update(cx, |v, cx| v.on_run_event(&event, cx));
        heights(&canvas, cx)
    };
    let sound = || RunEvent::NodeAudio { job: job.clone(), node: "make".into(), port: "sound".into(), sample_rate: 8000, channels: 1, pcm: vec![0; 4 * 8000] };
    tell(RunEvent::JobStarted { job: job.clone() }, cx);
    tell(RunEvent::NodeLive { job: job.clone(), node: "make".into() }, cx);
    let shown = tell(sound(), cx);
    assert!(shown[0] > 50.0 && shown[1] > 50.0, "{shown:?}");
    let playing = |cx: &mut VisualTestContext| {
        canvas.read_with(cx, |v, cx| {
            let graph = v.shared.graph.borrow();
            ["make", "save"].map(|id| {
                let host = v.media_slots.host(graph.find(id).expect("on screen")).expect("a slot").read(cx);
                host.audio_player().map(|p| p.read(cx).state())
            })
        })
    };
    assert_eq!(playing(cx), [Some(AudioState::Playing), Some(AudioState::Ready)]);
    let take = canvas.read_with(cx, |v, _| v.live_takes.player(&job, &["make".into()]).cloned()).expect("a take");
    take.update(cx, |p, cx| p.set_visible(false, cx));
    assert_eq!(playing(cx)[0], Some(AudioState::Playing), "out of view it plays on");

    tell(RunEvent::NodeState { job: job.clone(), node: "make".into(), state: NodeRunState::Failed { message: "the worker stopped".into() } }, cx);
    assert!(take.read_with(cx, |p, _| p.can_save_take() && p.duration() == 1.0));
    canvas.update(cx, |v, cx| v.on_run_event(&RunEvent::JobStarted { job: JobId("j2".into()) }, cx));
    assert_eq!(take.read_with(cx, |p, _| p.state()), AudioState::Paused, "a new run ends it");
    assert!(canvas.read_with(cx, |v, _| v.live_takes.player(&job, &["make".into()]).is_none()));
}
