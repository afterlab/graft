//! The picker: what it lists for an input and in which order, the keyboard, and long lists.

use super::*;
use core::prelude::v1::test;
use gpui_kit::VisualTestContext;
use graft_core::InstalledModels;
use serde_json::json;

use crate::models::library::catalog::tests::declared;

fn row(kind: &str, name: &str) -> Row {
    let entry = json!({"path": format!("/models/{name}"), "name": name, "size": 1_000_000, "mtime_ns": 0,
        "sha256": "ab".repeat(32), "format": "safetensors", "detected": {"kind": kind, "rule": "a test"}});
    Row::new(serde_json::from_value(entry).expect("an entry"))
}

fn want(kind: &str, archs: &[&str], current: Option<&str>) -> Want {
    Want {
        kind: kind.to_owned(),
        archs: archs.iter().map(|a| a.to_string()).collect(),
        current: current.map(str::to_owned),
        folder: false,
    }
}

fn bridge(cx: &mut TestAppContext) -> Entity<EngineBridge> {
    cx.update(|cx| {
        gpui_kit::init(cx);
        theme::apply(cx);
        crate::mounts::install(cx);
        cx.new(|cx| EngineBridge::new(None, None, cx))
    })
}

fn names(picker: &ModelPicker) -> Vec<&str> {
    let rows = picker.visible.iter().map(|ix| &picker.rows[*ix]);
    rows.map(|r| r.leaf.trim_end_matches(".safetensors"))
        .collect()
}

/// The panel has a file once, a picker once for each architecture two plugins know it as.
#[test]
fn a_file_is_listed_under_each_architecture() {
    let dir = std::env::temp_dir().join(format!("graft-picker-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let header = br#"{"w":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&[0; 8]);
    std::fs::write(dir.join("net.safetensors"), file).expect("a file");
    let root = serde_json::from_value(json!({"path": dir})).expect("a root");
    let models = ModelRegistry::open(vec![root], dir.join("index.json")).expect("open");
    let rules = ["xx", "yy"].map(|arch| {
        let spec = json!({"kind": "net", "arch": arch, "tensors": [{"name": "w"}]});
        graft_registry::PluginModelRule {
            plugin: graft_types::PluginName::new(format!("acme.{arch}")),
            spec: serde_json::from_value(spec).expect("a rule"),
        }
    });
    models.set_plugin_rules(rules.to_vec());
    models.scan().expect("scan");
    let rows = snapshot(&models, None).0;
    let arch = |r: &Row| r.entry.detected.arch.as_ref().map(|a| a.to_string());
    assert_eq!(
        rows.iter().filter_map(arch).collect::<Vec<_>>(),
        ["xx", "yy"]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Arrows move the ring while the search keeps the keyboard, Return takes the file, a new look at the disk keeps the place.
#[gpui_kit::test]
fn it_works_with_the_keyboard(cx: &mut TestAppContext) {
    let bridge = bridge(cx);
    let files = || {
        ["a", "b", "c", "d"]
            .map(|n| row("vae", &format!("{n}.safetensors")))
            .to_vec()
    };
    let (picker, cx) = cx.add_window_view(|_, cx| {
        let mut p = ModelPicker::new(bridge, want("vae", &[], Some("b.safetensors")), cx);
        p.apply((files(), Vec::new()), cx);
        p
    });
    let taken = Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = taken.clone();
    cx.update(|_, cx| {
        cx.subscribe(&picker, move |_, event: &PickerEvent, _| {
            if let PickerEvent::Picked(entry) = event {
                seen.borrow_mut().push(entry.name.clone());
            }
        })
        .detach();
    });
    cx.run_until_parked();
    cx.simulate_keystrokes("enter down");
    picker.update(cx, |p, cx| {
        let mut more = files();
        more.insert(0, row("vae", "0.safetensors"));
        p.apply((more, Vec::new()), cx);
    });
    cx.simulate_keystrokes("enter down down down enter");
    cx.simulate_input("a.s");
    cx.simulate_keystrokes("enter");
    let taken = taken.borrow().clone();
    let names: Vec<&str> = taken.iter().map(|n| &n[..1]).collect();
    assert_eq!(names, ["b", "c", "d", "a"]);
}

/// Issue #150: a text encoder input lists the files of its family, and nothing else when there is none.
#[gpui_kit::test]
fn it_lists_only_what_its_input_takes(cx: &mut TestAppContext) {
    let bridge = bridge(cx);
    let typed = |kind: &str, name: &str, subtype: Option<&str>| {
        let mut row = row(kind, name);
        row.entry.detected.subtype = subtype.map(str::to_owned);
        row
    };
    let files = || {
        vec![
            typed("text_encoder", "clip_l.safetensors", Some("clip_l")),
            typed("text_encoder", "t5xxl.safetensors", Some("t5xxl")),
            typed("text_encoder", "qwen_3_4b.safetensors", Some("qwen3_4b")),
            row("lora", "two.safetensors"),
        ]
    };
    let mut shown = |kind: &str, archs: &[&str], rows: Vec<Row>| {
        let picker = cx.new(|cx| ModelPicker::new(bridge.clone(), want(kind, archs, None), cx));
        picker.update(cx, |p, cx| {
            p.apply((rows, Vec::new()), cx);
            names(p).into_iter().map(str::to_owned).collect::<Vec<_>>()
        })
    };
    let annotators = vec![
        typed("annotator", "hed.pth", Some("hed")),
        typed("annotator", "mlsd.pth", Some("mlsd")),
        typed("annotator", "mine.pth", None),
    ];
    assert_eq!(
        shown("annotator", &["mlsd"], annotators),
        ["mlsd.pth", "mine.pth"],
        "an annotator nobody can name may be the right one"
    );
    assert!(shown("text_encoder", &["qwen3vl_8b"], files()).is_empty());
    assert_eq!(
        shown("text_encoder", &["qwen3_4b", "qwen3_8b"], files()),
        ["qwen_3_4b"]
    );
    let lora = vec![row("lora", "two.safetensors")];
    assert!(
        shown("text_encoder", &[], lora).is_empty(),
        "other kinds are never offered"
    );
}

/// The ones used last are on top of a long list, what Graft cannot load is at its end, and under it is what can be
/// downloaded: the best for this PC first, and not more than a few.
#[gpui_kit::test]
fn the_used_ones_come_first_and_downloads_last(cx: &mut TestAppContext) {
    let bridge = bridge(cx);
    let shelf = cx.update(|cx| shelf::of(&bridge, cx));
    let catalog = crate::models::library::catalog::tests::all();
    let used = |name: &str, at: u64| graft_core::InstalledFile {
        path: format!("/models/{name}.safetensors").into(),
        last_used_ms: Some(at),
        ..Default::default()
    };
    let all = InstalledModels {
        files: vec![used("c", 10), used("e", 20)],
        ..Default::default()
    };
    shelf.update(cx, |s, cx| s.preset(catalog, all, cx));
    let picker = cx.new(|cx| ModelPicker::new(bridge, want("vae", &[], None), cx));
    let letters = ["a", "b", "c", "d", "e", "f", "g"];
    let mut rows = letters
        .map(|n| row("vae", &format!("{n}.safetensors")))
        .to_vec();
    rows[0].entry.detected.unsupported = Some("too old".into());
    // "photo-big" is the file of a first choice (the cards of the tests).
    let sizes = [("w", 5), ("x", 4), ("y", 3), ("z", 2), ("photo-big", 9)];
    let mut offers = sizes.map(|(id, bytes)| declared(id, "vae", bytes)).to_vec();
    offers.push(declared("other", "lora", 1));
    offers.push(declared("here", "vae", 1));
    offers[6].installed = Some("here".into());
    picker.update(cx, |p, cx| {
        p.apply((rows, offers), cx);
        assert_eq!(names(p), ["e", "c", "b", "d", "f", "g", "a"]);
        let lines: Vec<String> = (p.lines.iter())
            .map(|l| match l {
                Line::Heading(title) => format!("# {title}"),
                Line::Files(r) => names(p)[r.start].to_owned(),
                Line::Offer(at) => format!("get {}", p.declared[p.offered[*at]].model.id),
                Line::More(n) => format!("{n} more"),
            })
            .collect();
        let end = [
            "# To download",
            "get photo-big",
            "get z",
            "get y",
            "get x",
            "1 more",
        ];
        assert_eq!(lines[..3], ["# Used last", "e", "c"]);
        assert_eq!(lines[3], "# Fits here");
        assert_eq!(lines[9..], end);
        // The ring goes on from the files to the downloads.
        assert_eq!((p.stops(), p.cursor), (11, Some(0)));
        p.go(Go::Last, cx);
        assert_eq!(p.cursor, Some(10));
    });
}

/// When a run used what is known a moment after the list opened: the order changes, the ring stays on its file.
#[gpui_kit::test]
fn the_ring_stays_on_the_file_in_use(cx: &mut TestAppContext) {
    let bridge = bridge(cx);
    let shelf = cx.update(|cx| shelf::of(&bridge, cx));
    let want = want("vae", &[], Some("a.safetensors"));
    let picker = cx.new(|cx| ModelPicker::new(bridge, want, cx));
    let letters = ["a", "b", "c", "d", "e", "f", "g"];
    let rows = letters.map(|n| row("vae", &format!("{n}.safetensors")));
    picker.update(cx, |p, cx| p.apply((rows.to_vec(), Vec::new()), cx));
    let used = graft_core::InstalledFile {
        path: "/models/e.safetensors".into(),
        last_used_ms: Some(20),
        ..Default::default()
    };
    let all = InstalledModels {
        files: vec![used],
        ..Default::default()
    };
    shelf.update(cx, |s, cx| s.preset(Default::default(), all, cx));
    cx.run_until_parked();
    picker.read_with(cx, |p, _| {
        assert_eq!(names(p)[..2], ["e", "a"]);
        assert_eq!(p.cursor, Some(1));
    });
}

#[gpui_kit::test]
fn it_is_as_high_as_its_list(cx: &mut TestAppContext) {
    let bridge = bridge(cx);
    let mut high = |count: usize| {
        let bridge = bridge.clone();
        let rows = (0..count)
            .map(|i| row("vae", &format!("{i}.safetensors")))
            .collect();
        let (_, cx) = cx.add_window_view(|window, cx| {
            let picker = cx.new(|cx| ModelPicker::new(bridge, want("vae", &[], None), cx));
            picker.update(cx, |p, cx| p.apply((rows, Vec::new()), cx));
            struct Frame(Entity<ModelPicker>);
            impl Render for Frame {
                fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                    crate::models::picker_popover(&self.0, Point::default(), |_, _| {})
                }
            }
            let frame = cx.new(|_| Frame(picker));
            gpui_kit::component::Root::new(frame, window, cx)
        });
        cx.simulate_resize(size(px(900.0), px(900.0)));
        cx.run_until_parked();
        let last = cx.debug_bounds("pick-file-1").is_some();
        let frame = cx.debug_bounds("model-picker-box").expect("it is drawn");
        // The way to the library stays in the frame under a long list.
        let library = cx.debug_bounds("picker-library").expect("it is drawn");
        assert!(library.bottom() <= frame.bottom(), "{library:?} {frame:?}");
        (frame.size.height, last)
    };
    let most = theme::px_size(tk::Size::ModelsDetailHeight);
    let (small, drawn) = high(2);
    assert!(drawn && small < most / 2.0, "{small:?}");
    let (large, drawn) = high(100);
    assert!(drawn && (large - most).abs() < px(1.0), "{large:?}");
}

/// The lists of a model and of a LoRA (as a list and as a grid): the wheel and the keys reach the last file.
#[gpui_kit::test]
fn the_last_file_of_a_long_list_is_reached(cx: &mut TestAppContext) {
    let bridge = bridge(cx);
    for kind in ["checkpoint", "lora"] {
        let rows = || (0..200).map(|i| row(kind, &format!("file {i:03}.safetensors")));
        let picked = Rc::new(std::cell::RefCell::new(None));
        let heard = picked.clone();
        let mut made = None;
        let given = bridge.clone();
        let (_, cx) = cx.add_window_view(|window, cx| {
            let want = want(kind, &[], Some("file 100.safetensors"));
            let picker = cx.new(|cx| ModelPicker::new(given, want, cx));
            picker.update(cx, |p, cx| p.apply((rows().collect(), Vec::new()), cx));
            cx.subscribe(&picker, move |_, _, e: &PickerEvent, _| {
                if let PickerEvent::Picked(entry) = e {
                    *heard.borrow_mut() = Some(entry.name.clone());
                }
            })
            .detach();
            made = Some(picker.clone());
            gpui_kit::component::Root::new(picker, window, cx)
        });
        let picker = made.expect("a picker");
        cx.simulate_resize(size(px(520.0), px(480.0)));
        // Opened in a window of this size.
        picker.update(cx, |p, _| p.keep_ring(None));
        let grids: &[bool] = if kind == "lora" {
            &[false, true]
        } else {
            &[false]
        };
        for grid in grids {
            cx.update(|_, cx| lora::set_grid(*grid, cx));
            let settle = |cx: &mut VisualTestContext| {
                for _ in 0..3 {
                    cx.update(|window, _| window.refresh());
                    cx.run_until_parked();
                }
            };
            settle(cx);
            let at = picker.read_with(cx, |p, _| p.cursor);
            assert_eq!(at, Some(100), "on the one in use");
            assert!(cx.debug_bounds("pick-file-100").is_some(), "{kind} {grid}");
            for _ in 0..800 {
                cx.simulate_event(gpui_kit::ScrollEvent {
                    position: point(px(200.0), px(300.0)),
                    delta: gpui_kit::ScrollDelta::Lines(point(0.0, -3.0)),
                    ..Default::default()
                });
            }
            settle(cx);
            assert!(
                cx.debug_bounds("pick-file-199").is_some(),
                "{kind} {grid}, wheel"
            );
            cx.simulate_keystrokes("home");
            settle(cx);
            assert!(cx.debug_bounds("pick-file-0").is_some());
            cx.simulate_keystrokes("end enter");
            settle(cx);
            assert!(cx.debug_bounds("pick-file-199").is_some());
            assert_eq!(picked.take().as_deref(), Some("file 199.safetensors"));
            cx.simulate_keystrokes("home");
            let down = "down ".repeat(if *grid { 70 } else { 199 });
            cx.simulate_keystrokes(down.trim());
            settle(cx);
            let line = picker.read_with(cx, |p, _| {
                (p.cursor.unwrap_or(0) / p.columns, 199 / p.columns)
            });
            assert_eq!(line.0, line.1);
            picker.update(cx, |p, _| p.keep_ring(None));
        }
    }
}

/// A LoRA with what its notes say, in a folder of its own.
fn noted(name: &str, words: &str) -> (std::path::PathBuf, Arc<ModelRegistry>) {
    let dir = std::env::temp_dir().join(format!("graft-notes-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a folder");
    let header =
        br#"{"lora_unet_a.lora_down.weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&[0; 8]);
    std::fs::write(dir.join("style.safetensors"), file).expect("a file");
    std::fs::write(
        dir.join("style.json"),
        format!(r#"{{"activation text": "{words}"}}"#),
    )
    .expect("notes");
    let root = serde_json::from_value(json!({"path": dir, "kind": "lora"})).expect("a root");
    let models = ModelRegistry::open(vec![root], dir.join(".index.json")).expect("open");
    models.scan().expect("scan");
    (dir, Arc::new(models))
}

/// The notes of the files are read when the list opens and when the model folders changed, never for a line drawn.
#[gpui_kit::test]
fn the_notes_of_a_lora_are_not_asked_of_the_disk_for_a_drawing(cx: &mut TestAppContext) {
    use graft_registry::sidecar::disk_questions;
    let (dir, models) = noted("draw", "sunlit");
    let (feed, events) = async_channel::unbounded();
    let bridge = cx.update(|cx| {
        gpui_kit::init(cx);
        theme::apply(cx);
        crate::mounts::install(cx);
        cx.new(|cx| EngineBridge::new(None, Some(events), cx))
    });
    let mut made = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let picker = cx.new(|cx| ModelPicker::new(bridge, want("lora", &[], None), cx));
        picker.update(cx, |p, cx| {
            p.registry = Some(models.clone());
            let before = disk_questions();
            p.apply(snapshot(&models, None), cx);
            assert_eq!(disk_questions(), before, "the window waits for no notes");
        });
        made = Some(picker.clone());
        gpui_kit::component::Root::new(picker, window, cx)
    });
    let picker = made.expect("a picker");
    cx.simulate_resize(size(px(900.0), px(900.0)));
    cx.run_until_parked();
    let found = |word: &str, cx: &mut VisualTestContext| {
        picker.update(cx, |p, cx| p.searched(word.to_owned(), cx));
        picker.read_with(cx, |p, _| names(p).len())
    };
    assert_eq!(found("sunlit", cx), 1, "found by its trigger word");
    for grid in [false, true] {
        cx.update(|_, cx| lora::set_grid(grid, cx));
        let before = disk_questions();
        for _ in 0..3 {
            picker.update(cx, |_, cx| cx.notify());
            cx.run_until_parked();
            cx.update(|window, cx| window.draw(cx).clear(cx));
        }
        assert_eq!(
            disk_questions(),
            before,
            "grid {grid}: a drawing asked the disk"
        );
    }

    std::fs::write(
        dir.join("style.json"),
        r#"{"activation text": "moonlit night"}"#,
    )
    .expect("notes");
    feed.send_blocking(EngineEvent::ModelsChanged)
        .expect("sent");
    cx.run_until_parked();
    assert_eq!(
        found("moonlit", cx),
        1,
        "a changed note shows after the event"
    );
    assert_eq!(found("sunlit", cx), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
