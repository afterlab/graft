//! `view_result` on real files: what is seen is compared with the pixels that were written. With GRAFT_LOOK_DIR set the
//! pictures are kept there, to be looked at.

use graft_core::{
    ApprovalDecision, ApprovalKind, Config, EngineApi, EngineEvent, JobId, LocalEngine,
    records::Kept,
};
use graft_mcp::{
    assets::{Access, Reader},
    call::{Call, Caller},
    call_tool,
};
use image::{DynamicImage, GenericImageView, Rgb, RgbImage, Rgba, RgbaImage};
use rmcp::model::ContentBlock;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex},
};

struct Nobody;

#[async_trait::async_trait]
impl Caller for Nobody {
    fn name(&self) -> String {
        "helper".into()
    }
    fn wants_progress(&self) -> bool {
        false
    }
    async fn progress(&self, _: f64, _: Option<f64>, _: String) {}
    async fn cancelled(&self) {
        std::future::pending::<()>().await;
    }
}

struct App {
    dir: PathBuf,
    local: Arc<LocalEngine>,
    engine: Arc<dyn EngineApi>,
    access: Access,
    asked: Arc<Mutex<Vec<ApprovalKind>>>,
    yes: Arc<Mutex<bool>>,
}

impl Drop for App {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl App {
    fn start(name: &str, reader: Reader) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-look-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("outputs")).unwrap();
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            ..Config::defaults()
        };
        let local = LocalEngine::start(config, false).unwrap();
        let asked: Arc<Mutex<Vec<ApprovalKind>>> = Arc::default();
        let yes = Arc::new(Mutex::new(false));
        let (events, person, log, say) =
            (local.subscribe(), local.clone(), asked.clone(), yes.clone());
        tokio::spawn(async move {
            while let Ok(e) = events.recv().await {
                let EngineEvent::ApprovalRequested { req } = e else {
                    continue;
                };
                let answer = match *say.lock().unwrap() {
                    true => ApprovalDecision::Approved { remember: false },
                    false => ApprovalDecision::Denied { reason: None },
                };
                log.lock().unwrap().push(req.kind);
                // The question is told a moment before it can be answered.
                for _ in 0..500 {
                    if person.resolve_approval(&req.id, answer.clone()) {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                }
            }
        });
        Self {
            engine: local.clone(),
            local,
            dir,
            access: Access::new(reader),
            asked,
            yes,
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join("outputs").join(name)
    }

    /// The record of a run that saved this file; `more` changes it.
    fn keep(&self, job: &str, name: &str, more: impl FnOnce(&mut Value)) -> String {
        let path = self.path(name);
        let plain = |name: &str| format!("graft.std@1.0/{name}");
        let mut record = json!({
            "format": "graft.manifest", "version": 1, "job": job, "created": "2027-01-01T00:00:00Z",
            "app": {"version": "0.1.6", "os": "linux"},
            "graph": {"format": "graft.graph", "version": 1, "id": "g", "meta": {"title": "Fox"}, "nodes": {
                "make": {"type": plain("StringConcat"), "inputs": {"prompt": {"value": "a red fox in snow"}, "steps": {"value": 20}}},
                "save": {"type": plain("PreviewText"), "inputs": {"text": {"from": "make:value"}}},
            }},
            "seeds": {"make": 7}, "models": [{"name": "fox.safetensors", "kind": "checkpoint"}], "plugins": [],
            "workers": [], "outputs": [{"node": "save", "port": "images", "index": 0, "file": name, "sha256": ""}],
            "timings": {"total_ms": 12300, "nodes": {"make": 12000}}, "cache": {"hits": 0, "misses": 2},
        });
        more(&mut record);
        let sha = graft_core::types::fs_util::sha256_file(&path, None).unwrap();
        let kept = [Kept {
            path: &path,
            sha256: &sha,
        }];
        let records = self.local.records();
        records.keep(job, &record.to_string(), &kept).unwrap();
        path.to_str().unwrap().to_owned()
    }

    fn picture(&self, job: &str, picture: &RgbImage) -> String {
        let name = format!("{job}.png");
        picture.save(self.path(&name)).unwrap();
        self.keep(job, &name, |_| {})
    }

    fn call(&self) -> Call<'_> {
        Call {
            engine: &self.engine,
            caller: &Nobody,
            attached: true,
            doc: None,
            turn: None,
            assets: &self.access,
        }
    }

    /// The answer and its picture; `name`: how it is kept to be looked at.
    async fn look(&self, name: &str, args: Value) -> (Value, Option<DynamicImage>) {
        let reply = call_tool(&self.call(), "view_result", args.as_object().cloned())
            .await
            .unwrap();
        let reply = reply.unwrap_or_else(|no| panic!("{name}: {:?}", no.content));
        let ContentBlock::Text(text) = &reply.content[0] else {
            panic!("no text");
        };
        let picture = reply.content.get(1).map(|b| {
            let ContentBlock::Image(i) = b else {
                panic!("no picture");
            };
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&i.data)
                .unwrap();
            if let Some(dir) = std::env::var_os("GRAFT_LOOK_DIR") {
                let ending = i.mime_type.rsplit('/').next().unwrap();
                std::fs::write(Path::new(&dir).join(format!("{name}.{ending}")), &bytes).unwrap();
            }
            image::load_from_memory(&bytes).unwrap()
        });
        (serde_json::from_str(&text.text).unwrap(), picture)
    }

    async fn no(&self, args: Value) -> String {
        let reply = call_tool(&self.call(), "view_result", args.as_object().cloned())
            .await
            .unwrap();
        let Err(no) = reply else {
            panic!("{args} was not refused");
        };
        let ContentBlock::Text(text) = &no.content[0] else {
            panic!("no text");
        };
        text.text.clone()
    }
}

/// Every pixel says where it is.
fn mapped(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        Rgb([
            (x % 251) as u8,
            (y % 241) as u8,
            ((x / 64 + y / 64) % 2 * 200) as u8,
        ])
    })
}

fn near(a: [u8; 3], b: [u8; 3], by: i32) -> bool {
    a.iter()
        .zip(b)
        .all(|(a, b)| (i32::from(*a) - i32::from(b)).abs() <= by)
}

fn rgb(p: &DynamicImage, x: u32, y: u32) -> [u8; 3] {
    let Rgba([r, g, b, _]) = p.get_pixel(x, y);
    [r, g, b]
}

#[tokio::test(flavor = "multi_thread")]
async fn one_picture_is_shown_whole_and_a_part_of_it_pixel_by_pixel() {
    let app = App::start("one", Reader::Here);
    let whole = mapped(2048, 1024);
    let path = app.picture("j1", &whole);
    let (told, seen) = app.look("one", json!({"of": [path]})).await;
    let (one, seen) = (&told["results"][0], seen.unwrap());
    assert_eq!(told["size"], json!([1568, 784]));
    assert_eq!(seen.dimensions(), (1568, 784));
    assert_eq!(one["scale"], 0.766);
    assert_eq!(
        (&one["width"], &one["height"]),
        (&json!(2048), &json!(1024))
    );
    assert_eq!(one["run_ms"], 12300);
    assert_eq!(one["prompts"][0]["text"], "a red fox in snow");
    assert_eq!(one["seeds"], json!({"make": 7}));
    assert_eq!(one["models"], json!(["fox.safetensors"]));
    assert!(one.get("settings").is_none() && one.get("take_over").is_none());
    // At full size each pixel is the one of the file.
    let (told, seen) = app
        .look("crop", json!({"of": [path], "crop": [0.25, 0.5, 0.5, 0.5]}))
        .await;
    let seen = seen.unwrap();
    assert_eq!(
        (seen.dimensions(), &told["results"][0]["scale"]),
        ((1024, 512), &json!(1.0))
    );
    for (x, y) in [(0, 0), (1023, 511), (300, 77)] {
        assert_eq!(rgb(&seen, x, y), whole.get_pixel(512 + x, 512 + y).0);
    }
    // A small part is drawn larger in whole steps: each pixel is a square.
    let (told, seen) = app
        .look(
            "small",
            json!({"of": [path], "crop": [0.0, 0.0, 0.03125, 0.0625]}),
        )
        .await;
    let seen = seen.unwrap();
    assert_eq!(
        (seen.dimensions(), &told["results"][0]["scale"]),
        ((512, 512), &json!(8.0))
    );
    for (x, y) in [(0, 0), (7, 7), (8, 0), (511, 300)] {
        assert_eq!(rgb(&seen, x, y), whole.get_pixel(x / 8, y / 8).0);
    }
    // No more than it may have.
    let (_, seen) = app
        .look("narrow", json!({"of": [path], "max_side": 64}))
        .await;
    assert_eq!(seen.unwrap().dimensions(), (64, 32));
}

#[tokio::test(flavor = "multi_thread")]
async fn nine_pictures_stand_side_by_side_under_their_numbers() {
    let app = App::start("nine", Reader::Here);
    let colour = |i: u32| Rgb([(i * 25) as u8, 90, (250 - i * 25) as u8]);
    let paths: Vec<String> = (0..9)
        .map(|i| {
            app.picture(
                &format!("j{i}"),
                &RgbImage::from_pixel(1024, 1024, colour(i)),
            )
        })
        .collect();
    let (told, seen) = app.look("nine", json!({"of": paths})).await;
    let seen = seen.unwrap();
    let [w, h] = [0, 1].map(|i| told["size"][i].as_u64().unwrap() as u32);
    assert_eq!(seen.dimensions(), (w, h));
    assert!(w <= 1568 && h <= 1568 && w > 1400, "{w}x{h}");
    for i in 0..9 {
        let one = &told["results"][i as usize];
        assert_eq!(one["number"], i + 1);
        let (x, y) = (w * (2 * (i % 3) + 1) / 6, h * (2 * (i / 3) + 1) / 6);
        assert_eq!(rgb(&seen, x, y), colour(i).0, "{i}");
    }
    // The same part of two sizes is drawn equally large.
    let large = app.picture("large", &RgbImage::from_pixel(1024, 1024, colour(1)));
    let small = app.picture("little", &RgbImage::from_pixel(256, 256, colour(2)));
    let of = json!({"of": [large, small], "crop": [0.25, 0.25, 0.5, 0.5]});
    let (told, _) = app.look("sizes", of).await;
    let scale = |i: usize| told["results"][i]["scale"].as_f64().unwrap();
    assert_eq!(scale(1), scale(0) * 4.0);
    // Ten are refused before anything is read.
    assert!(
        app.no(json!({"of": vec!["output:1"; 10]}))
            .await
            .contains("1 to 9")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn jpeg_and_webp_are_shown_and_what_is_see_through_has_a_checkerboard() {
    let app = App::start("kinds", Reader::Here);
    let picture = mapped(200, 100);
    let mut of = Vec::new();
    for (job, name) in [("j1", "a.jpg"), ("j2", "b.webp")] {
        picture.save(app.path(name)).unwrap();
        of.push(app.keep(job, name, |_| {}));
    }
    let (told, seen) = app.look("kinds", json!({"of": [of[0]]})).await;
    assert_eq!(told["results"][0]["mime"], "image/jpeg");
    assert_eq!(told["results"][0]["scale"], 3.0);
    assert!(near(
        rgb(&seen.unwrap(), 151, 151),
        picture.get_pixel(50, 50).0,
        24
    ));
    let (_, seen) = app.look("webp", json!({"of": [of[1]]})).await;
    assert_eq!(rgb(&seen.unwrap(), 151, 151), picture.get_pixel(50, 50).0);
    // Half of it is a green that nobody sees.
    let cut = RgbaImage::from_fn(600, 600, |x, _| match x < 300 {
        true => Rgba([0, 255, 0, 0]),
        false => Rgba([200, 30, 40, 255]),
    });
    cut.save(app.path("cut.png")).unwrap();
    let cut = app.keep("j3", "cut.png", |_| {});
    let (told, seen) = app.look("cut", json!({"of": [cut], "max_side": 301})).await;
    let seen = seen.unwrap();
    assert_eq!(told["results"][0]["see_through"], true);
    for x in 0..301 {
        let [r, g, b] = rgb(&seen, x, 5);
        assert!(g <= r.max(b) + 2, "a green rim at {x}: {r} {g} {b}");
    }
    assert_ne!(rgb(&seen, 2, 2), rgb(&seen, 14, 2), "the squares");
}

#[tokio::test(flavor = "multi_thread")]
async fn what_cannot_be_seen_is_told_and_the_rest_is_shown() {
    let app = App::start("broken", Reader::Here);
    let good = app.picture("j1", &mapped(64, 64));
    std::fs::write(app.path("bad.png"), "no picture").unwrap();
    let bad = app.keep("j2", "bad.png", |_| {});
    std::fs::write(app.path("thing.glb"), "glTF").unwrap();
    let thing = app.keep("j3", "thing.glb", |_| {});
    let (told, seen) = app.look("broken", json!({"of": [bad, good, thing]})).await;
    assert!(seen.is_some());
    let why = |i: usize| {
        told["results"][i]["not_shown"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };
    assert!(why(0).contains("cannot be read as a picture"), "{}", why(0));
    assert!(why(1).is_empty() && why(2).contains("only facts"));
    let (_, none) = app.look("none", json!({"of": [thing]})).await;
    assert!(none.is_none());
    // A file larger than any picture may be: it is not read at all.
    let big = std::fs::File::create(app.path("big.png")).unwrap();
    big.set_len(65 << 20).unwrap();
    drop(big);
    let big = app.keep("j4", "big.png", |_| {});
    let (told, _) = app.look("big", json!({"of": [big]})).await;
    let why = told["results"][0]["not_shown"].as_str().unwrap();
    assert!(why.contains("up to"), "{why}");
    // Arguments that mean nothing here are not passed over.
    assert!(
        app.no(json!({"of": [good], "at": 1}))
            .await
            .contains("films")
    );
    assert!(
        app.no(json!({"of": [good], "offset": 5}))
            .await
            .contains("text")
    );
    let outside = app.dir.join("outside.png");
    std::fs::copy(&good, &outside).unwrap();
    assert!(
        app.no(json!({"of": [outside]}))
            .await
            .contains("list_outputs")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_text_comes_in_pages_that_make_it_whole() {
    let app = App::start("text", Reader::Here);
    let text: String = (0..9_000).map(|i| format!("{i} żółw 🦊\r\n")).collect();
    std::fs::write(app.path("long.txt"), &text).unwrap();
    let path = app.keep("j1", "long.txt", |_| {});
    let (mut whole, mut offset, mut pages) = (String::new(), 0, 0);
    loop {
        let (told, none) = app
            .look("text", json!({"of": [path], "offset": offset}))
            .await;
        assert!(none.is_none());
        let page = &told["results"][0]["text"];
        assert_eq!(page["chars"], text.chars().count());
        whole.push_str(page["text"].as_str().unwrap());
        pages += 1;
        match page["next"].as_u64() {
            Some(next) => offset = next,
            None => break,
        }
    }
    assert!(pages > 3 && whole == text);
}

/// The values of a sweep with the edits that take one over, also inside a subgraph.
#[tokio::test(flavor = "multi_thread")]
async fn the_values_of_a_run_come_with_the_edits_that_take_them_over() {
    let app = App::start("values", Reader::Here);
    mapped(64, 64).save(app.path("a.png")).unwrap();
    let path = app.keep("j1", "a.png", |r| {
        let inner = r["graph"]["nodes"]["make"].clone();
        r["graph"]["subgraphs"] =
            json!({"sg": {"title": "S", "inputs": [], "outputs": [], "nodes": {"inner": inner}}});
        r["graph"]["nodes"]["group"] = json!({"type": "@sub/sg", "inputs": {}});
        r["graph"]["nodes"]["save"]["inputs"]["more"] = json!({"from": "group:x"});
        r["values"] = json!({"make:steps": 30, "group/inner:steps": 8, "gone/inner:steps": 1});
        r["cache"]["nodes"] = json!(["make"]);
    });
    let (told, _) = app
        .look("values", json!({"of": [path], "details": true}))
        .await;
    let one = &told["results"][0];
    assert_eq!(one["values"]["make:steps"], 30);
    let op = |scope: &str, to: &str, value: i32| json!({"op": "set_input", "scope": scope, "to": to, "value": value});
    assert_eq!(
        one["take_over"],
        json!([op("sg", "inner:steps", 8), op("root", "make:steps", 30)])
    );
    assert_eq!(one["settings"]["make:steps"], 20);
    assert_eq!(one["node_ms"], json!({"make": 12000}));
    assert_eq!(one["cached"], json!(["make"]));
}

/// A sound that says what is wrong with it: one second of silence in the middle, and a part that is cut off at the top.
fn sound(path: &Path) {
    let rate = 8_000u32;
    let mut data = Vec::new();
    for i in 0..rate * 4 {
        let t = f64::from(i) / f64::from(rate);
        let loud = match t {
            t if (1.0..2.0).contains(&t) => 0.0,
            t if t >= 3.0 => 1.6,
            _ => 0.4,
        };
        let wave = (t * 220.0 * std::f64::consts::TAU).sin() * loud;
        for side in [wave, wave * 0.5] {
            data.extend(((side.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
    }
    let mut wav = Vec::new();
    wav.extend(b"RIFF");
    wav.extend((36 + data.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend([1u16, 2].map(u16::to_le_bytes).concat());
    wav.extend([rate, rate * 4].map(u32::to_le_bytes).concat());
    wav.extend([4u16, 16].map(u16::to_le_bytes).concat());
    wav.extend(b"data");
    wav.extend((data.len() as u32).to_le_bytes());
    wav.extend(data);
    std::fs::write(path, wav).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sound_is_a_curve_with_its_silence_and_where_it_is_cut_off() {
    let app = App::start("sound", Reader::Here);
    sound(&app.path("a.wav"));
    let path = app.keep("j1", "a.wav", |_| {});
    let (told, seen) = app.look("sound", json!({"of": [path]})).await;
    let (one, seen) = (&told["results"][0], seen.unwrap());
    assert_eq!(one["duration_ms"], 4000);
    let sound = &one["sound"];
    assert_eq!(
        (&sound["channels"], &sound["sample_rate"]),
        (&json!(2), &json!(8000))
    );
    assert_eq!(sound["loudest_db"], 0.0);
    let silent = sound["silent"][0].as_array().unwrap();
    let at = |i: usize| silent[i].as_f64().unwrap();
    assert!(
        (at(0) - 1.0).abs() < 0.03 && (at(1) - 2.0).abs() < 0.03,
        "{silent:?}"
    );
    assert!(sound["cut_off"].as_u64().unwrap() > 100);
    assert!((sound["cut_off_at"].as_f64().unwrap() - 3.0).abs() < 0.03);
    assert!(seen.width() == 1568 && seen.height() > 300);
    app.look(
        "sound-part",
        json!({"of": [path], "crop": [0.74, 0, 0.02, 1]}),
    )
    .await;
    let picture = app.picture("j2", &mapped(640, 480));
    app.look("sound-and-picture", json!({"of": [path, picture, path]}))
        .await;
}

fn has_ffmpeg() -> bool {
    let there = Command::new("ffmpeg").arg("-version").output().is_ok();
    if !there {
        println!("skipped: no ffmpeg on this computer");
    }
    there
}

/// A film whose picture goes from black to white, with a name that looks like an option.
fn film(path: &Path, size: &str) {
    let source = format!("color=black:s={size}:r=10:d=3,geq=lum='16+N*7':cb=128:cr=128");
    let made = Command::new("ffmpeg")
        .args([
            "-v", "error", "-y", "-f", "lavfi", "-i", &source, "-pix_fmt", "yuv420p",
        ])
        .arg(path)
        .status();
    assert!(made.unwrap().success());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_film_is_shown_at_six_moments_or_at_one() {
    if !has_ffmpeg() {
        return;
    }
    let app = App::start("film", Reader::Here);
    film(&app.path("a b.mp4"), "320x180");
    let path = app.keep("j1", "a b.mp4", |_| {});
    let (told, seen) = app.look("film", json!({"of": [path]})).await;
    let (one, seen) = (&told["results"][0], seen.unwrap());
    assert_eq!(
        (&one["duration_ms"], &one["width"]),
        (&json!(3000), &json!(320))
    );
    let at = one["at"].as_array().unwrap();
    assert_eq!((at.len(), at[0].as_f64()), (6, Some(0.0)));
    assert!(at[5].as_f64().unwrap() > 2.8);
    // From dark to light.
    assert_eq!(seen.dimensions(), (1290, 1172), "two in a row, three rows");
    let first = rgb(&seen, 30, 60)[0];
    let last = rgb(&seen, seen.width() - 30, seen.height() - 30)[0];
    assert!(first < 20 && last > 200, "{first} {last}");
    let (told, seen) = app
        .look(
            "moment",
            json!({"of": [path], "at": 1.5, "crop": [0.5, 0.5, 0.5, 0.5]}),
        )
        .await;
    assert_eq!(told["results"][0]["at"], json!([1.5]));
    let middle = rgb(&seen.unwrap(), 100, 100)[0];
    assert!((90..150).contains(&middle), "{middle}");
    let (told, none) = app.look("late", json!({"of": [path], "at": 9})).await;
    assert!(
        none.is_none()
            && told["results"][0]["not_shown"]
                .as_str()
                .unwrap()
                .contains("3.00 s long")
    );
    // Two films: a row each, the same moments below each other.
    film(&app.path("b.mp4"), "320x180");
    let other = app.keep("j2", "b.mp4", |_| {});
    let (told, _) = app.look("films", json!({"of": [path, other]})).await;
    assert_eq!(told["results"][0]["at"], told["results"][1]["at"]);
    assert_eq!(told["results"][0]["at"].as_array().unwrap().len(), 3);
}

/// A program of another vendor in the chat: its own results without a question, others after one that holds for the chat.
#[tokio::test(flavor = "multi_thread")]
async fn a_program_asks_once_before_it_sees_results_it_did_not_make() {
    let reader = Reader::Program {
        name: "Claude Agent".into(),
        company: "Anthropic".into(),
    };
    let app = App::start("program", reader);
    let path = app.picture("j1", &mapped(64, 64));
    let said = app.no(json!({"of": [path]})).await;
    assert!(said.starts_with("denied"), "{said}");
    // A no holds until the user's next message.
    app.no(json!({"of": [path]})).await;
    assert_eq!(app.asked.lock().unwrap().len(), 1);
    app.access.next_message();
    *app.yes.lock().unwrap() = true;
    for _ in 0..2 {
        let (_, seen) = app.look("program", json!({"of": [path]})).await;
        assert!(seen.is_some());
    }
    let asked = app.asked.lock().unwrap().clone();
    assert_eq!(asked.len(), 2);
    let ApprovalKind::ResultRead { agent, goes_to } = &asked[1] else {
        panic!("{asked:?}");
    };
    assert_eq!(
        (agent.as_str(), goes_to.as_deref()),
        ("Claude Agent", Some("Anthropic"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_is_not_asked_about_what_it_was_given_and_a_client_about_nothing() {
    let reader = Reader::Program {
        name: "Codex".into(),
        company: "OpenAI".into(),
    };
    let app = App::start("given", reader);
    let path = app.picture("j1", &mapped(64, 64));
    app.access.gave(Path::new(&path));
    assert!(app.look("given", json!({"of": [path]})).await.1.is_some());
    let client = App::start("client", Reader::Client);
    let path = client.picture("j1", &mapped(64, 64));
    assert!(
        client
            .look("client", json!({"of": [path]}))
            .await
            .1
            .is_some()
    );
    assert!(app.asked.lock().unwrap().is_empty() && client.asked.lock().unwrap().is_empty());
}

/// What was given under one name of its folder is known under the other.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_picture_given_by_another_name_of_its_folder_is_not_asked_about() {
    let reader = Reader::Program {
        name: "Codex".into(),
        company: "OpenAI".into(),
    };
    let app = App::start("two-names", reader);
    let path = app.picture("j1", &mapped(64, 64));
    std::os::unix::fs::symlink(app.dir.join("outputs"), app.dir.join("short")).unwrap();
    app.access.gave(&app.dir.join("short/j1.png"));
    let seen = app.look("two-names", json!({"of": [path]})).await.1;
    assert!(seen.is_some() && app.asked.lock().unwrap().is_empty());
}

/// A sheet with the picture of an asset in it: whoever is not on this PC gets it after the question, and a no leaves a grey
/// field under its number. The model on this PC is not asked.
#[tokio::test(flavor = "multi_thread")]
async fn a_picture_of_an_asset_keeps_its_question_in_a_sheet() {
    use graft_core::{
        AssetsExt,
        types::{FileInput, NewAsset},
    };
    let program = || Reader::Program {
        name: "Codex".into(),
        company: "OpenAI".into(),
    };
    let red = [220, 20, 30];
    for (i, (reader, yes)) in [
        (Reader::Here, false),
        (Reader::Client, false),
        (Reader::Client, true),
        (program(), false),
        (program(), true),
    ]
    .into_iter()
    .enumerate()
    {
        let here = reader == Reader::Here;
        let app = App::start(&format!("asset-{i}"), reader);
        app.local.asset_library().set_keep_free(0);
        let face = app.dir.join("Private face.png");
        RgbImage::from_pixel(600, 600, Rgb(red))
            .save(&face)
            .unwrap();
        let new = NewAsset {
            name: "mira".into(),
            files: vec![FileInput::path(face).label("face")],
            ..NewAsset::default()
        };
        let mira = app.engine.assets().add(new).await.unwrap().asset;
        let own = app.picture("j1", &RgbImage::from_pixel(600, 600, Rgb([20, 30, 220])));
        // A run that only handed it on.
        RgbImage::from_pixel(600, 600, Rgb(red))
            .save(app.path("j2.png"))
            .unwrap();
        let hers = app.keep("j2", "j2.png", |r| {
            r["graph"]["nodes"]["make"] =
                json!({"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}}});
            r["graph"]["nodes"]["save"]["inputs"] = json!({"images": {"from": "make:picture"}});
            r["graph"]["assets"] = json!({"mira": mira.binding(mira.current)});
        });
        *app.yes.lock().unwrap() = yes;
        for path in [&own, &hers] {
            app.access.gave(Path::new(path));
        }
        let of = json!({"of": [own, hers], "details": true});
        let (told, seen) = app.look(&format!("asset-{i}"), of).await;
        let seen = seen.unwrap();
        let shown = here || yes;
        let at = |n: u32| rgb(&seen, seen.width() * (2 * n + 1) / 4, seen.height() / 2);
        assert_eq!(at(0), [20, 30, 220]);
        assert_eq!(near(at(1), red, 2), shown, "{i}: {:?}", at(1));
        let why = told["results"][1]["not_shown"].as_str().unwrap_or_default();
        assert_eq!(why.contains("it shows @mira (face)"), !shown, "{why}");
        let asked = app.asked.lock().unwrap().clone();
        assert!(
            asked
                .iter()
                .all(|k| matches!(k, ApprovalKind::AssetRead { .. })),
            "{asked:?}"
        );
        assert_eq!(asked.len(), usize::from(!here));
        assert!(here || !told.to_string().contains("Private face"), "{told}");
        // Without its record nobody can tell what is in it: it is not shown either.
        if !here {
            std::fs::write(app.path("lost.png"), std::fs::read(&own).unwrap()).unwrap();
            std::fs::write(app.path("lost.png.graft-manifest.json"), "{}").unwrap();
            let lost = app.path("lost.png");
            app.access.gave(&lost);
            let (told, none) = app.look("lost", json!({"of": [lost]})).await;
            assert!(
                none.is_none()
                    && told["results"][0]["not_shown"]
                        .as_str()
                        .unwrap()
                        .contains("not known")
            );
        }
    }
}

/// What the Assistant is told stays small, whatever the run had.
#[tokio::test(flavor = "multi_thread")]
async fn the_words_for_the_assistant_stay_short() {
    let app = App::start("words", Reader::Here);
    let long = "a fox, ".repeat(500);
    let paths: Vec<String> = (0..9)
        .map(|i| {
            let name = format!("{}{i}.png", "long name ".repeat(8));
            mapped(64, 64).save(app.path(&name)).unwrap();
            app.keep(&format!("j{i}"), &name, |r| {
                r["graph"]["nodes"]["make"]["inputs"]["prompt"]["value"] = json!(long);
                for n in 0..60 {
                    r["graph"]["nodes"]["make"]["inputs"][format!("setting_{n}")] =
                        json!({"value": "x".repeat(90)});
                    r["timings"]["nodes"][format!("make[{n}]")] = json!(n);
                }
                r["values"] = json!({"make:steps": i});
            })
        })
        .collect();
    for (args, most) in [
        (json!({"of": [paths[0]]}), 1_500),
        (json!({"of": paths}), 2_600),
        (json!({"of": [paths[0]], "details": true}), 5_800),
        (json!({"of": paths, "details": true}), 5_800),
    ] {
        let said = graft_mcp::look::in_words(&app.call(), args.as_object().cloned(), &[]).await;
        let (text, picture) = said.unwrap_or_else(|no| panic!("{:?}", no.content));
        assert!(picture.is_some());
        println!("{} bytes\n{text}\n", text.len());
        assert!(text.len() <= most, "{} bytes", text.len());
        assert!(text.contains("steps=0") && text.contains("a fox"), "{text}");
    }
    let said =
        graft_mcp::look::in_words(&app.call(), json!({"of": paths}).as_object().cloned(), &[])
            .await;
    let (text, _) = said.unwrap_or_else(|_| panic!("refused"));
    // What they share is said once, what differs for each.
    assert_eq!(text.matches("fox.safetensors").count(), 1);
    assert!(
        (0..9).all(|i| text.contains(&format!("steps={i}"))),
        "{text}"
    );
    let _ = JobId::fresh();
}

/// The Assistant gets the edits with the seed in them, whole or not at all.
#[tokio::test(flavor = "multi_thread")]
async fn the_edits_that_take_a_result_over_are_never_cut() {
    let app = App::start("edits", Reader::Here);
    mapped(64, 64).save(app.path("a.png")).unwrap();
    for (count, whole) in [(1, true), (40, false)] {
        let path = app.keep(&format!("j{count}"), "a.png", |r| {
            r["seeds"] = json!({});
            for n in 0..count {
                let id = format!("draw_{n}");
                let seed = json!({"value": {"mode": "fixed", "value": n + 5}});
                r["graph"]["nodes"][&id] = json!({"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": "a"}, "seed": seed}});
                r["graph"]["nodes"]["save"]["inputs"][format!("more.{n}")] =
                    json!({"from": format!("{id}:text")});
                r["seeds"][&id] = json!(n + 5);
            }
            r["values"] = json!({"make:steps": 30});
        });
        let args = json!({"of": [path]});
        let said = graft_mcp::look::in_words(&app.call(), args.as_object().cloned(), &[]).await;
        let (text, _) = said.unwrap_or_else(|no| panic!("{:?}", no.content));
        assert!(text.len() <= 1_500, "{} bytes", text.len());
        let line = text
            .lines()
            .find(|l| l.contains("To take them and the seed over"));
        let line = line.unwrap_or_else(|| panic!("{text}"));
        match line.split_once("edit_graph ") {
            Some((_, edits)) => {
                assert!(whole, "{line}");
                let edits: Value = serde_json::from_str(edits).unwrap();
                let fixed = json!({"mode": "fixed", "value": 5});
                let seed = json!({"op": "set_input", "to": "draw_0:seed", "value": fixed});
                assert_eq!(edits["ops"][1], seed);
            }
            None => assert!(!whole && line.contains("set_input for each"), "{line}"),
        }
    }
}

const HALVES: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="20" height="20" fill="#ff0000"/><rect x="20" width="20" height="20" fill="#0000ff"/></svg>"##;

/// Red on the left, blue on the right.
fn halves(seen: &DynamicImage) {
    let (w, h) = (seen.width(), seen.height());
    let (left, right) = (rgb(seen, w / 4, h / 2), rgb(seen, w * 3 / 4, h / 2));
    assert!(near(left, [255, 0, 0], 3), "{left:?}");
    assert!(near(right, [0, 0, 255], 3), "{right:?}");
}

/// What a node hands on as a file is seen as that file: previewed by a node, by a target, in a list.
#[tokio::test(flavor = "multi_thread")]
async fn a_previewed_file_is_seen_as_the_file() {
    let app = App::start("handed", Reader::Here);
    let svg = app.dir.join("halves.svg");
    std::fs::write(&svg, HALVES).unwrap();
    let plain = |name: &str| format!("graft.std@1.0/{name}");
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000ac",
    "meta": {"title": "Halves"}, "nodes": {
        "draw": {"type": plain("SvgToPng"), "inputs": {"file": {"value": {"path": svg}}}},
        "show": {"type": plain("PreviewAny"), "inputs": {"value": {"from": "draw:image"}}},
        "named": {"type": plain("PreviewAny"), "inputs": {"value": {"value": {"path": svg}}}},
    }});
    let run = |targets: Value| {
        let args = json!({"graph": graph, "targets": targets, "wait": true});
        let call = app.call();
        async move {
            let reply = call_tool(&call, "run", args.as_object().cloned()).await;
            let reply = reply
                .unwrap()
                .unwrap_or_else(|no| panic!("{:?}", no.content));
            let ContentBlock::Text(text) = &reply.content[0] else {
                panic!("no text");
            };
            let told: Value = serde_json::from_str(&text.text).unwrap();
            told["job_ids"][0].as_str().unwrap().to_owned()
        }
    };
    let job = run(json!(["show"])).await;
    let (told, seen) = app.look("handed", json!({"of": [job]})).await;
    let one = &told["results"][0];
    assert_eq!(
        (&one["mime"], &one["width"]),
        (&json!("image/png"), &json!(40)),
        "{told}"
    );
    assert_eq!(
        (&one["node"], &one["kind"]),
        (&json!("show"), &json!("preview"))
    );
    halves(&seen.unwrap());
    // By the path it was told with.
    let (again, seen) = app.look("handed-path", json!({"of": [one["path"]]})).await;
    assert_eq!(again["results"][0]["job"], one["job"]);
    assert!(seen.is_some());
    let job = run(json!(["draw:image"])).await;
    let of = format!("{job}/draw:image");
    halves(
        &app.look("handed-port", json!({"of": [of]}))
            .await
            .1
            .unwrap(),
    );
    // A file of the user's that a value names is told by its name, and not opened.
    let job = run(json!(["named"])).await;
    let (told, seen) = app.look("named", json!({"of": [job]})).await;
    assert!(seen.is_none(), "{told}");
    let text = told["results"][0]["text"]["text"].as_str().unwrap();
    assert!(
        text.contains("halves.svg") && !text.contains("<rect"),
        "{text}"
    );
    app.no(json!({"of": [svg]})).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drawing_is_shown_beside_its_text() {
    let app = App::start("drawing", Reader::Here);
    std::fs::write(app.path("halves.svg"), HALVES).unwrap();
    let good = app.keep("j1", "halves.svg", |_| {});
    let (told, seen) = app.look("drawing", json!({"of": [good]})).await;
    let one = &told["results"][0];
    assert_eq!([&one["width"], &one["height"]], [&json!(40), &json!(20)]);
    assert!(one["scale"].as_f64().unwrap() > 20.0, "{one}");
    assert_eq!(one["text"]["text"], HALVES);
    halves(&seen.unwrap());
    let part = json!({"of": [good], "crop": [0.5, 0, 0.5, 1]});
    let seen = app.look("drawing-part", part).await.1.unwrap();
    assert!(near(rgb(&seen, 5, seen.height() / 2), [0, 0, 255], 3));
    std::fs::write(app.path("bad.svg"), "<svg").unwrap();
    let bad = app.keep("j2", "bad.svg", |_| {});
    let (told, seen) = app.look("drawing-bad", json!({"of": [bad]})).await;
    assert!(seen.is_none());
    let one = &told["results"][0];
    assert!(
        one["not_shown"]
            .as_str()
            .unwrap()
            .contains("cannot be drawn"),
        "{one}"
    );
    assert_eq!(one["text"]["text"], "<svg");
}

/// The other kinds of picture a node saves, where there is ffmpeg.
#[tokio::test(flavor = "multi_thread")]
async fn tiff_and_avif_are_shown_by_ffmpeg() {
    if !has_ffmpeg() {
        return;
    }
    let app = App::start("other-kinds", Reader::Here);
    let plain = app.path("plain.png");
    mapped(64, 48).save(&plain).unwrap();
    let mut shown = 0;
    for name in ["one.tiff", "one.avif"] {
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args(["-v", "error", "-y", "-i"]).arg(&plain);
        // Not every ffmpeg can write AVIF.
        if !cmd.arg(app.path(name)).status().unwrap().success() {
            continue;
        }
        shown += 1;
        let file = app.keep(name, name, |_| {});
        let (told, seen) = app.look(name, json!({"of": [file]})).await;
        let one = &told["results"][0];
        assert_eq!(
            [&one["width"], &one["height"]],
            [&json!(64), &json!(48)],
            "{one}"
        );
        let seen = seen.unwrap();
        assert!(seen.width() >= 64, "{name}");
    }
    assert!(shown > 0);
}
