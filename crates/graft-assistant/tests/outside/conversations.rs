//! Whole conversations about runs and what they made, each played three times: with the model on this PC, with Claude Agent
//! and with Codex. What is said is recorded; the tools, the runs, the pictures and the questions are the real ones. With
//! GRAFT_PLAY_DIR set what each tool answered is written there, to be read.

use super::*;
use graft_assistant::fake::Script;

/// A call of a tool behind `more_tools`.
fn more(tool: &str, arguments: Value) -> Said {
    ("more_tools", json!({"tool": tool, "arguments": arguments}))
}

type Said = (&'static str, Value);
/// What the user says, and what the model does then.
type Turns = Vec<(&'static str, Vec<Said>)>;

struct Played {
    app: App,
    voice: String,
    turns: Turns,
    talk: Talk,
    log: String,
}

/// The conversation with each of the three. `turns` gets the app's folder and the first tab's id.
async fn play(name: &str, turns: impl Fn(&Path, &DocId) -> Turns) -> Vec<Played> {
    let mut all = Vec::new();
    for voice in [None, Some(Agent::Claude), Some(Agent::Codex)] {
        let mut app = match voice {
            Some(agent) => app(name, agent).await,
            None => {
                let name = format!("{name}-here");
                app_with(&name, Agent::Claude, &[], Vec::new(), false).await
            }
        };
        let turns = turns(&app.dir, &app.doc);
        if voice.is_none() {
            let scripts = turns.iter().map(|(said, calls)| Script {
                when: Some((*said).to_owned()),
                steps: (calls.iter().map(|(n, a)| Step::call(n, a.clone())))
                    .chain([Step::say("Done.")])
                    .collect(),
            });
            app.fake = Fake::new(scripts.collect());
            app.assistant = Assistant::scripted(app.engine.clone(), app.fake.clone());
        }
        let talk = app.talk();
        all.push(Played {
            voice: voice.map_or("local", Agent::id).to_owned(),
            log: format!("# {name}\n"),
            app,
            turns,
            talk,
        });
    }
    all
}

impl Played {
    /// The next turn: its tools, each done or not, and its words. Questions get this answer.
    async fn next(&mut self, allow: bool) -> Vec<(bool, String)> {
        let (said, calls) = self.turns.remove(0);
        let message = match self.voice == "local" {
            true => said.to_owned(),
            false => calls
                .iter()
                .map(|(n, a)| step(n, a.clone()))
                .collect::<Vec<_>>()
                .join("\n"),
        };
        let s = through(&self.talk, &message, allow).await;
        self.log.push_str(&format!("\n## {said}\n"));
        let used = tools(&s);
        assert_eq!(used.len(), calls.len(), "{}: {used:?}", self.voice);
        for ((name, args), t) in calls.iter().zip(&used) {
            let state = t.state;
            let pictures = t.pictures.len();
            self.log.push_str(&format!(
                "\n> {name} {args}\n[{state:?}, {pictures} pictures]\n{}\n",
                t.result
            ));
        }
        if let Some(dir) = std::env::var_os("GRAFT_PLAY_DIR") {
            let title = self.log.lines().next().unwrap()[2..].to_owned();
            let to = Path::new(&dir).join(format!("{title}-{}.md", self.voice));
            std::fs::write(to, &self.log).unwrap();
        }
        let all = used.iter();
        all.map(|t| (t.state == ToolState::Done, t.result.clone()))
            .collect()
    }

    async fn done(&mut self, allow: bool) -> Vec<String> {
        let all = self.next(allow).await;
        assert!(
            all.iter().all(|(done, _)| *done),
            "{}: {all:#?} {:?}",
            self.voice,
            last(&self.talk.snapshot()).end
        );
        all.into_iter().map(|(_, said)| said).collect()
    }

    /// What `node` has in this input in the chat's tab.
    async fn value(&self, node: &str, input: &str) -> Value {
        let doc = self.talk.snapshot().doc;
        let (_, graph) = self.app.engine.get_graph(doc).await.unwrap();
        json!(graph)["nodes"][node]["inputs"][input]["value"].clone()
    }
}

const FOX: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160"><path d="M60 120 L90 40 L120 80 L150 40 L180 120 Z" fill="#d2601a"/></svg>"##;

/// A picture on a ground of one colour, and its preview.
fn fox(dir: &Path) -> Said {
    let file = dir.join("fox.svg");
    std::fs::write(&file, FOX).unwrap();
    let inputs = json!({"file": {"value": {"path": file}}, "background": {"value": "#ffffff"}});
    let ops = json!([
        {"op": "add_node", "id": "pic", "type": "SvgToPng", "inputs": inputs},
        {"op": "add_node", "id": "see", "type": "PreviewAny", "inputs": {"value": {"from": "pic:image"}}},
    ]);
    ("edit_graph", json!({"ops": ops}))
}

#[tokio::test(flavor = "multi_thread")]
async fn five_variants_are_looked_at_and_the_best_is_taken_over() {
    let moods = ["at dawn", "in fog", "at night", "in snow", "at noon"];
    let all = play("variants", |_, _| {
        let sets = moods.map(|m| json!({"words:parts.1": m}));
        let five = json!(["output:5", "output:4", "output:3", "output:2", "output:1"]);
        let take = json!([{"op": "set_input", "to": "words:parts.1", "value": moods[1]}]);
        let parts = json!({"parts.0": {"value": "a red fox"}, "parts.1": {"value": "by day"}, "separator": {"value": " "}});
        let ops = json!([
            {"op": "add_node", "id": "words", "type": "StringConcat", "inputs": parts},
            {"op": "add_node", "id": "see", "type": "PreviewText", "inputs": {"text": {"from": "words:text"}}},
        ]);
        vec![
            ("Write of a fox", vec![("edit_graph", json!({"ops": ops}))]),
            (
                "Try five moods",
                vec![
                    ("run", json!({"sets": sets})),
                    ("view_result", json!({"of": five})),
                ],
            ),
            (
                "Take the second",
                vec![
                    ("view_result", json!({"of": ["output:4"], "details": true})),
                    ("edit_graph", json!({"ops": take})),
                ],
            ),
        ]
    })
    .await;
    for mut p in all {
        p.done(false).await;
        let said = p.done(false).await;
        assert!(said[0].starts_with("5 runs ended: 5 done."), "{}", said[0]);
        // Each with the value that made it.
        for (i, mood) in moods.iter().enumerate() {
            let number = format!("(output:{})", 5 - i);
            let line = said[0].lines().find(|l| l.contains(&number));
            assert!(line.is_some_and(|l| l.contains(mood)), "{}", said[0]);
            assert!(
                said[1].contains(&format!("a red fox {mood}")),
                "{}",
                said[1]
            );
        }
        // The workflow is as it was until the user has chosen.
        assert_eq!(p.value("words", "parts.1").await, "by day");
        let said = p.done(false).await;
        let take = format!(r#""value":"{}""#, moods[1]);
        assert!(
            said[0].contains("To take them over: edit_graph {\"ops\":[") && said[0].contains(&take),
            "{}",
            said[0]
        );
        assert_eq!(p.value("words", "parts.1").await, moods[1]);
    }
}

/// Two pictures the user made before, each with the record of its run.
pub(super) fn made_before(app: &App) -> Vec<PathBuf> {
    let colours = [("one", [210, 96, 26]), ("two", [29, 53, 87])];
    let all = colours.map(|(job, colour)| {
        let file = format!("fox-{job}.png");
        let path = app.engine.config.outputs_dir.join(&file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        image::RgbImage::from_pixel(320, 200, image::Rgb(colour))
            .save(&path)
            .unwrap();
        let record = json!({
            "format": "graft.manifest", "version": 1, "job": job, "created": "2027-01-01T00:00:00Z",
            "app": {"version": "0.1.6", "os": "linux"},
            "graph": {"format": "graft.graph", "version": 1, "id": "g", "meta": {"title": "Fox"}, "nodes": {
                "make": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"value": "a red fox"}}}}},
            "seeds": {"make": 7}, "models": [], "plugins": [], "workers": [],
            "outputs": [{"node": "make", "port": "images", "index": 0, "file": file, "sha256": ""}],
            "timings": {"total_ms": 12300, "nodes": {"make": 12000}}, "cache": {"hits": 0, "misses": 1},
        });
        let sha = graft_core::types::fs_util::sha256_file(&path, None).unwrap();
        let kept = [graft_core::records::Kept {
            path: &path,
            sha256: &sha,
        }];
        let records = app.engine.records();
        records.keep(job, &record.to_string(), &kept).unwrap();
        path
    });
    all.to_vec()
}

#[tokio::test(flavor = "multi_thread")]
async fn results_of_the_user_are_looked_at_after_one_question() {
    let all = play("results", |dir, _| {
        let of = ["one", "two"].map(|n| dir.join("outputs").join(format!("fox-{n}.png")));
        vec![
            (
                "Which fox is better",
                vec![
                    more("list_outputs", json!({"query": "fox"})),
                    ("view_result", json!({"of": of})),
                    (
                        "view_result",
                        json!({"of": [of[0]], "crop": [0.25, 0.25, 0.5, 0.5]}),
                    ),
                ],
            ),
            (
                "And the other one again",
                vec![("view_result", json!({"of": [of[1]]}))],
            ),
        ]
    })
    .await;
    for mut p in all {
        let paths = made_before(&p.app);
        let asked = p.app.engine.clone().subscribe();
        let said = p.done(true).await;
        for path in &paths {
            let name = path.file_name().unwrap().to_str().unwrap();
            assert!(said[0].contains(name), "{}", said[0]);
        }
        let blind = p.voice == "local";
        let pictures: Vec<usize> = tools(&p.talk.snapshot())
            .iter()
            .map(|t| t.pictures.len())
            .collect();
        let one = usize::from(!blind);
        assert_eq!(pictures, [0, one, one], "{}", p.voice);
        assert_eq!(said[1].contains("you cannot see"), blind, "{}", said[1]);
        p.done(true).await;
        // What stays on this PC needs no question; a program asks once in a chat.
        let mut questions = 0;
        while let Ok(e) = asked.try_recv() {
            if let graft_core::EngineEvent::ApprovalRequested { req } = e {
                assert!(matches!(req.kind, ApprovalKind::ResultRead { .. }));
                questions += 1;
            }
        }
        assert_eq!(questions, one, "{}", p.voice);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_run_is_started_looked_after_and_cancelled() {
    // One for each, which takes what is sent and never answers.
    let servers = std::sync::Mutex::new(Vec::new());
    let all = play("long-run", |_, _| {
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", server.local_addr().unwrap());
        servers.lock().unwrap().push(server);
        let inputs =
            json!({"url": {"value": url}, "body": {"value": "none"}, "method": {"value": "GET"}});
        let op = json!({"op": "add_node", "id": "send", "type": "HttpRequest", "inputs": inputs});
        vec![
            ("Fetch it", vec![("edit_graph", json!({"ops": [op]}))]),
            ("Start it and go on", vec![("run", json!({"wait": false}))]),
            ("How far is it", vec![("queue", json!({"action": "list"}))]),
            ("Stop it", vec![("queue", json!({"action": "cancel"}))]),
            (
                "And now",
                vec![
                    ("queue", json!({"action": "wait"})),
                    ("queue", json!({"action": "retry"})),
                    ("queue", json!({"action": "cancel"})),
                ],
            ),
        ]
    })
    .await;
    for (mut p, server) in all.into_iter().zip(servers.into_inner().unwrap()) {
        p.done(true).await;
        let said = p.done(true).await;
        assert!(
            said[0].starts_with("The run goes on by itself: "),
            "{}",
            said[0]
        );
        let job = tools(&p.talk.snapshot())[0].jobs.clone();
        assert_eq!(job.len(), 1);
        let (open, _) = server.accept().unwrap();
        // The turn is over, the run is not.
        let status = || {
            let job = graft_core::JobId(job[0].clone());
            p.app.engine.job_snapshot(&job).unwrap().status
        };
        assert_eq!(status(), JobStatus::Running);
        let said = p.done(true).await;
        assert!(said[0].starts_with("1 run now, 0 waiting."), "{}", said[0]);
        assert!(
            said[0].contains(&format!("{} \"", job[0])) && said[0].contains(", yours: running"),
            "{}",
            said[0]
        );
        // It is the model's own: nobody is asked.
        let said = p.done(false).await;
        assert!(said[0].starts_with("Cancelled 1 run: "), "{}", said[0]);
        // A request that is out ends the run only when it does.
        drop((open, server));
        let said = p.next(true).await;
        assert_eq!(said[0].1, "No run of this chat is going or waiting.");
        assert!(
            said[1].1.starts_with("The run goes on by itself: "),
            "{said:?}"
        );
        assert!(said[2].1.starts_with("Cancelled 1 run: "), "{said:?}");
        let left = || {
            let jobs = p.app.engine.runtime().jobs();
            let over = [JobStatus::Cancelled, JobStatus::Failed];
            jobs.iter().filter(|j| !over.contains(&j.status)).count()
        };
        let began = Instant::now();
        while left() > 0 {
            assert!(began.elapsed().as_secs() < 20, "{}", p.voice);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fault_is_found_with_the_log_and_mended() {
    let all = play("fault", |dir, _| {
        // Half a file: only the run finds that out.
        let (broken, whole) = (dir.join("half.svg"), dir.join("fox.svg"));
        let draw = fox(dir);
        std::fs::write(&broken, &FOX[..70]).unwrap();
        let change = |file: &Path| {
            json!({"ops": [{"op": "set_input", "to": "pic:file", "value": {"path": file}}]})
        };
        vec![
            ("Draw the other fox", vec![draw, ("edit_graph", change(&broken))]),
            ("Run it", vec![("run", json!({}))]),
            (
                "Why",
                vec![
                    ("queue", json!({"action": "log"})),
                    ("edit_graph", change(&whole)),
                    ("run", json!({})),
                ],
            ),
        ]
    })
    .await;
    for mut p in all {
        p.done(false).await;
        let said = p.next(false).await;
        assert!(
            !said[0].0 && said[0].1.contains("failed at pic: "),
            "{said:?}"
        );
        assert!(said[0].1.contains("queue {\"action\":\"log\""), "{said:?}");
        let said = p.done(false).await;
        assert!(said[0].contains("First went wrong at pic: "), "{}", said[0]);
        assert!(said[2].starts_with("The run is done."), "{}", said[2]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_subgraph_is_made_and_changed() {
    let all = play("subgraph", |dir, _| {
        let group = json!([{"op": "collapse_to_subgraph", "ids": ["pic"], "title": "Draw the fox", "subgraph": "sg_fox", "call": "fox"}]);
        let open = json!([{"op": "expand_subgraph_call", "id": "fox"}]);
        vec![
            ("Draw a fox", vec![fox(dir)]),
            (
                "Put the drawing into a subgraph",
                vec![
                    ("edit_graph", json!({"ops": group})),
                    ("more_tools", json!({"tool": "edit_more"})),
                    more("edit_more", json!({"ops": group})),
                    ("get_graph", json!({"scope": "sg_fox"})),
                    ("run", json!({"test": true})),
                ],
            ),
            (
                "Take it apart again",
                // By its own name, as an older chat calls it.
                vec![("edit_more", json!({"ops": open}))],
            ),
        ]
    })
    .await;
    for mut p in all {
        p.done(false).await;
        let said = p.next(false).await;
        // The refusal says the whole way.
        assert!(
            !said[0].0 && said[0].1.contains("more_tools {\"tool\": \"edit_more\""),
            "{said:?}"
        );
        assert!(
            said[1].1.contains("collapse_to_subgraph {ids, title"),
            "{said:?}"
        );
        assert!(said[1..].iter().all(|(done, _)| *done), "{said:#?}");
        assert!(said[3].1.contains("pic: SvgToPng"), "{}", said[3].1);
        // The window shows the tool that was meant, not the door.
        let s = p.talk.snapshot();
        let names: Vec<(&str, bool)> = tools(&s)
            .iter()
            .map(|t| (t.name.as_str(), t.more))
            .collect();
        assert_eq!(names[1..3], [("more_tools", false), ("edit_more", true)]);
        p.done(false).await;
        assert_eq!(p.value("pic", "background").await, "#ffffff");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_is_changed_and_compared_and_the_original_stays() {
    let all = play("copy", |dir, doc| {
        let blue = json!([{"op": "set_input", "to": "pic:background", "value": "#1d3557"}]);
        vec![
            ("Draw a fox", vec![fox(dir)]),
            (
                "Try blue without touching mine",
                vec![
                    more("workflows", json!({"action": "copy"})),
                    ("edit_graph", json!({"ops": blue})),
                    more("workflows", json!({"action": "compare", "with": doc.0})),
                ],
            ),
            (
                "Go back to mine",
                vec![
                    more("workflows", json!({"action": "go_to", "doc": doc.0})),
                    ("get_graph", json!({})),
                    more("workflows", json!({"action": "tabs"})),
                ],
            ),
        ]
    })
    .await;
    for mut p in all {
        p.done(false).await;
        let said = p.done(false).await;
        assert!(
            said[0].starts_with("A copy in a tab beside it"),
            "{}",
            said[0]
        );
        let back = json!({"action": "go_to", "doc": p.app.doc.0}).to_string();
        assert!(said[0].contains(&back), "{}", said[0]);
        assert!(
            said[2].contains("background") && said[2].contains("#1d3557"),
            "{}",
            said[2]
        );
        assert_ne!(p.talk.snapshot().doc, p.app.doc);
        let said = p.done(false).await;
        assert!(said[1].contains("#ffffff"), "{}", said[1]);
        assert_eq!(said[2].lines().count(), 2, "{}", said[2]);
        assert_eq!(p.talk.snapshot().doc, p.app.doc);
        assert_eq!(p.value("pic", "background").await, "#ffffff");
    }
}
