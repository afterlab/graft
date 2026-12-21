//! Recorded answers in place of the model, for tests and for a development build of the app: no worker, no card, no
//! download, and the same every time. Everything around it is real: the tools, the workflow, the questions, the chats.
//!
//! ```json
//! [{"when": "larger", "steps": [
//!    {"load": 4, "text": "I set the size.", "calls": [{"name": "edit_graph", "arguments": {"ops": []}}]},
//!    {"word_ms": 30, "text": "Done: it is 1536 wide now."}]},
//!  {"steps": [{"text": "I only know a few answers."}]}]
//! ```

pub mod prepare;

use graft_core::{ErrorInfo, ErrorKind, StepEvent, StepRequest, StepRun, StepRunner, StepWriter};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

/// The answer to one message of the user.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Script {
    /// Taken for a message with these words in it; without it for any message. The first one that fits is taken.
    pub when: Option<String>,
    /// One per step: after the tools of one have answered the next one is said.
    pub steps: Vec<Step>,
}

/// One step as a model would write it, and what may go wrong in it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Step {
    /// Waits this long behind a run before it starts.
    pub wait_ms: u64,
    /// Loads the model in this many parts.
    pub load: u32,
    /// Reads the messages in this many parts.
    pub read: u32,
    pub thinking: String,
    pub text: String,
    pub calls: Vec<Call>,
    /// Time of each part above and of each word.
    pub word_ms: u64,
    /// After this many words a run takes the card for this many milliseconds.
    pub pause: Option<(usize, u64)>,
    /// Ends like this instead of well, after the text.
    pub fails: Option<Fails>,
    /// Ignores Stop, like a worker that still imports its libraries.
    pub deaf: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Call {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fails {
    OutOfMemory,
    ModelLoad,
    /// Graft's Python packages are not set up.
    Dependency,
    Crash,
    /// The length of one step was used up.
    Length,
    /// The conversation does not fit.
    Context,
}

impl Step {
    pub fn say(text: &str) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    pub fn call(name: &str, arguments: Value) -> Self {
        Self {
            calls: vec![Call {
                name: name.into(),
                arguments,
            }],
            ..Self::default()
        }
    }
}

#[derive(Default)]
struct Told {
    /// The script that is being told, and its next step.
    now: Option<(usize, usize)>,
    asked: Vec<StepRequest>,
}

/// The model's stand-in.
#[derive(Clone, Default)]
pub struct Fake {
    scripts: Arc<Vec<Script>>,
    told: Arc<Mutex<Told>>,
}

impl Fake {
    pub fn new(scripts: Vec<Script>) -> Self {
        Self {
            scripts: Arc::new(scripts),
            told: Arc::default(),
        }
    }

    /// The same steps for any message.
    pub fn steps(steps: Vec<Step>) -> Self {
        Self::new(vec![Script { when: None, steps }])
    }

    /// From a file in the form above.
    pub fn from_json(text: &str) -> serde_json::Result<Self> {
        serde_json::from_str(text).map(Self::new)
    }

    /// Every step that was asked for, as the worker would have got it.
    pub fn asked(&self) -> Vec<StepRequest> {
        self.told().asked.clone()
    }

    fn told(&self) -> MutexGuard<'_, Told> {
        self.told.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn next(&self, req: StepRequest) -> Step {
        let mut told = self.told();
        let newest = req
            .params
            .get("messages")
            .and_then(|m| m.as_array()?.last());
        let newest = newest.cloned().unwrap_or_default();
        if newest["role"] == "user" && req.so_far.is_empty() {
            let words = newest["text"].as_str().unwrap_or_default().to_lowercase();
            let fits = |s: &Script| {
                let when = s.when.as_ref().map(|w| w.to_lowercase());
                when.is_none_or(|w| words.contains(&w))
            };
            // The same message again, after a failure, goes on in its script.
            let script = self.scripts.iter().position(fits);
            if told
                .now
                .is_none_or(|(at, next)| Some(at) != script || next >= self.scripts[at].steps.len())
            {
                told.now = script.map(|s| (s, 0));
            }
        }
        told.asked.push(req);
        let step = told.now.and_then(|(script, next)| {
            told.now = Some((script, next + 1));
            self.scripts[script].steps.get(next).cloned()
        });
        step.unwrap_or_else(|| Step::say("(No more recorded answers.)"))
    }
}

impl StepRunner for Fake {
    fn run_step(&self, req: StepRequest) -> StepRun {
        let so_far = req.so_far.get("answer").cloned().unwrap_or_default();
        // Getting ready says nothing and takes no step of the script.
        let step = match req.entry.ends_with(":prepare") {
            true => {
                self.told().asked.push(req);
                Step {
                    load: 4,
                    word_ms: 20,
                    ..Step::default()
                }
            }
            false => self.next(req),
        };
        let (out, run) = StepRun::scripted();
        tokio::spawn(async move {
            let last = tell(&step, &so_far, &out).await;
            out.send(last);
        });
        run
    }
}

/// Waits; `true` when the step was stopped meanwhile.
async fn rest(step: &Step, out: &StepWriter, ms: u64) -> bool {
    if ms == 0 {
        // Even the shortest sleep is a tick of the clock, 15 ms on Windows: seconds for a long text.
        tokio::task::yield_now().await;
        return out.is_stopped() && !step.deaf;
    }
    let time = tokio::time::sleep(Duration::from_millis(ms));
    if step.deaf {
        time.await;
        return false;
    }
    tokio::select! {
        () = out.stopped() => true,
        () = time => out.is_stopped(),
    }
}

async fn tell(step: &Step, so_far: &str, out: &StepWriter) -> StepEvent {
    if step.wait_ms > 0 {
        out.send(StepEvent::Waiting);
        if rest(step, out, step.wait_ms).await {
            return StepEvent::Stopped;
        }
    }
    out.send(StepEvent::Working);
    for (activity, total) in [("load", step.load), ("read", step.read)] {
        for part in 0..total {
            out.send(StepEvent::Progress {
                step: part,
                total,
                activity: activity.into(),
                message: None,
            });
            if rest(step, out, step.word_ms).await {
                return StepEvent::Stopped;
            }
        }
    }
    let text = step.text.strip_prefix(so_far).unwrap_or(&step.text);
    let thinking = if so_far.is_empty() {
        step.thinking.as_str()
    } else {
        ""
    };
    let mut words = 0;
    for (port, text) in [("thinking", thinking), ("answer", text)] {
        for word in text.split_inclusive(' ') {
            if rest(step, out, step.word_ms).await {
                return StepEvent::Stopped;
            }
            if let Some((_, ms)) = step.pause.filter(|(after, _)| *after == words) {
                out.send(StepEvent::Waiting);
                if rest(step, out, ms).await {
                    return StepEvent::Stopped;
                }
                out.send(StepEvent::Working);
            }
            words += 1;
            out.send(StepEvent::Text {
                port: port.into(),
                text: word.into(),
            });
        }
    }
    for call in &step.calls {
        out.send(StepEvent::Text {
            port: "tool".into(),
            text: format!("{}\n", call.name),
        });
        if rest(step, out, step.word_ms).await {
            return StepEvent::Stopped;
        }
    }
    let failed = |kind, message: &str| StepEvent::Failed {
        error: ErrorInfo {
            kind,
            message: message.into(),
            detail: None,
            hint: None,
        },
    };
    match step.fails {
        Some(Fails::OutOfMemory) => {
            failed(ErrorKind::OutOfMemory, "Not enough memory for the model")
        }
        Some(Fails::ModelLoad) => failed(ErrorKind::ModelLoad, "The model's file is gone"),
        Some(Fails::Dependency) => failed(ErrorKind::Dependency, "Python is not set up"),
        Some(Fails::Crash) => failed(ErrorKind::WorkerCrashed, "The worker stopped"),
        ends => {
            let stop = match ends {
                Some(Fails::Length) => "length",
                Some(Fails::Context) => "context",
                _ if step.calls.is_empty() => "end",
                _ => "calls",
            };
            let calls = match stop {
                "calls" => json!(step.calls),
                _ => json!([]),
            };
            let result = json!({
                "message": {"role": "assistant", "text": step.text, "thinking": step.thinking, "calls": calls},
                "stop": stop,
                "cut_call": null,
                "context": 32_768,
                "tokens": {"prompt": 1_000, "kept": 0, "read": 1_000, "written": words, "thinking": 0},
                "seconds": {"load": 0.0, "read": 0.0, "first": 0.0, "write": 0.0},
                "streamed": false,
                "searches": 0,
            });
            StepEvent::Done {
                result,
                stats: Default::default(),
            }
        }
    }
}
