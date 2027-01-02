//! Runs and what they made, as the Assistant handles them: `run`, `queue` and `view_result`. A run it waits for ends with Stop in
//! the chat; one that goes on by itself has its card there, and only that card or the Queue stops it.

use super::calls::{Answer, Tools, diagnosed, left_out, made, many, only, str, strings};
use super::turn::without_places;
use super::views;
use crate::GOES_ON;
use crate::context::{fit, fit_lines};
use graft_core::{
    ASSISTANT, Change, JobId, JobStatus, OutputRecord, QueueAction, RunLog, RunRef, RunsChanged,
    RunsPage, ValueSet,
    graph::{HeldNode, NotRun},
};
use graft_mcp::{assets, lines::short_value};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    path::PathBuf,
    sync::PoisonError,
    time::Duration,
};

/// Pictures of a run a model that sees is shown.
const SHOWN: usize = 2;
/// So many runs are told one by one with all they have to say; of more each has a line.
const FEW_RUNS: usize = 2;
/// Bytes of an answer about many runs, the list of them, or a log.
const RUNS: usize = 2_600;
/// Ids of runs that are named.
const NAMED: usize = 9;
/// Characters of an error's details.
const DETAIL: usize = 600;
/// Lines of a log, when nobody says how many.
const LOG: u64 = 40;
/// How often a wait looks whether the queue stands still.
const LOOKS: Duration = Duration::from_secs(1);

/// How a wait for runs ended.
enum Waited {
    Ended,
    /// The user said something.
    Said,
    /// The queue is paused and nothing runs: waiting on would be for ever.
    Paused(String),
}

fn over(status: JobStatus) -> bool {
    graft_mcp::wait::is_terminal(status)
}

fn seconds(ms: u64) -> String {
    match ms.div_ceil(1000) {
        s if s < 60 => format!("{s} s"),
        s if s < 3600 => format!("{} min {} s", s / 60, s % 60),
        s => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

/// "j1, j2 and 7 more".
fn ids(jobs: &[String]) -> String {
    let mut out = jobs[..jobs.len().min(NAMED)].join(", ");
    if jobs.len() > NAMED {
        let _ = write!(out, " and {} more", jobs.len() - NAMED);
    }
    out
}

/// "sampler:steps=20, sampler:cfg=3.5".
fn with_values<'a>(values: impl IntoIterator<Item = (&'a String, &'a Value)>) -> String {
    let all = values.into_iter();
    let all: Vec<String> = all
        .map(|(k, v)| format!("{k}={}", short_value(v)))
        .collect();
    fit(&all.join(", "), 200)
}

/// What is said of runs nobody waits for.
fn goes_on(jobs: &[String]) -> String {
    let (what, of) = match jobs {
        [one] => (one.clone(), one.clone()),
        all => {
            let batch = format!("batch:{}", all[0]);
            (format!("{} runs, {batch} ({})", all.len(), ids(all)), batch)
        }
    };
    let wait = json!({"action": "wait", "jobs": [of]});
    format!(
        "{GOES_ON} by itself: {what}. The user sees here how far it is and what it makes. Answer now, or wait for it with queue \
         {wait}; list says how far it is, cancel stops it."
    )
}

impl Tools<'_> {
    /// Queues first and waits then, so that Stop knows the runs it has to cancel.
    pub(super) async fn run(&self, args: &Value) -> Result<Answer, String> {
        let targets = strings(&args["targets"]);
        let mut asked = only(args, &["count"]);
        if args["sets"].as_array().is_some_and(|s| !s.is_empty()) {
            asked["sets"] = args["sets"].clone();
        }
        // A part of the workflow is run to see whether it works: it sends, uploads and saves nothing.
        if args["test"] == true || !targets.is_empty() {
            asked["hold"] = json!(["requests", "files"]);
        }
        if !targets.is_empty() {
            asked["targets"] = json!(targets);
        }
        if let Ok(sets) = serde_json::from_value::<Vec<ValueSet>>(args["sets"].clone()) {
            self.may_bring(Change::Values(&sets)).await?;
        }
        let queued = self.json("run", asked).await?;
        let jobs = strings(&queued["job_ids"]);
        if args["wait"] == false {
            return Ok(Answer {
                jobs: jobs.clone(),
                ..Answer::ok(goes_on(&jobs))
            });
        }
        {
            let started = self.started.jobs.lock();
            let mut started = started.unwrap_or_else(PoisonError::into_inner);
            started.extend(jobs.iter().cloned().map(JobId));
        }
        self.when_done(jobs, &targets).await
    }

    /// Waits for these runs and tells what came of them.
    async fn when_done(&self, jobs: Vec<String>, targets: &[String]) -> Result<Answer, String> {
        let (ended, how) = self.wait_for(&jobs).await;
        let mut answer = Answer::default();
        self.told_runs(&ended, targets, &mut answer).await;
        let left = jobs.len() - ended.len();
        // First, where the window looks for it.
        let first = match how {
            Waited::Ended => String::new(),
            Waited::Said => format!(
                "{GOES_ON}: the user wrote something meanwhile. Read that first. What the run makes is shown to the user here when \
                 it is done. If they do not want it any more, queue cancel stops it.\n"
            ),
            Waited::Paused(why) => format!(
                "{GOES_ON} only when the queue does: it is paused ({why}), and {} wait{}. Tell the user; resume only when they ask.\n",
                many(left as u64, "run"),
                if left == 1 { "s" } else { "" }
            ),
        };
        answer.text = (first + &answer.text).trim_end().to_owned();
        answer.jobs = jobs;
        Ok(answer)
    }

    /// The runs that ended, each as `job_status` tells it.
    async fn wait_for(&self, jobs: &[String]) -> (Vec<Value>, Waited) {
        let mut ended = Vec::new();
        for job in jobs {
            let asked = json!({"job_id": job, "wait": true});
            let (_, blocks) = tokio::select! {
                biased;
                done = self.raw("job_status", asked) => done,
                () = self.said.wait() => return (ended, Waited::Said),
                why = self.stands_still() => return (ended, Waited::Paused(why)),
            };
            let text = blocks.first().cloned().unwrap_or_default();
            // A failed run is an answer, flagged as a refusal; what is none says why the run is not known.
            ended.push(serde_json::from_str(&text).unwrap_or_else(
                |_| json!({"job": job, "status": "gone", "error": {"message": text}}),
            ));
        }
        (ended, Waited::Ended)
    }

    /// Until the queue is paused and nothing runs any more: why it is.
    async fn stands_still(&self) -> String {
        loop {
            tokio::time::sleep(LOOKS).await;
            let origin = self.context().origin();
            let now = self.api.queue(QueueAction::Status, origin).await;
            if let Ok(now) = now
                && now.running == 0
                && let Some(pause) = now.paused
            {
                return pause.message;
            }
        }
    }

    /// What runs that ended made, or why they failed.
    async fn told_runs(&self, ended: &[Value], targets: &[String], answer: &mut Answer) {
        let results = self.results();
        let few = ended.len() <= FEW_RUNS;
        let mut lines = String::new();
        let mut beside = Vec::new();
        for v in ended {
            let outputs: Vec<OutputRecord> =
                serde_json::from_value(v["outputs"].clone()).unwrap_or_default();
            let kept = graft_mcp::shown::withheld(&self.context(), &outputs).await;
            if few {
                self.ran(v, &results, &kept, targets, answer);
                continue;
            }
            beside.extend(self.in_a_line(v, &results, &kept, &mut lines));
        }
        if few {
            return;
        }
        let of = |s: &str| ended.iter().filter(|v| v["status"] == s).count();
        let done = of("succeeded");
        answer.failed = done == 0;
        let others = ["failed", "cancelled", "gone"].map(|s| (s, of(s)));
        let others = others.iter().filter(|(_, n)| *n > 0);
        let others: String = others.map(|(s, n)| format!(", {n} {s}")).collect();
        let _ = writeln!(
            answer.text,
            "{} ended: {done} done{others}. output:1 is always the newest: the numbers move on with the next run.",
            many(ended.len() as u64, "run")
        );
        answer.text.push_str(&fit_lines(&lines, RUNS - 300));
        if self.sees && beside.len() > 1 {
            beside.truncate(graft_core::MOST_RESULTS);
            let _ = writeln!(
                answer.text,
                "See them side by side: view_result {}",
                json!({"of": beside})
            );
        }
    }

    /// One of many runs, a line for each thing it made. Gives the name of the first picture or film it saved.
    fn in_a_line(
        &self,
        job: &Value,
        results: &[assets::Thing],
        kept: &BTreeMap<usize, String>,
        out: &mut String,
    ) -> Option<String> {
        let values = with_values(job["values"].as_object().into_iter().flatten());
        let with = match values.is_empty() {
            true => String::new(),
            false => format!(", with {values}"),
        };
        if job["status"] != "succeeded" {
            let e = &job["error"];
            let at = e["node"]
                .as_str()
                .map_or(String::new(), |n| format!(" at {n}"));
            let why = str(&e["message"]).lines().next().unwrap_or_default();
            let _ = writeln!(
                out,
                "- {} {}{at}: {}{with}",
                str(&job["job"]),
                str(&job["status"]),
                fit(why, 200)
            );
            return None;
        }
        let mut first = None;
        for (i, o) in job["outputs"].as_array().into_iter().flatten().enumerate() {
            if let Some(why) = kept.get(&i) {
                let _ = writeln!(
                    out,
                    "- {} made something that is not shown: {why}{with}",
                    str(&o["node"])
                );
                continue;
            }
            let path = PathBuf::from(str(&o["path"]));
            let number = results.iter().position(|r| r.path == path).map(|n| n + 1);
            let number = number.map(|n| format!("output:{n}"));
            let named = number.as_ref().map_or(String::new(), |n| format!(" ({n})"));
            let _ = writeln!(out, "- {}{named}{with}", fit(&made(o, &path), 300));
            let mime = str(&o["mime"]);
            if mime.starts_with("image/") || mime.starts_with("video/") {
                first = first.or(number);
            }
        }
        if job["outputs"].as_array().is_none_or(Vec::is_empty) {
            let _ = writeln!(out, "- {} made nothing{with}", str(&job["job"]));
        }
        first
    }

    /// `results`: for the numbers edit_asset and view_result take them by.
    /// `kept`: results that are an asset as it is and that the user does not show.
    fn ran(
        &self,
        job: &Value,
        results: &[assets::Thing],
        kept: &BTreeMap<usize, String>,
        targets: &[String],
        answer: &mut Answer,
    ) {
        let held: Vec<HeldNode> = serde_json::from_value(job["held"].clone()).unwrap_or_default();
        let not_run: Vec<NotRun> =
            serde_json::from_value(job["not_run"].clone()).unwrap_or_default();
        let (asked, held): (Vec<HeldNode>, Vec<HeldNode>) =
            held.into_iter().partition(|h| targets.contains(&h.node));
        let out = &mut answer.text;
        // What was asked for and did not run comes first.
        for h in asked {
            let _ = writeln!(out, "{}: {}", h.node, h.why);
        }
        let values = with_values(job["values"].as_object().into_iter().flatten());
        let with = match values.is_empty() {
            true => String::new(),
            false => format!(" with {values}"),
        };
        match str(&job["status"]) {
            "succeeded" => {
                let _ = writeln!(out, "The run{with} is done.");
            }
            "cancelled" => {
                answer.failed = true;
                let _ = writeln!(out, "The run{with} was cancelled.");
            }
            _ => {
                answer.failed = true;
                let e = &job["error"];
                let at = e["node"]
                    .as_str()
                    .map_or(String::new(), |n| format!(" at {n}"));
                let _ = writeln!(out, "The run{with} failed{at}: {}", str(&e["message"]));
                if let Some(detail) = e["detail"].as_str() {
                    let _ = writeln!(out, "{}", end_of(detail));
                }
                if let Some(id) = job["job"].as_str() {
                    let log = json!({"action": "log", "jobs": [id]});
                    let _ = writeln!(out, "If that does not say why: queue {log}");
                }
            }
        }
        out.push_str(&left_out(&held, &not_run));
        for (i, o) in (job["outputs"].as_array().into_iter().flatten()).enumerate() {
            if let Some(why) = kept.get(&i) {
                let _ = writeln!(
                    out,
                    "{} made something that is not shown: {why}",
                    str(&o["node"])
                );
                continue;
            }
            let path = PathBuf::from(str(&o["path"]));
            out.push_str(&made(o, &path));
            if let Some(n) = results.iter().position(|r| r.path == path) {
                let _ = write!(out, " (output:{})", n + 1);
            }
            out.push('\n');
            let picture = str(&o["mime"]).starts_with("image/");
            if self.sees && picture && answer.pictures.len() < SHOWN {
                self.access.gave(&path);
                answer.pictures.push(path);
            }
        }
    }

    // --- the queue ---------------------------------------------------------------------------------------------------

    pub(super) async fn queue(&self, args: &Value) -> Result<Answer, String> {
        let named = strings(&args["jobs"]);
        let action = match str(&args["action"]) {
            "" => "list",
            action => action,
        };
        match action {
            "status" | "pause" | "resume" => {
                let now = self.json("queue", json!({"action": action})).await?;
                Ok(Answer::ok(stands(&now)))
            }
            "list" => {
                let mut asked = only(args, &["state", "limit"]);
                asked["action"] = json!("list");
                if !named.is_empty() {
                    asked["jobs"] = json!(named);
                }
                let page = self.json("queue", asked).await?;
                let head = stands(&page);
                let page: RunsPage = serde_json::from_value(page).map_err(|e| e.to_string())?;
                Ok(Answer::ok(listed(&head, &page)))
            }
            "wait" => {
                let jobs = match named.is_empty() {
                    true => self.own_runs(|s| !over(s)),
                    false => self.runs_of(&named)?,
                };
                if jobs.is_empty() {
                    return Ok(Answer::ok("No run of this chat is going or waiting."));
                }
                // The card of these runs stands where they were started; no second one here.
                let answer = self.when_done(jobs, &[]).await?;
                let text = match answer.text.strip_prefix(GOES_ON) {
                    Some(rest) => format!("Not done yet{rest}"),
                    None => answer.text,
                };
                Ok(Answer {
                    text,
                    jobs: Vec::new(),
                    ..answer
                })
            }
            "log" => self.log(named, args["limit"].as_u64().unwrap_or(LOG)).await,
            "retry" | "first" | "cancel" => self.steer(action, named, args).await,
            other => Err(format!(
                "there is no action {other:?}; there are list, wait, log, retry, first, cancel, status, pause, resume"
            )),
        }
    }

    /// The runs this chat began that are kept, in the order they were queued.
    fn own_runs(&self, which: impl Fn(JobStatus) -> bool) -> Vec<String> {
        let ours: BTreeSet<&str> = self.ran.iter().map(String::as_str).collect();
        let runs = self.engine.runtime().runs();
        let ours = runs
            .iter()
            .rev()
            .filter(|r| ours.contains(r.job.0.as_str()));
        ours.filter(|r| which(r.status))
            .map(|r| r.job.0.clone())
            .collect()
    }

    /// The runs these names mean, those of a batch in their order.
    fn runs_of(&self, named: &[String]) -> Result<Vec<String>, String> {
        let runs = self.engine.runtime().runs();
        let mut out = Vec::new();
        for name in named {
            let found: Vec<String> = match name.parse::<RunRef>()? {
                RunRef::Job(job) => vec![job.0],
                RunRef::Batch(first) => {
                    let of = runs.iter().rev();
                    let of = of.filter(|r| r.batch.as_ref().is_some_and(|b| b.first == first));
                    of.map(|r| r.job.0.clone()).collect()
                }
            };
            if found.is_empty() {
                return Err(format!("there is no {name}: list shows the runs"));
            }
            out.extend(found);
        }
        Ok(out)
    }

    /// Runs again, first or cancelled. Without names it is about what this chat began: of runs made again the last of them.
    async fn steer(
        &self,
        action: &str,
        named: Vec<String>,
        args: &Value,
    ) -> Result<Answer, String> {
        let jobs = match (named.is_empty(), action) {
            (false, _) => named,
            (true, "retry") => self.last_begun(),
            (true, "first") => self.own_runs(|s| s == JobStatus::Queued),
            (true, _) => self.own_runs(|s| !over(s)),
        };
        if jobs.is_empty() {
            return Err(format!(
                "This chat has no run to {action}. list shows all runs; name the ones you mean with jobs."
            ));
        }
        let mut asked = only(args, &["state"]);
        asked["action"] = json!(action);
        asked["jobs"] = json!(jobs);
        let done = self.json("queue", asked).await?;
        let done: RunsChanged = serde_json::from_value(done).map_err(|e| e.to_string())?;
        let names = |jobs: &[JobId]| -> Vec<String> { jobs.iter().map(|j| j.0.clone()).collect() };
        let (jobs, new) = (names(&done.jobs), names(&done.new));
        let count = many(jobs.len() as u64, "run");
        let mut out = match (action, jobs.is_empty()) {
            ("retry", false) => format!(
                "{} They run as they were: what was mended since is not in them, for that use run.",
                goes_on(&new)
            ),
            ("retry", true) => {
                "No run was started: none of them failed, or they were made again already.".into()
            }
            ("first", false) => format!("{count} go before all others now: {}.", ids(&jobs)),
            ("first", true) => "None of them waits.".into(),
            (_, false) => format!("Cancelled {count}: {}. What they saved stays.", ids(&jobs)),
            (_, true) => "None of them was going or waiting.".into(),
        };
        let left: Vec<String> = (done.left.iter().take(NAMED))
            .map(|l| format!("\nLeft as it is: {}, {}.", l.job.0, l.why))
            .collect();
        out.push_str(&left.concat());
        if done.left.len() > NAMED {
            let _ = write!(out, "\nAnd {} more.", done.left.len() - NAMED);
        }
        Ok(Answer {
            jobs: new,
            ..Answer::ok(out)
        })
    }

    /// The last run or batch this chat began, when something of it did not end well.
    fn last_begun(&self) -> Vec<String> {
        let ours: BTreeSet<&str> = self.ran.iter().map(String::as_str).collect();
        let runs = self.engine.runtime().runs();
        let last = runs.iter().find(|r| ours.contains(r.job.0.as_str()));
        last.map(|r| match &r.batch {
            Some(b) => RunRef::Batch(b.first.clone()).to_string(),
            None => r.job.0.clone(),
        })
        .into_iter()
        .collect()
    }

    /// The log of a run; without a name of the newest that failed, whoever began it.
    async fn log(&self, named: Vec<String>, lines: u64) -> Result<Answer, String> {
        let mut runs = self.engine.runtime().runs();
        if !named.is_empty() {
            let named = self.runs_of(&named)?;
            runs.retain(|r| named.contains(&r.job.0));
        }
        let failed = runs.iter().find(|r| r.status == JobStatus::Failed);
        let Some(run) = failed.or(runs.first()) else {
            return Err("There was no run yet.".into());
        };
        let asked = json!({"job_id": run.job, "log": lines.clamp(1, 200)});
        let log = self.json("job_status", asked).await?;
        let log: RunLog = serde_json::from_value(log).map_err(|e| e.to_string())?;
        // Before anything is cut: half a path would no longer be known as one.
        let log = without_places(self.api, self.access, log).await;
        let log = log.ok_or("the log cannot be read")?;
        Ok(Answer::ok(logged(&run.title, &log)))
    }

    // --- results -----------------------------------------------------------------------------------------------------

    /// Results as one picture, and what made them.
    pub(super) async fn view_result(&self, args: &Value) -> Result<Answer, String> {
        let asked = only(args, &["of", "crop", "at", "details", "offset"]);
        let asked = asked.as_object().cloned();
        let things = self.results();
        let looked = graft_mcp::look::in_words(&self.context(), asked, &things).await;
        let (mut text, picture) = looked.map_err(diagnosed)?;
        let mut pictures = Vec::new();
        match picture {
            Some((bytes, mime)) if self.sees => {
                let kept = views::write(&self.engine.config.data_dir, &bytes, mime);
                pictures.push(kept.map_err(|e| format!("the picture was not written: {e}"))?);
            }
            Some(_) => text.push_str("\nThere is a picture of it, which you cannot see: say so, and do not judge how it looks."),
            None => {}
        }
        Ok(Answer {
            pictures,
            ..Answer::ok(text.trim_end())
        })
    }
}

/// The end of a traceback says most.
fn end_of(detail: &str) -> String {
    let skip = detail.chars().count().saturating_sub(DETAIL);
    detail.chars().skip(skip).collect()
}

/// How the queue stands, in a sentence.
fn stands(now: &Value) -> String {
    let (running, waiting) = (now["running"].as_u64(), now["waiting"].as_u64());
    let mut out = match (running.unwrap_or(0), waiting.unwrap_or(0)) {
        (0, 0) => "Nothing runs or waits.".to_owned(),
        (0, waiting) => format!("Nothing runs, {waiting} waiting."),
        (running, waiting) => format!("{} now, {waiting} waiting.", many(running, "run")),
    };
    if let Some(why) = now["paused"]["message"].as_str() {
        let _ = write!(out, " The queue is paused: {why}");
    }
    out
}

fn whose(by: Option<&str>) -> String {
    match by {
        None => "the user's".into(),
        Some(ASSISTANT) => "yours".into(),
        Some(other) => format!("{other}'s"),
    }
}

fn word(status: JobStatus) -> &'static str {
    match status {
        JobStatus::Queued => "waiting",
        JobStatus::Compiling | JobStatus::Running => "running",
        JobStatus::Succeeded => "done",
        JobStatus::Failed => "failed",
        JobStatus::Cancelled => "cancelled",
    }
}

/// Batches and runs, a line each, within [`RUNS`].
fn listed(head: &str, page: &RunsPage) -> String {
    let mut lines = Vec::new();
    for b in &page.batches {
        let mut line = format!(
            "{} {:?}, {}: {} of {} done",
            b.batch,
            b.workflow,
            whose(b.by.as_deref()),
            b.done,
            b.total
        );
        for (n, what) in [
            (b.failed, "failed"),
            (b.cancelled, "cancelled"),
            (b.running, "running"),
            (b.waiting, "waiting"),
        ] {
            if n > 0 {
                let _ = write!(line, ", {n} {what}");
            }
        }
        if let Some(left) = b.left_ms {
            let _ = write!(line, ", about {} left", seconds(left));
        }
        lines.push(line);
    }
    for r in &page.runs {
        let mut line = format!(
            "{} {:?}, {}: {}",
            r.job.0,
            r.workflow,
            whose(r.by.as_deref()),
            word(r.status)
        );
        if let Some(ms) = r.elapsed_ms {
            let _ = write!(line, " {}", seconds(ms));
        }
        if let Some(node) = &r.node {
            let _ = write!(line, ", at {node}");
        }
        if let Some([step, of]) = r.step.filter(|[_, of]| *of > 1) {
            let _ = write!(line, " step {step} of {of}");
        }
        let values = with_values(&r.values);
        if !values.is_empty() {
            let _ = write!(line, ", with {values}");
        }
        if let Some(why) = &r.error {
            let _ = write!(line, ": {}", fit(why, 160));
        }
        lines.push(line);
    }
    let all = lines.len() + page.more;
    let mut out = head.to_owned();
    let mut told = 0;
    for line in &lines {
        if out.len() + line.len() + 100 > RUNS {
            break;
        }
        let _ = write!(out, "\n{line}");
        told += 1;
    }
    if all > told {
        let _ = write!(
            out,
            "\nand {} more: ask with jobs or state for the ones you mean",
            all - told
        );
    }
    out
}

/// A log in short: what went wrong first, the warnings, and the lines round it.
fn logged(title: &str, log: &RunLog) -> String {
    let mut out = format!("{} of {title:?}: {}.\n", log.job.0, word(log.status));
    if let Some(e) = &log.cause {
        let at = e
            .node
            .as_ref()
            .map_or(String::new(), |n| format!(" at {n}"));
        let _ = writeln!(out, "First went wrong{at}: {}", fit(&e.message, DETAIL));
        if let Some(detail) = &e.detail {
            let _ = writeln!(out, "{}", end_of(detail));
        }
    }
    let warnings = log
        .warnings
        .iter()
        .map(|w| format!("warning at {}: {}\n", w.node, fit(&w.message, 200)));
    out.push_str(&fit_lines(&warnings.collect::<String>(), DETAIL));
    if log.lines.is_empty() {
        out.push_str("It wrote no log.");
        return out;
    }
    // Of what does not fit the oldest lines go.
    let mut room = RUNS.saturating_sub(out.len() + 60);
    let mut lines: Vec<String> = Vec::new();
    for line in log.lines.iter().rev() {
        let line = fit(line, 300);
        if line.len() + 1 > room {
            break;
        }
        room -= line.len() + 1;
        lines.push(line);
    }
    lines.reverse();
    let left = log.more + log.lines.len() - lines.len();
    let _ = match left {
        0 => writeln!(out, "log:"),
        n => writeln!(out, "log ({n} more lines are kept):"),
    };
    out + &lines.join("\n")
}

#[cfg(test)]
#[path = "runs_tests.rs"]
mod tests;
