//! `prepare_workflow`: everything a workflow needs, with one question (contract: `core-api.md` §8b). Without `start` it
//! only says what is missing. The work goes on in the engine, whether the caller waits for it or not.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult},
    results::Prepared,
};
use graft_core::{
    EngineEvent, EventStream, Preparation, PreparePlan, PrepareRequest, PrepareState,
    types::fs_util::size_label,
};
use serde_json::{Map, Value};
use std::time::Duration;

/// How often the engine is asked when no event comes.
const LOOK: Duration = Duration::from_secs(5);

type Row = (String, String);

pub async fn prepare_workflow(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::Prepare = parse("prepare_workflow", a)?;
    let events = c.engine.subscribe();
    let (plan, mut work) = match &a.id {
        Some(id) => {
            let of_start = a.start || a.then_run || !a.skip.is_empty() || !a.instead.is_empty();
            if of_start || a.doc.is_some() || a.path.is_some() || a.graph.is_some() {
                return Err(Reply::error(
                    "with id only action and wait can be given: the rest was settled when it started",
                ));
            }
            let work = match a.action {
                Some(action) => c.engine.prepare_control(id.clone(), action).await?,
                None => look(c, id).await?,
            };
            (None, work)
        }
        None if a.action.is_some() => {
            return Err(Reply::error(
                "action needs the id of a preparation (`preparation.id` of an earlier answer)",
            ));
        }
        None => {
            let mut req = PrepareRequest {
                source: c.source(a.doc, a.path, a.graph).await?,
                origin: c.origin(),
                skip: Vec::new(),
                instead: Vec::new(),
                then_run: a.then_run,
                turn: c.turn.as_ref().and_then(|t| t.turn_id()).map(str::to_owned),
                approvals: Vec::new(),
                asked: false,
                card: None,
            };
            let mut plan = c.engine.prepare_plan(req.clone()).await?;
            if !a.skip.is_empty() || !a.instead.is_empty() {
                req.instead = rows(&plan, &a.instead)?;
                req.skip = rows(&plan, &a.skip)?;
                plan = c.engine.prepare_plan(req.clone()).await?;
            }
            once(&mut plan.problems);
            if !a.start {
                return Ok(Reply::json(&Prepared {
                    plan: Some(plan),
                    preparation: None,
                }));
            }
            if c.attached && plan.has_work() && plan.running.is_none() {
                let said = "waiting for the user's answer in the Graft app";
                c.progress(0.0, None, said.into()).await;
            }
            (Some(plan), c.engine.prepare(req).await?)
        }
    };
    if a.wait {
        work = wait(c, &events, work).await?;
    }
    let failed = a.wait && work.state == PrepareState::Failed;
    Ok(Reply::json(&Prepared {
        plan,
        preparation: Some(work),
    })
    .flag_error(failed))
}

/// Sentences that say the same of several nodes ("Title: what is wrong") become one with all their titles.
fn once(problems: &mut Vec<String>) {
    let mut groups: Vec<(Vec<String>, Option<String>)> = Vec::new();
    for p in problems.drain(..) {
        let (title, same) = match p.split_once(": ") {
            Some((title, rest)) => (title.to_owned(), Some(rest.to_owned())),
            None => (p, None),
        };
        match groups
            .iter_mut()
            .find(|(_, r)| same.is_some() && *r == same)
        {
            Some((titles, _)) => titles.push(title),
            None => groups.push((vec![title], same)),
        }
    }
    problems.extend(groups.into_iter().map(|(titles, rest)| match rest {
        Some(rest) => format!("{}: {rest}", titles.join(", ")),
        None => titles.concat(),
    }));
}

/// Every download there is, whoever asked for it: a workflow's files, one model, a link of the user.
pub async fn list_downloads(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let _: args::NoArgs = parse("list_downloads", a)?;
    Ok(Reply::json(&c.engine.list_preparations().await?))
}

/// The rows these model ids name, or `plugin/model` where two plugins use one id.
fn rows(plan: &PreparePlan, ids: &[String]) -> Result<Vec<Row>, Reply> {
    let mut all: Vec<Row> = Vec::new();
    for d in &plan.downloads {
        all.push((d.plugin.clone(), d.model.clone()));
        all.extend(d.others.iter().map(|o| (o.plugin.clone(), o.model.clone())));
    }
    let find = |id: &String| {
        let named = |(plugin, model): &&Row| model == id || format!("{plugin}/{model}") == *id;
        all.iter().find(named).cloned().ok_or_else(|| {
            let known: Vec<&str> = all.iter().map(|(_, model)| model.as_str()).collect();
            Reply::error(match known.is_empty() {
                true => format!("{id:?} is not in the list: there is nothing to download"),
                false => format!("{id:?} is not in the list; it has {}", known.join(", ")),
            })
        })
    };
    ids.iter().map(find).collect()
}

async fn look(c: &Call<'_>, id: &str) -> Result<Preparation, Reply> {
    let all = c.engine.list_preparations().await?;
    all.into_iter()
        .find(|p| p.id == id)
        .ok_or_else(|| Reply::error(format!("there is no preparation {id:?}")))
}

/// Until it is over or somebody paused it. A caller that gives up gets what there is; the download goes on.
async fn wait(
    c: &Call<'_>,
    events: &EventStream,
    mut work: Preparation,
) -> Result<Preparation, Reply> {
    while !work.state.is_over() && work.state != PrepareState::Paused {
        tokio::select! {
            event = events.recv() => match event {
                Ok(EngineEvent::Preparation { preparation }) if preparation.id == work.id => work = *preparation,
                Ok(_) => continue,
                // Nothing is told any more: ask.
                Err(_) => {
                    tokio::time::sleep(LOOK).await;
                    work = look(c, &work.id).await?;
                }
            },
            () = tokio::time::sleep(LOOK) => work = look(c, &work.id).await?,
            () = c.caller.cancelled() => break,
        }
        if c.wants_progress() {
            let here = work.files.iter().chain(&work.python);
            let current = here.clone().find(|f| f.done_bytes < f.bytes);
            let message = format!(
                "{} of {}{}",
                size_label(work.done_bytes),
                size_label(work.total_bytes),
                current.map_or(String::new(), |f| format!(": {}", f.title)),
            );
            let total = Some(work.total_bytes as f64);
            c.progress(work.done_bytes as f64, total, message).await;
        }
    }
    Ok(work)
}

#[cfg(test)]
mod tests {
    #[test]
    fn what_several_nodes_lack_is_said_once_with_all_their_names() {
        let mut problems: Vec<String> = [
            "Load image: nothing is chosen for image yet.",
            "The workflow has no output.",
            "Load mask: nothing is chosen for image yet.",
            "Sampler: steps is 0: at least 1",
            "Load image 2: nothing is chosen for image yet.",
        ]
        .map(str::to_owned)
        .into();
        super::once(&mut problems);
        assert_eq!(
            problems,
            [
                "Load image, Load mask, Load image 2: nothing is chosen for image yet.",
                "The workflow has no output.",
                "Sampler: steps is 0: at least 1",
            ]
        );
    }
}
