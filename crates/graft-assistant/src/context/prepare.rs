//! What the model reads of a workflow that is being prepared (`core-api.md` §8b). The user sees the same on a card, with its
//! buttons, so it is said in few words here.

use graft_core::{
    Preparation, PrepareFile, PrepareFileState, PreparePlan, PrepareState,
    types::fs_util::size_label,
};

/// The answer of `prepare_workflow`: the question was answered and the work has begun, or there was nothing to do.
pub fn begun(plan: &PreparePlan, work: &Preparation) -> String {
    let mut out = match work.state {
        PrepareState::Done if work.ready => {
            "Nothing is missing and the inputs are filled in: the workflow is ready to run.".into()
        }
        PrepareState::Done => String::from("There is nothing left to download."),
        PrepareState::Failed | PrepareState::Cancelled => state(work),
        _ => {
            let then = match work.then_run {
                true => "fills the inputs in and runs the workflow",
                false => "fills the inputs in and says when it is ready to run",
            };
            format!(
                "The user agreed. {} It goes on in the background, {then}; the user sees a card with the progress. You are done with it: do not wait, check or call this again.",
                state(work)
            )
        }
    };
    if !work.jobs.is_empty() {
        out.push_str(" The run is queued.");
    }
    if !work.state.is_over() {
        for f in &work.files {
            let mut rows = plan.downloads.iter();
            let row = rows.find(|d| d.plugin == f.plugin && d.model == f.model);
            let why = row.map_or("", |d| d.why.as_str());
            out.push_str(&format!("\n- {}, {}", f.title, size_label(f.bytes)));
            if !why.is_empty() {
                out.push_str(&format!(" ({why})"));
            }
        }
    }
    let mut left: Vec<&str> = work.problems.iter().map(String::as_str).collect();
    if left.is_empty() {
        left.extend(plan.unknown.iter().map(|u| u.message.as_str()));
        left.extend(plan.plugins.iter().map(|p| p.message.as_str()));
        left.extend(plan.problems.iter().map(String::as_str));
    }
    if !left.is_empty() {
        out.push_str("\nThe user still has to do this:\n- ");
        out.push_str(&left.join("\n- "));
    }
    out
}

/// How far it is, in one line: `2 of 5 files are here, 12.1 GB of 33.1 GB, paused`.
pub fn state(work: &Preparation) -> String {
    let parts = work.files.iter().chain(&work.python);
    let done = |f: &&PrepareFile| f.state == PrepareFileState::Done;
    let here = parts.clone().filter(done).count();
    let mut out = format!(
        "{here} of {} files are here, {} of {}",
        parts.clone().count(),
        size_label(work.done_bytes),
        size_label(work.total_bytes)
    );
    out.push_str(match work.state {
        PrepareState::Paused => ", paused",
        PrepareState::Failed => ", some failed (Retry is on the card)",
        PrepareState::Cancelled => ", cancelled",
        _ => "",
    });
    out.push('.');
    for f in parts {
        if let Some(p) = &f.problem {
            out.push_str(&format!("\n- {}: {}", f.title, p.message));
        }
    }
    out
}
